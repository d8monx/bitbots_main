#include <bitbots_vision/onnx_session.hpp>
#include <bitbots_vision/rfdetr_handler.hpp>
#include <bitbots_vision/rfdetr_processing.hpp>
#include <rclcpp/logging.hpp>
#include <stdexcept>
#include <string>

namespace bitbots_vision {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

RfdetrHandler::RfdetrHandler(const std::string& model_path, const ModelConfig& model_config, const RfdetrConfig& cfg,
                             const rclcpp::Logger& logger)
    : env_(ORT_LOGGING_LEVEL_WARNING, "bitbots_vision"), cfg_(cfg), logger_(logger) {
  det_class_names_ = model_config.detection_classes();

  init_session(model_path);
}

// ---------------------------------------------------------------------------
// init_session – loads the model and validates its inputs and outputs
// ---------------------------------------------------------------------------

void RfdetrHandler::init_session(const std::string& model_path) {
  session_ = create_onnx_session(env_, model_path + "/onnx/rfdetr.onnx", logger_);

  // ---- Introspect model I/O ----
  Ort::AllocatorWithDefaultOptions allocator;

  // Input
  auto in_name_ptr = session_->GetInputNameAllocated(0, allocator);
  input_name_ = std::string(in_name_ptr.get());
  input_shape_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  // Expected shape: [1, 3, H_net, W_net], fixed at 384x384 for the current RF-DETR export.
  if (const auto error = processing::check_input_shape(input_shape_)) {
    throw std::runtime_error("RF-DETR model " + *error);
  }
  // Preprocessing resizes to the network resolution, so it must be fixed.
  if (input_shape_[2] <= 0 || input_shape_[3] <= 0) {
    throw std::runtime_error("RF-DETR model input height and width must be static");
  }
  input_shape_[0] = 1;  // a dynamic batch dimension is run with batch size 1
  if (input_shape_[2] != 384 || input_shape_[3] != 384) {
    RCLCPP_WARN(logger_, "RF-DETR model input is %lldx%lld, expected 384x384 — proceeding anyway",
                static_cast<long long>(input_shape_[2]), static_cast<long long>(input_shape_[3]));
  }

  // Outputs — resolved by name (not position), since the output set/order
  // can vary between model exports (e.g. an older export without a
  // "line_mask" output).
  const size_t num_outputs = session_->GetOutputCount();
  for (size_t i = 0; i < num_outputs; ++i) {
    auto out_name_ptr = session_->GetOutputNameAllocated(i, allocator);
    output_names_.emplace_back(out_name_ptr.get());
    if (output_names_.back() == "dets") {
      dets_idx_ = static_cast<int>(i);
    } else if (output_names_.back() == "labels") {
      labels_idx_ = static_cast<int>(i);
    } else if (output_names_.back() == "line_mask") {
      line_mask_idx_ = static_cast<int>(i);
    }
  }

  if (dets_idx_ < 0 || labels_idx_ < 0) {
    throw std::runtime_error("RF-DETR model is missing a required 'dets' or 'labels' output");
  }
  if (line_mask_idx_ < 0) {
    RCLCPP_WARN(logger_, "RF-DETR model has no 'line_mask' output — line segmentation will be empty");
  }

  // Reject models that violate the output contract up front. Dynamic
  // dimensions are checked again against the actual outputs per inference.
  const auto output_shape = [this](int idx) {
    return session_->GetOutputTypeInfo(static_cast<size_t>(idx)).GetTensorTypeAndShapeInfo().GetShape();
  };
  if (const auto error =
          processing::check_detection_output_shapes(output_shape(dets_idx_), output_shape(labels_idx_))) {
    throw std::runtime_error("RF-DETR model " + *error);
  }
  if (line_mask_idx_ >= 0) {
    if (const auto error = processing::check_line_mask_output_shape(output_shape(line_mask_idx_))) {
      throw std::runtime_error("RF-DETR model " + *error);
    }
  }

  RCLCPP_INFO(logger_, "Model loaded – input '%s' [1, 3, %lld, %lld], %zu outputs (line_mask: %s)", input_name_.c_str(),
              static_cast<long long>(input_shape_[2]), static_cast<long long>(input_shape_[3]), num_outputs,
              line_mask_idx_ >= 0 ? "yes" : "no");
}

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

void RfdetrHandler::reconfigure(const RfdetrConfig& cfg) { cfg_ = cfg; }

void RfdetrHandler::set_image(const cv::Mat& bgr_image) {
  det_results_.clear();
  line_mask_result_ = cv::Mat();
  preprocess(bgr_image);
  prediction_is_fresh_ = false;
}

void RfdetrHandler::predict() {
  if (prediction_is_fresh_) {
    return;
  }
  run_inference();
  prediction_is_fresh_ = true;
}

std::vector<Candidate> RfdetrHandler::get_detection_candidates_for(const std::string& class_name) {
  predict();
  auto it = det_results_.find(class_name);
  return (it != det_results_.end()) ? it->second : std::vector<Candidate>{};
}

cv::Mat RfdetrHandler::get_line_mask() {
  predict();
  return line_mask_result_;
}

const std::vector<std::string>& RfdetrHandler::detection_class_names() const { return det_class_names_; }

// ---------------------------------------------------------------------------
// Preprocessing  (BGR uint8 → RGB float32, direct resize, CHW)
// ---------------------------------------------------------------------------

void RfdetrHandler::preprocess(const cv::Mat& bgr_image) {
  orig_h_ = bgr_image.rows;
  orig_w_ = bgr_image.cols;

  const int net_h = static_cast<int>(input_shape_[2]);
  const int net_w = static_cast<int>(input_shape_[3]);
  input_data_ = processing::preprocess_image_rfdetr(bgr_image, net_h, net_w);
  input_shape_[0] = 1;  // batch dimension is always 1
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

void RfdetrHandler::run_inference() {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data_.data(), input_data_.size(),
                                                            input_shape_.data(), input_shape_.size());

  const char* input_name_cstr = input_name_.c_str();
  std::vector<const char*> out_name_cstrs;
  for (const auto& n : output_names_) {
    out_name_cstrs.push_back(n.c_str());
  }

  auto outputs = session_->Run(Ort::RunOptions{nullptr}, &input_name_cstr, &input_tensor, 1, out_name_cstrs.data(),
                               out_name_cstrs.size());

  const auto& dets_out = outputs[static_cast<size_t>(dets_idx_)];
  const auto& labels_out = outputs[static_cast<size_t>(labels_idx_)];

  const auto dets_shape = dets_out.GetTensorTypeAndShapeInfo().GetShape();
  const auto labels_shape = labels_out.GetTensorTypeAndShapeInfo().GetShape();
  // The postprocessing indexes the raw buffers with sizes taken from these
  // shapes, so a mismatch would read out of bounds. Drop this frame instead.
  if (const auto error = processing::check_detection_output_shapes(dets_shape, labels_shape)) {
    RCLCPP_ERROR_THROTTLE(logger_, throttle_clock_, 5000, "Skipping frame: RF-DETR %s", error->c_str());
    return;
  }

  const int64_t num_dets = dets_shape[1];
  const int64_t num_classes = labels_shape[2];

  det_results_ = processing::postprocess_detections_rfdetr(
      dets_out.GetTensorData<float>(), labels_out.GetTensorData<float>(), num_dets, num_classes, det_class_names_,
      cfg_.class_conf_thresholds, cfg_.default_conf_threshold, orig_h_, orig_w_);

  if (line_mask_idx_ >= 0) {
    const auto& line_mask_out = outputs[static_cast<size_t>(line_mask_idx_)];
    const auto line_mask_shape = line_mask_out.GetTensorTypeAndShapeInfo().GetShape();
    if (const auto error = processing::check_line_mask_output_shape(line_mask_shape)) {
      RCLCPP_ERROR_THROTTLE(logger_, throttle_clock_, 5000, "Skipping line mask: RF-DETR %s", error->c_str());
    } else {
      const int mask_h = static_cast<int>(line_mask_shape[2]);
      const int mask_w = static_cast<int>(line_mask_shape[3]);
      line_mask_result_ = processing::postprocess_line_mask_rfdetr(line_mask_out.GetTensorData<float>(), mask_h, mask_w,
                                                                   cfg_.line_mask_threshold, orig_h_, orig_w_);
    }
  }
}

}  // namespace bitbots_vision
