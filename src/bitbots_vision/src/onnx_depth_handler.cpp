#include <algorithm>
#include <array>
#include <bitbots_vision/depth_processing.hpp>
#include <bitbots_vision/onnx_depth_handler.hpp>
#include <bitbots_vision/onnx_session.hpp>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bitbots_vision {

OnnxDepthHandler::OnnxDepthHandler(const std::string& model_dir, const rclcpp::Logger& logger)
    : config_(DepthModelConfig::load_from(model_dir)),
      env_(ORT_LOGGING_LEVEL_WARNING, "bitbots_vision_depth"),
      session_(create_onnx_session(env_, model_dir + "/onnx/model.onnx", logger)) {
  // Fail at startup instead of on the first image if the config belongs to another model.
  const auto input_names = session_->GetInputNames();
  if (std::find(input_names.begin(), input_names.end(), config_.input_name) == input_names.end()) {
    throw std::runtime_error("Depth model in '" + model_dir + "' has no input '" + config_.input_name + "'");
  }
  const auto output_names = session_->GetOutputNames();
  if (std::find(output_names.begin(), output_names.end(), config_.depth_output_name) == output_names.end()) {
    throw std::runtime_error("Depth model in '" + model_dir + "' has no output '" + config_.depth_output_name + "'");
  }
}

cv::Mat OnnxDepthHandler::predict(const cv::Mat& bgr) {
  std::vector<float> input = processing::preprocess_image_depth(bgr, config_);

  // [batch, number of images, channels, height, width]
  const std::array<int64_t, 5> input_shape{1, 1, 3, config_.input_height, config_.input_width};
  const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  // The tensor only refers to the data in `input`, it does not copy it.
  const Ort::Value input_tensor =
      Ort::Value::CreateTensor<float>(memory_info, input.data(), input.size(), input_shape.data(), input_shape.size());

  // Request only the depth, the model's other outputs are not needed.
  const char* input_name = config_.input_name.c_str();
  const char* output_name = config_.depth_output_name.c_str();
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, &input_name, &input_tensor, 1, &output_name, 1);

  // The cv::Mat below reads height * width floats, so the shape has to match.
  const std::vector<int64_t> expected_shape{1, 1, config_.input_height, config_.input_width};
  if (outputs[0].GetTensorTypeAndShapeInfo().GetShape() != expected_shape) {
    throw std::runtime_error("Depth model output '" + config_.depth_output_name + "' has an unexpected shape");
  }

  // The data belongs to `outputs` and is freed when this function returns, so return a copy.
  const cv::Mat depth(config_.input_height, config_.input_width, CV_32FC1, outputs[0].GetTensorMutableData<float>());
  return depth.clone();
}

}  // namespace bitbots_vision
