#pragma once

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

#include <bitbots_vision/depth_model_config.hpp>
#include <memory>
#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>
#include <string>

namespace bitbots_vision {

/// Runs a depth model with ONNX Runtime.
class OnnxDepthHandler {
 public:
  /// Load `<model_dir>/model_config.yaml` and `<model_dir>/onnx/model.onnx`.
  /// Throws if the model cannot be loaded or does not match its config.
  OnnxDepthHandler(const std::string& model_dir, const rclcpp::Logger& logger);

  /// Estimate the depth of a BGR image (CV_8UC3).
  /// Returns a CV_32FC1 image at the model's input resolution. Larger values
  /// are farther away, the unit depends on `config().depth_kind`.
  cv::Mat predict(const cv::Mat& bgr);

  const DepthModelConfig& config() const { return config_; }

 private:
  DepthModelConfig config_;
  // The environment has to outlive the session, so it is declared first.
  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
};

}  // namespace bitbots_vision
