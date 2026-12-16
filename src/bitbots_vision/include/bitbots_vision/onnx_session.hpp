#pragma once

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

#include <memory>
#include <rclcpp/logger.hpp>
#include <string>

namespace bitbots_vision {

/// Create an ONNX Runtime session for the model file `onnx_file`, preferring GPU
/// execution providers and falling back to CPU-only.
/// `env` must outlive the returned session.
/// Throws if the file does not exist or no session can be created.
std::unique_ptr<Ort::Session> create_onnx_session(const Ort::Env& env, const std::string& onnx_file,
                                                  const rclcpp::Logger& logger);

}  // namespace bitbots_vision
