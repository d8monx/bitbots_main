#include <algorithm>
#include <bitbots_vision/onnx_session.hpp>
#include <cstdlib>
#include <filesystem>
#include <rclcpp/logging.hpp>
#include <stdexcept>

namespace bitbots_vision {

namespace {

// Allows forcing CPU-only inference at runtime (no rebuild needed), e.g. for
// dev-machine debugging or to work around a flaky/unavailable GPU EP on the robot.
bool cpu_fallback_forced() {
  const char* val = std::getenv("BITBOTS_VISION_FORCE_CPU");
  return val != nullptr && std::string(val) != "0" && std::string(val) != "";
}

// Builds a fresh SessionOptions with execution providers registered in
// priority order (TensorRT -> CUDA -> WebGPU), or CPU-only if force_cpu is set.
Ort::SessionOptions build_session_options(bool force_cpu, const rclcpp::Logger& logger) {
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1);
  session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  // Register execution providers in priority order.
  // Ort::GetAvailableProviders() returns providers compiled into this ORT build.
  // CUDA and TensorRT require typed registration APIs; other providers use the generic API.
  const auto available = Ort::GetAvailableProviders();
  auto has_ep = [&](const std::string& name) {
    return std::find(available.begin(), available.end(), name) != available.end();
  };

  if (force_cpu) {
    RCLCPP_WARN(logger, "Skipping all GPU execution providers, using CPU only");
  } else {
    // TRT and CUDA use typed registration APIs and dynamically load their provider shared
    // libraries at registration time. Wrap in try/catch so a missing system library
    // (e.g. libcublasLt.so) causes graceful fallback rather than a crash.
    if (has_ep("TensorrtExecutionProvider")) {
      try {
        OrtTensorRTProviderOptions trt_opts{};
        session_options.AppendExecutionProvider_TensorRT(trt_opts);
        RCLCPP_INFO(logger, "ONNX Runtime: registered TensorrtExecutionProvider");
      } catch (const Ort::Exception& e) {
        RCLCPP_WARN(logger, "TensorrtExecutionProvider unavailable: %s", e.what());
      }
    }

    if (has_ep("CUDAExecutionProvider")) {
      try {
        OrtCUDAProviderOptions cuda_opts{};
        session_options.AppendExecutionProvider_CUDA(cuda_opts);
        RCLCPP_INFO(logger, "ONNX Runtime: registered CUDAExecutionProvider");
      } catch (const Ort::Exception& e) {
        RCLCPP_WARN(logger, "CUDAExecutionProvider unavailable: %s", e.what());
      }
    }

    if (has_ep("WebGpuExecutionProvider")) {
      try {
        session_options.AppendExecutionProvider("WebGPU", {});
        RCLCPP_INFO(logger, "ONNX Runtime: registered WebGpuExecutionProvider");
      } catch (const Ort::Exception& e) {
        RCLCPP_WARN(logger, "WebGpuExecutionProvider unavailable: %s", e.what());
      }
    }
  }

  // List available providers for debugging
  RCLCPP_INFO(logger, "Available ONNX Runtime execution providers:");
  for (const auto& ep : available) {
    RCLCPP_INFO(logger, "  %s", ep.c_str());
  }

  // CPU is always the implicit fallback — no explicit registration needed.
  return session_options;
}

}  // namespace

std::unique_ptr<Ort::Session> create_onnx_session(const Ort::Env& env, const std::string& onnx_file,
                                                  const rclcpp::Logger& logger) {
  if (!std::filesystem::exists(onnx_file)) {
    throw std::runtime_error("ONNX model file not found: " + onnx_file);
  }

  const bool force_cpu = cpu_fallback_forced();
  if (force_cpu) {
    RCLCPP_WARN(logger, "BITBOTS_VISION_FORCE_CPU is set — forcing CPU-only inference");
  }

  RCLCPP_INFO(logger, "Loading ONNX model: %s", onnx_file.c_str());
  try {
    Ort::SessionOptions session_options = build_session_options(force_cpu, logger);
    return std::make_unique<Ort::Session>(env, onnx_file.c_str(), session_options);
  } catch (const Ort::Exception& e) {
    if (force_cpu) {
      throw;  // Already CPU-only — nothing left to fall back to.
    }
    // A registered GPU EP can fail not just at registration time but also
    // later, when ORT actually compiles the graph for it during session
    // creation (e.g. a WebGPU shader requiring f16 on a device without f16
    // support). That failure throws out of the Session constructor itself,
    // so it has to be caught here rather than around AppendExecutionProvider.
    RCLCPP_ERROR(logger, "Session creation with GPU execution providers failed (%s) — retrying CPU-only", e.what());
    Ort::SessionOptions cpu_only_options = build_session_options(true, logger);
    return std::make_unique<Ort::Session>(env, onnx_file.c_str(), cpu_only_options);
  }
}

}  // namespace bitbots_vision
