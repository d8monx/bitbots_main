#include <gtest/gtest.h>
#include <unistd.h>

#include <bitbots_vision/model_config.hpp>
#include <bitbots_vision/onnx_session.hpp>
#include <bitbots_vision/rfdetr_handler.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <rclcpp/logger.hpp>
#include <stdexcept>
#include <string>

using bitbots_vision::create_onnx_session;
using bitbots_vision::ModelConfig;
using bitbots_vision::RfdetrConfig;
using bitbots_vision::RfdetrHandler;

namespace {

/// Find an installed `bitbots_model_*` package that contains an RF-DETR model.
/// Searching instead of naming the package keeps the test valid when the
/// default model is replaced.
std::optional<std::string> find_installed_rfdetr_model() {
  const char* prefix = std::getenv("CONDA_PREFIX");
  if (!prefix) {
    return std::nullopt;
  }
  const std::filesystem::path share = std::filesystem::path(prefix) / "share";
  if (!std::filesystem::is_directory(share)) {
    return std::nullopt;
  }
  for (const auto& entry : std::filesystem::directory_iterator(share)) {
    const bool is_model_package = entry.path().filename().string().rfind("bitbots_model_", 0) == 0;
    if (is_model_package && std::filesystem::exists(entry.path() / "onnx" / "rfdetr.onnx")) {
      return entry.path().string();
    }
  }
  return std::nullopt;
}

/// Forces CPU inference, so the result does not depend on the GPU and drivers
/// of the machine running the tests.
class OnnxSession : public ::testing::Test {
 protected:
  void SetUp() override { setenv("BITBOTS_VISION_FORCE_CPU", "1", /*overwrite=*/1); }
  void TearDown() override { unsetenv("BITBOTS_VISION_FORCE_CPU"); }

  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "test_onnx_session"};
  rclcpp::Logger logger_ = rclcpp::get_logger("test_onnx_session");
};

}  // namespace

TEST_F(OnnxSession, ThrowsWhenFileIsMissing) {
  EXPECT_THROW(create_onnx_session(env_, "/nonexistent/model.onnx", logger_), std::runtime_error);
}

TEST_F(OnnxSession, ThrowsWhenFileIsNotAModel) {
  const auto file =
      std::filesystem::temp_directory_path() / ("bitbots_vision_invalid_model_" + std::to_string(getpid()) + ".onnx");
  std::ofstream(file) << "not an ONNX model";

  EXPECT_THROW(create_onnx_session(env_, file.string(), logger_), Ort::Exception);

  std::filesystem::remove(file);
}

TEST_F(OnnxSession, RfdetrHandlerLoadsAndRunsInstalledModel) {
  const auto model_dir = find_installed_rfdetr_model();
  if (!model_dir) {
    GTEST_SKIP() << "No RF-DETR model package is installed";
  }

  const auto model_config = ModelConfig::load_from(*model_dir);
  std::unique_ptr<RfdetrHandler> handler;
  ASSERT_NO_THROW(handler = std::make_unique<RfdetrHandler>(*model_dir, model_config, RfdetrConfig{}, logger_));
  EXPECT_EQ(handler->detection_class_names(), model_config.detection_classes());

  // Detections on a blank image are up to the model, so only check that inference runs.
  const cv::Mat image = cv::Mat::zeros(480, 640, CV_8UC3);
  handler->set_image(image);
  ASSERT_NO_THROW(handler->predict());

  // The line mask is optional, but has to match the input image if the model provides it.
  const cv::Mat line_mask = handler->get_line_mask();
  if (!line_mask.empty()) {
    EXPECT_EQ(line_mask.size(), image.size());
  }
}
