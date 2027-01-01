#include <gtest/gtest.h>

#include <bitbots_vision/onnx_depth_handler.hpp>
#include <cstdlib>
#include <filesystem>
#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>
#include <stdexcept>
#include <string>

using bitbots_vision::OnnxDepthHandler;

namespace {

/// Forces CPU inference, so the result does not depend on the GPU and drivers
/// of the machine running the tests.
class OnnxDepthHandlerTest : public ::testing::Test {
 protected:
  void SetUp() override { setenv("BITBOTS_VISION_FORCE_CPU", "1", /*overwrite=*/1); }
  void TearDown() override { unsetenv("BITBOTS_VISION_FORCE_CPU"); }

  rclcpp::Logger logger_ = rclcpp::get_logger("test_onnx_depth_handler");
};

}  // namespace

TEST_F(OnnxDepthHandlerTest, ThrowsWhenModelDirectoryIsMissing) {
  EXPECT_THROW(OnnxDepthHandler("/nonexistent", logger_), std::runtime_error);
}

TEST_F(OnnxDepthHandlerTest, PredictsDepthForEveryPixel) {
  // The model weights are not part of the repository and have to be downloaded.
  const std::string model_dir = std::string(BITBOTS_VISION_MODELS_DIR) + "/da3-small";
  if (!std::filesystem::exists(model_dir + "/onnx/model.onnx")) {
    GTEST_SKIP() << "No depth model found in " << model_dir;
  }
  OnnxDepthHandler handler(model_dir, logger_);

  // Random noise instead of a real image, because only the output format is checked.
  cv::Mat image(480, 640, CV_8UC3);
  cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(256));
  const cv::Mat depth = handler.predict(image);

  EXPECT_EQ(depth.type(), CV_32FC1);
  EXPECT_EQ(depth.cols, handler.config().input_width);
  EXPECT_EQ(depth.rows, handler.config().input_height);
  EXPECT_TRUE(cv::checkRange(depth)) << "Depth contains NaN or infinity";
}
