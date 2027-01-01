#include <gtest/gtest.h>

#include <bitbots_vision/depth_processing.hpp>
#include <opencv2/core.hpp>

using bitbots_vision::processing::colorize_depth;

TEST(ColorizeDepth, KeepsSizeAndReturnsColorImage) {
  cv::Mat depth(4, 6, CV_32FC1);
  cv::randu(depth, 1.0f, 5.0f);

  const cv::Mat colored = colorize_depth(depth);

  EXPECT_EQ(colored.size(), depth.size());
  EXPECT_EQ(colored.type(), CV_8UC3);
}

TEST(ColorizeDepth, NearIsRedAndFarIsBlue) {
  const cv::Mat depth = (cv::Mat_<float>(1, 3) << 1.0f, 2.0f, 3.0f);

  const cv::Mat colored = colorize_depth(depth);

  const auto near = colored.at<cv::Vec3b>(0, 0);
  const auto far = colored.at<cv::Vec3b>(0, 2);
  EXPECT_GT(near[2], near[0]);
  EXPECT_GT(far[0], far[2]);
}

TEST(ColorizeDepth, ConstantDepthGivesOneColor) {
  const cv::Mat depth(3, 3, CV_32FC1, cv::Scalar(2.0f));

  const cv::Mat colored = colorize_depth(depth);

  EXPECT_EQ(colored.at<cv::Vec3b>(0, 0), colored.at<cv::Vec3b>(2, 2));
}
