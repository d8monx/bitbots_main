#pragma once

#include <bitbots_vision/depth_model_config.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace bitbots_vision::processing {

/// Convert a BGR image (CV_8UC3) to the normalized RGB float tensor in CHW
/// layout that the depth model described by cfg expects.
std::vector<float> preprocess_image_depth(const cv::Mat& bgr, const DepthModelConfig& cfg);

/// Convert a depth image (CV_32FC1) to a BGR image (CV_8UC3) for humans, from
/// red (near) to blue (far). The colors are scaled to the range of this image,
/// so they cannot be compared between images.
cv::Mat colorize_depth(const cv::Mat& depth);

}  // namespace bitbots_vision::processing
