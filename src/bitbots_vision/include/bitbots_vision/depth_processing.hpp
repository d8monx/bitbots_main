#pragma once

#include <bitbots_vision/depth_model_config.hpp>
#include <opencv2/core.hpp>
#include <vector>

namespace bitbots_vision::processing {

/// Convert a BGR image (CV_8UC3) to the normalized RGB float tensor in CHW
/// layout that the depth model described by cfg expects.
std::vector<float> preprocess_image_depth(const cv::Mat& bgr, const DepthModelConfig& cfg);

}  // namespace bitbots_vision::processing
