#include <bitbots_vision/depth_processing.hpp>
#include <opencv2/imgproc.hpp>

namespace bitbots_vision::processing {

std::vector<float> preprocess_image_depth(const cv::Mat& bgr, const DepthModelConfig& cfg) {
  const cv::Size size(cfg.input_width, cfg.input_height);
  // Same rule as the official DA3 preprocessing: cubic when upscaling, area when downscaling
  const bool upscale = size.area() > bgr.size().area();
  cv::Mat rgb;
  cv::resize(bgr, rgb, size, 0, 0, upscale ? cv::INTER_CUBIC : cv::INTER_AREA);
  cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
  std::vector<float> tensor(cfg.input_width * cfg.input_height * 3);
  for (int c = 0; c < 3; ++c) {
    for (int h = 0; h < cfg.input_height; ++h) {
      for (int w = 0; w < cfg.input_width; ++w) {
        const float value = rgb.at<cv::Vec3b>(h, w)[c] / 255.0f;
        tensor[c * cfg.input_height * cfg.input_width + h * cfg.input_width + w] = (value - cfg.mean[c]) / cfg.std[c];
      }
    }
  }

  return tensor;
}

}  // namespace bitbots_vision::processing
