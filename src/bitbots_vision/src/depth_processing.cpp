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

cv::Mat colorize_depth(const cv::Mat& depth) {
  double min, max;
  cv::minMaxLoc(depth, &min, &max);
  // Map the nearest depth to 255 and the farthest to 0. A constant depth has no range to scale.
  const double scale = max > min ? 255.0 / (max - min) : 0.0;
  cv::Mat inverted, colored;
  depth.convertTo(inverted, CV_8UC1, -scale, max * scale);
  cv::applyColorMap(inverted, colored, cv::COLORMAP_TURBO);
  return colored;
}

}  // namespace bitbots_vision::processing
