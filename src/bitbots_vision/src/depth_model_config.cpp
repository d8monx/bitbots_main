#include <yaml-cpp/yaml.h>

#include <bitbots_vision/depth_model_config.hpp>
#include <filesystem>
#include <stdexcept>

namespace bitbots_vision {

DepthModelConfig DepthModelConfig::load_from(const std::string& model_dir) {
  const std::string path = model_dir + "/model_config.yaml";
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("model_config.yaml not found at: " + path);
  }

  YAML::Node root = YAML::LoadFile(path);

  DepthModelConfig cfg;

  cfg.input_name = root["input"]["name"].as<std::string>();
  cfg.input_height = root["input"]["height"].as<int>();
  cfg.input_width = root["input"]["width"].as<int>();
  cfg.mean = root["input"]["mean"].as<std::array<float, 3>>();
  cfg.std = root["input"]["std"].as<std::array<float, 3>>();
  cfg.depth_output_name = root["output"]["depth"]["name"].as<std::string>();
  std::string depth_kind_str = root["output"]["depth"]["kind"].as<std::string>();

  // The model splits the image into square patches, so both sides must be
  // multiples of the patch size.
  int patch_size = root["input"]["patch_size"].as<int>();
  if (patch_size <= 0) {
    throw std::runtime_error("model_config.yaml at '" + path + "' has invalid input.patch_size");
  }

  if (cfg.input_height <= 0 || cfg.input_width <= 0) {
    throw std::runtime_error("model_config.yaml at '" + path + "' has invalid input dimensions");
  }

  if (cfg.input_height % patch_size != 0 or cfg.input_width % patch_size != 0) {
    throw std::runtime_error("model_config.yaml at '" + path +
                             "' has input dimensions not divisible by input.patch_size");
  }

  for (const auto value : cfg.std) {
    if (value <= 0) {
      throw std::runtime_error("model_config.yaml at '" + path + "' has invalid input.std value");
    }
  }

  std::string color_order = root["input"]["channel_order"].as<std::string>();
  if (color_order != "rgb") {
    throw std::runtime_error("model_config.yaml at '" + path + "' has an invalid channel order. It should be rgb");
  }

  if (depth_kind_str == "relative") {
    cfg.depth_kind = DepthKind::RELATIVE;
  } else if (depth_kind_str == "metric") {
    cfg.depth_kind = DepthKind::METRIC;
  } else {
    throw std::runtime_error("model_config.yaml at '" + path + "' has invalid depth.kind");
  }

  return cfg;
}

}  // namespace bitbots_vision
