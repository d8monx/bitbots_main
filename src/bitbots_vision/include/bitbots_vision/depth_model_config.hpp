#pragma once

#include <array>
#include <string>

namespace bitbots_vision {

enum class DepthKind { RELATIVE, METRIC };

struct DepthModelConfig {
  std::string input_name;
  int input_height, input_width;
  std::array<float, 3> mean;  // RGB order
  std::array<float, 3> std;   // RGB order
  std::string depth_output_name;
  DepthKind depth_kind;

  /// Load from `<model_dir>/model_config.yaml`. Throws std::runtime_error
  /// if the file or a field is missing or invalid
  static DepthModelConfig load_from(const std::string& model_dir);
};

}  // namespace bitbots_vision
