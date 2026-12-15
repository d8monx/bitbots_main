#include <bitbots_vision/model_path.hpp>
#include <cstdlib>
#include <filesystem>
#include <rclcpp/logging.hpp>
#include <string>

namespace bitbots_vision {
std::string resolve_model_path(const std::string& path, const rclcpp::Logger& logger) {
  if (std::filesystem::exists(path)) {
    return path;
  }
  // Try backward-compatible conda convention:  $CONDA_PREFIX/share/bitbots_model_<name>
  const char* prefix = std::getenv("CONDA_PREFIX");
  if (!prefix) {
    prefix = std::getenv("PIXI_PREFIX");
  }
  if (prefix) {
    const std::string resolved = std::string(prefix) + "/share/bitbots_model_" + path;
    if (std::filesystem::exists(resolved)) {
      RCLCPP_INFO(logger, "Resolved model path: %s", resolved.c_str());
      return resolved;
    }
  }
  RCLCPP_WARN(logger, "Model path '%s' does not exist and could not be resolved via CONDA_PREFIX / PIXI_PREFIX",
              path.c_str());
  return path;
}
}  // namespace bitbots_vision
