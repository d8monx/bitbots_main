#pragma once

#include <rclcpp/logger.hpp>
#include <string>

namespace bitbots_vision {

/// Resolve a model path to a model directory. `path` is either an existing
/// path or the name of an installed `bitbots_model_<name>` package.
/// Logs a warning and returns `path` unchanged if neither exists.
std::string resolve_model_path(const std::string& path, const rclcpp::Logger& logger);

}  // namespace bitbots_vision
