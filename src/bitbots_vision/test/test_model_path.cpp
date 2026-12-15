#include <gtest/gtest.h>
#include <unistd.h>

#include <bitbots_vision/model_path.hpp>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <rclcpp/logger.hpp>
#include <string>

using bitbots_vision::resolve_model_path;

namespace {

/// Sets or unsets an environment variable and restores its old value on
/// destruction, so the tests neither depend on nor change the Pixi environment
/// they run in.
class ScopedEnv {
 public:
  ScopedEnv(const std::string& name, const std::optional<std::string>& value) : name_(name) {
    if (const char* old_value = std::getenv(name.c_str())) {
      old_value_ = old_value;
    }
    set(value);
  }
  ~ScopedEnv() { set(old_value_); }

  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set(const std::optional<std::string>& value) {
    if (value) {
      setenv(name_.c_str(), value->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  std::string name_;
  std::optional<std::string> old_value_;
};

/// Provides an empty temporary directory that is removed after each test.
class ModelPath : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = std::filesystem::temp_directory_path() / ("bitbots_vision_model_path_test_" + std::to_string(getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
  }

  void TearDown() override { std::filesystem::remove_all(root_); }

  /// Create the directory of an installed model package and return its path.
  std::string install_model(const std::string& prefix, const std::string& model_name) const {
    const auto dir = root_ / prefix / "share" / ("bitbots_model_" + model_name);
    std::filesystem::create_directories(dir);
    return dir.string();
  }

  std::string prefix_path(const std::string& prefix) const { return (root_ / prefix).string(); }

  std::filesystem::path root_;
  rclcpp::Logger logger_ = rclcpp::get_logger("test_model_path");
};

}  // namespace

TEST_F(ModelPath, ReturnsExistingPathUnchanged) {
  const std::string dir = (root_ / "my_model").string();
  std::filesystem::create_directories(dir);

  EXPECT_EQ(resolve_model_path(dir, logger_), dir);
}

TEST_F(ModelPath, ResolvesPackageNameViaCondaPrefix) {
  const std::string installed = install_model("conda", "my_model");
  const ScopedEnv conda("CONDA_PREFIX", prefix_path("conda"));
  const ScopedEnv pixi("PIXI_PREFIX", std::nullopt);

  EXPECT_EQ(resolve_model_path("my_model", logger_), installed);
}

TEST_F(ModelPath, UsesPixiPrefixWhenCondaPrefixIsUnset) {
  const std::string installed = install_model("pixi", "my_model");
  const ScopedEnv conda("CONDA_PREFIX", std::nullopt);
  const ScopedEnv pixi("PIXI_PREFIX", prefix_path("pixi"));

  EXPECT_EQ(resolve_model_path("my_model", logger_), installed);
}

TEST_F(ModelPath, PrefersCondaPrefixOverPixiPrefix) {
  const std::string conda_model = install_model("conda", "my_model");
  install_model("pixi", "my_model");
  const ScopedEnv conda("CONDA_PREFIX", prefix_path("conda"));
  const ScopedEnv pixi("PIXI_PREFIX", prefix_path("pixi"));

  EXPECT_EQ(resolve_model_path("my_model", logger_), conda_model);
}

TEST_F(ModelPath, ReturnsUnknownNameUnchanged) {
  const ScopedEnv conda("CONDA_PREFIX", prefix_path("conda"));
  const ScopedEnv pixi("PIXI_PREFIX", std::nullopt);

  EXPECT_EQ(resolve_model_path("missing_model", logger_), "missing_model");
}

TEST_F(ModelPath, ReturnsNameUnchangedWithoutAnyPrefix) {
  const ScopedEnv conda("CONDA_PREFIX", std::nullopt);
  const ScopedEnv pixi("PIXI_PREFIX", std::nullopt);

  EXPECT_EQ(resolve_model_path("my_model", logger_), "my_model");
}
