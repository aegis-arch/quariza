#pragma once

#include "Config.hpp"
#include <filesystem>
#include <string>

namespace quariza {

class Parser {
public:
  static Config parse(const std::filesystem::path &filepath);
};

} // namespace quariza
