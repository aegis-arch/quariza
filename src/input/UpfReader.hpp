#pragma once

#include "physics/Pseudopotential.hpp"
#include <filesystem>
#include <string>

namespace quariza {

class UpfReader {
public:
  static Pseudopotential read(const std::filesystem::path &filepath);
};

} // namespace quariza
