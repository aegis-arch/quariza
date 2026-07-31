#pragma once

#include "core/Types.hpp"
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace quariza {

struct AtomConfig {
  std::string species;
  Vector3 position;
};

struct SystemConfig {
  std::string name;
  Matrix33 lattice_vectors;
  Real cutoff_energy = 0.0;
  std::string functional = "LDA"; // Default XC functional
};

struct ElectronsConfig {
  Real mixing_beta = 0.7;
  std::string diagonalization = "davidson"; // Default
};

struct OptimizationConfig {
  bool optimize = false;
  Real force_tolerance = 1e-3;
  size_t max_iterations = 50;
  Real learning_rate = 0.1;
};

struct Config {
  SystemConfig system;
  ElectronsConfig electrons;
  OptimizationConfig optimization;
  std::vector<AtomConfig> atoms;
  std::map<std::string, std::string> pseudos;
};

} // namespace quariza
