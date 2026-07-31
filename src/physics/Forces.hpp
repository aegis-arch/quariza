#pragma once

#include "core/Types.hpp"
#include <vector>

namespace quariza {

// Represents the forces acting on atoms
struct Forces {
  // Force vectors for each atom [atom_index][xyz]
  std::vector<Vector3> total;
  std::vector<Vector3> ewald;
  std::vector<Vector3> local;
  std::vector<Vector3> nonlocal;
  std::vector<Vector3> scc; // Stress/Self-consistency corrections

  void resize(size_t num_atoms) {
    total.assign(num_atoms, {0.0, 0.0, 0.0});
    ewald.assign(num_atoms, {0.0, 0.0, 0.0});
    local.assign(num_atoms, {0.0, 0.0, 0.0});
    nonlocal.assign(num_atoms, {0.0, 0.0, 0.0});
    scc.assign(num_atoms, {0.0, 0.0, 0.0});
  }

  void reset() {
    std::fill(total.begin(), total.end(), Vector3{0.0, 0.0, 0.0});
    std::fill(ewald.begin(), ewald.end(), Vector3{0.0, 0.0, 0.0});
    std::fill(local.begin(), local.end(), Vector3{0.0, 0.0, 0.0});
    std::fill(nonlocal.begin(), nonlocal.end(), Vector3{0.0, 0.0, 0.0});
    std::fill(scc.begin(), scc.end(), Vector3{0.0, 0.0, 0.0});
  }

  void sum() {
    for (size_t i = 0; i < total.size(); ++i) {
      total[i] = ewald[i] + local[i] + nonlocal[i] + scc[i];
    }
  }
};

} // namespace quariza
