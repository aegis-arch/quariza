#pragma once

#include "core/Types.hpp"
#include <string>
#include <vector>

namespace quariza {

// Kleinman-Bylander projector
struct BetaProjector {
  int l;                    // Angular momentum quantum number
  int index;                // Projector index within PP
  std::vector<Real> beta_r; // β(r) on the radial mesh
};

struct Pseudopotential {
  std::string element;
  Real z_valence;
  std::string functional; // XC functional from UPF (e.g., "PBE", "LDA")
  Real mesh_size;
  std::vector<Real> r;
  std::vector<Real> rab;
  std::vector<Real> v_loc;

  // Non-local (KB) projectors
  int num_projectors = 0;
  std::vector<BetaProjector> betas;
  std::vector<std::vector<Real>> D_ij; // Coupling matrix D[i][j]
};

} // namespace quariza
