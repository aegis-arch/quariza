#pragma once

#include "core/Types.hpp"
#include "input/Config.hpp" // For AtomConfig
#include "physics/PlaneWaveBasis.hpp"
#include "physics/Pseudopotential.hpp"
#include <vector>

namespace quariza {

class Ewald {
public:
  Ewald(const physics::PlaneWaveBasis &basis,
        const std::vector<AtomConfig> &atoms,
        const std::vector<Pseudopotential> &pseudos);

  // Calculate Ewald Energy (Ion-Ion Interaction)
  Real calculate_energy() const;

  // Calculate Ewald Forces
  std::vector<Vector3> calculate_forces() const;

private:
  const physics::PlaneWaveBasis &basis_;
  const std::vector<AtomConfig> &atoms_;

  // Map from species string to valence charge Z
  // We can just store a vector of Z for each atom for speed
  std::vector<Real> atom_Z_;

  Real alpha_; // Ewald convergence parameter
  Real r_max_; // Real space cutoff
  Real g_max_; // Reciprocal space cutoff (separate from wavefunctions)
};

} // namespace quariza
