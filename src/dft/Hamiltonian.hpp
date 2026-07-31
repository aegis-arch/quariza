#pragma once

#include "core/Types.hpp"
#include <vector>

namespace quariza {

// Abstract interface for Hamiltonian operator
// Represents H = T + V_local + V_nonlocal
class Hamiltonian {
public:
  virtual ~Hamiltonian() = default;

  // Apply H to a wavefunction vector psi_in, result in psi_out
  // |psi_out> = H |psi_in>
  virtual void apply(const std::vector<Real> &psi_in,
                     std::vector<Real> &psi_out) const = 0;

  // Get dimension of the basis set
  virtual size_t dimension() const = 0;

  // Apply Preconditioner K to residual R
  // out = K * in. Typically K ~ 1/T
  virtual void apply_preconditioner(const std::vector<Real> &in,
                                    std::vector<Real> &out) const = 0;
};

} // namespace quariza
