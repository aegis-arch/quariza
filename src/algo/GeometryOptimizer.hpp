#pragma once

#include "core/Types.hpp"
#include "input/Config.hpp"
#include "physics/Forces.hpp"
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

namespace quariza {

class GeometryOptimizer {
public:
  using EnergyForceCalc =
      std::function<std::pair<Real, Forces>(const std::vector<AtomConfig> &)>;

  struct Params {
    Real learning_rate = 0.1;    // Alpha for SD
    Real force_tolerance = 1e-3; // Force convergence criterion (Ha/Bohr)
    int max_iterations = 50;
  };

  GeometryOptimizer(const Params &params) : params_(params) {}

  // Optimize geometry
  // Returns final energy
  // Updates atoms vector in-place
  Real optimize(std::vector<AtomConfig> &atoms, EnergyForceCalc calc_func) {
    std::cout << "Starting Geometry Optimization (Steepest Descent)\n";
    std::cout << "Tolerance: " << params_.force_tolerance << " Ha/Bohr\n";

    Real current_energy = 0.0;

    for (int iter = 0; iter < params_.max_iterations; ++iter) {
      // 1. Calculate Energy and Forces
      // We pass current atoms config
      // But wait, the Hamiltonian usually holds const ref to atoms?
      // If we change atoms, we need to Re-build Hamiltonian (or at least
      // Local/NonLocal potentials/Ewald). Our callback 'calc_func' should
      // handle this re-initialization.

      auto [energy, forces] = calc_func(atoms);
      current_energy = energy;

      // 2. Check Convergence
      Real max_force = 0.0;
      Real rms_force = 0.0;
      for (const auto &f : forces.total) {
        Real norm = f.norm();
        if (norm > max_force)
          max_force = norm;
        rms_force += norm * norm;
      }
      rms_force = std::sqrt(rms_force / atoms.size());

      std::cout << "GeoOpt Iter " << iter << ": E = " << std::setprecision(8)
                << energy << " Ha, Max Force = " << max_force << " Ha/Bohr"
                << std::endl;

      if (max_force < params_.force_tolerance) {
        std::cout << "Geometry Optimization Converged!\n";
        return current_energy;
      }

      // 3. Update Positions (Steepest Descent)
      // R_new = R_old + alpha * F  (Force is negative gradient, so we ADD
      // force) F = -dE/dR. We want to move against gradient -> - (dE/dR) = F.
      // Yes, move along Force.

      for (size_t i = 0; i < atoms.size(); ++i) {
        atoms[i].position =
            atoms[i].position + forces.total[i] * params_.learning_rate;
      }
    }

    std::cout << "Geometry Optimization reached max iterations.\n";
    return current_energy;
  }

private:
  Params params_;
};

} // namespace quariza
