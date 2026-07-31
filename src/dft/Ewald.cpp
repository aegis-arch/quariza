#include "dft/Ewald.hpp"
#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>

namespace quariza {

constexpr Real pi = std::numbers::pi;

Ewald::Ewald(const physics::PlaneWaveBasis &basis,
             const std::vector<AtomConfig> &atoms,
             const std::vector<Pseudopotential> &pseudos)
    : basis_(basis), atoms_(atoms) {

  // Map species to Z
  for (const auto &atom : atoms) {
    Real Z = 0.0;
    for (const auto &pp : pseudos) {
      if (pp.element == atom.species) {
        Z = pp.z_valence;
        break;
      }
    }
    atom_Z_.push_back(Z);
  }

  // Heuristic for alpha
  // alpha ~ 1/R_max ~ G_max
  // A standard choice is large enough so real space converges quickly
  // usually alpha approx 1.0 - 3.0 bohr^-1?
  // Quantum ESPRESSO uses alpha = 2.9 (example) but adapts.
  // We'll calculate an optimal alpha based on cell size.
  // Volume V. Radius R ~ V^(1/3).
  // alpha = sqrt(pi) / R_cut?

  // Let's use a fixed conservative value for now or a simple scaler.
  alpha_ = 0.5; // Decreased for safety, determines split between Real/Recip.

  // Cutoffs
  r_max_ = 4.0 / alpha_;          // ~8 sigma
  g_max_ = 4.0 * alpha_ * alpha_; // 4*alpha^2
}

Real Ewald::calculate_energy() const {
  Real E_ewald = 0.0;
  Real volume = basis_.volume();
  Real charge_sq_sum = 0.0;
  Real total_charge = 0.0;

  for (Real z : atom_Z_) {
    charge_sq_sum += z * z;
    total_charge += z;
  }

  // 1. Reciprocal Space Sum
  // Sum over G-vectors (excluding G=0)
  // We need G-vectors for Ewald, which might go higher than wavefunction
  // cutoff. Ideally we generate a separate set. For now, use basis vectors
  // (approximation). This is inaccurate if wavefunction cutoff is low! BUT:
  // Ewald converges purely on Gaussian width. If alpha is small, Recip sum
  // needs few Gs. If alpha is large, Real sum needs few Rs. With alpha=0.5,
  // exp(-G^2/4alpha^2) -> exp(-G^2). G^2=10 -> exp(-10) negligible. Our basis
  // usually goes up to G^2 ~ 20-50 Ry. So basis Gs are sufficient.

  const auto &g_vecs = basis_.g_vectors();

  for (const auto &g : g_vecs) {
    Real q2 = g.q2;
    if (q2 < 1e-9)
      continue; // Skip G=0

    // Structure Factor S(G) = sum_I Z_I exp(-i G.R_I)
    std::complex<Real> S_G(0.0, 0.0);
    for (size_t i = 0; i < atoms_.size(); ++i) {
      Real arg = g.vec.x * atoms_[i].position.x +
                 g.vec.y * atoms_[i].position.y +
                 g.vec.z * atoms_[i].position.z;
      S_G += std::polar(atom_Z_[i], -arg);
    }

    Real term =
        (2.0 * pi / volume) * std::exp(-q2 / (4.0 * alpha_ * alpha_)) / q2;
    E_ewald += term * std::norm(S_G); // norm is |S_G|^2
  }

  // 2. Real Space Sum
  // Sum over R lattice vectors and pairs (i, j)
  // Need to iterate lattice vectors R within r_max.
  // This requires neighbor lists or simple loop over a box of cells.
  // Simple implementation: Loop -2 to 2 cells.

  // Just use Minimum Image Convention for now?
  // Assuming unit cell is large enough (> 2*r_max).
  // If small cell, we need loop over R.
  // Let's loop over a small block of cells explicitly.

  // Lattice vectors
  Vector3 a1 = basis_.lattice_vectors()[0];
  Vector3 a2 = basis_.lattice_vectors()[1];
  Vector3 a3 = basis_.lattice_vectors()[2];

  int n_cells = 1; // +/- 1 unit cell

  for (int i1 = -n_cells; i1 <= n_cells; ++i1) {
    for (int i2 = -n_cells; i2 <= n_cells; ++i2) {
      for (int i3 = -n_cells; i3 <= n_cells; ++i3) {
        Vector3 R = a1 * (Real)i1 + a2 * (Real)i2 + a3 * (Real)i3;

        for (size_t i = 0; i < atoms_.size(); ++i) {
          for (size_t j = 0; j < atoms_.size(); ++j) {
            // Exclude self-interaction in central cell (i==j, R=0)
            if (i == j && i1 == 0 && i2 == 0 && i3 == 0)
              continue;

            // Avoid double counting (i,j) and (j,i) IF we loop full matrix?
            // Formula is 1/2 sum. So loop full is fine.

            Vector3 diff = atoms_[i].position - atoms_[j].position + R;
            Real dist = diff.norm();

            E_ewald +=
                0.5 * atom_Z_[i] * atom_Z_[j] * std::erfc(alpha_ * dist) / dist;
          }
        }
      }
    }
  }

  // 3. Self-interaction Correction (Gaussian self-energy)
  // Subtract interaction of Gaussian with itself at R=0
  Real self_energy = -(alpha_ / std::sqrt(pi)) * charge_sq_sum;
  E_ewald += self_energy;

  // 4. Background Neutralization (G=0 divergence)
  Real background =
      -(pi / (2.0 * volume * alpha_ * alpha_)) * total_charge * total_charge;
  E_ewald += background;

  return E_ewald;
}

std::vector<Vector3> Ewald::calculate_forces() const {
  std::vector<Vector3> forces(atoms_.size(), {0.0, 0.0, 0.0});
  Real volume = basis_.volume();

  // 1. Reciprocal Space Forces
  // F_I = Sum_G [ term(G) * d/dR_I |S(G)|^2 ]
  // |S|^2 = Sum_I Sum_J Z_I Z_J exp(i G (R_I - R_J))
  // d/dR_K |S|^2 = Sum_J Z_K Z_J i G exp(...) - Sum_I Z_I Z_K i G exp(...) ...
  // Easier: derivative of Energy term w.r.t R_I
  // E_G = coeff * | Sum_J Z_J exp(-i G R_J) |^2
  // dE_G/dR_I = coeff * ( S* dS/dR_I + S dS*/dR_I )
  // dS/dR_I = Z_I (-i G) exp(-i G R_I)

  const auto &g_vecs = basis_.g_vectors();

  for (const auto &g : g_vecs) {
    Real q2 = g.q2;
    if (q2 < 1e-9)
      continue;

    // Calculate Structure Factor S
    std::complex<Real> S(0.0, 0.0);
    for (size_t j = 0; j < atoms_.size(); ++j) {
      Real arg = g.vec.x * atoms_[j].position.x +
                 g.vec.y * atoms_[j].position.y +
                 g.vec.z * atoms_[j].position.z;
      S += std::polar(atom_Z_[j], -arg);
    }

    Real term =
        (2.0 * pi / volume) * std::exp(-q2 / (4.0 * alpha_ * alpha_)) / q2;

    for (size_t i = 0; i < atoms_.size(); ++i) {
      // dS/dR_I
      Real arg_i = g.vec.x * atoms_[i].position.x +
                   g.vec.y * atoms_[i].position.y +
                   g.vec.z * atoms_[i].position.z;

      std::complex<Real> dS_dR =
          std::polar(atom_Z_[i], -arg_i) * std::complex<Real>(0, -1);
      // We need vector components. The scalar part is common.
      // Force = - dE/dR
      // dE/dR = term * ( S^* dS + S dS^* )
      //       = term * 2 Real( S^* dS )

      Real common = 2.0 * term * (std::conj(S) * dS_dR).real();

      // Vector G
      forces[i] -=
          Vector3{g.vec.x * common, g.vec.y * common, g.vec.z * common};
    }
  }

  // 2. Real Space Forces
  // d/dR_I ( 0.5 * Z_I Z_J erfc(alpha r)/r )
  // derivative w.r.t r is ( -erfc/r^2 - 2 alpha/sqrt(pi) exp(-alpha^2 r^2)/r )
  // d r / d R_I = (R_I - R_J) / r

  Vector3 a1 = basis_.lattice_vectors()[0];
  Vector3 a2 = basis_.lattice_vectors()[1];
  Vector3 a3 = basis_.lattice_vectors()[2];

  int n_cells = 1;

  for (int i1 = -n_cells; i1 <= n_cells; ++i1) {
    for (int i2 = -n_cells; i2 <= n_cells; ++i2) {
      for (int i3 = -n_cells; i3 <= n_cells; ++i3) {
        Vector3 R = a1 * (Real)i1 + a2 * (Real)i2 + a3 * (Real)i3;

        for (size_t i = 0; i < atoms_.size(); ++i) {
          for (size_t j = 0; j < atoms_.size(); ++j) {
            if (i == j && i1 == 0 && i2 == 0 && i3 == 0)
              continue;

            // Vector r_ij = pos_i - pos_j + R_lattice
            // Wait, if we vary R_i, r increases?
            // Vector v = r_i - r_j + R.
            // dist = |v|.
            // d dist / d r_i = v / dist.

            Vector3 diff = atoms_[i].position - atoms_[j].position + R;
            Real r = diff.norm();

            // Derivative of potential function V(r) = erfc(a*r)/r
            // dV/dr = -erfc(ar)/r^2 - (2a/sqrt(pi) * exp(-a^2 r^2))/r
            Real term1 = std::erfc(alpha_ * r) / (r * r);
            Real term2 = (2.0 * alpha_ / std::sqrt(pi)) *
                         std::exp(-alpha_ * alpha_ * r * r) / r;
            Real dV_dr = -(term1 + term2);

            // Force on i due to j = - dE/dRi
            // E = Z_i Z_j V(r)
            // F_i = - Z_i Z_j dV/dr * (diff / r)

            Real force_scalar = -atom_Z_[i] * atom_Z_[j] * dV_dr / r;
            // Note: summation has 1/2 factor for pairs. But calculating force
            // on I sums over all J. The 1/2 in Energy handles double counting
            // (i,j) and (j,i). Force on I involves sum over J. If we loop i and
            // j, we are calculating F_i explicitly. NO 1/2 factor for Force.
            // Actually, the loop contains both (i,j) and (j,i).
            // If we compute Force[i], we just sum over j.
            // Wait, usually Real space sum is: E = 0.5 sum_i!=j V_ij.
            // F_k = - dE/dR_k = - 0.5 sum_i!=j dV_ij/dR_k
            // Only terms with i=k or j=k contribute.
            // i=k: sum_j dV_kj/dR_k. j=k: sum_i dV_ik/dR_k.
            // By symmetry V_kj = V_jk, sums are equal.
            // So F_k = - sum_j!=k dV_kj/dR_k.
            // Correct. The 1/2 cancels with the two terms.

            // BUT my loop computes Ewald energy with 0.5 factor.
            // I must NOT use the outer loop over i for forces if I simply want
            // to populate forces[i]. I CAN use the nested loop, but only add to
            // forces[i]. The term computed is force on i exerted by j.

            // So: force_scalar * diff is Force vector on I.

            forces[i] += diff * force_scalar;
          }
        }
      }
    }
  }

  return forces;
}

} // namespace quariza
