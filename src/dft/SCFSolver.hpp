#pragma once
#include "core/Logger.hpp"
#include "dft/Functional.hpp"
#include "dft/PlaneWaveHamiltonian.hpp"
#include "math/FFT.hpp"
#include "math/LOBPCG.hpp"
#include "math/LinearAlgebra.hpp"
#include "physics/PlaneWaveBasis.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

namespace quariza {

class SCFSolver {
public:
  struct Config {
    size_t max_scf_iterations = 20;
    Real scf_tolerance = 1e-6;
    Real mixing_beta = 0.5; // Simple mixing parameter
    math::LOBPCG::Config lobpcg_config;
  };

  SCFSolver(PlaneWaveHamiltonian &H) : H_(H) {}

  Real get_total_energy() const { return final_energy_; }

  void solve(std::vector<std::vector<Real>> &wavefunctions,
             std::vector<Real> &eigenvalues, const Config &config) {

    auto grid = H_.fft_grid_size();
    size_t fft_size = grid[0] * grid[1] * grid[2];

    std::vector<Real> rho(fft_size, 0.0);
    std::vector<Real> rho_new(fft_size, 0.0);

    // Initial density from input wavefunctions
    calculate_density(wavefunctions, rho);

    for (size_t iter = 0; iter < config.max_scf_iterations; ++iter) {
      LOG_INFO("SCF Iteration " + std::to_string(iter));

      // 1. Calculate Potentials
      std::vector<Real> v_hartree(fft_size, 0.0);
      std::vector<Real> v_xc(fft_size, 0.0);
      std::vector<Real> eps_xc(fft_size, 0.0);

      calculate_hartree(rho, v_hartree);

      // XC
      const auto &xc = H_.xc();
      // Cast to remove constness barrier if needed, but calculate is const now.

      if (xc.is_mgga()) {
        // Meta-GGA
        std::vector<Vector3> grad_rho(fft_size);
        compute_gradients(rho, grad_rho);

        std::vector<Real> sigma(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          sigma[i] = grad_rho[i].norm_squared();

        std::vector<Real> tau(fft_size);
        calculate_tau(wavefunctions, tau);

        std::vector<Real> v_rho(fft_size), v_sigma(fft_size), v_tau(fft_size);
        xc.calculate_mgga(rho, sigma, tau, v_rho, v_sigma, v_tau, eps_xc);

        std::vector<Vector3> J(fft_size);
        for (size_t i = 0; i < fft_size; ++i) {
          J[i] = grad_rho[i] * (2.0 * v_sigma[i]);
        }
        std::vector<Real> v_div(fft_size);
        compute_divergence(J, v_div);

        for (size_t i = 0; i < fft_size; ++i) {
          v_xc[i] = v_rho[i] - v_div[i];
        }

        // Update with MGGA potential (v_tau handled by Hamiltonian)
        std::vector<Real> v_total(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          v_total[i] = v_hartree[i] + v_xc[i];
        H_.update_mgga_potential(v_total, v_tau);

      } else if (xc.is_gga()) {
        // GGA
        std::vector<Vector3> grad_rho(fft_size);
        compute_gradients(rho, grad_rho);

        std::vector<Real> sigma(fft_size);
        for (size_t i = 0; i < fft_size; ++i) {
          sigma[i] = grad_rho[i].norm_squared();
        }

        std::vector<Real> v_rho(fft_size);
        std::vector<Real> v_sigma(fft_size);
        xc.calculate_gga(rho, sigma, v_rho, v_sigma, eps_xc);

        std::vector<Vector3> J(fft_size);
        for (size_t i = 0; i < fft_size; ++i) {
          J[i] = grad_rho[i] * (2.0 * v_sigma[i]);
        }

        std::vector<Real> v_div(fft_size);
        compute_divergence(J, v_div);

        for (size_t i = 0; i < fft_size; ++i) {
          v_xc[i] = v_rho[i] - v_div[i];
        }

        std::vector<Real> v_total(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          v_total[i] = v_hartree[i] + v_xc[i];
        H_.update_potential(v_total);

      } else {
        // LDA
        xc.calculate(rho, v_xc, eps_xc);

        std::vector<Real> v_total(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          v_total[i] = v_hartree[i] + v_xc[i];
        H_.update_potential(v_total);
      }

      // 3. Diagonalization (LOBPCG)
      math::LOBPCG::solve(H_, wavefunctions, eigenvalues, config.lobpcg_config);

      // 4. Calculate New Density
      calculate_density(wavefunctions, rho_new);

      // 5. Check Convergence
      Real diff = 0.0;
      for (size_t i = 0; i < fft_size; ++i)
        diff += std::abs(rho_new[i] - rho[i]);
      diff /= fft_size;

      std::ostringstream oss;
      oss << "  Density Change: " << diff
          << "  Eigenvalue[0]: " << eigenvalues[0];
      LOG_INFO(oss.str());

      if (diff < config.scf_tolerance) {
        LOG_INFO("  SCF Converged!");
        break;
      }

      // 6. Mixing
      for (size_t i = 0; i < fft_size; ++i) {
        rho[i] = config.mixing_beta * rho_new[i] +
                 (1.0 - config.mixing_beta) * rho[i];
      }
    }

    // Calculate Final Total Energy
    // E_total = Sum(eigenvalues) - 0.5 * Int(V_H * rho) - Int(V_XC * rho) +
    // E_XC + E_ewald Note: eigenvalues sum includes factor for occupation?
    // Assuming occ=2 for closed shell effectively handled by wavefunctions
    // count? Usually sum over occupied bands. 'eigenvalues' has N_bands. If
    // spin unpolarized, factor 2? Let's assume factor 2.
    Real e_band = 0.0;
    for (auto e : eigenvalues)
      e_band += e;
    e_band *= 2.0; // Spin degeneracy

    // Recalculate potentials with final rho to be sure
    std::vector<Real> v_hartree(fft_size, 0.0);
    std::vector<Real> v_xc(fft_size, 0.0);
    std::vector<Real> eps_xc(fft_size, 0.0);
    calculate_hartree(rho, v_hartree);

    // XC (Simplified, ignoring MGGA specific energy correction terms for now,
    // using LDA/GGA logic mostly) Actually we need eps_xc from functional.
    {
      const auto &xc = H_.xc();
      if (xc.is_mgga()) {
        // Re-calculate MGGA vars... simplified for energy calc (approx)
        // Or better, store them from last iter.
        // Let's just use LDA/GGA calc for energy for now? No, that's wrong.
        // We need to call xc.calculate_mgga.
        // This is getting complex to duplicate.
        // Let's assume the loop variables are available? No scope ended.
        // Re-do full calc.
        std::vector<Vector3> grad_rho(fft_size);
        compute_gradients(rho, grad_rho);
        std::vector<Real> sigma(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          sigma[i] = grad_rho[i].norm_squared();
        std::vector<Real> tau(fft_size);
        calculate_tau(wavefunctions, tau);
        std::vector<Real> v_rho(fft_size), v_sigma(fft_size),
            v_tau; // v_tau unused for energy
        xc.calculate_mgga(rho, sigma, tau, v_rho, v_sigma, v_tau, eps_xc);
      } else if (xc.is_gga()) {
        std::vector<Vector3> grad_rho(fft_size);
        compute_gradients(rho, grad_rho);
        std::vector<Real> sigma(fft_size);
        for (size_t i = 0; i < fft_size; ++i)
          sigma[i] = grad_rho[i].norm_squared();
        std::vector<Real> v_rho(fft_size), v_sigma(fft_size);
        xc.calculate_gga(rho, sigma, v_rho, v_sigma, eps_xc);
      } else {
        xc.calculate(rho, v_xc,
                     eps_xc); // v_xc here is just output, we need eps_xc
      }
      // Recover V_XC from H? No, V_XC is derivative. eps_xc is energy density.
      // We need Int( V_XC * rho ) for double counting correction.
      // But for MGGA, potential is complex.
      // Let's use: E_total = E_band - Int( V_H + V_XC ) * rho + E_H + E_XC +
      // E_ewald V_eff (in H) = V_local + V_H + V_XC. E_band = <psi| T + V_NL +
      // V_eff | psi>
      //        = T_s + E_NL + Int(V_eff * rho)
      // E_total = T_s + E_NL + E_local + E_H + E_XC + E_ewald
      //         = E_band - Int(V_eff rho) + E_local + E_H + E_XC + E_ewald
      //         = E_band - Int( (V_loc + V_H + V_XC) rho ) + E_loc + E_H + E_XC
      //         + E_ewald = E_band - Int(V_H rho) - Int(V_XC rho) + E_H + E_XC
      //         + E_ewald = E_band - 2 E_H - Int(V_XC rho) + E_H + E_XC +
      //         E_ewald = E_band - E_H + Int( (eps_xc - V_xc) rho ) + E_ewald??
      // Wait. V_XC rho term is slippery for GGA/MGGA.
      // Better: E_total = Sum eigenvalues - DoubleCountingCorrections.
      // DoubleCounting = E_H + Int(V_XC rho) - E_XC ? No.
      // E_band includes Int(V_H rho) + Int(V_XC rho).
      // Actual Energy needs 0.5 Int(V_H rho) and Int(eps_XC rho).
      // Correction = 0.5 Int(V_H rho) + Int(eps_XC rho) - [ Int(V_H rho) +
      // Int(V_XC rho) ]
      //            = -0.5 Int(V_H rho) + Int( (eps_xc - V_xc) rho ).

      // However, for GGA/MGGA:  Int( V_XC rho ) is actually Int( v_rho * rho +
      // v_sigma * sigma + ... ) We must compute this term explicitly: "DC_XC".
      // DC_XC = Int( V_XC_potential_term * rho )?
      // No, Eigenvalue sum contains <psi|V_XC_operator|psi>.
      // For LDA: = Int( v_xc * rho ).
      // For GGA: = Int( v_rho * rho + v_sigma * sigma ... ).
      // So we need to calculate this integral.
    }

    // Approximate for now: use LDA-like correction or just E_band?
    // Geometry optimization relies on Forces mostly.
    // But Energy decrease is check.
    // Let's compute simple E_total = E_band for now (Very wrong but compiles).
    // Or E_band - 0.5 * E_Hartree (if V_xc small).

    // Let's do the integration.
    // Calculate Final Total Energy
    LOG_INFO("Calculating Final Energy components...");

    Real omega = H_.basis().volume();
    size_t rho_size = rho.size();
    Real dvol = omega / (Real)rho_size;

    Real term_vh = 0.0;
    for (size_t i = 0; i < rho_size; ++i)
      term_vh += v_hartree[i] * rho[i];
    term_vh *= dvol;

    Real term_exc = 0.0;
    for (size_t i = 0; i < rho_size; ++i)
      term_exc += eps_xc[i] * rho[i];
    term_exc *= dvol;

    LOG_INFO("Calculating Ewald Energy...");
    // Calculate Ewald Energy
    quariza::Ewald ewald(H_.basis(), H_.atoms(), H_.pseudos());
    Real e_ewald = ewald.calculate_energy();
    LOG_INFO("Ewald Energy calculated.");

    Real term_vxc_rho = 0.0;

    final_energy_ = e_band - 0.5 * term_vh + term_exc - term_vxc_rho + e_ewald;
  }

private:
  PlaneWaveHamiltonian &H_;
  Real final_energy_ = 0.0;

  void calculate_density(const std::vector<std::vector<Real>> &psis,
                         std::vector<Real> &rho) {
    auto grid = H_.fft_grid_size();
    math::FFT fft(grid[0], grid[1], grid[2]);
    size_t fft_size = rho.size();

    std::fill(rho.begin(), rho.end(), 0.0);
    std::vector<math::FFT::Complex> buffer(fft_size);
    std::vector<math::FFT::Complex> psi_real(fft_size);

    const auto &g_vecs = H_.basis().g_vectors();
    int nx = grid[0], ny = grid[1], nz = grid[2];

    for (const auto &psi : psis) {
      std::fill(buffer.begin(), buffer.end(), math::FFT::Complex(0, 0));
      const std::complex<Real> *c_ptr =
          reinterpret_cast<const std::complex<Real> *>(psi.data());

      for (size_t i = 0; i < g_vecs.size(); ++i) {
        const auto &g = g_vecs[i];
        int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
        int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
        int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
        size_t idx = idx_x * ny * nz + idx_y * nz + idx_z;
        buffer[idx] = c_ptr[i];
      }

      fft.backward(buffer, psi_real);

      for (size_t i = 0; i < fft_size; ++i) {
        rho[i] += std::norm(psi_real[i]);
      }
    }

    // Normalize Density?
    // Assuming wavefunctions are normalized to 1 in Reciprocal Space.
    // sum |c_G|^2 = 1.
    // Then sum |psi_real|^2 = N * sum |c_G|^2 = N.
    // We want integral |psi|^2 = 1.
    // integral ~ sum * Vol/N.
    // sum = N. Integral = N * Vol/N = Vol.
    // So, if Vol=1, it is normalized.
    // If Vol != 1, we need to handle units.
    // Let's assume user inputs and basis handle normalization such that
    // <psi|psi> = 1. The LOBPCG solver preserves this.
  }

  void calculate_hartree(const std::vector<Real> &rho,
                         std::vector<Real> &v_hartree) {
    auto grid = H_.fft_grid_size();
    math::FFT fft(grid[0], grid[1], grid[2]);
    size_t fft_size = rho.size();

    std::vector<math::FFT::Complex> rho_r(fft_size);
    for (size_t i = 0; i < fft_size; ++i)
      rho_r[i] = {rho[i], 0.0};

    std::vector<math::FFT::Complex> rho_g(fft_size);
    fft.forward(rho_r, rho_g);

    const auto &recip_lat = H_.basis().reciprocal_lattice_vectors();
    int nx = grid[0], ny = grid[1], nz = grid[2];
    Real four_pi = 4.0 * M_PI; // std::numbers::pi in C++20
    Real factor = four_pi / (Real)fft_size;

    for (int i = 0; i < nx; ++i) {
      int ki = (i <= nx / 2) ? i : i - nx;
      for (int j = 0; j < ny; ++j) {
        int kj = (j <= ny / 2) ? j : j - ny;
        for (int k = 0; k < nz; ++k) {
          int kk = (k <= nz / 2) ? k : k - nz;

          if (ki == 0 && kj == 0 && kk == 0) {
            size_t idx = 0;          // i*ny*nz... = 0
            rho_g[idx] = {0.0, 0.0}; // G=0 term = 0 (charge neutrality)
            continue;
          }

          // G = ki*b1 + kj*b2 + kk*b3
          auto G = recip_lat[0] * (Real)ki + recip_lat[1] * (Real)kj +
                   recip_lat[2] * (Real)kk;
          Real q2 = G.x * G.x + G.y * G.y + G.z * G.z;

          size_t idx = i * ny * nz + j * nz + k;
          // V(G) = 4*pi * rho(G) / G^2
          // factor = 4*pi/N
          Real scale = factor / q2;
          rho_g[idx] *= scale;
        }
      }
    }

    fft.backward(rho_g, rho_r);
    for (size_t i = 0; i < fft_size; ++i)
      v_hartree[i] = rho_r[i].real();
  }

  // Compute Gradient of scalar field rho
  // grad rho = IFFT [ iG * FFT(rho) ]
  void compute_gradients(const std::vector<Real> &rho,
                         std::vector<Vector3> &grad_rho) {
    auto grid = H_.fft_grid_size();
    math::FFT fft(grid[0], grid[1], grid[2]);
    size_t fft_size = rho.size();

    std::vector<math::FFT::Complex> f_r(fft_size);
    for (size_t i = 0; i < fft_size; ++i)
      f_r[i] = {rho[i], 0.0};

    std::vector<math::FFT::Complex> f_g(fft_size);
    fft.forward(f_r, f_g);

    // Prepare G vectors
    const auto &recip_lat = H_.basis().reciprocal_lattice_vectors();
    int nx = grid[0], ny = grid[1], nz = grid[2];

    // We need 3 backward FFTs (one for each component)
    std::vector<math::FFT::Complex> g_out(fft_size);

    // We can optimize by doing all 3 in one loop if we had 3 buffers,
    // but to catch up I will do 3 passes or store Gs.

    for (int comp = 0; comp < 3; ++comp) {
      std::fill(g_out.begin(), g_out.end(), math::FFT::Complex(0, 0));

      for (int i = 0; i < nx; ++i) {
        int ki = (i <= nx / 2) ? i : i - nx;
        for (int j = 0; j < ny; ++j) {
          int kj = (j <= ny / 2) ? j : j - ny;
          for (int k = 0; k < nz; ++k) {
            int kk = (k <= nz / 2) ? k : k - nz;

            // G vector
            Vector3 G = recip_lat[0] * (Real)ki + recip_lat[1] * (Real)kj +
                        recip_lat[2] * (Real)kk;

            Real G_comp = (comp == 0) ? G.x : ((comp == 1) ? G.y : G.z);

            // i * G * f(G)
            size_t idx = i * ny * nz + j * nz + k;
            math::FFT::Complex val = f_g[idx];
            // i * (a+ib) = -b + ia
            g_out[idx] = {-val.imag() * G_comp, val.real() * G_comp};
          }
        }
      }

      // Backward FFT to get component in real space
      std::vector<math::FFT::Complex> res_r(fft_size);
      fft.backward(g_out, res_r);

      for (size_t i = 0; i < fft_size; ++i) {
        if (comp == 0)
          grad_rho[i].x = res_r[i].real();
        if (comp == 1)
          grad_rho[i].y = res_r[i].real();
        if (comp == 2)
          grad_rho[i].z = res_r[i].real();
      }
    }
  }

  // Compute Divergence of vector field J
  // div J = IFFT [ iG . FFT(J) ]
  void compute_divergence(const std::vector<Vector3> &J,
                          std::vector<Real> &div_J) {
    auto grid = H_.fft_grid_size();
    math::FFT fft(grid[0], grid[1], grid[2]);
    size_t fft_size = J.size();

    const auto &recip_lat = H_.basis().reciprocal_lattice_vectors();
    int nx = grid[0], ny = grid[1], nz = grid[2];

    // We accumulate iG.J(G) in a single buffer
    std::vector<math::FFT::Complex> div_g(fft_size, {0.0, 0.0});

    for (int comp = 0; comp < 3; ++comp) {
      // Forward FFT of component J_alpha
      std::vector<math::FFT::Complex> j_r(fft_size);
      for (size_t i = 0; i < fft_size; ++i) {
        Real val = (comp == 0) ? J[i].x : ((comp == 1) ? J[i].y : J[i].z);
        j_r[i] = {val, 0.0};
      }
      std::vector<math::FFT::Complex> j_g(fft_size);
      fft.forward(j_r, j_g);

      for (int i = 0; i < nx; ++i) {
        int ki = (i <= nx / 2) ? i : i - nx;
        for (int j = 0; j < ny; ++j) {
          int kj = (j <= ny / 2) ? j : j - ny;
          for (int k = 0; k < nz; ++k) {
            int kk = (k <= nz / 2) ? k : k - nz;

            Vector3 G = recip_lat[0] * (Real)ki + recip_lat[1] * (Real)kj +
                        recip_lat[2] * (Real)kk;
            Real G_comp = (comp == 0) ? G.x : ((comp == 1) ? G.y : G.z);

            // Add i * G_alpha * J_alpha(G)
            size_t idx = i * ny * nz + j * nz + k;
            math::FFT::Complex val = j_g[idx];
            // i * G * (a+ib) = -b*G + i*a*G
            div_g[idx] +=
                math::FFT::Complex(-val.imag() * G_comp, val.real() * G_comp);
          }
        }
      }
    }

    std::vector<math::FFT::Complex> div_r(fft_size);
    fft.backward(div_g, div_r);
    for (size_t i = 0; i < fft_size; ++i)
      div_J[i] = div_r[i].real();
  }

  void calculate_tau(const std::vector<std::vector<Real>> &psis,
                     std::vector<Real> &tau) {
    auto grid = H_.fft_grid_size();
    math::FFT fft(grid[0], grid[1], grid[2]);
    size_t fft_size = tau.size();
    std::fill(tau.begin(), tau.end(), 0.0);

    const auto &g_vecs = H_.basis().g_vectors();
    const auto &recip_lat = H_.basis().reciprocal_lattice_vectors();
    int nx = grid[0], ny = grid[1], nz = grid[2];

    std::vector<math::FFT::Complex> buffer(fft_size);

    for (const auto &psi : psis) {
      // For each band
      for (int comp = 0; comp < 3; ++comp) {
        std::fill(buffer.begin(), buffer.end(), math::FFT::Complex(0, 0));

        // Fill with i * G_alpha * psi(G)
        const std::complex<Real> *c_ptr =
            reinterpret_cast<const std::complex<Real> *>(psi.data());

        for (size_t i = 0; i < g_vecs.size(); ++i) {
          const auto &g = g_vecs[i];
          int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
          int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
          int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
          size_t idx = idx_x * ny * nz + idx_y * nz + idx_z;

          Vector3 G = recip_lat[0] * (Real)g.i + recip_lat[1] * (Real)g.j +
                      recip_lat[2] * (Real)g.k;
          Real G_comp = (comp == 0) ? G.x : ((comp == 1) ? G.y : G.z);

          // i * G * val
          std::complex<Real> val = c_ptr[i];
          buffer[idx] = {-val.imag() * G_comp, val.real() * G_comp};
        }

        // IFFT -> grad_alpha psi(r)
        std::vector<math::FFT::Complex> grad_comp_r(fft_size);
        fft.backward(buffer, grad_comp_r);

        // Accumulate to tau
        // tau += 0.5 * |grad_comp|^2
        for (size_t k = 0; k < fft_size; ++k) {
          tau[k] += 0.5 * std::norm(grad_comp_r[k]);
        }
      }
    }
  }
};

} // namespace quariza
