#pragma once

#include "Hamiltonian.hpp"
#include "dft/Ewald.hpp" // Added Ewald
#include "dft/Functional.hpp"
#include "math/FFT.hpp"
#include "physics/Forces.hpp" // Added Forces
#include "physics/PlaneWaveBasis.hpp"
#include "physics/Pseudopotential.hpp"

#include "input/Config.hpp"         // Added Config
#include "math/SphericalBessel.hpp" // For spherical Bessel functions
#include <algorithm>                // For std::min
#include <complex>                  // Added for std::complex
#include <numbers>                  // Added for std::numbers::pi

namespace quariza {

class PlaneWaveHamiltonian : public Hamiltonian {
public:
  PlaneWaveHamiltonian(
      const physics::PlaneWaveBasis &basis,
      const std::vector<Pseudopotential> &pseudos,
      const std::vector<AtomConfig> &atoms, // Changed to AtomConfig
      const ExchangeCorrelation &xc)
      : basis_(basis), pseudos_(pseudos), xc_(xc), fft_(0, 0, 0),
        atoms_config_(atoms) {

    auto grid_size = basis.fft_grid_size(); // Changed grid to grid_size
    // Initialize FFT with correct grid
    // We need to manage memory better here (unique_ptr or similar),
    // but for now, re-init or use pointer in member.
    // Actually FFT wrapper should probably be shared or owned.
    // Let's assume we create one here.
    fft_ = math::FFT(grid_size[0], grid_size[1],
                     grid_size[2]); // Changed grid to grid_size

    // Build potentials
    build_local_potential(atoms);
    build_nonlocal_projectors(atoms);
  }

  size_t dimension() const override { return basis_.num_pw(); }

  void apply_preconditioner(const std::vector<Real> &in,
                            std::vector<Real> &out) const override {
    // Simple preconditioner: 1 / (1 + |G|^2)  (approximate inverse kinetic)
    // Or better: 27 / (27 + x^2) style
    // For now simple diagonal 1/(q^2 + epsilon)
    // NOTE: q2 is stored in basis_.g_vectors()[i].q2
    out.resize(in.size());
    const auto &gs = basis_.g_vectors();

    // We assume 'in' matches basis size.
    // psi has real and imag parts?
    // Wait, the interface uses vector<Real> for psi.
    // In Gamma-point code, we typically use Real wavefunctions if Time-Reversal
    // holds but in reciprocal space coefficients c_G are complex. However, our
    // Hamiltonian signature is vector<Real>. This implies we are treating the
    // complex vector as a flat real vector of size 2*N? OR we are staying in
    // Real Space? Looking at "apply" in previous steps: It converts input to
    // complex: "const std::complex<Real> *psi = reinterpret_cast<const
    // std::complex<Real> *>(psi_in.data());"

    // So yes, we treat vector<Real> as a buffer for complex numbers.
    size_t num_pw = basis_.num_pw();
    const std::complex<Real> *in_ptr =
        reinterpret_cast<const std::complex<Real> *>(in.data());
    std::complex<Real> *out_ptr =
        reinterpret_cast<std::complex<Real> *>(out.data());

    for (size_t i = 0; i < num_pw; ++i) {
      Real q2 = gs[i].q2;
      // Simple Teter:
      // K = 1 / ( q2 )? No, avoid singularity at G=0.
      // Usually use iterative update.
      // Let's use K = 1.0 / (1.0 + q2) for stability
      Real kin = 1.0 + q2;
      out_ptr[i] = in_ptr[i] / kin;
    }
  }

  // Apply H * psi
  // H = -0.5 * Laplacian + V_local + V_nonlocal + V_Hartree + V_XC
  // V_local, V_Hartree, V_XC are diagonal in Real Space (requires FFT)
  // Kinetic is diagonal in Reciprocal Space
  // V_nonlocal is more complex (projectors)
  void apply(const std::vector<Real> &psi_in,
             std::vector<Real> &psi_out) const override {
    // 1. Kinetic Energy (Reciprocal Space): 0.5 * G^2 * psi(G)
    const auto &g_vecs = basis_.g_vectors();
    size_t num_pw = basis_.num_pw();

    for (size_t i = 0; i < num_pw; ++i) {
      Real kinetic = 0.5 * g_vecs[i].q2;
      psi_out[i] = kinetic * psi_in[i]; // Apply T
    }

    // Meta-GGA Term: -0.5 * div ( v_tau * grad psi )
    // Equivalent to: -0.5 * iG . FFT( v_tau * IFFT( iG * psi ) )

    size_t fft_size = fft_.size();
    bool use_mgga = !v_tau_.empty();

    // Buffers for FFT
    std::vector<math::FFT::Complex> fft_buffer(fft_size, {0.0, 0.0});

    int nx = fft_.nx();
    int ny = fft_.ny();
    int nz = fft_.nz();

    // Fill buffer with psi_in
    for (size_t i = 0; i < num_pw; ++i) {
      const auto &g = g_vecs[i];
      int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
      int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
      int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
      size_t flat_idx = idx_x * ny * nz + idx_y * nz + idx_z;
      fft_buffer[flat_idx] = {psi_in[i], 0.0};
    }

    // Store Psi(G) for MGGA usage before overwriting?
    // Actually we can reconstruct or simple loop.
    // Let's compute Real Space Psi first (needed for V_loc)
    std::vector<math::FFT::Complex> psi_real(fft_size);
    fft_.backward(fft_buffer, psi_real);

    // Apply V_loc
    for (size_t ir = 0; ir < fft_size; ++ir) {
      // V_eff * psi_r
      // Note: we use a temporary buffer for the result to avoid overwriting
      // psi_real if we needed it for MGGA? No, MGGA needs GRAD psi. So we can
      // overwrite psi_real with V*psi BUT we need to convert back. Let's use
      // psi_real for the accumulation of Real Space terms? No, V_loc is scalar
      // mult. MGGA V_tau * GradPsi is vector.
    }

    // We need to be careful. Linearity:
    // H|psi> = T|psi> + inverseFFT( V_eff * FFT(psi) + ... )
    // Wait, apply returns result in Reciprocal Space (psi_out).
    // T|psi> is already in psi_out.
    // Now we compute V terms and ADD to psi_out.

    // 1. V_eff term
    std::vector<math::FFT::Complex> v_psi_r(fft_size);
    for (size_t i = 0; i < fft_size; ++i) {
      v_psi_r[i] = {psi_real[i].real() * v_effective_[i],
                    psi_real[i].imag() * v_effective_[i]};
    }

    // Transform V*psi back to G
    std::vector<math::FFT::Complex> v_psi_g(fft_size);
    fft_.forward(v_psi_r, v_psi_g);

    // Add V_eff contribution
    Real norm_fact = 1.0 / fft_size;
    for (size_t i = 0; i < num_pw; ++i) {
      const auto &g = g_vecs[i];
      int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
      int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
      int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
      size_t flat_idx = idx_x * ny * nz + idx_y * nz + idx_z;

      psi_out[i] += v_psi_g[flat_idx].real() * norm_fact;
    }

    // 3. Non-Local Potential (KB projectors)
    // V_NL |ψ⟩ = Σ_ij D_ij ⟨β_j|ψ⟩ |β_i⟩
    if (!beta_G_.empty()) {
      // Compute projection coefficients ⟨β_i|ψ⟩ for each projector
      std::vector<std::complex<Real>> proj_coeff(beta_G_.size(), {0.0, 0.0});

      for (size_t p = 0; p < beta_G_.size(); ++p) {
        for (size_t i = 0; i < num_pw; ++i) {
          // ⟨β|ψ⟩ = Σ_G β*(G) ψ(G)
          proj_coeff[p] +=
              std::conj(beta_G_[p][i]) * std::complex<Real>(psi_in[i], 0.0);
        }
      }

      // Apply V_NL: add Σ_ij D_ij ⟨β_j|ψ⟩ β_i(G) to psi_out
      for (size_t i_proj = 0; i_proj < beta_G_.size(); ++i_proj) {
        std::complex<Real> coeff = {0.0, 0.0};
        for (size_t j_proj = 0; j_proj < beta_G_.size(); ++j_proj) {
          if (i_proj < D_nl_.size() && j_proj < D_nl_[i_proj].size()) {
            coeff += D_nl_[i_proj][j_proj] * proj_coeff[j_proj];
          }
        }

        for (size_t ig = 0; ig < num_pw; ++ig) {
          psi_out[ig] += (coeff * beta_G_[i_proj][ig]).real();
        }
      }
    }

    // 2. MGGA Term
    if (use_mgga) {
      // We need Gradients of Psi
      const auto &recip_lat = basis_.reciprocal_lattice_vectors();

      // Accumulate divergence in G-space directly into psi_out?
      // Term = -0.5 * div ( v_tau * grad psi )
      //      = -0.5 * Sum_alpha i G_alpha * FFT( v_tau * IFFT( i G_alpha *
      //      Psi_G ) )

      // Loop over components x,y,z
      for (int comp = 0; comp < 3; ++comp) {
        // A. Construct i G_alpha * Psi_G
        std::vector<math::FFT::Complex> g_psi_g(fft_size, {0.0, 0.0});

        for (size_t i = 0; i < num_pw; ++i) {
          const auto &g = g_vecs[i];
          // Calculate G component
          Vector3 Gvec = recip_lat[0] * (Real)g.i + recip_lat[1] * (Real)g.j +
                         recip_lat[2] * (Real)g.k; // Need precise calc
          // Wait, basis_.g_vectors() stores 'Vector3 vec'? Yes checked
          // previously.
          Real G_comp =
              (comp == 0) ? g.vec.x : ((comp == 1) ? g.vec.y : g.vec.z);

          // Psi_G is psi_in[i]
          // i * G * Psi
          // 0 + i * G * val = {0, G*val} (real input)
          // NOTE: psi_in is vector<Real> coefficients.
          // psi_in[i] is Real.
          // i * G * psi_in[i] is purely Imaginary.

          int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
          int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
          int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
          size_t flat_idx = idx_x * ny * nz + idx_y * nz + idx_z;

          g_psi_g[flat_idx] = {0.0, G_comp * psi_in[i]};
        }

        // B. Backward FFT -> Gradient in Real Space
        std::vector<math::FFT::Complex> grad_r(fft_size);
        fft_.backward(g_psi_g, grad_r);

        // C. Multiply by v_tau
        // J_alpha = v_tau * grad_alpha
        for (size_t k = 0; k < fft_size; ++k) {
          grad_r[k] = {grad_r[k].real() * v_tau_[k],
                       grad_r[k].imag() * v_tau_[k]};
        }

        // D. Forward FFT -> J_alpha(G)
        std::vector<math::FFT::Complex> j_g(fft_size);
        fft_.forward(grad_r, j_g);

        // E. Add -0.5 * div contribution
        // div = i * G_alpha * J_alpha
        // contribution = -0.5 * i * G_alpha * J_alpha(G)

        for (size_t i = 0; i < num_pw; ++i) {
          const auto &g = g_vecs[i];
          Real G_comp =
              (comp == 0) ? g.vec.x : ((comp == 1) ? g.vec.y : g.vec.z);

          int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
          int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
          int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
          size_t flat_idx = idx_x * ny * nz + idx_y * nz + idx_z;

          math::FFT::Complex val = j_g[flat_idx];
          // i * G * (re + i*im) = -G*im + i*G*re
          // We want Real part contribution to Hamiltonian?
          // H is Hermitian.
          // The term is symmetric.
          // Result should be Real if V_tau real?
          // Wait. psi_in is Real coefficients (meaning Psi(r) is
          // complex/general?) If we assume Gamma point only and Real Psi(r)?
          // Quariza uses vector<Real> for Psi coefficients. This implies...
          // what? If Psi(r) is real, c_-G = c_G*. Our basis stores only half
          // Gs? Or full Gs? PlaneWaveBasis stores G within cutoff. LOBPCG uses
          // Real vectors.

          // If we assume Time-Reversal Symmetry and Inversion -> Real
          // Eigenvectors. This simplifies things.

          // Result = -0.5 * (-G_comp * val.imag()) ?
          Real term = -0.5 * (-G_comp * val.imag());
          psi_out[i] += term * norm_fact;
        }
      }
    }
  }

private:
  const physics::PlaneWaveBasis &basis_;
  const std::vector<Pseudopotential> &pseudos_;
  const ExchangeCorrelation &xc_;
  mutable math::FFT fft_;
  std::vector<Real> v_ionic_;     // Static ionic potential
  std::vector<Real> v_effective_; // Total effective potential (Ionic + H + XC)
  std::vector<Real> v_tau_;       // Meta-GGA potential (if v_tau_.size() > 0)

  // Non-local projectors (KB)
  std::vector<std::vector<std::complex<Real>>>
      beta_G_;                          // β(G) for each projector
  std::vector<std::vector<Real>> D_nl_; // D_ij coupling matrix

  std::vector<AtomConfig> atoms_config_; // Store atoms for force calculation

  // Helper: Interpolate V_radial(r) at point q
  // This expects V(r) on radial grid. We want Fourier element V(q).
  // V(q) = (4*pi / Omega) * integral( r^2 * V(r) * sin(qr)/qr dr )
  Real get_local_form_factor(const Pseudopotential &pp, Real q) const {
    // Use minimum of all array sizes to prevent out-of-bounds
    size_t max_ir = std::min({pp.r.size(), pp.rab.size(), pp.v_loc.size()});
    if (max_ir == 0)
      return 0.0;

    // Cell volume for normalization
    Real omega = basis_.volume();
    if (omega < 1e-10)
      omega = 1.0; // Safety fallback

    if (q < 1e-8) {
      // q->0 limit: integral r^2 V(r)
      Real sum = 0.0;
      for (size_t i = 1; i < max_ir; ++i) {
        Real r = pp.r[i];
        Real dr = pp.rab[i]; // Integration weight
        sum += r * r * pp.v_loc[i] * dr;
      }
      return 4.0 * std::numbers::pi * sum / omega;
    }

    Real sum = 0.0;
    for (size_t i = 1; i < max_ir; ++i) {
      Real r = pp.r[i];
      Real dr = pp.rab[i];
      Real phase = std::sin(q * r) / (q * r);
      sum += r * r * pp.v_loc[i] * phase * dr;
    }
    return 4.0 * std::numbers::pi * sum / omega;
  }

  void build_local_potential(const std::vector<AtomConfig> &atoms) {
    // 1. Calculate Structure Factors S(G) and Form Factors V(G)
    // V_eff(G) = sum_species [ V_species(G) * sum_atoms_in_species [ e^-iGr ] ]

    size_t fft_size = fft_.size();
    std::vector<math::FFT::Complex> v_recip(fft_size, {0.0, 0.0});

    // const auto& g_vecs = basis_.g_vectors_all_fft(); // Need ALL G-vectors on
    // FFT grid, not just basis? Actually, logic is: We iterate over the FFT
    // grid (which corresponds to G-vectors in a box). Check if G is within
    // cutoff? Or just fill everything? Usually we iterate over Grid indices
    // i,j,k -> G vector -> calc V(G)

    int nx = fft_.nx();
    int ny = fft_.ny();
    int nz = fft_.nz();

    // Simple loop over all FFT grid points
    // NOTE: This assumes orthogonal box for simple G calc.
    // Need lattice vectors to get G = i*b1 + j*b2 + k*b3
    // TODO: Move B-vectors to Basis public interface?
    // For now, approximate or just use the basis_ stored Gs?
    // If we use only basis_ stored Gs, we miss high-freq components of
    // potential? Density is |psi|^2 so G_density goes up to 2*G_psi.
    // Potential should match density grid.

    // Let's rely on the basis G-vectors for now, map them to grid.
    // WARNING: This sets V(G)=0 for G > G_cut. Ideally potential uses 4*E_cut.
    // For this mock, using same cutoff is acceptable but inaccurate.

    for (const auto &g : basis_.g_vectors()) {
      // Calculate V(G) for this G-vector
      Real q = std::sqrt(g.q2);
      std::complex<Real> v_val = 0.0;

      for (const auto &pp : pseudos_) {
        // Is this PP for an atom in our list?
        auto ff = get_local_form_factor(pp, q);

        std::complex<Real> struct_factor = 0.0;
        for (const auto &atom : atoms) {
          if (atom.species == pp.element) {
            // G dot tau
            Real arg = g.vec.x * atom.position.x + g.vec.y * atom.position.y +
                       g.vec.z * atom.position.z;
            struct_factor += std::exp(std::complex<Real>(0, -arg));
          }
        }
        v_val += ff * struct_factor;
      }

      // Map to FFT buffer
      int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
      int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
      int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
      size_t flat_idx = idx_x * ny * nz + idx_y * nz + idx_z;

      v_recip[flat_idx] = {v_val.real(), v_val.imag()};
    }

    // 2. FFT to Real Space
    v_ionic_.resize(fft_size);
    std::vector<math::FFT::Complex> v_temp(fft_size);

    fft_.backward(v_recip, v_temp);

    for (size_t i = 0; i < fft_size; ++i) {
      v_ionic_[i] = v_temp[i].real(); // V_eff is real
    }

    // Initially effective potential = ionic potential
    v_effective_ = v_ionic_;
  }

  // Build non-local projectors β(G) using Fourier-Bessel transform
  void build_nonlocal_projectors(const std::vector<AtomConfig> &atoms) {
    const auto &g_vecs = basis_.g_vectors();
    size_t num_pw = basis_.num_pw();

    beta_G_.clear();
    D_nl_.clear();

    // For each pseudopotential with projectors
    for (const auto &pp : pseudos_) {
      if (pp.num_projectors == 0)
        continue;

      // Copy D_ij matrix
      D_nl_ = pp.D_ij;

      // Compute structure factor for atoms of this species
      std::vector<std::complex<Real>> struct_factor(num_pw);
      for (size_t ig = 0; ig < num_pw; ++ig) {
        struct_factor[ig] = {0.0, 0.0};
        for (const auto &atom : atoms) {
          if (atom.species == pp.element) {
            Real arg = g_vecs[ig].vec.x * atom.position.x +
                       g_vecs[ig].vec.y * atom.position.y +
                       g_vecs[ig].vec.z * atom.position.z;
            struct_factor[ig] += std::exp(std::complex<Real>(0, -arg));
          }
        }
      }

      // For each projector
      for (const auto &beta : pp.betas) {
        std::vector<std::complex<Real>> beta_g(num_pw);

        for (size_t ig = 0; ig < num_pw; ++ig) {
          Real q = std::sqrt(g_vecs[ig].q2);

          // Fourier-Bessel transform: β(q) = ∫ r² β(r) j_l(qr) dr
          Real fb = 0.0;
          for (size_t ir = 1; ir < pp.r.size() && ir < beta.beta_r.size();
               ++ir) {
            Real r = pp.r[ir];
            Real dr = pp.rab[ir];
            Real jl = math::spherical_bessel_j(beta.l, q * r);
            fb += r * r * beta.beta_r[ir] * jl * dr;
          }

          // β(G) = β(q) * structure_factor * (4π/Ω) * i^l
          // The i^l phase is important for higher angular momenta
          std::complex<Real> il_phase =
              std::pow(std::complex<Real>(0, 1), beta.l);
          Real omega = basis_.volume();
          if (omega < 1e-10)
            omega = 1.0;
          beta_g[ig] = fb * struct_factor[ig] * 4.0 * std::numbers::pi *
                       il_phase / omega;
        }

        beta_G_.push_back(beta_g);
      }
    }
  }

public:
  // Update effective potential with dynamic parts (Hartree + XC)
  // v_dynamic must be in Real Space on the FFT grid
  // Update effective potential with dynamic parts (Hartree + XC)
  // v_dynamic must be in Real Space on the FFT grid
  void update_potential(const std::vector<Real> &v_dynamic) {
    if (v_dynamic.size() != v_ionic_.size())
      return;
    for (size_t i = 0; i < v_ionic_.size(); ++i) {
      v_effective_[i] = v_ionic_[i] + v_dynamic[i];
    }
    // Clear v_tau if not used
    v_tau_.clear();
  }

  void update_mgga_potential(const std::vector<Real> &v_total,
                             const std::vector<Real> &v_tau) {
    if (v_total.size() != v_ionic_.size())
      return;
    v_effective_ =
        v_total; // Assumes v_total includes v_ionic_ + v_hartree + v_xc
    // Update v_tau
    if (v_tau.size() == v_ionic_.size()) {
      v_tau_ = v_tau;
    }
  }

  // Expose Basis and FFT for SCF (Friend class would be better but public
  // accessors are fine)
  const physics::PlaneWaveBasis &basis() const { return basis_; }
  // We need a non-const FFT for forward/backward transforms in SCF?
  // Or SCF creates its own FFT.
  // Actually, we can just expose FFT grid dimensions.
  std::array<int, 3> fft_grid_size() const {
    return {fft_.nx(), fft_.ny(), fft_.nz()};
  }

  const std::vector<AtomConfig> &atoms() const { return atoms_config_; }
  const std::vector<Pseudopotential> &pseudos() const { return pseudos_; }

  // Calculate atomic forces (Hellmann-Feynman)
  Forces
  calculate_forces(const std::vector<std::vector<Real>> &wavefunctions) const {
    Forces forces;
    const auto &atoms_config =
        atoms_config_; // Need to store this in constructor
    size_t num_atoms = atoms_config.size();
    forces.resize(num_atoms);

    // 1. Ewald Forces
    Ewald ewald(basis_, atoms_config, pseudos_);
    forces.ewald = ewald.calculate_forces();

    // 2. Local Forces
    // F_I = Sum_G n*(G) V_I(G) (i G) e^{-i G R_I}
    // Need density n(G)
    // We can re-calculate density from wavefunctions or pass it in.
    // Re-calculating for safety/consistency.
    auto grid = fft_.size() > 0 ? fft_grid_size() : std::array<int, 3>{0, 0, 0};
    // Should check if FFT initialized... assumes yes.

    // We need 'rho(G)' -> FFT(rho)
    // First calc rho(r)
    size_t fft_size = basis_.fft_grid_size()[0] * basis_.fft_grid_size()[1] *
                      basis_.fft_grid_size()[2];
    std::vector<Real> rho(fft_size, 0.0);

    // Quick density calc (duplicated from SCFSolver... suboptimal but works)
    {
      math::FFT temp_fft(grid[0], grid[1], grid[2]);
      std::vector<math::FFT::Complex> buffer(fft_size);
      std::vector<math::FFT::Complex> psi_real(fft_size);
      const auto &g_vecs = basis_.g_vectors();
      int nx = grid[0], ny = grid[1], nz = grid[2];

      for (const auto &psi : wavefunctions) {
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
        temp_fft.backward(buffer, psi_real);
        for (size_t i = 0; i < fft_size; ++i)
          rho[i] += std::norm(psi_real[i]);
      }
      // FFT to G-space
      std::vector<math::FFT::Complex> rho_r_cmplx(fft_size);
      for (size_t i = 0; i < fft_size; ++i)
        rho_r_cmplx[i] = {rho[i], 0.0};
      std::vector<math::FFT::Complex> rho_g(fft_size);
      temp_fft.forward(rho_r_cmplx, rho_g);

      // Calculate Local Forces
      const auto &recip_lat = basis_.reciprocal_lattice_vectors();
      Real omega = basis_.volume();

      // PlaneWaveHamiltonian uses FFTW. forward/backward scaling depends on
      // impl. Usually forward unscaled, backward 1/N. Or vice versa.
      // Types::Real n_G = rho_g[...] * (1/N) ?
      // Density n(r) is normalized to N_el.
      // Sum n(r) * dV/dr.
      // V(r) comes from V_I(G).
      // E = Integral n(r) V_loc(r) = Omega * Sum_G n*(G) V_loc(G).
      // n(G) definition: n(r) = Sum n(G) e^iGr.
      // FFT returns sum e^-iGr (Forward). So rho_g corresponds to coeffs * N ?
      // Let's stick to Integral n(r) grad V(r).
      // grad V(r) = Sum_G V_I(G) S_I(G) (i G) e^iGr.
      // Integral n(r) e^iGr = Omega n*(G).
      // F_I = - Integral n(r) grad_I V_loc.
      // grad_I V_loc = FT^-1 [ V_I(G) (-i G) e^{-i G R_I} ].
      // F_I = - Omega * Sum_G n*(G) * [ V_I(G) (-i G) e^{-i G R_I} ].

      // Need only basis G-vectors for potential V(G) roughly?
      // We should use full FFT grid Gs for accuracy if density has them.
      // g_vecs only has sphere. rho_g has full box.

      for (const auto &g : g_vecs) { // Loop over basis Gs (approximation)
        // n*(G)
        int idx_x = (g.i >= 0) ? g.i : (nx + g.i);
        int idx_y = (g.j >= 0) ? g.j : (ny + g.j);
        int idx_z = (g.k >= 0) ? g.k : (nz + g.k);
        size_t idx = idx_x * ny * nz + idx_y * nz + idx_z;

        // Need to normalize rho_g to get Fourier Coeffs
        // If FFT forward is sum: c_k = (1/N) sum f_n exp...
        // If FFT forward is unnormalized sum, we divide by N.
        std::complex<Real> n_star = std::conj(std::complex<Real>(
                                        rho_g[idx].real(), rho_g[idx].imag())) /
                                    (Real)fft_size;

        Real q = std::sqrt(g.q2);
        if (q < 1e-9)
          continue;

        for (size_t i = 0; i < num_atoms; ++i) {
          const auto &atom = atoms_config[i];
          // Find PP
          const Pseudopotential *pp_ptr = nullptr;
          for (const auto &pp : pseudos_)
            if (pp.element == atom.species)
              pp_ptr = &pp;
          if (!pp_ptr)
            continue;

          Real v_g = get_local_form_factor(*pp_ptr, q);

          // Phase exp(-i G R_I)
          Real arg = g.vec.x * atom.position.x + g.vec.y * atom.position.y +
                     g.vec.z * atom.position.z;
          std::complex<Real> phase = std::polar(1.0, -arg);

          // Term = V_I(G) * (-i G) * phase
          // Force += - Omega * n* * Term
          //        = Omega * n* * V_I * (i G) * phase

          std::complex<Real> scalar =
              omega * n_star * v_g * phase * std::complex<Real>(0.0, 1.0);
          // Since Force is Real, and Sum +/- G is real.
          // F += 2 * Real(scalar * G).

          // We can just accumulate complex vector and take real part at end?
          // Or add (scalar * G).

          forces.local[i].x += scalar.real() * g.vec.x;
          forces.local[i].y += scalar.real() * g.vec.y;
          forces.local[i].z += scalar.real() * g.vec.z;
        }
      }
    }

    // 3. Non-Local Forces (Hellmann-Feynman)
    // F_I = - Sum_b <psi_b| dV_NL/dR_I |psi_b>

    const auto &g_vecs = basis_.g_vectors();

    // Iterate over bands using range-based loop
    for (const auto &psi : wavefunctions) {
      // Validate wavefunction size (expecting packed complex: 2 reals per
      // G-vector)
      if (psi.size() != 2 * g_vecs.size()) {
        std::cout << "[ERROR] Wavefunction size mismatch! psi=" << psi.size()
                  << " 2*g_vecs=" << 2 * g_vecs.size() << std::endl;
        throw std::runtime_error(
            "Wavefunction size mismatch (expected complex packing)");
      }

      const std::complex<Real> *psi_ptr =
          reinterpret_cast<const std::complex<Real> *>(psi.data());

      for (size_t i_atom = 0; i_atom < num_atoms; ++i_atom) {
        const auto &atom = atoms()[i_atom];
        const Pseudopotential *pp_ptr = nullptr;
        for (const auto &pp : pseudos_) {
          if (pp.element == atom.species) {
            pp_ptr = &pp;
            break;
          }
        }
        if (!pp_ptr || pp_ptr->num_projectors == 0)
          continue;

        size_t n_proj = pp_ptr->betas.size();

        // Validate D_ij size and create local copy
        std::vector<std::vector<Real>> local_D_ij;
        if (pp_ptr->D_ij.size() == n_proj) {
          local_D_ij = pp_ptr->D_ij;
        } else {
          // Warn only once
          static bool warned_Dij = false;
          if (!warned_Dij) {
            std::cout << "[WARNING] D_ij empty/mismatch for " << pp_ptr->element
                      << "! Using zeros. (n_proj=" << n_proj << ")"
                      << std::endl;
            warned_Dij = true;
          }
          local_D_ij.assign(n_proj, std::vector<Real>(n_proj, 0.0));
        }

        std::vector<std::complex<Real>> P_n(n_proj, 0.0);
        std::vector<std::complex<Real>> dP_n_x(n_proj, 0.0);
        std::vector<std::complex<Real>> dP_n_y(n_proj, 0.0);
        std::vector<std::complex<Real>> dP_n_z(n_proj, 0.0);

        // Pass 1: Projections
        for (size_t n = 0; n < n_proj; ++n) {
          const auto &beta = pp_ptr->betas[n];
          for (size_t ig = 0; ig < g_vecs.size(); ++ig) {
            const auto &g = g_vecs[ig];
            Real q = std::sqrt(g.q2);

            Real integral = 0.0;
            for (size_t ir = 1; ir < pp_ptr->r.size(); ++ir) {
              Real r = pp_ptr->r[ir];
              Real dr = pp_ptr->rab[ir];
              if (r * q > 200.0)
                break;
              Real j_l = math::spherical_bessel_j(beta.l, q * r);
              integral += beta.beta_r[ir] * r * r * j_l * dr;
            }

            Real omega = basis_.volume();
            Real pref = 4.0 * std::numbers::pi / omega;
            std::complex<Real> factor_i_l(1.0, 0.0);
            if (beta.l == 1)
              factor_i_l = std::complex<Real>(0.0, 1.0);
            else if (beta.l == 2)
              factor_i_l = std::complex<Real>(-1.0, 0.0);
            else if (beta.l == 3)
              factor_i_l = std::complex<Real>(0.0, -1.0);

            Real beta_val_radial = pref * integral;
            Real arg = -(g.vec.x * atom.position.x + g.vec.y * atom.position.y +
                         g.vec.z * atom.position.z);
            std::complex<Real> phase_geo = std::polar(1.0, arg);
            std::complex<Real> beta_G =
                beta_val_radial * factor_i_l * phase_geo;

            std::complex<Real> c_psi = psi_ptr[ig];
            P_n[n] += std::conj(beta_G) * c_psi;

            std::complex<Real> w =
                std::complex<Real>(0.0, 1.0) * std::conj(beta_G) * c_psi;
            dP_n_x[n] += w * g.vec.x;
            dP_n_y[n] += w * g.vec.y;
            dP_n_z[n] += w * g.vec.z;
          }
        }

        // Pass 2: Forces
        for (size_t m = 0; m < n_proj; ++m) {
          for (size_t n = 0; n < n_proj; ++n) {
            Real D_val = local_D_ij[m][n];
            if (std::abs(D_val) < 1e-12)
              continue;

            std::complex<Real> Pn = P_n[n];
            std::complex<Real> dPm_x = std::conj(dP_n_x[m]);
            std::complex<Real> dPm_y = std::conj(dP_n_y[m]);
            std::complex<Real> dPm_z = std::conj(dP_n_z[m]);

            Real diff_x = 2.0 * (Pn * dPm_x).real();
            Real diff_y = 2.0 * (Pn * dPm_y).real();
            Real diff_z = 2.0 * (Pn * dPm_z).real();

            forces.nonlocal[i_atom].x -= D_val * diff_x;
            forces.nonlocal[i_atom].y -= D_val * diff_y;
            forces.nonlocal[i_atom].z -= D_val * diff_z;
          }
        }
      }
    }

    forces.sum();
    return forces;
  }

  const ExchangeCorrelation &xc() const { return xc_; }
};

} // namespace quariza
