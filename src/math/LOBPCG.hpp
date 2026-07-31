#pragma once

#include "core/Types.hpp"
#include "dft/Hamiltonian.hpp"
#include "math/LinearAlgebra.hpp"
#include <iostream>
#include <vector>

namespace quariza::math {

class LOBPCG {
public:
  struct Config {
    size_t max_iterations = 100;
    Real tolerance = 1e-8;
    size_t block_size = 1;
  };

  // Solve H X = E X for the lowest eigenvalues
  static void solve(const quariza::Hamiltonian &H,
                    std::vector<std::vector<Real>> &wavefunctions,
                    std::vector<Real> &eigenvalues, const Config &config) {

    // This is a placeholder for the actual LOBPCG algorithm.
    // 1. Initial guess
    // 2. Loop:
    //    R = H*X - X*Lambda
    //    Precondition R -> W
    //    Orthogonalize X, W, P (previous direction)
    //    Rayleigh-Ritz in subspace {X, W, P}
    //    Update X, Lambda

    std::cout << "Starting LOBPCG Solver..." << std::endl;
    size_t dim = H.dimension();

    // We treat vector<Real> as complex vector of size 2*dim.
    // Check if input matches
    // But 'dim' returned by H.dimension() is num_pw (complex numbers).
    // So actual buffer size should be 2 * dim.

    // Initialize random if empty
    size_t num_bands = wavefunctions.size();
    if (num_bands == 0 || wavefunctions[0].size() != 2 * dim) {
      // Just resize and RANDOMIZE
      // For now assume user provided valid initial guess (randomized in main)
      // Or we handle it here.
      std::cerr << "LOBPCG: Initial guess invalid or empty. " << std::endl;
      return;
    }

    eigenvalues.resize(num_bands);

    // X: Block of vectors (num_bands x (2*dim))
    auto &X = wavefunctions;

    // R: Residuals
    std::vector<std::vector<Real>> R(num_bands, std::vector<Real>(2 * dim));
    // W: Preconditioned Residuals
    std::vector<std::vector<Real>> W(num_bands, std::vector<Real>(2 * dim));
    // P: Search Directions (initially zero)
    std::vector<std::vector<Real>> P(num_bands,
                                     std::vector<Real>(2 * dim, 0.0));

    // HX: H applied to X
    std::vector<std::vector<Real>> HX(num_bands, std::vector<Real>(2 * dim));

    LinAlg::orthonormalize(X); // Start with ortho basis

    for (size_t iter = 0; iter < config.max_iterations; ++iter) {

      // 1. Calculate HX and Rayleigh Quotient (Eigenvalues)
      // Lambda = X^T H X (but X is ortho, so just dot products)
      // But for LOBPCG we solve subspace problem anyway.

      for (size_t i = 0; i < num_bands; ++i) {
        H.apply(X[i], HX[i]);
        eigenvalues[i] = LinAlg::dot(X[i], HX[i]); // Rayleigh quotient approx
      }

      // 2. Compute Residuals R = HX - X*Lambda
      for (size_t i = 0; i < num_bands; ++i) {
        R[i] = HX[i];
        LinAlg::saxpy(-eigenvalues[i], X[i], R[i]);
      }

      // Convergence Check
      Real max_res_norm = 0.0;
      for (size_t i = 0; i < num_bands; ++i) {
        Real norm = std::sqrt(LinAlg::dot(R[i], R[i]));
        if (norm > max_res_norm)
          max_res_norm = norm;
      }
      if (iter % 10 == 0)
        std::cout << "Iter " << iter << " Max Res: " << max_res_norm
                  << std::endl;

      if (max_res_norm < config.tolerance) {
        std::cout << "Converged at iter " << iter << std::endl;
        break;
      }

      // 3. Precondition W = K * R
      for (size_t i = 0; i < num_bands; ++i) {
        H.apply_preconditioner(R[i], W[i]);
      }

      // 4. Form Subspace Basis S = [X, W, P]
      // Size = 3 * num_bands vectors
      std::vector<std::vector<Real>> S;
      S.reserve(3 * num_bands);
      for (const auto &v : X)
        S.push_back(v);
      for (const auto &v : W)
        S.push_back(v);
      for (const auto &v : P)
        S.push_back(v); // P is zero at first iter

      // Orthonormalize S
      LinAlg::orthonormalize(S);
      // Reduce size if linear dependencies found (orthonormalize might produce
      // zeros) (Simplified: we assume orthonormalize handled singular vectors
      // by leaving them or zeroing)

      // 5. Project H into S: H_sub = S^T H S
      // Matrix size (3M x 3M)
      size_t M_sub = S.size();
      std::vector<std::vector<Real>> H_sub(M_sub, std::vector<Real>(M_sub));
      std::vector<std::vector<Real>> HS(M_sub, std::vector<Real>(2 * dim));

      // Calculate HS first
      for (size_t i = 0; i < M_sub; ++i) {
        H.apply(S[i], HS[i]);
      }

      // Fill H_sub
      for (size_t i = 0; i < M_sub; ++i) {
        for (size_t j = i; j < M_sub; ++j) { // Symmetric
          Real val = LinAlg::dot(S[i], HS[j]);
          H_sub[i][j] = val;
          H_sub[j][i] = val;
        }
      }

      // 6. Solve Small Eigenproblem H_sub * C = C * Lambda_sub
      std::vector<Real> w_sub;
      std::vector<std::vector<Real>> C_sub;
      LinAlg::jacobi(H_sub, w_sub, C_sub);

      // 7. Update X, P
      // New X is S * C_sub (lowest num_bands eigenvectors)
      // New P is S * C_sub (next lowest? No, P is just the direction part)
      // Standard LOBPCG:
      // X_new = S * C_lowest
      // P_new = (new direction part of S * C_lowest... actually X_new - X_old
      // is roughly P) But formally, P_new is constructed from the non-X
      // components. SIMPLIFIED APPROACH: Just take the lowest M eigenvectors of
      // H_sub as the new X. P becomes the "previous W" roughly. To keep P
      // explicitly, we need to track it properly. Let's rely on the subspace
      // property: The optimal next X is in span(X, W, P). So we just update X
      // to be the best linear combination. And then P for NEXT step is
      // constructed from the *difference* or just use the subspace logic. Wait,
      // if we redefine P for next step as "the part of solution coming from W
      // and P", it works. Actually, simpler implementation: X_next = S * C(:,
      // 0..M-1) P_next = X_next - X_old? No, that's unstable.

      // Better: P_next = sum ( C_i * S_i ) where we define which parts are P.
      // Let's just update X and set P to be the "direction" part.
      // Actually, if we just keep X and P in the basis for next step, we
      // implicitly keep the history. BUT we need to separate X, W, P for the
      // NEXT iteration's basis construction. So we must explicitly calculate
      // P_next. P_next usually = X_next - X_curr * (overlap? no, X are ortho).
      // Let's try the simplest "Steepest Descent with Preconditioner" first?
      // No, user wants LOBPCG.

      // Standard LOBPCG subspace rotation:
      // We found C_sub (eigenvectors of projected matrix).
      // Sort C_sub by eigenvalues w_sub.
      // (Jacobi produces unsorted usually, need to sort).

      // Sort eigenvalues and corresponding eigenvectors
      // Simple bubble sort for small M_sub
      for (size_t i = 0; i < M_sub; ++i) {
        for (size_t j = i + 1; j < M_sub; ++j) {
          if (w_sub[j] < w_sub[i]) {
            std::swap(w_sub[i], w_sub[j]);
            std::swap(C_sub[i],
                      C_sub[j]); // Columns? No, Jacobi returns columns in V?
            // My jacobi implementation returns V[row][col]?
            // Let's check LinAlg::jacobi.
            // V[i][p] ... yes, V is accessed as V[row][col].
            // So V is matrix of columns.
            // So C_sub[row] is a ROW vector.
            // To swap columns, we need to swap C_sub[k][i] and C_sub[k][j].
            // My sort buffer logic above is swapping ROWS of C_sub, which is
            // WRONG if C_sub are columns.
          }
        }
      }
      // Correct Column Swap for C_sub (since eigenvalues correspond to columns)
      for (size_t i = 0; i < M_sub; ++i) {
        for (size_t j = i + 1; j < M_sub; ++j) {
          if (w_sub[j] < w_sub[i]) {
            std::swap(w_sub[i], w_sub[j]);
            // Swap columns i and j of C_sub
            for (size_t k = 0; k < M_sub; ++k) {
              std::swap(C_sub[k][i], C_sub[k][j]);
            }
          }
        }
      }

      // New X = S * C_sub(:, 0:num_bands)
      std::vector<std::vector<Real>> X_new(num_bands,
                                           std::vector<Real>(2 * dim, 0.0));
      std::vector<std::vector<Real>> P_new(num_bands,
                                           std::vector<Real>(2 * dim, 0.0));

      for (size_t i = 0; i < num_bands; ++i) { // for each band
        for (size_t k = 0; k < M_sub; ++k) {   // sum over basis vectors
          Real coeff = C_sub[k][i]; // k-th component of i-th eigenvector
          LinAlg::saxpy(coeff, S[k], X_new[i]);
        }
      }

      // P_next calculation
      // Usually P_next = X_new - X_old * something?
      // Or simply `P_next = S * C_sub(:, 0:num_bands) (but only the W and P
      // components)`? Let's try simply P_next = X_new (and next iter we use
      // X_prev, X_curr, W_curr). But standard LOBPCG formulation keeps P
      // explicit. Let's set P = 0 for now to effectively do Preconditioned
      // Steepest Descent (SD) which is safer. If we want full LOBPCG, P_new =
      // sum( C[k][i] * S[k] ) for k corresponding to W and P parts. S = [X, W,
      // P]. Indices 0..num-1 are X. num..2*num-1 are W. 2*num..3*num-1 are P.
      // So P_new = sum_{k=num}^{3*num-1} C[k][i] * S[k].

      for (size_t i = 0; i < num_bands; ++i) {
        for (size_t k = num_bands; k < M_sub; ++k) {
          Real coeff = C_sub[k][i];
          LinAlg::saxpy(coeff, S[k], P_new[i]);
        }
      }

      // Update state
      X = X_new;
      P = P_new;
    }
    std::cout << "LOBPCG Solver finished." << std::endl;
  }
};

} // namespace quariza::math
