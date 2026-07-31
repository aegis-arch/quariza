#pragma once

#include "core/Types.hpp"
#include <cmath>
#include <iostream>
#include <vector>

namespace quariza::math {

// Placeholder for BLAS/LAPACK calls
// In production, link against MKL or OpenBLAS

class LinAlg {
public:
  // Basic types
  using Vector = std::vector<Real>;
  using Matrix = std::vector<std::vector<Real>>; // Row-major dense matrix

  // y = alpha * x + y
  static void saxpy(Real alpha, const Vector &x, Vector &y) {
    for (size_t i = 0; i < x.size(); ++i) {
      y[i] += alpha * x[i];
    }
  }

  // scale: x = alpha * x
  static void scale(Real alpha, Vector &x) {
    for (auto &val : x)
      val *= alpha;
  }

  // dot product
  static Real dot(const Vector &x, const Vector &y) {
    Real sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
      sum += x[i] * y[i];
    }
    return sum;
  }

  // Block Orthogonalization (Modified Gram-Schmidt)
  // block is a set of column vectors: vector<vector<Real>> (num_cols x dim)
  // WARNING: In C++, vector<vector> is row-major usually, but here we treat
  // outer as columns? Let's standardize: vector<vector<Real>> X where X[i] is
  // the i-th vector of dimension N.
  static void orthonormalize(std::vector<Vector> &X) {
    size_t num_cols = X.size();
    if (num_cols == 0)
      return;
    size_t dim = X[0].size();

    for (size_t i = 0; i < num_cols; ++i) {
      // Normalize current
      Real n = std::sqrt(dot(X[i], X[i]));
      if (n < 1e-14) {
        // Handle singular? Reset to random?
        // For now just zero out or leave
        continue;
      }
      scale(1.0 / n, X[i]);

      // Project out from subsequent
      for (size_t j = i + 1; j < num_cols; ++j) {
        Real s = dot(X[i], X[j]);
        saxpy(-s, X[i], X[j]);
      }
      // Re-orthogonalize (Modified GS is usually stable enough, but could do
      // twice)
    }
  }

  // Dense Matrix Multiplication C = A * B
  // A, B, C are small dense row-major matrices
  // A: M x K, B: K x N -> C: M x N
  static std::vector<std::vector<Real>>
  matmul(const std::vector<std::vector<Real>> &A,
         const std::vector<std::vector<Real>> &B) {
    if (A.empty() || B.empty())
      return {};
    size_t M = A.size();
    size_t K = A[0].size();
    if (B.size() != K)
      return {}; // error
    size_t N = B[0].size();

    std::vector<std::vector<Real>> C(M, std::vector<Real>(N, 0.0));
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        for (size_t k = 0; k < K; ++k) {
          C[i][j] += A[i][k] * B[k][j];
        }
      }
    }
    return C;
  }

  // Jacobi Method for Symmetric Matrix Diagonalization
  // Input: Symmetric matrix A (N x N)
  // Output: Eigenvalues w, Eigenvectors V (columns)
  static void jacobi(std::vector<std::vector<Real>> A, std::vector<Real> &w,
                     std::vector<std::vector<Real>> &V) {
    size_t n = A.size();
    V.assign(n, std::vector<Real>(n, 0.0));
    for (size_t i = 0; i < n; ++i)
      V[i][i] = 1.0;

    int max_iter = 100;
    for (int iter = 0; iter < max_iter; ++iter) {
      // Find max off-diagonal
      Real max_val = 0.0;
      size_t p = 0, q = 0;
      for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
          if (std::abs(A[i][j]) > max_val) {
            max_val = std::abs(A[i][j]);
            p = i;
            q = j;
          }
        }
      }

      if (max_val < 1e-10)
        break;

      // Rotate
      Real theta = 0.5 * (A[q][q] - A[p][p]) / A[p][q];
      Real t = 1.0 / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
      if (theta < 0)
        t = -t;
      Real c = 1.0 / std::sqrt(t * t + 1.0);
      Real s = t * c;

      // Update A
      Real app = A[p][p];
      Real aqq = A[q][q];
      A[p][p] = c * c * app - 2 * s * c * A[p][q] + s * s * aqq;
      A[q][q] = s * s * app + 2 * s * c * A[p][q] + c * c * aqq;
      A[p][q] = 0.0;
      A[q][p] = 0.0;

      for (size_t i = 0; i < n; ++i) {
        if (i != p && i != q) {
          Real api = A[p][i];
          Real aqi = A[q][i];
          A[p][i] = c * api - s * aqi;
          A[i][p] = A[p][i];
          A[q][i] = s * api + c * aqi;
          A[i][q] = A[q][i];
        }
      }

      // Update V (eigenvectors)
      for (size_t i = 0; i < n; ++i) {
        Real vip = V[i][p];
        Real viq = V[i][q];
        V[i][p] = c * vip - s * viq;
        V[i][q] = s * vip + c * viq;
      }
    }

    w.resize(n);
    for (size_t i = 0; i < n; ++i)
      w[i] = A[i][i];
  }
};

} // namespace quariza::math
