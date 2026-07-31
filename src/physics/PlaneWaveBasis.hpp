#pragma once

#include "core/Types.hpp"
#include <cmath>
#include <vector>

namespace quariza::physics {

// Reciprocal vector G
struct GVector {
  Vector3 vec; // Cartesian components (kx, ky, kz) in 2pi/a units or similar
  Real q2;     // |G|^2
  int i, j, k; // Indices (miller indices)
};

class PlaneWaveBasis {
public:
  PlaneWaveBasis(const Matrix33 &lat_vectors, Real e_cutoff_ry)
      : lat_vectors_(lat_vectors), e_cutoff_(e_cutoff_ry) {
    setup();
  }

  const std::vector<GVector> &g_vectors() const { return g_vectors_; }
  int num_pw() const { return g_vectors_.size(); }

  // Estimate FFT grid size needed
  std::array<int, 3> fft_grid_size() const {
    return {2 * max_i_ + 1, 2 * max_j_ + 1, 2 * max_k_ + 1}; // simplified
  }

  const Matrix33 &lattice_vectors() const { return lat_vectors_; }
  const Matrix33 &reciprocal_lattice_vectors() const {
    return recip_lat_vectors_;
  }
  Real volume() const { return volume_; }

private:
  Matrix33 lat_vectors_;
  Matrix33 recip_lat_vectors_; // Added
  Real e_cutoff_;              // Rydberg
  Real volume_ = 0.0;          // Cell volume in Bohr^3
  std::vector<GVector> g_vectors_;
  int max_i_ = 0, max_j_ = 0, max_k_ = 0;

  void setup() {
    // 1. Calculate Reciprocal Lattice Vectors
    // B = 2pi * (A^-1)^T

    // Volume
    Vector3 a1 = lat_vectors_[0];
    Vector3 a2 = lat_vectors_[1];
    Vector3 a3 = lat_vectors_[2];

    // Cross products
    auto cross = [](Vector3 u, Vector3 v) {
      return Vector3(u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z,
                     u.x * v.y - u.y * v.x);
    };
    auto dot = [](Vector3 u, Vector3 v) {
      return u.x * v.x + u.y * v.y + u.z * v.z;
    };

    Real vol = dot(a1, cross(a2, a3));
    volume_ = std::abs(vol);

    Vector3 b1 = cross(a2, a3) * (2 * M_PI / vol);
    Vector3 b2 = cross(a3, a1) * (2 * M_PI / vol);
    Vector3 b3 = cross(a1, a2) * (2 * M_PI / vol);

    recip_lat_vectors_[0] = b1;
    recip_lat_vectors_[1] = b2;
    recip_lat_vectors_[2] = b3;

    // 2. Determine Max Indices based on Cutoff
    // |G|^2 < E_cut (where E_cut includes 2m/hbar factor, usually |G|^2 in Ry
    // is just G^2) G = i*b1 + j*b2 + k*b3

    Real G_max = std::sqrt(e_cutoff_);

    // Approximate grid bounds (naive loop)
    int N =
        (int)(G_max / (2 * M_PI / vol * std::pow(vol, 1.0 / 3.0)) * 2.0) + 5;

    for (int i = -N; i <= N; ++i) {
      for (int j = -N; j <= N; ++j) {
        for (int k = -N; k <= N; ++k) {
          Vector3 G = b1 * i + b2 * j + b3 * k;
          Real q2 = dot(G, G);
          if (q2 <= e_cutoff_) {
            g_vectors_.push_back({G, q2, i, j, k});
            if (std::abs(i) > max_i_)
              max_i_ = std::abs(i);
            if (std::abs(j) > max_j_)
              max_j_ = std::abs(j);
            if (std::abs(k) > max_k_)
              max_k_ = std::abs(k);
          }
        }
      }
    }
  }
};

} // namespace quariza::physics
