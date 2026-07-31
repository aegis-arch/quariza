#pragma once

#include "core/Types.hpp"
#include <complex>
#include <fftw3.h>
#include <vector>

namespace quariza::math {

class FFT {
public:
  using Complex = std::complex<Real>;

  FFT(int nx, int ny, int nz) : nx_(nx), ny_(ny), nz_(nz) {
    size_ = nx * ny * nz;
    // Allocate FFTW buffers
    in_ = fftw_alloc_complex(size_);
    out_ = fftw_alloc_complex(size_);

    // Create plans (ESTIMATE for speed init, MEASURE for best perf)
    plan_fwd_ =
        fftw_plan_dft_3d(nx, ny, nz, in_, out_, FFTW_FORWARD, FFTW_ESTIMATE);
    plan_bwd_ =
        fftw_plan_dft_3d(nx, ny, nz, in_, out_, FFTW_BACKWARD, FFTW_ESTIMATE);
  }

  // Delete copy
  FFT(const FFT &) = delete;
  FFT &operator=(const FFT &) = delete;

  // Move Constructor
  FFT(FFT &&other) noexcept
      : nx_(other.nx_), ny_(other.ny_), nz_(other.nz_), size_(other.size_),
        in_(other.in_), out_(other.out_), plan_fwd_(other.plan_fwd_),
        plan_bwd_(other.plan_bwd_) {
    other.in_ = nullptr;
    other.out_ = nullptr;
    other.plan_fwd_ = nullptr;
    other.plan_bwd_ = nullptr;
  }

  // Move Assignment
  FFT &operator=(FFT &&other) noexcept {
    if (this != &other) {
      if (plan_fwd_)
        fftw_destroy_plan(plan_fwd_);
      if (plan_bwd_)
        fftw_destroy_plan(plan_bwd_);
      if (in_)
        fftw_free(in_);
      if (out_)
        fftw_free(out_);

      nx_ = other.nx_;
      ny_ = other.ny_;
      nz_ = other.nz_;
      size_ = other.size_;
      in_ = other.in_;
      out_ = other.out_;
      plan_fwd_ = other.plan_fwd_;
      plan_bwd_ = other.plan_bwd_;

      other.in_ = nullptr;
      other.out_ = nullptr;
      other.plan_fwd_ = nullptr;
      other.plan_bwd_ = nullptr;
    }
    return *this;
  }

  ~FFT() {
    if (plan_fwd_)
      fftw_destroy_plan(plan_fwd_);
    if (plan_bwd_)
      fftw_destroy_plan(plan_bwd_);
    if (in_)
      fftw_free(in_);
    if (out_)
      fftw_free(out_);
  }

  // Forward FFT: Real Space -> Reciprocal Space
  // Note: FFTW is unnormalized.
  void forward(const std::vector<Complex> &input,
               std::vector<Complex> &output) {
    for (size_t i = 0; i < size_; ++i) {
      in_[i][0] = input[i].real();
      in_[i][1] = input[i].imag();
    }
    fftw_execute(plan_fwd_);
    for (size_t i = 0; i < size_; ++i) {
      output[i] = Complex(out_[i][0], out_[i][1]);
    }
  }

  // Backward FFT: Reciprocal Space -> Real Space
  void backward(const std::vector<Complex> &input,
                std::vector<Complex> &output) {
    for (size_t i = 0; i < size_; ++i) {
      in_[i][0] = input[i].real();
      in_[i][1] = input[i].imag();
    }
    fftw_execute(plan_bwd_);
    // Normalize? Usually done by caller, but let's keep raw FFTW behavior
    // (scaled by N)
    for (size_t i = 0; i < size_; ++i) {
      output[i] = Complex(out_[i][0], out_[i][1]);
    }
  }

  int size() const { return size_; }
  int nx() const { return nx_; }
  int ny() const { return ny_; }
  int nz() const { return nz_; }

private:
  int nx_, ny_, nz_;
  int size_;
  fftw_complex *in_, *out_;
  fftw_plan plan_fwd_, plan_bwd_;
};

} // namespace quariza::math
