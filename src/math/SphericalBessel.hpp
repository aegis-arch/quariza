#pragma once

#include <cmath>

namespace quariza {
namespace math {

// Spherical Bessel functions j_l(x) for l = 0, 1, 2, 3
// j_0(x) = sin(x)/x
// j_1(x) = sin(x)/x^2 - cos(x)/x
// j_2(x) = (3/x^2 - 1)sin(x)/x - 3cos(x)/x^2
// j_3(x) = (15/x^3 - 6/x)sin(x)/x - (15/x^2 - 1)cos(x)/x

inline double spherical_bessel_j(int l, double x) {
  if (x < 1e-10) {
    // Small x limit: j_l(x) ~ x^l / (2l+1)!!
    if (l == 0)
      return 1.0;
    if (l == 1)
      return x / 3.0;
    if (l == 2)
      return x * x / 15.0;
    if (l == 3)
      return x * x * x / 105.0;
    return 0.0;
  }

  double sinx = std::sin(x);
  double cosx = std::cos(x);

  switch (l) {
  case 0:
    return sinx / x;
  case 1:
    return sinx / (x * x) - cosx / x;
  case 2: {
    double x2 = x * x;
    return (3.0 / x2 - 1.0) * sinx / x - 3.0 * cosx / x2;
  }
  case 3: {
    double x2 = x * x;
    double x3 = x2 * x;
    return (15.0 / x3 - 6.0 / x) * sinx / x - (15.0 / x2 - 1.0) * cosx / x;
  }
  default:
    // General recursion: j_{l+1}(x) = (2l+1)/x * j_l(x) - j_{l-1}(x)
    double j_lm1 = sinx / x;                // j_0
    double j_l = sinx / (x * x) - cosx / x; // j_1
    for (int n = 1; n < l; ++n) {
      double j_lp1 = (2 * n + 1) / x * j_l - j_lm1;
      j_lm1 = j_l;
      j_l = j_lp1;
    }
    return j_l;
  }
}

// Spherical harmonic Y_lm phase factor for real spherical harmonics
// For KB projectors we typically only need the angular integral factor
// which for l=0 is 1, and involves Legendre polynomials for l>0

// Angular integral factor for (l,m) = l-dependent prefactor
// Ylm contribution is handled via structure factor phase
inline double ylm_prefactor(int l) {
  // (4π / (2l+1))^0.5 factor often appears in KB formulation
  // But actual implementation depends on convention
  return std::sqrt(4.0 * M_PI / (2.0 * l + 1.0));
}

} // namespace math
} // namespace quariza
