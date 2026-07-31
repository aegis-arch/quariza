#pragma once

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace quariza {

using Real = double;
using Index = size_t;

struct Vector3 {
  Real x, y, z;

  constexpr Vector3() : x(0), y(0), z(0) {}
  constexpr Vector3(Real _x, Real _y, Real _z) : x(_x), y(_y), z(_z) {}

  Vector3 operator+(const Vector3 &other) const {
    return {x + other.x, y + other.y, z + other.z};
  }
  Vector3 operator-(const Vector3 &other) const {
    return {x - other.x, y - other.y, z - other.z};
  }
  Vector3 operator*(Real scalar) const {
    return {x * scalar, y * scalar, z * scalar};
  }

  Vector3 &operator+=(const Vector3 &other) {
    x += other.x;
    y += other.y;
    z += other.z;
    return *this;
  }

  Vector3 &operator-=(const Vector3 &other) {
    x -= other.x;
    y -= other.y;
    z -= other.z;
    return *this;
  }

  Vector3 &operator*=(Real scalar) {
    x *= scalar;
    y *= scalar;
    z *= scalar;
    return *this;
  }

  Real norm() const { return std::sqrt(x * x + y * y + z * z); }
  Real norm_squared() const { return x * x + y * y + z * z; }

  friend std::ostream &operator<<(std::ostream &os, const Vector3 &v) {
    os << "[" << v.x << ", " << v.y << ", " << v.z << "]";
    return os;
  }
};

using Matrix33 = std::array<Vector3, 3>;

} // namespace quariza
