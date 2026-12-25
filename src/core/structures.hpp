// 初期構造: FCC バルク、表面スラブ、ナノ粒子、合金
#pragma once
#include <algorithm>
#include <random>

#include "types.hpp"

namespace mlip {

// 主成分 a に b を frac だけ混ぜる
inline void alloy(System& s, int a, int b, double frac, std::mt19937& rng) {
  std::uniform_real_distribution<double> u(0, 1);
  for (auto& z : s.z) z = static_cast<uint8_t>(u(rng) < frac ? b : a);
}
inline double mixed_lattice(int a, int b, double frac) { return kLattice[a] * (1 - frac) + kLattice[b] * frac; }

inline System fcc_bulk(int nx, int ny, int nz, double a) {
  static const double base[4][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
  System s;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        for (auto& b : base) {
          // 原子面を箱の境界から a/4 離しておく (熱振動で境界をまたいで表示がちらつくのを防ぐ)
          s.pos.insert(s.pos.end(), {(i + b[0] + .25) * a, (j + b[1] + .25) * a, (k + b[2] + .25) * a});
          s.z.push_back(0);
        }
  s.box = {nx * a, ny * a, nz * a};
  s.periodic = {true, true, true};
  return s;
}

// (100) 表面のスラブ。x, y は周期的、z 方向は両側が真空。
inline System fcc_slab(int nx, int ny, int layers, double a) {
  System b = fcc_bulk(nx, ny, (layers + 1) / 2, a), s;
  for (int i = 0; i < b.size(); ++i)
    if (b.pos[3 * i + 2] < layers * a / 2) {
      s.pos.insert(s.pos.end(), {b.pos[3 * i], b.pos[3 * i + 1], b.pos[3 * i + 2]});
      s.z.push_back(0);
    }
  s.box = {nx * a, ny * a, 0};
  s.periodic = {true, true, false};
  return s;
}

// FCC から球形に切り出した n 原子のナノ粒子
inline System fcc_ball(int n, double a) {
  int m = 2;
  while (4 * m * m * m < 4 * n) ++m;
  System b = fcc_bulk(m, m, m, a), s;
  const double c = (m / 2 + 0.38) * a;  // 格子点から中心を少しずらして対称性を崩す
  std::vector<std::pair<double, int>> r;
  for (int i = 0; i < b.size(); ++i) {
    double q = 0;
    for (int d = 0; d < 3; ++d) q += (b.pos[3 * i + d] - c) * (b.pos[3 * i + d] - c);
    r.push_back({q, i});
  }
  std::sort(r.begin(), r.end());
  for (int k = 0; k < n; ++k) {
    for (int d = 0; d < 3; ++d) s.pos.push_back(b.pos[3 * r[k].second + d] - c);
    s.z.push_back(0);
  }
  return s;
}

// Mackay 二十面体: 13, 55, 147, 309, 561, 923 原子
inline System icosahedron(int shells, double a) {
  const double phi = (1 + std::sqrt(5.0)) / 2, nrm = std::sqrt(1 + phi * phi), d = a / std::sqrt(2.0);
  std::vector<std::array<double, 3>> v;
  for (int p : {-1, 1})
    for (int q : {-1, 1}) {
      v.push_back({0, p / nrm, q * phi / nrm});
      v.push_back({p / nrm, q * phi / nrm, 0});
      v.push_back({q * phi / nrm, 0, p / nrm});
    }
  auto dist = [](const std::array<double, 3>& x, const std::array<double, 3>& y) {
    return std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]));
  };
  double edge = 1e9;
  for (int i = 1; i < 12; ++i) edge = std::min(edge, dist(v[0], v[i]));
  System s;
  s.pos = {0, 0, 0};
  s.z = {0};
  for (int k = 1; k <= shells; ++k) {
    std::vector<std::array<double, 3>> seen;
    for (int a1 = 0; a1 < 12; ++a1)
      for (int b1 = a1 + 1; b1 < 12; ++b1)
        for (int c1 = b1 + 1; c1 < 12; ++c1) {
          if (std::abs(dist(v[a1], v[b1]) - edge) > 1e-6 || std::abs(dist(v[b1], v[c1]) - edge) > 1e-6 || std::abs(dist(v[a1], v[c1]) - edge) > 1e-6) continue;
          for (int x = 0; x <= k; ++x)
            for (int y = 0; x + y <= k; ++y) {
              std::array<double, 3> p;
              for (int t = 0; t < 3; ++t) p[t] = x * v[a1][t] + y * v[b1][t] + (k - x - y) * v[c1][t];
              bool dup = false;
              for (auto& q : seen) dup |= dist(p, q) < 1e-6;
              if (!dup) seen.push_back(p);
            }
        }
    for (auto& p : seen) {
      s.pos.insert(s.pos.end(), {p[0] * d, p[1] * d, p[2] * d});
      s.z.push_back(0);
    }
  }
  return s;
}

// 表面の隅にナノ粒子を載せた系。粒子の上と横は真空なので、体積で等分すると仕事が大きく偏る
inline System deposit(int cells, int layers, int ball, int base, int top) {
  System s = fcc_slab(cells, cells, layers, kLattice[base] * 1.01), b = fcc_ball(ball, kLattice[top] * 1.01);
  for (auto& z : s.z) z = static_cast<uint8_t>(base);
  double roof = -1e300, low = 1e300;
  for (int i = 0; i < s.size(); ++i) roof = std::max(roof, s.pos[3 * i + 2]);
  for (int i = 0; i < b.size(); ++i) low = std::min(low, b.pos[3 * i + 2]);
  for (int i = 0; i < b.size(); ++i) {
    s.pos.insert(s.pos.end(), {b.pos[3 * i] + 0.345 * s.box[0], b.pos[3 * i + 1] + 0.345 * s.box[1], b.pos[3 * i + 2] - low + roof + 2.4});
    s.z.push_back(static_cast<uint8_t>(top));
  }
  return s;
}

}  // namespace mlip
