// ベンチマーク共通の小物
#pragma once
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../core/engine.hpp"
#include "../core/io.hpp"
#include "../core/md.hpp"
#include "../core/structures.hpp"

namespace mlip {

inline std::string cpu_name() {
  std::ifstream f("/proc/cpuinfo");
  std::string s;
  while (std::getline(f, s))
    if (s.rfind("model name", 0) == 0) return s.substr(s.find(':') + 2);
  return "unknown";
}

inline double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}

// 速い側 2 割の平均。共有マシンではほかの仕事に邪魔された回が混ざり、遅い側にだけ裾を引く。
// 1 回だけの最小値よりは運に左右されにくく、平均や中央値よりは邪魔の影響を受けにくい。
inline double fast_mean(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const std::size_t k = std::max<std::size_t>(1, v.size() / 5);
  double s = 0;
  for (std::size_t i = 0; i < k; ++i) s += v[i];
  return s / k;
}

// 熱平衡に近い状態の銅の結晶 (cells^3 x 4 原子)
inline MdSession warm_copper(int cells, double kelvin, Engine& fast, int steps = 400) {
  MdSession m;
  m.s = fcc_bulk(cells, cells, cells, 3.65);
  for (auto& z : m.s.z) z = 1;
  m.temperature = kelvin;
  m.gamma = 0.01;
  m.init_velocities(7);
  Gang one(1);
  for (int k = 0; k <= steps; ++k) {
    m.begin_step();
    update_neighbors(m.s, kCutoff, m.skin, m.nl);
    EvalItem it{&m.s, &m.nl, m.f.data(), 0};
    fast.eval(&it, 1, one, nullptr);
    m.end_step(it.energy);
  }
  m.gamma = 0;
  return m;
}

}  // namespace mlip
