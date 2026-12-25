// テスト共通の小物: 合否の表示と、JAX (FP64) で作った答えの読み込み
#pragma once
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../core/types.hpp"

namespace mlip {

inline int g_fail = 0, g_pass = 0;
inline void check(bool ok, const char* what, double got = 0, double lim = 0) {
  (ok ? g_pass : g_fail)++;
  std::printf("  %s %-58s %.3e (許容 %.1e)\n", ok ? "ok  " : "FAIL", what, got, lim);
}

struct Case {
  std::string name;
  System s;
  double e;
  std::vector<double> f;
};

inline std::vector<Case> load_cases(const std::string& path) {
  std::ifstream in(path);
  int n = 0;
  in >> n;
  std::vector<Case> out(n);
  for (Case& c : out) {
    int m, px, py, pz;
    in >> c.name >> m >> px >> py >> pz >> c.s.box[0] >> c.s.box[1] >> c.s.box[2] >> c.e;
    c.s.periodic = {px != 0, py != 0, pz != 0};
    for (int i = 0; i < m; ++i) {
      int z;
      double x[6];
      in >> z;
      for (double& v : x) in >> v;
      c.s.z.push_back(static_cast<uint8_t>(z));
      c.s.pos.insert(c.s.pos.end(), x, x + 3);
      c.f.insert(c.f.end(), x + 3, x + 6);
    }
  }
  return out;
}

inline double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

}  // namespace mlip
