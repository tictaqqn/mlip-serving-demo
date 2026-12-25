// デモの利用者たち。大きさも材料も温度もばらばらの MD を同時に回す。
#pragma once
#include <string>
#include <vector>

#include "../core/md.hpp"
#include "../core/structures.hpp"

namespace mlip {

struct Tenant {
  std::string name;
  MdSession md;
};

enum class Mix : int { Mixed = 0, Small = 1, Large = 2 };

inline Tenant make_tenant(const std::string& name, System s, int a, int b, double frac, double T, unsigned seed) {
  std::mt19937 rng(seed);
  Tenant t;
  t.name = name;
  alloy(s, a, b, frac, rng);
  t.md.s = std::move(s);
  t.md.temperature = T;
  t.md.gamma = 0.002;  // 0.5 ps で熱浴となじむ程度の弱い Langevin
  t.md.init_velocities(seed * 7919 + 1);
  return t;
}

// 元素は Ni=0 Cu=1 Pd=2 Ag=3 Pt=4 Au=5
inline std::vector<Tenant> make_workload(Mix mix, int n, unsigned seed = 1) {
  std::vector<Tenant> out;
  std::mt19937 rng(seed);
  auto el = [&](int k) { return kElement[k]; };
  auto label = [&](const char* kind, int a, int b, double f, int atoms) {
    std::string s = el(a);
    if (f > 0) s += el(b);
    return s + " " + kind + " " + std::to_string(atoms);
  };
  auto pick = [&](int m) { return static_cast<int>(rng() % m); };
  auto small = [&](unsigned sd) {
    const int a = pick(6), b = (a + 1 + pick(5)) % 6;
    const double f = pick(3) ? 0.0 : 0.3, lat = mixed_lattice(a, b, f);
    System s;
    const int k = pick(4);
    if (k == 0) s = icosahedron(1, lat);
    else if (k == 1) s = icosahedron(2, lat);
    else s = fcc_ball(16 + pick(48), lat);
    const int at = s.size();
    return make_tenant(label("粒子", a, b, f, at), std::move(s), a, b, f, 250 + 100 * pick(6), sd);
  };
  auto medium = [&](unsigned sd) {
    const int a = pick(6), b = (a + 1 + pick(5)) % 6;
    const double f = pick(2) ? 0.0 : 0.25, lat = mixed_lattice(a, b, f);
    const int k = pick(3);
    System s = k == 0 ? fcc_bulk(3, 3, 3, lat * 1.01) : k == 1 ? fcc_slab(3, 3, 6, lat * 1.005) : icosahedron(3, lat);
    const int at = s.size();
    return make_tenant(label(k == 0 ? "結晶" : k == 1 ? "表面" : "粒子", a, b, f, at), std::move(s), a, b, f, 300 + 100 * pick(6), sd);
  };
  auto large = [&](unsigned sd) {
    const int a = pick(6), b = (a + 1 + pick(5)) % 6, k = pick(2);
    const double f = 0.5, lat = mixed_lattice(a, b, f);
    System s = k == 0 ? fcc_bulk(5, 5, 5, lat * 1.01) : icosahedron(5, lat);
    const int at = s.size();
    return make_tenant(label(k == 0 ? "合金" : "粒子", a, b, f, at), std::move(s), a, b, f, 600 + 100 * pick(4), sd);
  };
  for (int i = 0; i < n; ++i) {
    const unsigned sd = seed * 1000 + i;
    if (mix == Mix::Small) out.push_back(small(sd));
    else if (mix == Mix::Large) out.push_back(i % 3 == 0 ? large(sd) : medium(sd));
    else out.push_back(i % 16 == 5 ? large(sd) : i % 8 == 2 ? medium(sd) : small(sd));
  }
  return out;
}

}  // namespace mlip
