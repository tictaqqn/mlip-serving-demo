// 分子動力学のクライアント側。1 ステップごとに推論を 1 回必要とする。
#pragma once
#include <random>

#include "neighbor.hpp"
#include "types.hpp"

namespace mlip {

// 研究者 1 人ぶんのシミュレーション。
//   begin_step(): 座標を進める → この座標で推論を依頼する
//   end_step()  : 返ってきた力で速度を更新する
struct MdSession {
  System s;
  std::vector<double> v, f;
  NeighborList nl;
  double energy = 0;      // 直近のポテンシャルエネルギー [eV]
  double dt = 2.0;        // [fs]
  double temperature = 300;
  double gamma = 0;       // Langevin の摩擦 [1/fs]。0 なら NVE。
  double skin = 0.5;
  uint64_t step = 0;      // 完了したステップ数
  bool has_force = false;
  std::mt19937 rng{1};

  void init_velocities(unsigned seed) {
    rng.seed(seed);
    std::normal_distribution<double> g;
    const int n = s.size();
    v.assign(3 * n, 0);
    f.assign(3 * n, 0);
    double p[3] = {}, m = 0;
    for (int i = 0; i < n; ++i) {
      const double w = std::sqrt(kBoltzmann * temperature * kAcc / kMass[s.z[i]]);
      for (int d = 0; d < 3; ++d) v[3 * i + d] = w * g(rng), p[d] += kMass[s.z[i]] * v[3 * i + d];
      m += kMass[s.z[i]];
    }
    for (int i = 0; i < n; ++i)
      for (int d = 0; d < 3; ++d) v[3 * i + d] -= p[d] / m;
  }

  void begin_step() {
    if (!has_force) return;  // 最初の 1 回は今の座標の力を求めるだけ
    kick();
    for (std::size_t k = 0; k < v.size(); ++k) s.pos[k] += v[k] * dt;
  }
  void end_step(double e) {
    energy = e;
    if (!has_force) {
      has_force = true;
      return;
    }
    kick();
    if (gamma > 0) thermostat();
    ++step;
  }

  double kinetic() const {
    double k = 0;
    for (int i = 0; i < s.size(); ++i)
      k += 0.5 * kMass[s.z[i]] / kAcc * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2]);
    return k;
  }
  double kelvin() const { return s.size() ? 2 * kinetic() / (3 * s.size() * kBoltzmann) : 0; }

 private:
  void kick() {
    const int n = s.size();
    for (int i = 0; i < n; ++i) {
      const double c = 0.5 * dt * kAcc / kMass[s.z[i]];
      for (int d = 0; d < 3; ++d) v[3 * i + d] += c * f[3 * i + d];
    }
  }
  void thermostat() {
    std::normal_distribution<double> g;
    const double a = std::exp(-gamma * dt), b = std::sqrt(1 - a * a);
    for (int i = 0; i < s.size(); ++i) {
      const double w = b * std::sqrt(kBoltzmann * temperature * kAcc / kMass[s.z[i]]);
      for (int d = 0; d < 3; ++d) v[3 * i + d] = a * v[3 * i + d] + w * g(rng);
    }
  }
};

}  // namespace mlip
