// 基本の型。単位は A, eV, fs, amu。
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mlip {

inline constexpr int kSpecies = 6;
inline constexpr const char* kElement[kSpecies] = {"Ni", "Cu", "Pd", "Ag", "Pt", "Au"};
inline constexpr int kAtomicNumber[kSpecies] = {28, 29, 46, 47, 78, 79};
inline constexpr double kLattice[kSpecies] = {3.52, 3.61, 3.89, 4.09, 3.92, 4.08};
inline constexpr double kMass[kSpecies] = {58.693, 63.546, 106.42, 107.868, 195.084, 196.967};

// モデルの形
inline constexpr int F = 32;  // 特徴量の次元
inline constexpr int H = 32;  // MLP の隠れ層
inline constexpr int K = 16;  // Bessel 基底の数
inline constexpr int L = 2;   // メッセージパッシングの段数

inline constexpr double kCutoff = 5.0;            // モデルのカットオフ [A]
inline constexpr double kBoltzmann = 8.617333e-5; // eV/K
inline constexpr double kAcc = 9.648533e-3;       // (eV/A/amu) -> A/fs^2

struct System {
  std::vector<double> pos;  // [x0 y0 z0 x1 ...]
  std::vector<uint8_t> z;   // 元素の通し番号 (0..kSpecies-1)
  std::array<double, 3> box{0, 0, 0};
  std::array<bool, 3> periodic{false, false, false};
  int size() const { return static_cast<int>(z.size()); }
};

// 計測の区分。最適化がどこに効いたかを見るために段ごとに時間を取る。
enum Stage { kNeighbor, kGeometry, kFilter, kNetwork, kForce, kStageCount };
inline constexpr const char* kStageName[kStageCount] = {"neighbor", "geometry", "filter", "network", "force"};

struct StageTimes {
  double us[kStageCount] = {};
  double total() const {
    double t = 0;
    for (double x : us) t += x;
    return t;
  }
};

inline double now_us() {
  using namespace std::chrono;
  return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace mlip
