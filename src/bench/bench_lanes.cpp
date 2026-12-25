// 「全レーンが同じカーネルを一斉に回すデバイス」にとって、バッチがなぜ効くか。
// 55 原子の粒子を 1〜128 個まとめ、レーン数を変えて処理量を測る。スレッドが GPU の演算器の代わり。
// 使い方: bench_lanes model/weights.bin results/lanes.json
#include "common.hpp"

using namespace mlip;

int main(int argc, char** argv) {
  static Weights w;
  if (argc < 3 || !load_weights(argv[1], w)) return 1;
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  auto en = make_engine(Kernel::TableF32, w);
  std::vector<System> sys(128);
  std::vector<NeighborList> nl(128);
  std::vector<std::vector<double>> f(128);
  std::mt19937 rng(1);
  std::normal_distribution<double> g(0, 0.06);
  for (int k = 0; k < 128; ++k) {
    sys[k] = icosahedron(2, kLattice[4]);
    for (auto& z : sys[k].z) z = 4;
    for (double& x : sys[k].pos) x += g(rng);
    build_cells(sys[k], kCutoff, 0.5, nl[k]);
    f[k].resize(sys[k].pos.size());
  }
  // レーン数とバッチの大きさの全組み合わせを、順番に何周も測る
  struct Cell {
    int lanes, systems;
    std::vector<double> us;
  };
  std::vector<Cell> grid;
  for (int lanes = 1; lanes <= cores; lanes *= 2)
    for (int b = 1; b <= 128; b *= 2) grid.push_back({lanes, b, {}});
  const double t0 = now_us();
  for (int round = 0; round < 6 || now_us() - t0 < 25e6; ++round) {
    std::unique_ptr<Gang> gang;
    for (Cell& c : grid) {
      if (!gang || gang->lanes() != c.lanes) gang = std::make_unique<Gang>(c.lanes);
      std::vector<EvalItem> it(c.systems);
      const double a = now_us();
      do {
        for (int k = 0; k < c.systems; ++k) it[k] = {&sys[k], &nl[k], f[k].data(), 0};
        const double t = now_us();
        en->eval(it.data(), c.systems, *gang, nullptr);
        c.us.push_back(now_us() - t);
      } while (now_us() - a < 20e3);
    }
  }
  std::ofstream js(argv[2]);
  js << "{\"cpu\":\"" << cpu_name() << "\",\"atoms_per_system\":55,\"rows\":[";
  for (std::size_t i = 0; i < grid.size(); ++i) {
    const Cell& c = grid[i];
    const double us = fast_mean(c.us);
    std::printf("レーン %d  %3d 系  %8.1f us  %6.2f M原子/s\n", c.lanes, c.systems, us, 55.0 * c.systems / us);
    js << (i ? "," : "") << "\n{\"lanes\":" << c.lanes << ",\"systems\":" << c.systems << ",\"us\":" << us << "}";
  }
  js << "]}\n";
}
