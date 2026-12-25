// CUDA 版の速さを測る。1 分ほどで終わる。
//   1. 55 原子の白金粒子を 1〜1024 個まとめたときの時間。1 バッチの固定費と、近傍 1 つあたりの時間を直線で当てはめる
//   2. MD を 1 バッチに何歩か続けて進めたとき (固定費の割り勘)
//   3. 銅の結晶 1 つを大きくしていったとき (近傍探索が総当たりなので、大きい系では割高になる)
//   4. 比べる相手として、同じ計算を CPU 版の 1 スレッドで
// 時間は Engine::run を呼んでから返るまで。座標の詰め替えと転送も含む。
// 使い方: bench_cuda model/weights.bin results/cuda.json [GPU の番号]
#include "../cuda/model.hpp"
#include "common.hpp"

using namespace mlip;

struct Batch {
  std::vector<System> sys;
  std::vector<std::vector<double>> f, v;
  std::vector<gpu::Task> tasks;
  int atoms = 0;
  long edges = 0;

  Batch(const System& s, int copies, int steps = 0) {
    std::mt19937 rng(1);
    std::normal_distribution<double> g(0, 0.06);
    sys.assign(copies, s), f.resize(copies), v.resize(copies), tasks.resize(copies);
    for (int k = 0; k < copies; ++k) {
      for (double& x : sys[k].pos) x += g(rng);
      f[k].resize(sys[k].pos.size());
      gpu::Task& t = tasks[k];
      t.n = s.size(), t.z = sys[k].z.data(), t.pos = sys[k].pos.data(), t.box = s.box, t.periodic = s.periodic, t.force = f[k].data();
      atoms += t.n;
      if (!steps) continue;
      MdSession m;
      m.s = sys[k], m.temperature = 300;
      m.init_velocities(k + 1);
      v[k] = m.v;
      t.vel = v[k].data(), t.steps = steps, t.dt = 1, t.gamma = 0.002, t.temperature = 300, t.seed = k;
    }
  }
  // 1 回あたりの時間 [ms]。速い側 2 割の平均
  double time(gpu::Engine& en, double budget_ms) {
    std::vector<double> ms;
    en.run(tasks.data(), static_cast<int>(tasks.size()));  // 最初の 1 回は確保とコードの読み込みが入る
    const double t0 = now_us();
    do {
      const double t = now_us();
      en.run(tasks.data(), static_cast<int>(tasks.size()));
      ms.push_back((now_us() - t) * 1e-3);
      for (gpu::Task& q : tasks) q.step += q.steps;  // 進めないと、熱浴が毎回同じ向きに蹴って、粒子がばらばらになる
    } while (ms.size() < 3 || now_us() - t0 < budget_ms * 1e3);
    edges = 0;
    for (const gpu::Task& t : tasks) edges += t.edges;
    return fast_mean(ms);
  }
};

int main(int argc, char** argv) {
  static Weights w;
  if (argc < 3 || !load_weights(argv[1], w)) return 1;
  const int device = argc > 3 ? std::atoi(argv[3]) : 0;
  std::string why;
  if (gpu::count(&why) <= device) {
    std::fprintf(stderr, "GPU %d を使えません: %s\n", device, why.empty() ? "その番号の GPU はありません" : why.c_str());
    return 2;
  }
  const gpu::Info info = gpu::describe(device);
  auto en = gpu::Engine::create(gpu::make_model(w), device);
  std::printf("%s\n", info.name.c_str());
  const int most = info.emulated ? 8 : 1024;
  const double budget = info.emulated ? 1 : 700;

  System ball = icosahedron(2, kLattice[4]);
  for (auto& z : ball.z) z = 4;
  struct Row {
    int systems, atoms;
    long edges;
    double ms;
  };
  std::vector<Row> rows;
  std::printf("\n55 原子の粒子をまとめる\n    個数     原子    1 バッチ [ms]   1 個あたり [ms]   百万原子/秒\n");
  for (int s = 1; s <= most; s *= 2) {
    Batch b(ball, s);
    const double ms = b.time(*en, budget);
    rows.push_back({s, b.atoms, b.edges, ms});
    std::printf("  %6d  %7d  %12.3f  %14.4f  %12.2f\n", s, b.atoms, ms, ms / s, b.atoms / ms * 1e-3);
  }
  // 当てはめは相対誤差で。絶対誤差で合わせると、大きいバッチだけに引きずられて固定費が決まらない
  double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const Row& r : rows) {
    const double q = 1 / (r.ms * r.ms), x = static_cast<double>(r.edges);
    sw += q, sx += q * x, sy += q * r.ms, sxx += q * x * x, sxy += q * x * r.ms;
  }
  const double slope = std::max(0.0, (sw * sxy - sx * sy) / (sw * sxx - sx * sx)), alpha = std::max(0.0, (sy - slope * sx) / sw), ns = slope * 1e6;
  std::printf("  1 バッチの固定費 %.3f ms、近傍 1 つあたり %.2f ns (結晶の 1 原子なら %.3f us)\n", alpha, ns, ns * 48e-3);

  struct Md {
    int systems, steps;
    double ms;
  };
  std::vector<Md> md;
  std::printf("\nMD を続けて進める\n    個数   歩数   1 歩あたり [ms]   百万原子ステップ/秒\n");
  for (int s : info.emulated ? std::vector<int>{2} : std::vector<int>{1, 32, 512})
    for (int k : info.emulated ? std::vector<int>{1, 4} : std::vector<int>{1, 10, 50}) {
      Batch b(ball, s, k);
      const double ms = b.time(*en, budget) / k;
      md.push_back({s, k, ms});
      std::printf("  %6d  %5d  %14.4f  %18.2f\n", s, k, ms, b.atoms / ms * 1e-3);
    }

  struct Big {
    int atoms;
    double us;
  };
  std::vector<Big> big;
  std::printf("\n銅の結晶 1 つ\n    原子    1 原子あたり [us]\n");
  for (int c : info.emulated ? std::vector<int>{3} : std::vector<int>{5, 8, 13, 17}) {
    System s = fcc_bulk(c, c, c, 3.65);
    for (auto& z : s.z) z = 1;
    Batch b(s, 1);
    big.push_back({b.atoms, b.time(*en, budget) * 1e3 / b.atoms});
    std::printf("  %6d  %14.4f\n", big.back().atoms, big.back().us);
  }

  // CPU 版 1 スレッド。近傍リストは使い回せるものとして、含めない
  Batch c(ball, 16);
  std::vector<NeighborList> nl(16);
  std::vector<EvalItem> it(16);
  auto cpu = make_engine(Kernel::TableF32, w);
  Gang one(1);
  std::vector<double> us;
  for (int k = 0; k < 16; ++k) build_cells(c.sys[k], kCutoff, 0.5, nl[k]);
  for (const double t0 = now_us(); us.size() < 20 || now_us() - t0 < 5e5;) {
    for (int k = 0; k < 16; ++k) it[k] = {&c.sys[k], &nl[k], c.f[k].data(), 0};
    const double t = now_us();
    cpu->eval(it.data(), 16, one, nullptr);
    us.push_back((now_us() - t) / c.atoms);
  }
  const double cpu_us = fast_mean(us);
  std::printf("\n比べる相手: CPU 版 1 スレッド (%s, %s) は 1 原子 %.3f us\n", cpu_name().c_str(), simd_name(), cpu_us);
  const Row& last = rows.back();
  std::printf("この GPU は、%d 個まとめたとき 1 原子 %.4f us (CPU 1 スレッドの %.0f 倍)。1 個ずつなら %.3f us (%.1f 倍)\n", last.systems, last.ms * 1e3 / last.atoms, cpu_us * last.atoms / (last.ms * 1e3),
              rows[0].ms * 1e3 / rows[0].atoms, cpu_us * rows[0].atoms / (rows[0].ms * 1e3));

  std::ofstream js(argv[2]);
  js << "{\"gpu\":\"" << info.name << "\",\"emulated\":" << (info.emulated ? "true" : "false") << ",\"cpu\":\"" << cpu_name() << "\",\"cpu_us_per_atom\":" << cpu_us << ",\"atoms_per_system\":55,\n\"fit\":{\"alpha_ms\":" << alpha
     << ",\"ns_per_edge\":" << ns << "},\n\"batched\":[";
  for (std::size_t k = 0; k < rows.size(); ++k) js << (k ? "," : "") << "\n{\"systems\":" << rows[k].systems << ",\"atoms\":" << rows[k].atoms << ",\"edges\":" << rows[k].edges << ",\"ms\":" << rows[k].ms << "}";
  js << "],\n\"md\":[";
  for (std::size_t k = 0; k < md.size(); ++k) js << (k ? "," : "") << "\n{\"systems\":" << md[k].systems << ",\"steps\":" << md[k].steps << ",\"ms_per_step\":" << md[k].ms << "}";
  js << "],\n\"crystal\":[";
  for (std::size_t k = 0; k < big.size(); ++k) js << (k ? "," : "") << "\n{\"atoms\":" << big[k].atoms << ",\"us_per_atom\":" << big[k].us << "}";
  js << "]}\n";
}
