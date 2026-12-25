// 計算を速くしても物理が壊れていないか: 熱浴なし (NVE) の MD で全エネルギーが保存するかを見る。
// 使い方: bench_nve model/weights.bin results/nve.json [ps]
#include <atomic>

#include "common.hpp"

using namespace mlip;

struct Run {
  const char *id, *label;
  Kernel k;
  int intervals;     // フィルタ表の区間数
  int fixed_every;   // 0: 動いた距離で作り直す。>0: 何も見ずに N ステップごとに作り直す (間違った最適化の例)
  std::vector<std::pair<double, double>> series;  // [ps, meV/原子]
  double worst = 0, slope = 0, rms = 0, force_err = 0;
  bool ok = false;
};

int main(int argc, char** argv) {
  static Weights w;
  if (argc < 3 || !load_weights(argv[1], w)) return 1;
  const double ps = argc > 3 ? std::atof(argv[3]) : 50, dt = 2.0;
  const int steps = static_cast<int>(ps * 1000 / dt);
  auto fast = make_engine(Kernel::TableF64, w, 2048);
  const MdSession base = warm_copper(4, 900, *fast, 2000);
  const int n = base.s.size();

  std::vector<Run> runs = {
      {"f64", "FP64", Kernel::TableF64, kDefaultIntervals, 0, {}},
      {"f32", "FP32", Kernel::TableF32, kDefaultIntervals, 0, {}},
      {"f32-coarse", "FP32、表を1/16に粗く", Kernel::TableF32, 32, 0, {}},
      {"mixed", "FP16で保存、FP32で計算", Kernel::TableMixed, kDefaultIntervals, 0, {}},
      {"f16", "特徴量の計算もFP16", Kernel::TableF16, kDefaultIntervals, 0, {}},
      {"stale", "FP32、近傍リストを200ステップ固定", Kernel::TableF32, kDefaultIntervals, 200, {}},
  };
  std::atomic<int> next{0};
  auto work = [&] {
    auto exact = make_engine(Kernel::RefF64, w);
    for (int r; (r = next++) < static_cast<int>(runs.size());) {
      Run& q = runs[r];
      auto en = make_engine(q.k, w, q.intervals);
      if (!en) continue;
      Gang one(1);
      MdSession m = base;
      m.dt = dt;
      m.nl = NeighborList{};
      double e0 = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
      int cnt = 0;
      for (int s = 0; s <= steps; ++s) {
        m.begin_step();
        if (!q.fixed_every) update_neighbors(m.s, kCutoff, m.skin, m.nl);
        else if (s % q.fixed_every == 0) wrap(m.s), build_cells(m.s, kCutoff, m.skin, m.nl);
        EvalItem it{&m.s, &m.nl, m.f.data(), 0};
        en->eval(&it, 1, one, nullptr);
        if (s % std::max(1, steps / 8) == 0 && s) {  // 途中の構造で、定義どおりの FP64 計算と力を比べる
          NeighborList nl;
          build_brute(m.s, kCutoff, 0, nl);
          std::vector<double> f(3 * n);
          EvalItem ex{&m.s, &nl, f.data(), 0};
          exact->eval(&ex, 1, one, nullptr);
          for (int k = 0; k < 3 * n; ++k) q.force_err = std::max(q.force_err, std::abs(f[k] - m.f[k]));
        }
        m.end_step(it.energy);
        const double e = (m.energy + m.kinetic()) / n * 1000;
        if (s == 0) e0 = e;
        const double t = s * dt / 1000, y = e - e0;
        if (!std::isfinite(y) || std::abs(y) > 2000) break;  // 爆発したら打ち切る
        q.worst = std::max(q.worst, std::abs(y));
        sx += t, sy += y, sxx += t * t, sxy += t * y, syy += y * y, ++cnt;
        if (s % std::max(1, steps / 250) == 0) q.series.push_back({t, y});
      }
      q.slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
      const double c = (sy - q.slope * sx) / cnt;
      q.rms = std::sqrt(std::max(0.0, (syy - c * sy - q.slope * sxy) / cnt));
      q.ok = true;
    }
  };
  std::vector<std::thread> th;
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  for (int k = 0; k < std::max(1, std::min(cores, 3)); ++k) th.emplace_back(work);
  for (auto& t : th) t.join();

  std::ofstream js(argv[2]);
  js << "{\"cpu\":\"" << cpu_name() << "\",\"system\":\"Cu " << n << " atoms, NVE, start 900 K\",\"dt_fs\":" << dt << ",\"runs\":[";
  bool first = true;
  for (Run& q : runs) {
    if (!q.ok) continue;
    std::printf("%-12s 最大のずれ %.3f meV/原子  傾き %+.2e /ps  ゆらぎ %.4f  力の最大誤差 %.2e eV/A  (%s)\n", q.id, q.worst, q.slope, q.rms, q.force_err, q.label);
    js << (first ? "" : ",") << "\n{\"id\":\"" << q.id << "\",\"label\":\"" << q.label << "\",\"max_dev\":" << q.worst << ",\"slope\":" << q.slope << ",\"rms\":" << q.rms << ",\"force_err\":" << q.force_err << ",\"series\":[";
    first = false;
    for (std::size_t k = 0; k < q.series.size(); ++k) js << (k ? "," : "") << "[" << q.series[k].first << "," << q.series[k].second << "]";
    js << "]}";
  }
  js << "]}\n";
}
