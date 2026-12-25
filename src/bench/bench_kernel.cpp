// 1 回の推論 (エネルギー + 力) を、最適化を 1 つずつ足しながら測る。1 スレッド。
// 使い方: bench_kernel model/weights.bin results/kernel.json
//
// 各版を順番に少しずつ動かして何周もする。ある版だけが混んだ時間帯に当たるのを避けるため。
#include "common.hpp"

using namespace mlip;

struct Row {
  const char *id, *label, *note;
  Kernel k;
  int neighbor;  // 0 総当たり, 1 セルリスト (毎回), 2 セルリスト + スキン
};

struct Runner {
  Row row;
  std::unique_ptr<Engine> en;
  MdSession m;
  std::vector<double> us[kStageCount], rebuild;  // 1 ステップごとの時間
  int steps = 0;

  void step(bool keep) {
    Gang one(1);
    m.begin_step();
    StageTimes st;
    const double a = now_us();
    bool built = true;
    if (row.neighbor == 0) wrap(m.s), build_brute(m.s, kCutoff, 0, m.nl);
    else if (row.neighbor == 1) wrap(m.s), build_cells(m.s, kCutoff, 0, m.nl);
    else built = update_neighbors(m.s, kCutoff, m.skin, m.nl);
    st.us[kNeighbor] = now_us() - a;
    EvalItem it{&m.s, &m.nl, m.f.data(), 0};
    en->eval(&it, 1, one, &st);
    m.end_step(it.energy);
    if (!keep) return;
    ++steps;
    for (int k = 0; k < kStageCount; ++k)
      if (k != kNeighbor) us[k].push_back(st.us[k]);
    (row.neighbor == 2 && built ? rebuild : us[kNeighbor]).push_back(st.us[kNeighbor]);
  }
  // 区分ごとの代表値 [us/原子]。使い回しの版の近傍探索は「毎回の判定 + 作り直しの割り勘」。
  void summary(double out[kStageCount]) const {
    for (int k = 0; k < kStageCount; ++k) out[k] = fast_mean(us[k]) / m.s.size();
    if (row.neighbor == 2) out[kNeighbor] += fast_mean(rebuild) * rebuild.size() / steps / m.s.size();
  }
};

static void put(std::ofstream& js, const Row& r, const double us[kStageCount], int samples) {
  double total = 0;
  for (int k = 0; k < kStageCount; ++k) total += us[k];
  js << "{\"id\":\"" << r.id << "\",\"label\":\"" << r.label << "\",\"note\":\"" << r.note << "\",\"total\":" << total << ",\"samples\":" << samples << ",\"us\":{";
  for (int k = 0; k < kStageCount; ++k) js << (k ? "," : "") << "\"" << kStageName[k] << "\":" << us[k];
  js << "}}";
}

int main(int argc, char** argv) {
  static Weights w;
  if (argc < 3 || !load_weights(argv[1], w)) return 1;
  const std::vector<Row> ladder = {
      {"naive", "式をそのまま書いた版", "FP64、近傍は総当たり、演算ごとに配列を作る", Kernel::RefF64, 0},
      {"cells", "+ セルリスト", "近傍探索を O(N²) から O(N) に", Kernel::RefF64, 1},
      {"fp32", "+ FP32", "座標とエネルギーの和は FP64 のまま", Kernel::RefF32, 1},
      {"fused", "+ 演算の融合とSIMD", "数十の演算を4つのパスに畳む。残る中間配列はフィルタだけ", Kernel::SimdF32, 1},
      {"table", "+ フィルタの表引き", "距離の関数だったMLPを3次補間の表に", Kernel::TableF32, 1},
      {"skin", "+ 近傍リストの使い回し", "0.5 Åの余白を持たせ、大きく動いたときだけ作り直す", Kernel::TableF32, 2},
  };
  const std::vector<Row> precision = {
      {"f64", "FP64", "", Kernel::TableF64, 2},
      {"f32", "FP32", "", Kernel::TableF32, 2},
      {"mixed", "FP16で保存、FP32で計算", "", Kernel::TableMixed, 2},
      {"f16", "特徴量の計算もFP16", "", Kernel::TableF16, 2},
  };
  auto fast = make_engine(Kernel::TableF32, w);
  std::ofstream js(argv[2]);
  js << "{\"cpu\":\"" << cpu_name() << "\",\"simd\":\"" << simd_name() << "\",\"threads\":1,\"system\":\"Cu fcc 600K\"";

  auto measure = [&](const std::vector<Row>& rows, int cells, double seconds) {
    const MdSession base = warm_copper(cells, 600, *fast);
    std::vector<Runner> run;
    for (const Row& r : rows) {
      auto en = make_engine(r.k, w);
      if (!en) continue;
      Runner q{r, std::move(en), base, {}, {}, 0};
      q.m.skin = r.neighbor == 2 ? 0.5 : 0.0;
      q.m.nl = NeighborList{};
      q.step(false);  // 最初の 1 回は作業領域の確保が入るので捨てる
      run.push_back(std::move(q));
    }
    const double t0 = now_us();
    for (int round = 0; round < 5 || now_us() - t0 < seconds * 1e6; ++round)
      for (Runner& q : run) {
        const double a = now_us();
        do q.step(true);
        while (now_us() - a < 40e3);
      }
    double top = 0;
    std::printf("\nCu %d 原子, %.0f 辺/原子 (スキン込み)\n", base.s.size(), base.nl.edges() / double(base.s.size()));
    bool first = true;
    for (const Runner& q : run) {
      double us[kStageCount], total = 0;
      q.summary(us);
      for (double x : us) total += x;
      if (!top) top = total;
      std::printf("  %-7s %8.3f us/原子  x%-6.1f", q.row.id, total, top / total);
      for (int k = 0; k < kStageCount; ++k) std::printf(" %s %.3f", kStageName[k], us[k]);
      std::printf("  (%d 回", q.steps);
      if (q.row.neighbor == 2) std::printf(", 作り直しは %.0f ステップに 1 回", double(q.steps) / std::max<std::size_t>(1, q.rebuild.size()));
      std::printf(")\n");
      js << (first ? "" : ",") << "\n ";
      put(js, q.row, us, q.steps);
      first = false;
    }
    return base.s.size();
  };

  js << ",\"sizes\":[";
  bool first = true;
  for (int cells : {3, 5, 8}) {
    js << (first ? "" : ",") << "\n{\"atoms\":" << 4 * cells * cells * cells << ",\"rows\":[";
    measure(ladder, cells, 14);
    js << "]}";
    first = false;
  }
  js << "],\n\"precision\":{\"atoms\":500,\"rows\":[";
  measure(precision, 5, 6);
  js << "]}}\n";
}
