// 1 つの大きな系を何台かに切り分けたときの速さ。1 スレッドを 1 台のデバイスに見立てる。
// 使い方: bench_split model/weights.bin results/split.json
#include "../core/split.hpp"
#include "common.hpp"

using namespace mlip;

struct Case {
  int devices;
  Halo halo;
  Cut cut;
  std::unique_ptr<SplitRig> rig;
  std::vector<double> ms, alone_ms;  // 1 歩の時間と、同じ計算を、受け渡しなしで同時に走らせた時間 (全員が終わるまで)
};
// 1 つの系と、比べる切り方
struct Trial {
  System s;
  std::vector<double> f;
  std::vector<Case> cases;
  Trial(const Weights& w, System sys, const std::vector<std::tuple<int, Halo, Cut>>& what) : s(std::move(sys)), f(s.pos.size()) {
    // 熱で揺れている形にする。揺れていない結晶は原子の面ごとにしか切れず、台数によっては切り分けが不自然に悪くなる
    std::mt19937 rng(1);
    std::normal_distribution<double> g(0, 0.08);
    for (double& x : s.pos) x += g(rng);
    for (auto [d, halo, cut] : what) cases.push_back({d, halo, cut, std::make_unique<SplitRig>(w, d, halo, cut), {}, {}}), cases.back().rig->eval(s, f.data());
  }
  // どの切り方も交互に測る
  void run(double seconds) {
    const double start = now_us();
    do {
      for (Case& c : cases) {
        SplitRig& r = *c.rig;
        const auto alone = [&] {
          r.gang.run([&](int d) {
            EvalItem it = r.plan.item(d);
            r.engine[d]->eval(&it, 1, *r.lanes[d], nullptr);
          });
        };
        r.eval(s, f.data()), alone();  // 1 回めは、ほかの測定で追い出されたキャッシュを温めるだけ
        // 2 つを 1 回ずつ交互に測る。まとめて測ると、動くコアの数が変わった直後のクロックの上がり下がりで、後のほうが速く見える
        const double a = now_us();
        for (int n = 0; n < 4 || now_us() - a < 50e3; ++n) {
          const double t0 = now_us();
          r.eval(s, f.data());
          const double t1 = now_us();
          alone();
          c.ms.push_back((t1 - t0) * 1e-3), c.alone_ms.push_back((now_us() - t1) * 1e-3);
        }
      }
    } while (now_us() - start < seconds * 1e6);
  }
};
// 銅の結晶。cells^3 x 4 原子
System copper(int cells, double a = 3.65) {
  System s = fcc_bulk(cells, cells, cells, a);
  for (auto& z : s.z) z = 1;
  return s;
}

int main(int argc, char** argv) {
  static Weights w;
  if (argc < 3 || !load_weights(argv[1], w)) return 1;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // ファイルに書くときも、1 行ずつ経過が見えるように
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  std::ofstream js(argv[2]);
  js << "{\"cpu\":\"" << cpu_name() << "\",\"simd\":\"" << simd_name() << "\",\"cores\":" << cores;
  std::vector<int> devices;
  for (int d = 1; d <= std::min(cores, 8); ++d)
    if (d <= 4 || d % 2 == 0) devices.push_back(d);

  // 共有のマシンなので、速さが時間とともに変わる。どの大きさも同じだけ影響を受けるように、短く測っては次へ進むのを繰り返す
  std::vector<Trial> sizes;
  {
    std::vector<std::tuple<int, Halo, Cut>> what;
    for (int d : devices) what.push_back({d, Halo::Swap, Cut::Work});
    if (devices.back() > 1) what.push_back({devices.back(), Halo::Thick, Cut::Work});
    for (int cells : {10, 16, 25, 40}) sizes.emplace_back(w, copper(cells), what);
  }
  std::vector<std::tuple<int, Halo, Cut>> what{{1, Halo::Swap, Cut::Work}};
  for (int d : devices)
    if (d > 1) what.push_back({d, Halo::Swap, Cut::Work}), what.push_back({d, Halo::Swap, Cut::Volume});
  Trial uneven(w, deposit(44, 6, 20000, 1, 5), what);
  for (int lap = 0; lap < 5; ++lap) {
    for (Trial& t : sizes) t.run(3);
    uneven.run(2);
  }

  std::printf("---- 台数と大きさ (銅の結晶)\n");
  js << ",\"scaling\":[";
  const char* comma = "\n";
  for (const Trial& t : sizes) {
    const double one = fast_mean(t.cases[0].ms);
    for (const Case& c : t.cases) {
      const Split& p = c.rig->plan;
      const double ms = fast_mean(c.ms), alone = fast_mean(c.alone_ms);
      long copies = 0, edges = 0;
      int most = 0;
      for (int k = 0; k < c.devices; ++k) copies += p.zone(k).copies(), edges += p.zone(k).nl.edges(), most = std::max(most, p.zone(k).sys.size());
      double part[3] = {}, sum = 0;
      for (const auto& k : c.rig->team.clock) part[0] += k.compute, part[1] += k.copy, part[2] += k.wait, sum += k.compute + k.copy + k.wait;
      const char* name = c.halo == Halo::Swap ? "swap" : "thick";
      std::printf("%7d 原子 %d 台 %-5s %8.2f ms  %.2f 倍  効率 %3.0f%% (受け渡しなしなら %3.0f%%)  写し %.2f 倍  計算 %.1f%% 受け渡し %.1f%% 待ち %.1f%%\n", t.s.size(), c.devices, name, ms, one / ms,
                  100 * one / ms / c.devices, 100 * one / alone / c.devices, double(copies) / t.s.size(), 100 * part[0] / sum, 100 * part[1] / sum, 100 * part[2] / sum);
      js << comma << "{\"atoms\":" << t.s.size() << ",\"devices\":" << c.devices << ",\"halo\":\"" << name << "\",\"ms\":" << ms << ",\"alone_ms\":" << alone << ",\"copies\":" << copies << ",\"most_atoms\":" << most
         << ",\"edges\":" << edges << ",\"compute\":" << part[0] / sum << ",\"copy\":" << part[1] / sum << ",\"wait\":" << part[2] / sum << "}";
      comma = ",\n";
    }
  }

  std::printf("---- 切り方 (表面に載った粒子)\n");
  js << "],\"cut\":[";
  comma = "\n";
  for (const Case& c : uneven.cases) {
    double most = 0, sum = 0;
    for (int k = 0; k < c.devices; ++k) most = std::max(most, c.rig->plan.load(k)), sum += c.rig->plan.load(k);
    const double ms = fast_mean(c.ms), busy = most * c.devices / sum;
    const char* name = c.cut == Cut::Work ? "work" : "volume";
    std::printf("%7d 原子 %d 台 %-6s %8.2f ms  %.2f 倍  一番忙しい台 / 平均 %.3f\n", uneven.s.size(), c.devices, name, ms, fast_mean(uneven.cases[0].ms) / ms, busy);
    js << comma << "{\"atoms\":" << uneven.s.size() << ",\"devices\":" << c.devices << ",\"cut\":\"" << name << "\",\"ms\":" << ms << ",\"busiest\":" << busy << "}";
    comma = ",\n";
  }

  std::printf("---- MD (座標を進める計算と、切り直しも含む)\n");
  js << "],\"md\":[";
  comma = "\n";
  for (int d : devices) {
    MdSession m;
    m.s = copper(16);
    m.temperature = 300, m.gamma = 0;
    m.init_velocities(7);
    SplitRig r(w, d);
    const int steps = 150;
    std::vector<double> ms;
    double t = now_us();
    int cuts = 0;
    for (int k = 0; k < steps; ++k) {
      m.begin_step();
      m.end_step(r.eval(m.s, m.f.data()));
      if (k == 29) r.team.clock.assign(d, {}), cuts = r.plan.cuts(), t = now_us();
    }
    const double each = (now_us() - t) * 1e-3 / (steps - 30), build = r.team.clock[0].build * 1e-3 / (steps - 30);
    cuts = r.plan.cuts() - cuts;
    std::printf("%7d 原子 %d 台  %.2f ms/歩  うち切り直し %.2f ms (%d 歩に %d 回)\n", m.s.size(), d, each, build, steps - 30, cuts);
    js << comma << "{\"atoms\":" << m.s.size() << ",\"devices\":" << d << ",\"ms\":" << each << ",\"recut_ms\":" << build << ",\"steps\":" << steps - 30 << ",\"cuts\":" << cuts << "}";
    comma = ",\n";
  }

  // 近傍の多さが違う結晶で 4 つのパスを別々に測り、a x 原子 + b x 辺 に分ける
  std::printf("---- パスごとの時間\n");
  struct Row {
    double edges;
    std::vector<double> us[4];
  };
  std::vector<Row> rows(6);
  std::vector<std::unique_ptr<Trial>> lattice;
  for (double a : {3.5, 3.65, 3.9, 4.3, 4.9, 5.6}) lattice.push_back(std::make_unique<Trial>(w, copper(12, a), std::vector<std::tuple<int, Halo, Cut>>{{1, Halo::Swap, Cut::Work}}));
  for (std::size_t i = 0; i < rows.size(); ++i) rows[i].edges = lattice[i]->cases[0].rig->plan.zone(0).nl.edges();
  const double t0 = now_us();
  const int atoms = lattice[0]->s.size();
  while (now_us() - t0 < 10e6)
    for (std::size_t i = 0; i < rows.size(); ++i)
      for (int k = 0; k < 4; ++k) {
        double last = now_us();
        const Swap mark = [&](int pass, bool ready, char*, std::size_t) {
          if (ready) return;
          const double t = now_us();
          if (k) rows[i].us[pass].push_back(t - last);
          last = t;
        };
        SplitRig& r = *lattice[i]->cases[0].rig;
        EvalItem it = r.plan.item(0);
        r.engine[0]->eval(&it, 1, *r.lanes[0], nullptr, &mark);
        if (k) rows[i].us[3].push_back(now_us() - last);
      }
  double A = 0, B = 0, share[4], sum = 0;
  for (int p = 0; p < 4; ++p) {
    double n = 0, x = 0, y = 0, xx = 0, xy = 0;
    for (Row& r : rows) {
      const double e = r.edges / atoms, u = fast_mean(r.us[p]) / atoms;
      n++, x += e, y += u, xx += e * e, xy += e * u;
    }
    const double b = (n * xy - x * y) / (n * xx - x * x), a = (y - b * x) / n;
    share[p] = fast_mean(rows[1].us[p]), sum += share[p];
    A += a, B += b;
    std::printf("パス %d: %.3f us/原子 + %.2f ns/辺\n", p + 1, a, b * 1e3);
  }
  for (const Row& r : rows) std::printf("  近傍 %.1f: %.3f us/原子\n", r.edges / atoms, (fast_mean(r.us[0]) + fast_mean(r.us[1]) + fast_mean(r.us[2]) + fast_mean(r.us[3])) / atoms);
  std::printf("合計: %.3f us/原子 + %.2f ns/辺。原子 1 つは辺 %.1f 本ぶん\n", A, B * 1e3, A / B);
  js << "],\"passes\":{\"share\":[" << share[0] / sum << "," << share[1] / sum << "," << share[2] / sum << "," << share[3] / sum << "],\"atom_us\":" << A << ",\"edge_ns\":" << B * 1e3 << "}}\n";
}
