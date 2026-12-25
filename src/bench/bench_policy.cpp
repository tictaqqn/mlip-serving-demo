// バッチの組み方の比較 (GPU の所要時間はモデル)。
// 使い方: bench_policy [固定費 ms] [ns/辺] [人数] [GPU 台数] [メモリに載る辺] [応答から次の依頼までの間隔 ms] [ばらつき]
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../serve/sim.hpp"

using namespace mlip;

int main(int argc, char** argv) {
  const double alpha = argc > 1 ? std::atof(argv[1]) : 10, ns = argc > 2 ? std::atof(argv[2]) : 300;
  const int n = argc > 3 ? std::atoi(argv[3]) : 32;
  struct Row {
    const char* name;
    Policy p;
    int count;
    double budget;
    bool resident;
  };
  const Row rows[] = {{"1件ずつ", Policy::Fifo, 1, 0, false},      {"件数バッチ 4", Policy::Count, 4, 0, false},
                      {"件数バッチ 8", Policy::Count, 8, 0, false}, {"件数バッチ 16", Policy::Count, 16, 0, false},
                      {"件数バッチ 32", Policy::Count, 32, 0, false},
                      {"計算量で自動", Policy::Cost, 0, 500, false}, {"計算量 (上限15ms)", Policy::Cost, 0, 15, false},
                      {"常駐 + 自動", Policy::Cost, 0, 500, true}};
  for (Mix mix : {Mix::Mixed, Mix::Small, Mix::Large}) {
    long atoms = 0, edges = 0;
    double base = 0;
    std::printf("\n[%s] alpha=%.1fms %.0fns/edge\n", mix == Mix::Mixed ? "混在" : mix == Mix::Small ? "小さい系だけ" : "大きい系だけ", alpha, ns);
    for (const Row& r : rows) {
      SimConfig c;
      c.alpha_ms = alpha, c.ns_per_edge = ns;
      c.sched.policy = r.p, c.sched.max_count = r.count, c.sched.cap_ms = r.budget;
      if (argc > 4) c.devices = std::atoi(argv[4]);
      if (argc > 5) c.mem_edges = std::atol(argv[5]);
      c.rtt_ms = argc > 6 ? std::atof(argv[6]) : 7;
      c.client_ms = 0;
      c.jitter = argc > 7 ? std::atof(argv[7]) : 0.1;  // 画面と同じ、間隔の 1 割
      c.spread_ms = c.jitter > 0 ? 100 : 0;
      c.resident = r.resident;
      SimPanel p(make_workload(mix, n), c, nullptr);
      if (!atoms) {
        for (auto& t : p.tenants()) atoms += t.md.s.size(), edges += t.md.nl.edges();
        std::printf("  %d 系, %ld 原子, %ld 辺\n", n, atoms, edges);
      }
      p.advance(2000);
      p.take_latencies();
      const double a0 = p.atom_steps, b0 = p.busy_ms, o0 = p.overhead_ms;
      const long r0 = p.requests, k0 = p.batches, m0 = p.ooms;
      p.advance(22000);
      auto lat = p.take_latencies();
      std::sort(lat.begin(), lat.end());
      const double T = 20.0;
      const double thr = (p.atom_steps - a0) / T;
      if (!base) base = thr;
      std::printf("  %-18s %8.0f 原子ステップ/s (x%.1f)  step/s/人 %5.1f  p50 %6.1f p99 %6.1f ms  稼働 %3.0f%% (固定費 %2.0f%%)  平均 %.1f 件  OOM %ld  組 %d\n", r.name, thr, thr / base,
                  (p.requests - r0) / T / n, lat[lat.size() / 2], lat[lat.size() * 99 / 100], (p.busy_ms - b0) / (T * 1000 * c.devices) * 100,
                  (p.overhead_ms - o0) / (p.busy_ms - b0) * 100, double(p.requests - r0) / (p.batches - k0), p.ooms - m0, p.scheduler().groups());
    }
  }
}
