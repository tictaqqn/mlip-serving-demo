// 推論サービスの離散イベントシミュレータ。
//
// GPU が手元になくても「バッチの組み方で何が変わるか」を見られるように、デバイスの所要時間だけを
//   起動オーバーヘッド + 辺の数 x 係数
// でモデル化し、仮想時刻で進める。スケジューラは実サーバと同じコード、原子の動きは推論エンジンで
// 本当に計算した力による MD。つまり「推論が 1 回終わるたびに、その系が 1 ステップ動く」。
#pragma once
#include <algorithm>
#include <memory>
#include <queue>
#include <random>
#include <vector>

#include "../core/engine.hpp"
#include "scheduler.hpp"
#include "workload.hpp"

namespace mlip {

struct SimConfig {
  int devices = 2;
  double alpha_ms = 10;       // 1 バッチごとの固定費 (カーネル起動、同期、転送)
  double ns_per_edge = 300;   // デバイスの計算速度
  int64_t mem_edges = 150000;    // デバイスメモリに載る辺の数
  double rtt_ms = 6;          // 通信 1 往復 (シリアライズ込み)
  double client_ms = 1;       // クライアント側で 1 ステップ進めるのにかかる時間
  // 時間のばらつき。どちらも 0 だと全員が足並みをそろえて動き続け、実際には起きない「全員が同じバッチに乗る」
  // ような状態が固定されてしまう。式との答え合わせのときだけ 0 にする。
  double jitter = 0;          // 往復ごとに、往復時間の jitter 倍を平均とする指数分布の遅れを足す
  double spread_ms = 0;       // 利用者が動き始める時刻を、この幅にばらけさせる
  bool resident = false;      // MD ループをサーバ側で回し、系をデバイスに常駐させる
  SchedConfig sched;
};

enum class Phase : uint8_t { Client = 0, Queued = 1, Running = 2 };

struct BatchRecord {
  uint64_t id;
  int device;
  double t0, t1, overhead_ms;
  bool oom;
  int atoms;
  int64_t edges;
  std::vector<Job> jobs;
};

class SimPanel {
 public:
  // engine が null なら力は計算せず、時刻だけ進める (方式の比較計測用)
  SimPanel(std::vector<Tenant> tenants, SimConfig cfg, Engine* engine)
      : cfg_(cfg), tenants_(std::move(tenants)), engine_(engine), gang_(1), phase_(tenants_.size(), Phase::Client), sent_(tenants_.size(), 0.0), done_(tenants_.size(), 0) {
    apply();
    for (std::size_t k = 0; k < tenants_.size(); ++k) {
      MdSession& m = tenants_[k].md;
      update_neighbors(m.s, kCutoff, m.skin, m.nl);
      const double start = cfg_.spread_ms > 0 ? std::uniform_real_distribution<double>(0, cfg_.spread_ms)(rng_) : 0.05 * static_cast<double>(k);
      push(start, kArrive, static_cast<int>(k));
    }
  }

  void configure(const SimConfig& c) {
    cfg_ = c;
    apply();
    poll();
  }
  const SimConfig& config() const { return cfg_; }

  // 仮想時刻を until まで進める。実時間が wall_us を超えたら途中で戻る。戻り値は到達した仮想時刻。
  double advance(double until, double wall_us = 1e300) {
    const double w0 = now_us();
    while (!events_.empty() && events_.top().t <= until) {
      const Event e = events_.top();
      events_.pop();
      now_ = std::max(now_, e.t);
      switch (e.kind) {
        case kArrive: {
          const MdSession& m = tenants_[e.a].md;
          sched_.push({++job_id_, e.a, m.s.size(), m.nl.edges(), now_});
          phase_[e.a] = Phase::Queued;
          break;
        }
        case kDone:
          finish(e.a);
          break;
        case kWake:
          if (e.t >= wake_ - 1e-9) wake_ = 1e300;
          break;
      }
      poll();
      if (e.kind == kDone && now_us() - w0 > wall_us) return now_;
    }
    now_ = std::max(now_, until);
    return now_;
  }

  double now() const { return now_; }
  std::vector<Tenant>& tenants() { return tenants_; }
  Phase phase(int k) const { return phase_[k]; }
  long steps(int k) const { return done_[k]; }
  std::size_t queued() const { return sched_.queued(); }
  const Scheduler& scheduler() const { return sched_; }

  // 前回の呼び出し以降に「始まった」バッチ
  std::vector<BatchRecord> take_started() {
    std::vector<BatchRecord> r;
    r.swap(started_);
    return r;
  }
  // 前回の呼び出し以降に終わった依頼の、クライアントから見た待ち時間 [ms]
  std::vector<float> take_latencies() {
    std::vector<float> r;
    r.swap(latency_);
    return r;
  }

  // 累積値
  double atom_steps = 0, edge_steps = 0;
  long requests = 0, batches = 0, ooms = 0;
  double busy_ms = 0, overhead_ms = 0;

 private:
  enum Kind { kArrive, kDone, kWake };
  struct Event {
    double t;
    uint64_t seq;
    Kind kind;
    int a;
    bool operator<(const Event& o) const { return t != o.t ? t > o.t : seq > o.seq; }
  };
  struct Device {
    bool busy = false;
    BatchRecord b;
  };

  void push(double t, Kind k, int a) { events_.push({t, ++seq_, k, a}); }

  void apply() {
    sched_.cfg = cfg_.sched;
    sched_.cfg.mem_edges = cfg_.mem_edges;
    sched_.cfg.devices = cfg_.devices;
    dev_.resize(std::max<std::size_t>(dev_.size(), cfg_.devices));
  }

  void poll() {
    for (int d = 0; d < cfg_.devices; ++d) {
      if (dev_[d].busy) continue;
      Batch b;
      double wake;
      if (!sched_.next(now_, b, wake)) {
        if (wake < 1e299 && wake < wake_) wake_ = wake, push(wake, kWake, 0);
        return;
      }
      start(d, b);
    }
  }

  void start(int d, const Batch& b) {
    BatchRecord r{++batch_id_, d, now_, 0, cfg_.alpha_ms, false, b.atoms, b.edges, b.jobs};
    std::normal_distribution<double> g(1.0, 0.02);
    const double work = b.edges * cfg_.ns_per_edge * 1e-6;
    if (b.edges > cfg_.mem_edges && b.jobs.size() > 1) {
      // 途中まで計算してからメモリ不足で落ちる。その時間は捨てになる。
      r.oom = true;
      r.t1 = now_ + cfg_.alpha_ms + 0.4 * work;
      r.overhead_ms = r.t1 - now_;
      ++ooms;
    } else {
      r.t1 = now_ + (cfg_.alpha_ms + work) * std::clamp(g(rng_), 0.9, 1.1);
    }
    for (const Job& j : b.jobs) phase_[j.session] = Phase::Running;
    dev_[d].busy = true;
    dev_[d].b = r;
    started_.push_back(r);
    push(r.t1, kDone, d);
  }

  void finish(int d) {
    dev_[d].busy = false;
    BatchRecord& r = dev_[d].b;
    busy_ms += r.t1 - r.t0;
    overhead_ms += r.overhead_ms;
    ++batches;
    if (r.oom) {  // 半分に割って先頭に戻す
      for (const Job& j : r.jobs) phase_[j.session] = Phase::Queued;
      sched_.push_front(r.jobs);
      if (d >= cfg_.devices) return;  // 外されたデバイスでは割り直さない。残っているデバイスが拾う
      const int half = std::max<int>(1, static_cast<int>(r.jobs.size()) / 2);
      Batch b;
      // 先頭の半分だけをすぐ再実行し、残りはキューに置いたままにする
      SchedConfig c = sched_.cfg, one = c;
      one.policy = Policy::Count, one.max_count = half, one.max_wait_ms = 0;
      sched_.cfg = one;
      double wake;
      sched_.next(now_, b, wake);
      sched_.cfg = c;
      start(d, b);
      return;
    }
    sched_.cost.observe(static_cast<double>(r.edges), r.t1 - r.t0);

    std::vector<EvalItem> items;
    for (const Job& j : r.jobs) {
      MdSession& m = tenants_[j.session].md;
      items.push_back({&m.s, &m.nl, m.f.data(), 0});
    }
    if (engine_) engine_->eval(items.data(), static_cast<int>(items.size()), gang_, nullptr);
    const double rtt = cfg_.resident ? 0 : cfg_.rtt_ms;
    for (std::size_t k = 0; k < r.jobs.size(); ++k) {
      const Job& j = r.jobs[k];
      MdSession& m = tenants_[j.session].md;
      if (engine_) {
        m.end_step(items[k].energy);
        m.begin_step();
        update_neighbors(m.s, kCutoff, m.skin, m.nl);
      }
      sched_.replied(j.session, now_);
      ++done_[j.session];
      ++requests;
      atom_steps += j.atoms, edge_steps += j.edges;
      phase_[j.session] = Phase::Client;
      const double back = now_ + rtt / 2;
      latency_.push_back(static_cast<float>(back - sent_[j.session]));
      sent_[j.session] = back + (cfg_.resident ? 0 : cfg_.client_ms);
      const double late = cfg_.jitter > 0 && rtt > 0 ? cfg_.jitter * rtt * std::exponential_distribution<double>(1)(rng_) : 0;
      push(sent_[j.session] + rtt / 2 + late, kArrive, j.session);
    }
  }

  SimConfig cfg_;
  std::vector<Tenant> tenants_;
  Engine* engine_;
  Gang gang_;
  std::vector<Phase> phase_;
  std::vector<double> sent_;  // 直近の依頼をクライアントが出した時刻
  std::vector<long> done_;
  Scheduler sched_;
  std::vector<Device> dev_;
  std::priority_queue<Event> events_;
  std::vector<BatchRecord> started_;
  std::vector<float> latency_;
  std::mt19937 rng_{12345};
  double now_ = 0, wake_ = 1e300;
  uint64_t seq_ = 0, job_id_ = 0, batch_id_ = 0;
};

}  // namespace mlip
