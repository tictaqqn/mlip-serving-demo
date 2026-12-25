// バッチの組み方。実サーバと離散イベントシミュレータ (WASM 版も) が同じコードを使う。
//
//   Fifo   1 件ずつ
//   Count  件数で切る。中身の大きさは見ない
//   Cost   計算量で切る。所要時間とメモリを見積もり、利用者を何組に分けて回すかも実測値から決める
//
// Cost が「入るだけ詰める」ではない理由:
// MD は応答が返るまで次の依頼を出さない (閉ループ)。全員を 1 バッチに詰めると、その間ほかの GPU に
// 回す仕事がなくなって空いてしまう。かといって細かく割ると起動の固定費を何度も払う。
// 利用者を n 組に分けたとき、1 人が 1 ステップ進むのにかかる時間は
//     C(n) = max( a + W/n + g ,  (n a + W) / G )
//            ~~~~~~~~~~~~~~~~    ~~~~~~~~~~~~~~~
//            自分の組の一巡       GPU の処理能力で決まる一巡
// (a: 起動の固定費, W: 全員ぶんの計算時間, g: 応答してから次の依頼が届くまで, G: GPU 台数)。
// a, W, g はどれも運転中に測れるので、C(n) が最小の n を選び、1 バッチの予算を W/n にする。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace mlip {

struct Job {
  uint64_t id = 0;
  int session = 0;
  int atoms = 0;
  int edges = 0;
  double t_in = 0;  // キューに入った時刻 [ms]
};

// バッチの所要時間 = 起動 (件数によらず 1 回) + 辺の数に比例する分。
// 係数は実測から逐次更新する。古い観測は指数的に忘れるので、負荷や機材が変わっても追従する。
class CostModel {
 public:
  double alpha_ms = 1.0;      // 起動オーバーヘッド
  double ns_per_edge = 100;   // 1 辺あたり

  double job_ms(int edges) const { return edges * ns_per_edge * 1e-6; }
  double batch_ms(int64_t edges) const { return alpha_ms + edges * ns_per_edge * 1e-6; }

  void observe(double edges, double ms) {
    constexpr double keep = 0.98;
    w_ = keep * w_ + 1;
    x_ = keep * x_ + edges;
    y_ = keep * y_ + ms;
    xx_ = keep * xx_ + edges * edges;
    xy_ = keep * xy_ + edges * ms;
    const double mx = x_ / w_, my = y_ / w_, det = w_ * xx_ - x_ * x_;
    const double b = ++count_ >= 8 && det > 1e-3 * w_ * xx_ ? (w_ * xy_ - x_ * y_) / det : 0, a = my - b * mx;
    if (b > 0 && a >= 0) {
      ns_per_edge = b * 1e6, alpha_ms = a;
    } else if (b > 0) {  // 切片が負なら、原点を通る直線で合わせ直す
      ns_per_edge = xy_ / xx_ * 1e6, alpha_ms = 0;
    } else {
      // 傾きを決められない。大きさがほぼ一定か、速度が変わった直後で新旧の観測が混ざっている。
      // 内訳の比は変えずに平均だけ合わせる。ここで何もしないと、古い値 (起動直後なら初期値) に固まってしまう。
      const double r = my / std::max(1e-9, alpha_ms + mx * ns_per_edge * 1e-6);
      alpha_ms *= r, ns_per_edge *= r;
    }
    alpha_ms = std::max(alpha_ms, 1e-3 * my);  // 0 にすると、比を保つ更新では二度と戻らない
  }

 private:
  double w_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
  long count_ = 0;
};

enum class Policy : int { Fifo = 0, Count = 1, Cost = 2 };
inline constexpr const char* kPolicyId[] = {"fifo", "count", "cost"};

struct SchedConfig {
  Policy policy = Policy::Cost;
  int max_count = 8;        // Count: 1 バッチの最大件数
  double max_wait_ms = 2;   // Count: バッチを太らせるために先頭の 1 件を待たせてよい時間
  double cap_ms = 60;       // Cost: 1 バッチの計算時間の上限 (起動分は除く)。小さくすると待ち時間が縮む
  int devices = 1;          // Cost: GPU 台数
  int64_t mem_edges = int64_t(1) << 40;  // Cost: デバイスメモリに載る辺の数
};

struct Batch {
  std::vector<Job> jobs;
  int atoms = 0;
  int64_t edges = 0;
  void add(const Job& j) {
    jobs.push_back(j);
    atoms += j.atoms;
    edges += j.edges;
  }
};

class Scheduler {
 public:
  SchedConfig cfg;
  CostModel cost;

  void push(const Job& j) {
    q_.push_back(j);
    Client& c = clients_[j.session];
    c.edges = j.edges;
    c.seen = j.t_in, c.pending = true;
    if (c.replied >= 0) {
      gap_ms_ += 0.05 * (std::min(j.t_in - c.replied, 1000.0) - gap_ms_);
      c.replied = -1;
    }
  }
  // 応答を返したら呼ぶ。次の依頼が届くまでの間隔 g を測る。
  void replied(int session, double now) {
    auto it = clients_.find(session);
    if (it != clients_.end()) it->second.replied = it->second.seen = now, it->second.pending = false;
  }
  // 利用者がいなくなったら呼ぶ。待っていた依頼を取り除き、戻ってくるのを当てにしないようにする。取り除いたら true。
  bool leave(int session) {
    clients_.erase(session);
    return std::erase_if(q_, [&](const Job& j) { return j.session == session; }) > 0;
  }
  // メモリ不足で割れたバッチを戻す (待ち時間は元の時刻から数え続ける)。
  // 先頭に積むだけだと、ほかのデバイスから先に戻っていた古い依頼を追い越す。それが続くと、何十秒も順番の来ない人が出る。
  void push_front(const std::vector<Job>& js) {
    const auto mid = q_.insert(q_.begin(), js.begin(), js.end()) + static_cast<std::ptrdiff_t>(js.size());
    std::inplace_merge(q_.begin(), mid, q_.end(), [](const Job& a, const Job& b) { return a.t_in < b.t_in; });
  }
  std::size_t queued() const { return q_.size(); }
  const std::deque<Job>& queue() const { return q_; }

  // 空いたデバイスから呼ぶ。出せるバッチがあれば out に入れて true。
  // まだ待つべきなら false を返し、wake_at に「次に見に来る時刻」を入れる (キューが空なら無限大)。
  bool next(double now, Batch& out, double& wake_at) {
    out = Batch{};
    wake_at = 1e300;
    if (q_.empty()) return false;
    forget(now);
    const double deadline = q_.front().t_in + cfg.max_wait_ms;
    const bool expired = now >= deadline - 1e-9;
    switch (cfg.policy) {
      case Policy::Fifo:
        out.add(q_.front());
        q_.pop_front();
        return true;
      case Policy::Count:
        if (static_cast<int>(q_.size()) < cfg.max_count && !expired) {
          wake_at = deadline;
          return false;
        }
        while (!q_.empty() && static_cast<int>(out.jobs.size()) < std::max(1, cfg.max_count)) {
          out.add(q_.front());
          q_.pop_front();
        }
        return true;
      case Policy::Cost: {
        const double budget = budget_ms(now);
        double sum = 0;
        int64_t edges = 0;
        std::vector<int64_t> mine;  // 並んでいる人が、前回どのバッチで処理されたか
        for (const Job& j : q_) {
          sum += cost.job_ms(j.edges), edges += j.edges;
          if (const auto it = clients_.find(j.session); it != clients_.end()) mine.push_back(it->second.batch);
        }
        std::sort(mine.begin(), mine.end());
        // 目標に届いていないとき、応答を返した直後でもうすぐ次を出してくる利用者を待つ。待つのは次の 2 通りだけ。
        //   同じ組の残り: 前回同じバッチだった人が並んでいれば、残りもほぼ同時に戻ってくる
        //   ほかの組との合流: いまは組が多すぎて、合流で縮む 1 巡の 3 回ぶんより短い待ちで済む
        // 待ちは、空いたデバイスが仕事を見つけた時刻から数える。先頭の到着から数えると、前のバッチの計算中に期限が切れるので、
        // 終わったばかりの組を一度も待てず、組が割れたまま固定されてしまう。
        if (hold_ < 0) hold_ = now;
        double until = -1;
        if (sum < 0.97 * std::min(target_ms_, budget) && edges < cfg.mem_edges) {
          const double late = 1.25 * gap_ms_ + 0.5;  // 応答からこれだけ過ぎても来ない人は、もう待たない
          for (const auto& [id, c] : clients_) {
            if (c.replied < 0 || now - c.replied >= late) continue;
            if (std::binary_search(mine.begin(), mine.end(), c.batch) || (excess_ms_ > 0 && c.replied + gap_ms_ - hold_ < 3 * excess_ms_)) until = std::max(until, c.replied + late);
          }
          until = std::min(until, hold_ + cost.alpha_ms);  // 起動 1 回ぶんより長く待っても元は取れない
        }
        if (until > now + 1e-9) {
          wake_at = until;
          return false;
        }
        hold_ = -1;
        // 到着順に見て、予算とメモリに収まるものを入れる。収まらないものは飛ばして残す。
        // 先頭は必ず入れるので、大きい系がいつまでも後回しにされることはない。
        std::deque<Job> rest;
        double t = 0;
        for (const Job& j : q_) {
          const double c = cost.job_ms(j.edges);
          if (out.jobs.empty() || (t + c <= budget && out.edges + j.edges <= cfg.mem_edges)) {
            out.add(j);
            t += c;
          } else {
            rest.push_back(j);
          }
        }
        q_.swap(rest);
        ++batch_;
        for (const Job& j : out.jobs)
          if (const auto it = clients_.find(j.session); it != clients_.end()) it->second.batch = batch_;
        return true;
      }
    }
    return false;
  }

  // 利用者を何組に分けるか (画面表示にも使う)
  int groups() const { return groups_; }
  double gap_ms() const { return gap_ms_; }

  // 1 バッチに入れてよい計算時間 [ms]
  double budget_ms(double now) {
    double work = 0;
    int64_t edges = 0;
    std::vector<int64_t> last;
    for (const auto& [id, c] : clients_) {
      if (gone(c, now)) continue;
      work += cost.job_ms(c.edges), edges += c.edges;
      last.push_back(c.batch);
    }
    groups_ = 1, excess_ms_ = target_ms_ = 0;
    const int n = static_cast<int>(last.size());
    if (!n) return 0;
    const double a = cost.alpha_ms, G = std::max(1, cfg.devices);
    const auto cycle = [&](double b, int m) { return std::max(a + b + gap_ms_, (m * a + work) / G); };
    // 1 バッチの件数 k で試す。組の数 n で試すと、W/n が半端な件数になったときに切り捨てられ、組が予定より増える。
    double best = 1e300;
    for (int k = n; k >= 1; --k) {
      const double b = work / n * k;
      if (k > 1 && (b > cfg.cap_ms || edges * k / n > cfg.mem_edges)) continue;
      const int m = (n + k - 1) / k;
      const double c = cycle(b, m);
      if (c < best) best = c, target_ms_ = b, groups_ = m;
    }
    std::sort(last.begin(), last.end());
    const int split = static_cast<int>(std::unique(last.begin(), last.end()) - last.begin());  // いま実際に何組に割れているか
    if (split > groups_) excess_ms_ = std::max(0.0, cycle(work / split, split) - best);
    return std::min(cfg.cap_ms, 1.05 * (a + target_ms_) - a);  // 起動も含めた所要時間で 5% の余裕をみる
  }

 private:
  struct Client {
    int edges = 0;
    double seen = 0, replied = -1;
    bool pending = false;  // 依頼がキューか計算中にある
    int64_t batch = 0;     // 最後に処理されたバッチ
  };
  // しばらく依頼がない利用者は数えない。計算待ちの人は、遅くても数え続ける。
  static bool gone(const Client& c, double now) { return now - c.seen > (c.pending ? 60000 : 2000); }
  void forget(double now) {
    if (now < forget_at_) return;
    forget_at_ = now + 500;
    std::erase_if(clients_, [&](const auto& kv) { return gone(kv.second, now); });
  }
  std::deque<Job> q_;
  std::unordered_map<int, Client> clients_;
  double gap_ms_ = 5;
  int groups_ = 1;
  double target_ms_ = 0, excess_ms_ = 0;  // 1 バッチの計算時間の目標、組が割れているせいで 1 巡が延びているぶん
  double hold_ = -1, forget_at_ = 0;      // 空いたデバイスが仕事を見つけた時刻 (なければ負)、次に記録を掃除する時刻
  int64_t batch_ = 0;
};

}  // namespace mlip
