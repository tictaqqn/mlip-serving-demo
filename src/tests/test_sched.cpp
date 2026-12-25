// スケジューラとシミュレータの性質テスト。
// 決まった入力と答えの組ではなく「どんな負荷と設定でも成り立つはずのこと」を、乱数で作った条件を大量に流して確かめる。
//  1. 依頼はちょうど 1 回だけ渡される (開ループ、閉ループ)
//  2. バッチの上限 (件数、計算時間、メモリ) を守る
//  3. 待ちぼうけが出ない。一番古い依頼は必ず次のバッチに入る
//  4. 起こし忘れも空回りもない
//  5. コストモデルは固定費と速度を当て、変化に追いつき、壊れない
//  6. 閉じた式 C(n) の当たり具合と、自動選択と最良の固定件数との差 (計測値)
//  7. シミュレータ: 再現性、刻み幅によらないこと、動かしながらの設定変更、メモリ不足からの復帰
//  8. バッチの組み方を変えても、各系の軌跡は 1 ビットも変わらない
// 違反が見つかったら、同じ性質が破れたままになる範囲で条件を削り、短い再現条件にして表示する。
//   test_sched [model のあるディレクトリ] [量の倍率] [乱数の種]
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../core/io.hpp"
#include "../serve/sim.hpp"

using namespace mlip;

// 記録が溜まり続けていないかを見るために、このスレッドで生きているメモリ塊の数を数える
static thread_local long t_blocks = 0;
__attribute__((noinline)) void* operator new(std::size_t n) {
  void* p = std::malloc(n ? n : 1);
  if (!p) std::abort();
  ++t_blocks;
  return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept {
  if (p) --t_blocks, std::free(p);
}
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { operator delete(p); }

// ---------------------------------------------------------------- 道具
static int g_fail = 0, g_pass = 0;
static int g_case = 0;  // いま試している条件の番号

__attribute__((format(printf, 1, 2))) static std::string fmt(const char* f, ...) {
  va_list a, b;
  va_start(a, f);
  va_copy(b, a);
  std::string s(std::vsnprintf(nullptr, 0, f, a), 0);  // まず長さだけ測る。固定長だと全角の途中で切れることがある
  std::vsnprintf(s.data(), s.size() + 1, f, b);
  va_end(a), va_end(b);
  return s;
}
// 全角を 2 桁と数えて右を空白で埋める
static std::string pad(const std::string& s, int width) {
  int w = 0;
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    if ((u & 0xC0) != 0x80) w += u >= 0xE0 ? 2 : 1;
  }
  return s + std::string(std::max(0, width - w), ' ');
}
static void line(bool ok, const std::string& what, const std::string& result, const std::string& where) {
  (ok ? g_pass : g_fail)++;
  std::printf("  %s %s %s\n", ok ? "ok  " : "FAIL", pad(what, 72).c_str(), result.c_str());
  if (!ok && !where.empty()) std::printf("         再現条件: %s\n", where.c_str());
}
static void check(bool ok, const std::string& what, double got, double lim, const std::string& where = "") { line(ok, what, fmt("%.4g (許容 %.4g)", got, lim), where); }

// 1 つの性質。何度も確かめて、最後に 1 行にまとめる。
struct Prop {
  std::string what;
  long n = 0, bad = 0;
  int first = -1;  // 最初に破れた条件の番号
  std::string where;
  explicit Prop(std::string w) : what(std::move(w)) {}
  void expect(bool ok) {
    ++n;
    if (!ok && !bad++) first = g_case;
  }
  template <class W>
  void expect(bool ok, W&& w) {
    if (!ok && !bad) where = w();
    expect(ok);
  }
  // 一度も確かめていない性質は、成り立ったことにしない
  void report() const { line(n && !bad, what, fmt("違反 %ld / %ld 回", bad, n), where); }
};

// 条件 x を少しずつ単純にし、broken のままなら採用する。どの手も効かなくなったら終わり。
template <class T>
static T shrink(T x, const std::vector<std::function<bool(T&)>>& moves, const std::function<bool(const T&)>& broken) {
  for (bool again = true; again;) {
    again = false;
    for (const auto& move : moves)
      for (T y = x; move(y) && broken(y); y = x) x = y, again = true;
  }
  return x;
}
template <class V>
static bool set(V& x, V v) {  // 値が変わったときだけ true
  if (x == v) return false;
  x = v;
  return true;
}

static double unit(std::mt19937& g) { return std::uniform_real_distribution<double>(0, 1)(g); }
static double logu(std::mt19937& g, double lo, double hi) { return lo * std::pow(hi / lo, unit(g)); }
static int pick(std::mt19937& g, int n) { return static_cast<int>(g() % static_cast<unsigned>(std::max(1, n))); }
static double quantile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[std::min(v.size() - 1, static_cast<std::size_t>(p * static_cast<double>(v.size())))];
}
static void parallel(int n, const std::function<void(int)>& f) {
  std::atomic<int> next{0};
  const auto work = [&] {
    for (int i; (i = next++) < n;) f(i);
  };
  std::vector<std::thread> th;
  for (unsigned t = 1; t < std::min(4u, std::thread::hardware_concurrency()); ++t) th.emplace_back(work);
  work();
  for (auto& t : th) t.join();
}
static const char* policy_name(Policy p) { return kPolicyId[static_cast<int>(p)]; }
inline constexpr int64_t kNoLimit = int64_t(1) << 40;

// ---------------------------------------------------------------- 1 から 4: スケジューラ単体
struct Trial {
  SchedConfig cfg;
  bool closed = true;  // 閉ループ: 応答を受け取ってから次を出す。開ループ: 毎回新しい利用者が勝手に来る
  bool fails = false;  // 実行中のバッチがときどき失敗し、push_front で戻ってくる
  int giant = 0;       // この番号の依頼だけ桁違いに大きくする
  int sessions = 1, jobs = 1;
  double alpha = 1, ns = 100, gap = 1;  // デバイスの本当の性能と、応答から次の依頼まで (開ループでは到着の間隔)
  int edges = 1000;                     // 依頼の大きさの上限
  unsigned seed = 0;
  std::string str() const {
    return fmt("%s 最大 %d 件 待ち %.3g ms 上限 %.3g ms メモリ %.3g 辺, %d 台, %s %d 人, 依頼 %d 件 (%d 辺まで), 固定費 %.3g ms, %.3g ns/辺, 間隔 %.3g ms%s, 種 %u", policy_name(cfg.policy), cfg.max_count, cfg.max_wait_ms,
               cfg.cap_ms, static_cast<double>(cfg.mem_edges), cfg.devices, closed ? "閉ループ" : "開ループ", closed ? sessions : jobs, jobs, edges, alpha, ns, gap, fails ? ", バッチがときどき失敗" : "", seed);
  }
};

// level (0..1) が小さいほど小さい条件を作る
static Trial random_trial(std::mt19937& g, double level, bool closed) {
  Trial t;
  t.closed = closed;
  t.cfg.policy = static_cast<Policy>(pick(g, 3));
  t.cfg.max_count = pick(g, 3 + static_cast<int>(level * 40));
  t.cfg.max_wait_ms = pick(g, 4) ? logu(g, 0.05, 20) : 0;
  t.cfg.cap_ms = pick(g, 12) ? logu(g, 0.5, 200) : 0;
  t.cfg.devices = 1 + pick(g, 1 + static_cast<int>(level * 8));
  if (pick(g, 3)) t.cfg.mem_edges = static_cast<int64_t>(logu(g, 1e3, 1e6));
  t.sessions = 1 + pick(g, 2 + static_cast<int>(level * 60));
  t.jobs = t.sessions * (2 + pick(g, 4 + static_cast<int>(level * 20)));
  t.alpha = logu(g, 0.05, 50), t.ns = logu(g, 10, 3000);
  t.gap = closed ? logu(g, 0.01, 50) : logu(g, 0.05, 20);
  t.edges = pick(g, 12) ? static_cast<int>(logu(g, 10, 1e5)) : 0;
  t.seed = g();
  return t;
}
static std::vector<std::function<bool(Trial&)>> trial_moves() {
  return {[](Trial& t) { return set(t.jobs, (t.jobs + 1) / 2); },
          [](Trial& t) { return set(t.jobs, std::max(1, t.jobs - 1)); },
          [](Trial& t) { return set(t.sessions, (t.sessions + 1) / 2); },
          [](Trial& t) { return set(t.sessions, std::max(1, t.sessions - 1)); },
          [](Trial& t) { return set(t.cfg.devices, std::max(1, t.cfg.devices - 1)); },
          [](Trial& t) { return set(t.cfg.max_count, std::max(1, t.cfg.max_count - 1)); },
          [](Trial& t) { return set(t.giant, 0); },
          [](Trial& t) { return set(t.cfg.mem_edges, kNoLimit); },
          [](Trial& t) { return set(t.cfg.max_wait_ms, 2.0); },
          [](Trial& t) { return set(t.cfg.cap_ms, 60.0); },
          [](Trial& t) { return set(t.alpha, 10.0); },
          [](Trial& t) { return set(t.ns, 100.0); },
          [](Trial& t) { return set(t.gap, 1.0); },
          [](Trial& t) { return set(t.edges, 1000); }};
}

struct SchedProps {
  Prop open{"開ループ: どの依頼もちょうど 1 回だけ渡される"};
  Prop closed{"閉ループ: どの依頼もちょうど 1 回だけ渡される"};
  Prop returned{"失敗して戻ったバッチがあっても、どの依頼も 1 回だけ完了する"};
  Prop order{"渡したぶんと残りを合わせると元のキューになり、残りの順番も変わらない"};
  Prop fifo{"fifo は 1 件ずつ"};
  Prop count{"count は max_count 件以下"};
  Prop budget{"cost は 1 件だけのときを除き、予算 (計算時間) 以内"};
  Prop memory{"cost は 1 件だけのときを除き、メモリ以内"};
  Prop oldest{"一番古い依頼は必ず次のバッチに入る"};
  Prop turns{"先客が k 件なら、k + 1 回以内のバッチで出る"};
  Prop bounded{"待ち時間は (先客 / 台数 + 1) x (最長のバッチ + 許した待ち) 以内"};
  Prop giant{"小さい依頼が途切れず来ても、巨大な依頼が上の時間内に出る"};
  Prop oldest_back{"失敗したバッチが戻ってきたあとも、一番古い依頼が次のバッチに入る"};
  Prop wake{"待てと言うときは、次に見に来る時刻が有限で、いまより後"};
  Prop patience{"待つ長さは、許した待ち時間と起動の固定費の長いほうまで"};
  Prop fire{"その時刻に見に行けば、新しい依頼が来ていなくてもバッチが出る"};
  Prop drained{"到着が止まれば、キューは必ず空になる"};
};

// next() を 1 回呼び、その場で言えることをすべて確かめる
static bool ask(Scheduler& s, double now, Batch& b, double& wake, bool fails, SchedProps& P) {
  const std::vector<Job> before(s.queue().begin(), s.queue().end());
  const SchedConfig& c = s.cfg;
  const double budget = c.policy == Policy::Cost ? s.budget_ms(now) : 0;
  const bool got = s.next(now, b, wake);

  std::set<uint64_t> out;
  for (const Job& j : b.jobs) out.insert(j.id);
  bool same = out.size() == b.jobs.size() && before.size() == b.jobs.size() + s.queued() && got == !b.jobs.empty();
  std::size_t k = 0;
  for (const Job& j : before)
    if (!out.count(j.id)) same = same && k < s.queued() && s.queue()[k].id == j.id, ++k;
  P.order.expect(same);

  if (got) {
    double work = 0, first = 1e300, oldest = 1e300;
    int64_t edges = 0;
    for (const Job& j : b.jobs) work += s.cost.job_ms(j.edges), edges += j.edges, first = std::min(first, j.t_in);
    for (const Job& j : before) oldest = std::min(oldest, j.t_in);
    const bool one = b.jobs.size() == 1;
    if (c.policy == Policy::Fifo) P.fifo.expect(one);
    if (c.policy == Policy::Count) P.count.expect(static_cast<int>(b.jobs.size()) <= std::max(1, c.max_count));
    if (c.policy == Policy::Cost) P.budget.expect(one || work <= budget * (1 + 1e-9)), P.memory.expect(one || edges <= c.mem_edges);
    (fails ? P.oldest_back : P.oldest).expect(first <= oldest);
  } else if (!before.empty()) {
    P.wake.expect(wake > now && wake < 1e299);
    P.patience.expect(wake <= now + std::max(c.max_wait_ms, s.cost.alpha_ms) + 1e-6);
    Scheduler t = s;
    Batch later;
    double w;
    P.fire.expect(t.next(wake, later, w) && !later.jobs.empty());
  }
  return got;
}

// スケジューラを、名目どおりに動く小さなデバイス群につないで最後まで回す
static void drive(const Trial& c, SchedProps& P) {
  enum { kArrive, kDone, kReady, kWake };
  struct Event {
    double t;
    long seq;
    int kind, a;  // a は利用者かデバイスの番号
    bool operator<(const Event& o) const { return t != o.t ? t > o.t : seq > o.seq; }
  };
  struct Device {
    bool busy = false, failed = false;
    double ms = 0;
    Batch b;
  };
  std::mt19937 g(c.seed);
  std::exponential_distribution<double> ex(1);
  std::normal_distribution<double> noise(1, 0.02);
  Scheduler s;
  s.cfg = c.cfg;
  std::priority_queue<Event> ev;
  std::vector<Device> dev(c.cfg.devices);
  std::vector<int> handed(c.jobs + 1), done(c.jobs + 1), ahead(c.jobs + 1), edges(c.sessions);
  std::vector<long> born(c.jobs + 1);
  for (int& e : edges) e = c.edges ? static_cast<int>(logu(g, 1, c.edges)) : 0;
  long seq = 0, batches = 0, turns = 0;
  int sent = 0;
  double longest = 0, patience = 0;
  const auto at = [&](double t, int kind, int a) { ev.push({t, ++seq, kind, a}); };
  for (int k = 0; k < (c.closed ? c.sessions : 1); ++k) at(ex(g) * c.gap, kArrive, k);

  while (!ev.empty() && ++turns < 400L * c.jobs + 1000) {
    const Event e = ev.top();
    ev.pop();
    const double now = e.t;
    if (e.kind == kArrive && sent < c.jobs) {
      Job j{static_cast<uint64_t>(++sent), c.closed ? e.a : sent, 1 + pick(g, 60), edges[c.closed ? e.a : pick(g, c.sessions)], now};
      if (sent == c.giant) j.edges = 20 * c.edges + 1000000;
      ahead[j.id] = static_cast<int>(s.queued()), born[j.id] = batches;
      s.push(j);
      if (!c.closed) at(now + ex(g) * c.gap, kArrive, 0);
    }
    if (e.kind == kDone) {
      Device& d = dev[e.a];
      d.busy = d.failed;
      if (d.failed) {  // 失敗したデバイスは、立ち直るまでしばらく使えない
        s.push_front(d.b.jobs);
        at(now + c.alpha, kReady, e.a);
      } else {
        s.cost.observe(static_cast<double>(d.b.edges), d.ms);
        for (const Job& j : d.b.jobs) {
          ++done[j.id];
          s.replied(j.session, now);
          if (c.closed) at(now + c.gap * (0.8 + 0.4 * unit(g)), kArrive, j.session);
        }
      }
    }
    if (e.kind == kReady) dev[e.a].busy = false;
    for (std::size_t k = 0; k < dev.size(); ++k) {
      Device& d = dev[k];
      if (d.busy) continue;
      double wake;
      patience = std::max({patience, c.cfg.max_wait_ms, s.cost.alpha_ms});
      if (!ask(s, now, d.b, wake, c.fails, P)) {
        if (wake < 1e299) at(wake, kWake, 0);
        break;
      }
      ++batches;
      for (const Job& j : d.b.jobs) {
        ++handed[j.id];
        if (c.fails) continue;
        P.turns.expect(batches - born[j.id] <= ahead[j.id] + 1);
        (static_cast<int>(j.id) == c.giant ? P.giant : P.bounded).expect(now - j.t_in <= (ahead[j.id] / c.cfg.devices + 1) * (longest + patience) + 1e-6);
      }
      d.busy = true;
      d.failed = c.fails && d.b.jobs.size() > 1 && unit(g) < 0.5;
      d.ms = (c.alpha + d.b.edges * c.ns * 1e-6) * std::clamp(noise(g), 0.9, 1.1) * (d.failed ? 0.5 : 1);
      longest = std::max(longest, d.ms);
      at(now + d.ms, kDone, static_cast<int>(k));
    }
  }
  P.drained.expect(s.queued() == 0 && sent == c.jobs && ev.empty());
  for (int id = 1; id <= sent; ++id) (c.fails ? P.returned : c.closed ? P.closed : P.open).expect(done[id] == 1 && (c.fails || handed[id] == 1));
}

// 性質を順に表示する。破れていれば、最初の違反から出発して再現条件を短くする。
template <class P, class T, class Run>
static void report(const P& p, const std::vector<T>& tried, const std::vector<std::function<bool(T&)>>& moves, Run&& run, std::initializer_list<Prop P::*> list) {
  for (Prop P::*m : list) {
    Prop q = p.*m;
    if (q.bad) {
      q.where = shrink<T>(tried[q.first], moves, [&](const T& t) {
                  P one;
                  run(t, one);
                  return (one.*m).bad > 0;
                }).str();
    }
    q.report();
  }
}

static void test_scheduler(double scale, unsigned seed) {
  SchedProps P;
  std::vector<Trial> tried;
  std::mt19937 g(seed);
  const int n = static_cast<int>(1200 * scale);
  for (int i = 0; i < n; ++i) {
    Trial t = random_trial(g, static_cast<double>(i) / n, pick(g, 2));
    if (i % 4 == 3) t.fails = true, t.cfg.devices += 1 + pick(g, 3);
    else if (i % 4 == 1) t.giant = 1 + pick(g, t.jobs);
    tried.push_back(t);
    g_case = i;
    drive(t, P);
  }
  const auto show = [&](std::initializer_list<Prop SchedProps::*> list) { report(P, tried, trial_moves(), drive, list); };
  using S = SchedProps;
  std::printf("\n[1] 依頼の保存\n");
  show({&S::open, &S::closed, &S::returned, &S::order});
  for (Policy p : {Policy::Fifo, Policy::Count, Policy::Cost}) {
    // 1 回きりの利用者が 1 ms ごとに来ては去る。スケジューラが覚えておく必要があるのは、直近 2 秒の利用者だけ。
    const long before = t_blocks;
    Scheduler s;
    s.cfg.policy = p;
    Batch b;
    double wake;
    for (int i = 0; i < 50000; ++i) {
      s.push({static_cast<uint64_t>(i), i, 10, 500, 1.0 * i});
      while (s.next(i + 10.0, b, wake))
        for (const Job& j : b.jobs) s.replied(j.session, i + 10.0);
    }
    const long left = t_blocks - before;
    check(left < 5000, fmt("%s: 5 万人が 1 回ずつ使って去ったあとに残る記録の数", policy_name(p)), static_cast<double>(left), 5000, "上のとおり (1 ms ごとに新しい session の依頼を 1 件ずつ、50 秒ぶん)");
  }
  std::printf("\n[2] バッチの上限\n");
  show({&S::fifo, &S::count, &S::budget, &S::memory});
  std::printf("\n[3] 待ちぼうけ\n");
  show({&S::oldest, &S::turns, &S::bounded, &S::giant, &S::oldest_back});
  std::printf("\n[4] 起こし忘れと空回り\n");
  show({&S::wake, &S::patience, &S::fire, &S::drained});
}

// ---------------------------------------------------------------- 5: コストモデル
// 速度が変わってから、いま出しているバッチの予測が 10% 以内に戻るまでの観測回数
static int recover(double alpha, double ns, double speed, double x0, double x1, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<double> noise(1, 0.02);
  CostModel m;
  for (int i = 0; i < 400; ++i) {
    const double x = x0 * (0.8 + 0.4 * unit(g));
    m.observe(x, (alpha + x * ns * 1e-6) * noise(g));
  }
  int last = 0;
  const double truth = alpha + x1 * ns * speed * 1e-6;
  for (int i = 1; i <= 1500; ++i) {
    const double x = x1 * (0.8 + 0.4 * unit(g));
    m.observe(x, (alpha + x * ns * speed * 1e-6) * noise(g));
    if (std::abs(m.batch_ms(static_cast<int64_t>(x1)) / truth - 1) > 0.1) last = i;
  }
  return last;
}

static void test_cost(double scale, unsigned seed) {
  std::printf("\n[5] コストモデル\n");
  std::mt19937 g(seed);
  std::normal_distribution<double> gauss;
  {
    // 重み付き最小二乗の標準誤差は、観測した大きさから計算できる。ずれをその何倍かで測れば、条件によらず同じ基準で判定できる。
    std::vector<double> ends;
    double worst = 0;
    std::string where;
    for (int t = 0; t < 400 * scale; ++t) {
      const double alpha = logu(g, 0.1, 50), ns = logu(g, 10, 3000), lo = logu(g, 300, 1e5), spread = logu(g, 1, 20);
      const int n = 300;
      std::vector<double> x(n), w(n);
      CostModel m;
      double W = 0, X = 0;
      for (int i = 0; i < n; ++i) {
        x[i] = lo * (1 + spread * unit(g)), w[i] = std::pow(0.98, n - 1 - i);
        W += w[i], X += w[i] * x[i];
        m.observe(x[i], (alpha + x[i] * ns * 1e-6) * (1 + 0.02 * gauss(g)));
      }
      const double mean = X / W;
      double S = 0, vb = 0, va = 0;
      for (int i = 0; i < n; ++i) S += w[i] * (x[i] - mean) * (x[i] - mean);
      for (int i = 0; i < n; ++i) {
        const double sd = 0.02 * (alpha + x[i] * ns * 1e-6), cb = w[i] * (x[i] - mean) / S, ca = w[i] / W - mean * cb;
        vb += cb * cb * sd * sd, va += ca * ca * sd * sd;
      }
      const double zb = std::abs(m.ns_per_edge - ns) * 1e-6 / std::sqrt(vb), za = m.alpha_ms > 0 ? std::abs(m.alpha_ms - alpha) / std::sqrt(va) : 0;
      // 傾きが雑音に埋もれる条件 (固定費がほとんど) では符号も決まらないので、傾きが標準誤差の 6 倍以上ある条件だけで判定する
      if (ns * 1e-6 > 6 * std::sqrt(vb) && std::max(za, zb) > worst) worst = std::max(za, zb), where = fmt("固定費 %.3g ms, %.3g ns/辺, %.0f から %.0f 辺", alpha, ns, lo, lo * (1 + spread));
      for (double e : {lo, lo * (1 + spread)}) ends.push_back(std::abs((m.alpha_ms + e * m.ns_per_edge * 1e-6) / (alpha + e * ns * 1e-6) - 1));
    }
    check(worst < 5.5, "雑音 2% の観測から固定費と速度を当てる (標準誤差の何倍ずれたか)", worst, 5.5, where);
    std::printf("  計測 一番小さいバッチと一番大きいバッチの所要時間の予測誤差: 中央値 %.1f%%, 95%% 点 %.1f%%, 最大 %.1f%%\n", 100 * quantile(ends, 0.5), 100 * quantile(ends, 0.95), 100 * quantile(ends, 1));
  }
  {
    Prop finite("どんな観測の列でも、固定費と速度は有限で負にならない");
    Prop mean("8 回観測したあとは、最近のバッチの平均時間をいつでも 5% 以内で言い当てる");
    Prop empty("辺が 0 本のバッチだけでも、同じように言い当てる");
    const char* const name[] = {"一定", "0", "ばらばら", "2 種類", "ほぼ一定", "途中で速度と大きさが変わる"};
    for (int t = 0; t < 600 * scale; ++t) {
      const int kind = t % 6;
      const double alpha = pick(g, 5) ? logu(g, 0.01, 50) : 0, ns = logu(g, 10, 3000), base = std::floor(logu(g, 20, 1e5)), speed = kind == 5 ? logu(g, 0.1, 10) : 1;
      CostModel m;
      double W = 0, X = 0, Y = 0;
      for (int i = 0; i < 400; ++i) {
        const bool later = i >= 200;
        double x = kind == 1 ? 0 : kind == 2 ? base * unit(g) : kind == 3 ? base * (1 + pick(g, 2)) : kind == 4 ? base * (1 + 0.03 * unit(g)) : base;
        if (kind == 5) x = base * (0.8 + 0.4 * unit(g)) / (later ? speed : 1);
        const double y = std::max(1e-4, (alpha + x * ns * 1e-6 * (later ? speed : 1)) * (1 + 0.02 * gauss(g)));
        m.observe(x, y);
        W = 0.98 * W + 1, X = 0.98 * X + x, Y = 0.98 * Y + y;
        const double pred = m.alpha_ms + X / W * m.ns_per_edge * 1e-6;
        const auto where = [&] {
          return fmt("固定費 %.3g ms, %.3g ns/辺, 大きさは%s (%.0f 辺%s): %d 回目で予測 %.3g ms, 実測の平均 %.3g ms", alpha, ns, name[kind], kind == 1 ? 0 : base, kind == 5 ? fmt(", 200 回のあと速度 %.2g 倍", 1 / speed).c_str() : "", i + 1, pred, Y / W);
        };
        finite.expect(std::isfinite(m.alpha_ms) && std::isfinite(m.ns_per_edge) && m.alpha_ms >= 0 && m.ns_per_edge >= 0, where);
        if (i >= 8) (kind == 1 ? empty : mean).expect(std::abs(pred / (Y / W) - 1) < 0.05, where);
      }
    }
    finite.report(), mean.report(), empty.report();
  }
  {
    // 忘却係数 0.98 なら、古い観測の影響は m 回で 0.98^m になる。平均を合わせるだけでも、そこまで待てば追いつける。
    Prop same("速度が変わっても、古い観測を忘れる速さで追いつく (大きさの分布は同じ)");
    Prop moved("速度につられてバッチの大きさも変わったときに、同じ速さで追いつく");
    int slow[2] = {};
    for (int t = 0; t < 60 * scale; ++t) {
      const double alpha = logu(g, 0.5, 20), ns = logu(g, 50, 1000), x0 = logu(g, 5e3, 1e5), speed = pick(g, 2) ? logu(g, 2, 10) : 1 / logu(g, 2, 10);
      for (int k = 0; k < 2; ++k) {
        const double x1 = k ? (speed > 1 ? x0 / 5 : x0 * 5) : x0;  // 遅くなれば予算に入る辺は減り、速くなれば増える
        // 変わった直後のずれ: 観測の平均と、古い係数のまま新しい大きさに当てはめた予測の、悪いほう
        const double truth = alpha + x1 * ns * speed * 1e-6, off = std::max(std::abs((alpha + x0 * ns * 1e-6) / truth - 1), std::abs((alpha + x1 * ns * 1e-6) / truth - 1));
        const int limit = 40 + static_cast<int>(1.3 * std::max(0.0, std::log(10 * off) / -std::log(0.98))), got = recover(alpha, ns, speed, x0, x1, g());
        (k ? moved : same).expect(got <= limit, [&] {
          return fmt("固定費 %.3g ms, %.3g -> %.3g ns/辺, バッチ %.0f -> %.0f 辺: 戻るまで %d 回 (許容 %d 回)", alpha, ns, ns * speed, x0, x1, got, limit);
        });
        slow[k] = std::max(slow[k], got);
      }
    }
    same.report(), moved.report();
    std::printf("  計測 予測が 10%% 以内に戻るまでの観測: 大きさが同じなら最大 %d 回, 大きさも変わると最大 %d 回\n", slow[0], slow[1]);
  }
}

// ---------------------------------------------------------------- 6: 閉じた式と自動選択
struct Size {
  int atoms, edges;
};
// 中身のない利用者。力を計算しないときは、原子と辺の数だけが効く。
static std::vector<Tenant> hollow(const std::vector<Size>& v) {
  std::vector<Tenant> out(v.size());
  for (std::size_t k = 0; k < v.size(); ++k) {
    MdSession& m = out[k].md;
    m.s.z.assign(v[k].atoms, 0);
    m.s.pos.assign(3 * v[k].atoms, 0.0);
    m.nl.begin.assign(v[k].atoms + 1, 0);
    m.nl.ref_pos = m.s.pos;
    m.nl.skin = m.skin;
    m.nl.used = v[k].edges;
  }
  return out;
}
static std::string describe(const SimConfig& c) {
  const std::string count = c.sched.policy == Policy::Count ? fmt(" %d 件", c.sched.max_count) : "";
  return fmt("%s%s 待ち %.3g ms 上限 %.3g ms, %d 台, 固定費 %.3g ms, %.3g ns/辺, メモリ %.3g 辺, %s", policy_name(c.sched.policy), count.c_str(), c.sched.max_wait_ms, c.sched.cap_ms, c.devices, c.alpha_ms, c.ns_per_edge,
             static_cast<double>(c.mem_edges), c.resident ? "常駐" : fmt("往復 %.3g ms + 手元 %.3g ms", c.rtt_ms, c.client_ms).c_str());
}

// ヘッダの式 C(n) = max(a + W/n + g, (n a + W) / G) に本当の性能を入れたもの
static double cycle_ms(const std::vector<Size>& users, const SimConfig& c, int n) {
  double work = 0;
  for (const Size& u : users) work += u.edges * c.ns_per_edge * 1e-6;
  return std::max(c.alpha_ms + work / n + (c.resident ? 0 : c.rtt_ms + c.client_ms), (n * c.alpha_ms + work) / c.devices);
}
// 上限とメモリを満たす n の中で一番短い 1 巡
static double best_cycle_ms(const std::vector<Size>& users, const SimConfig& c) {
  double edges = 0, best = 1e300;
  for (const Size& u : users) edges += u.edges;
  const int n = static_cast<int>(users.size());
  for (int k = 1; k <= n; ++k)
    if (k == n || (edges / k * c.ns_per_edge * 1e-6 <= c.sched.cap_ms && edges / k <= static_cast<double>(c.mem_edges))) best = std::min(best, cycle_ms(users, c, k));
  return best;
}
struct Speed {
  double step_ms = 0;  // 1 人が 1 ステップ進むのにかかる時間の平均
  double atoms = 0;    // 原子ステップ/s
};
static Speed measure(const std::vector<Size>& users, const SimConfig& c, double cycle) {
  SimPanel p(hollow(users), c, nullptr);
  const double warm = 300 + 40 * cycle, span = 60 * cycle;
  p.advance(warm);
  const double a = p.atom_steps;
  const long r = p.requests;
  p.advance(warm + span);
  return {span * static_cast<double>(users.size()) / static_cast<double>(std::max(1L, p.requests - r)), (p.atom_steps - a) / span * 1000};
}
static std::string setting(std::size_t users, const SimConfig& c) {
  return fmt("%zu 人, %d 台, 固定費 %.3g ms, %.3g ns/辺, %s", users, c.devices, c.alpha_ms, c.ns_per_edge, c.resident ? "常駐" : fmt("往復 %.3g ms", c.rtt_ms).c_str());
}

static void test_formula(unsigned seed) {
  std::printf("\n[6] 閉じた式 C(n) と自動選択\n");
  {
    // 式の前提どおりの負荷: 全員が同じ大きさ。固定件数 N/n なら、組はちょうど n 個のまま崩れない。
    struct Row {
      std::vector<Size> users;
      SimConfig c;
      double fixed = 0, off = 0;  // 式とのずれ: 固定した組 (最大)、自動選択
    };
    std::vector<Row> rows;
    for (int n : {4, 12, 24})
      for (int devices : {1, 2, 4})
        for (double alpha : {0.2, 2.0, 10.0, 40.0})
          for (double job : {0.05, 0.5, 4.0})  // 1 件の計算時間 [ms]。合計がちょうど上限 60 ms になる組み合わせは避ける
            for (double rtt : {-1.0, 0.0, 6.0, 50.0}) {
              Row r;
              r.users.assign(n, {50, 5000});
              r.c.devices = devices, r.c.alpha_ms = alpha, r.c.ns_per_edge = job * 200, r.c.rtt_ms = std::max(0.0, rtt), r.c.resident = rtt < 0;
              rows.push_back(r);
            }
    parallel(static_cast<int>(rows.size()), [&](int i) {
      Row& r = rows[i];
      const int n = static_cast<int>(r.users.size());
      SimConfig c = r.c;
      c.sched.policy = Policy::Count, c.mem_edges = kNoLimit;
      for (int k = 1; k <= n; ++k) {
        if (n % k) continue;
        c.sched.max_count = n / k;
        const double t = cycle_ms(r.users, c, k), e = measure(r.users, c, t).step_ms / t - 1;
        if (std::abs(e) > std::abs(r.fixed)) r.fixed = e;
      }
      const double t = best_cycle_ms(r.users, r.c);
      r.off = measure(r.users, r.c, t).step_ms / t - 1;
    });
    std::vector<double> off;
    const Row *a = &rows[0], *b = &rows[0];
    for (const Row& r : rows) {
      off.push_back(r.off);
      if (std::abs(r.fixed) > std::abs(a->fixed)) a = &r;
      if (r.off > b->off) b = &r;
    }
    check(std::abs(a->fixed) < 0.03, "全員が同じ大きさで組を n 個に固定すれば、1 ステップは C(n) どおり", std::abs(a->fixed), 0.03, setting(a->users.size(), a->c));
    const std::string worst = fmt("全員 5000 辺の %s", setting(b->users.size(), b->c).c_str());
    check(quantile(off, 0.95) < 0.15, "同じ負荷を自動選択に任せても、最小の C(n) から 15% 以内 (95% 点)", quantile(off, 0.95), 0.15, worst);
    std::printf("  計測 自動選択の 1 ステップ / 最小の C(n) - 1 (同じ大きさ, %zu 条件): 中央値 %+.1f%%, 75%% 点 %+.1f%%, 95%% 点 %+.1f%%, 最大 %+.1f%% (%s)\n", rows.size(), 100 * quantile(off, 0.5), 100 * quantile(off, 0.75),
                100 * quantile(off, 0.95), 100 * quantile(off, 1), worst.c_str());
  }
  // ここからは画面と同じ 3 種類の負荷。条件も画面のつまみで動かせる範囲から取る。合否はつけず、測った値をそのまま出す。
  const char* const mixes[] = {"混在", "小さい系だけ", "大きい系だけ"};
  std::vector<Size> users[3];
  for (int m = 0; m < 3; ++m)
    for (Tenant& t : make_workload(static_cast<Mix>(m), 64, seed)) {
      update_neighbors(t.md.s, kCutoff, t.md.skin, t.md.nl);
      users[m].push_back({t.md.s.size(), t.md.nl.edges()});
    }
  struct Row {
    int mix = 0, n = 0, count = 0;
    SimConfig c;
    double cycle = 0;
    Speed cost, best;
  };
  std::vector<Row> wide, deep;
  for (int m = 0; m < 3; ++m)
    for (int n : {4, 16, 32, 64})
      for (int devices : {1, 2, 4})
        for (double alpha : {0.2, 2.0, 10.0, 40.0})
          for (double us : {3.0, 30.0, 200.0})  // 1 原子あたり [us]。画面と同じく 48 辺/原子で換算する
            for (double rtt : {-1.0, 0.0, 6.0, 50.0}) {
              Row r;
              r.mix = m, r.n = n;
              r.c.devices = devices, r.c.alpha_ms = alpha, r.c.ns_per_edge = us * 1000 / 48, r.c.mem_edges = 2500 * 48, r.c.rtt_ms = std::max(0.0, rtt), r.c.resident = rtt < 0, r.c.sched.cap_ms = 500;
              wide.push_back(r);
              if (n >= 16 && n <= 32 && us == 30.0 && rtt != 0) deep.push_back(r);
            }
  const auto load = [&](const Row& r) { return std::vector<Size>(users[r.mix].begin(), users[r.mix].begin() + r.n); };
  parallel(static_cast<int>(wide.size()), [&](int i) {
    Row& r = wide[i];
    r.cycle = best_cycle_ms(load(r), r.c);
    r.cost = measure(load(r), r.c, r.cycle);
  });
  std::printf("  計測 自動選択の 1 ステップ / 最小の C(n) - 1 (画面の負荷, %zu 条件)\n", wide.size());
  for (int m = 0; m < 3; ++m) {
    std::vector<double> off;
    const Row* worst = nullptr;
    for (const Row& r : wide) {
      if (r.mix != m) continue;
      off.push_back(r.cost.step_ms / r.cycle - 1);
      if (!worst || r.cost.step_ms / r.cycle > worst->cost.step_ms / worst->cycle) worst = &r;
    }
    std::printf("         %s 最小 %+4.0f%%, 5%% 点 %+4.0f%%, 中央値 %+4.1f%%, 95%% 点 %+4.0f%%, 最大 %+4.0f%% (%s: 予測 %.4g ms, 実測 %.4g ms)\n", pad(mixes[m], 12).c_str(), 100 * quantile(off, 0), 100 * quantile(off, 0.05),
                100 * quantile(off, 0.5), 100 * quantile(off, 0.95), 100 * quantile(off, 1), setting(worst->n, worst->c).c_str(), worst->cycle, worst->cost.step_ms);
  }
  // 固定件数の総当たり。人数より大きい件数はどれも「そろわず時間切れで出る」同じ動きになるので、64 で代表させる。
  parallel(static_cast<int>(deep.size()), [&](int i) {
    Row& r = deep[i];
    r.cycle = best_cycle_ms(load(r), r.c);
    r.c.jitter = 0.1, r.c.spread_ms = 100;  // ぴったり同じ間隔だと足並みがそろい、件数の選び方しだいで極端な値になる
    r.cost = measure(load(r), r.c, r.cycle);
    SimConfig c = r.c;
    c.sched.policy = Policy::Count;
    for (int k = 1; k <= 64; k = k == r.n ? 64 : k + 1) {
      c.sched.max_count = k;
      const Speed s = measure(load(r), c, r.cycle);
      if (s.atoms > r.best.atoms) r.best = s, r.count = k;
      if (k == 64) break;
    }
  });
  std::printf("  計測 自動選択 / 最良の固定件数 (原子ステップ/s の比。件数は 1 から 64 を総当たり, %zu 条件)\n", deep.size());
  for (int m = 0; m < 3; ++m) {
    std::vector<double> ratio;
    const Row* worst = nullptr;
    for (const Row& r : deep) {
      if (r.mix != m) continue;
      ratio.push_back(r.cost.atoms / r.best.atoms);
      if (!worst || r.cost.atoms / r.best.atoms < worst->cost.atoms / worst->best.atoms) worst = &r;
    }
    std::printf("         %s 最悪 %.2f, 5%% 点 %.2f, 中央値 %.2f, 最良 %.2f (最悪は %s: 自動 %.0f, 固定 %d 件 %.0f 原子ステップ/s)\n", pad(mixes[m], 12).c_str(), quantile(ratio, 0), quantile(ratio, 0.05), quantile(ratio, 0.5), quantile(ratio, 1),
                setting(worst->n, worst->c).c_str(), worst->cost.atoms, worst->count, worst->best.atoms);
  }
}

// ---------------------------------------------------------------- 7: シミュレータ
// 利用者、最初の設定、途中の設定変更をまとめた 1 本の筋書き
struct Plan {
  std::vector<Size> users;
  SimConfig first;
  std::vector<std::pair<double, SimConfig>> change;  // 時刻順
  double end = 0;
  unsigned seed = 0;  // 刻み幅の乱数
  std::string str() const {
    std::string s = fmt("%zu 人 (", users.size());
    for (std::size_t k = 0; k < users.size() && k < 8; ++k) s += fmt("%s%d", k ? " " : "", users[k].edges);
    s += fmt("%s 辺), %.4g ms まで\n           最初: %s", users.size() > 8 ? " .." : "", end, describe(first).c_str());
    for (std::size_t k = 0; k < change.size() && k < 4; ++k) s += fmt("\n           %.4g ms: %s", change[k].first, describe(change[k].second).c_str());
    if (change.size() > 4) s += fmt("\n           ほか %zu 回の変更", change.size() - 4);
    return s;
  }
};

static SimConfig random_sim(std::mt19937& g, double level) {
  SimConfig c;
  c.devices = 1 + pick(g, 2 + static_cast<int>(level * 6));
  c.alpha_ms = logu(g, 0.1, 40), c.ns_per_edge = logu(g, 20, 3000);
  c.mem_edges = pick(g, 3) ? static_cast<int64_t>(logu(g, 3e3, 3e5)) : kNoLimit;
  c.rtt_ms = pick(g, 5) ? logu(g, 0.05, 60) : 0, c.client_ms = pick(g, 5) ? logu(g, 0.01, 5) : 0;
  c.resident = pick(g, 3) == 0;
  c.sched.policy = static_cast<Policy>(pick(g, 3));
  c.sched.max_count = 1 + pick(g, 2 + static_cast<int>(level * 40));
  c.sched.max_wait_ms = pick(g, 4) ? logu(g, 0.05, 20) : 0;
  c.sched.cap_ms = logu(g, 0.5, 300);
  return c;
}
static Plan random_plan(std::mt19937& g, double level, bool moving) {
  Plan p;
  const int n = 1 + pick(g, 2 + static_cast<int>(level * 40));
  double edges = 0;
  for (int k = 0; k < n; ++k) {
    p.users.push_back({1 + pick(g, 100), static_cast<int>(logu(g, 10, 5e4))});
    edges += p.users.back().edges;
  }
  p.first = random_sim(g, level);
  double t = 0;
  for (int k = moving ? 1 + pick(g, 1 + static_cast<int>(level * 12)) : 0; k >= 0; --k) {
    const SimConfig c = p.change.empty() ? p.first : p.change.back().second;
    t += (0.2 + 4 * unit(g)) * (c.alpha_ms + (c.alpha_ms * n + edges * c.ns_per_edge * 1e-6) / c.devices + c.rtt_ms);
    if (!k) break;
    SimConfig d = random_sim(g, level), e = c;  // 1 つだけ動かすか、全部まとめて動かす
    switch (pick(g, 6)) {
      case 0: e.sched = d.sched; break;
      case 1: e.devices = d.devices; break;
      case 2: e.mem_edges = d.mem_edges; break;
      case 3: e.resident = !e.resident; break;
      case 4: e.alpha_ms = d.alpha_ms, e.ns_per_edge = d.ns_per_edge; break;
      default: e = d;
    }
    p.change.push_back({t, e});
  }
  p.end = t, p.seed = g();
  return p;
}
static std::vector<std::function<bool(Plan&)>> plan_moves() {
  std::vector<std::function<bool(Plan&)>> v;
  for (std::size_t k = 0; k < 16; ++k) {
    v.push_back([k](Plan& p) { return k < p.change.size() && (p.change.erase(p.change.begin() + k), true); });
    v.push_back([k](Plan& p) { return k < p.users.size() && p.users.size() > 1 && (p.users.erase(p.users.begin() + k), true); });
  }
  v.push_back([](Plan& p) {
    if (p.users.size() < 2) return false;
    p.users.resize((p.users.size() + 1) / 2);
    return true;
  });
  v.push_back([](Plan& p) {
    p.end *= 0.7;
    while (!p.change.empty() && p.change.back().first >= p.end) p.change.pop_back();
    return p.end > 1;
  });
  v.push_back([](Plan& p) {
    bool moved = false;
    for (Size& u : p.users) moved = set(u.edges, 1000) || moved;
    return moved;
  });
  const auto each = [&](std::function<bool(SimConfig&)> f) {  // 最初の設定と、途中の設定のすべてに同じ手を当てる
    v.push_back([f](Plan& p) {
      bool moved = f(p.first);
      for (auto& [t, c] : p.change) moved = f(c) || moved;
      return moved;
    });
  };
  const auto either = [](bool a, bool b) { return a || b; };  // 引数は両方とも評価される
  each([=](SimConfig& c) { return either(set(c.alpha_ms, 10.0), set(c.ns_per_edge, 100.0)); });
  each([=](SimConfig& c) { return either(set(c.rtt_ms, 6.0), set(c.client_ms, 1.0)); });
  each([](SimConfig& c) { return set(c.resident, false); });
  each([=](SimConfig& c) { return either(set(c.sched.max_wait_ms, 2.0), set(c.sched.cap_ms, 60.0)); });
  each([](SimConfig& c) { return set(c.mem_edges, kNoLimit); });
  each([](SimConfig& c) { return c.mem_edges != kNoLimit && set<int64_t>(c.mem_edges, 1500); });
  each([](SimConfig& c) { return c.devices > 2 && set(c.devices, c.devices - 1); });
  each([](SimConfig& c) { return c.sched.max_count > 2 && set(c.sched.max_count, c.sched.max_count - 1); });
  return v;
}

struct SimProps {
  Prop again{"同じ条件なら 2 回目も同じ記録になる"};
  Prop steps{"細かく刻んで進めても、一気に進めても同じ記録になる"};
  Prop pause{"実時間の制限で途中で戻っても、続ければ同じ記録になる"};
  Prop phase{"利用者の状態 (手元、待ち、実行中) は、バッチの記録とキューに一致する"};
  Prop overlap{"同じデバイスのバッチは時間が重ならない"};
  Prop busy{"稼働時間は 台数 x 経過時間 以下"};
  Prop removed{"台数を減らしたら、外したデバイスで新しいバッチは始まらない"};
  Prop totals{"累計 (依頼、バッチ、メモリ不足、稼働時間) が記録の合計と一致する"};
  Prop idle{"仕事が待っているのに、許した待ちを超えてデバイスが空くことはない"};
  Prop progress{"設定をどう変えても、全員が進み続ける"};
  Prop split{"メモリ不足は 2 件以上で上限を超えたときだけ起き、割り直しは半分以下"};
  Prop once{"どの依頼も、成功するバッチはちょうど 1 つ"};
  Prop oldest{"どのバッチにも、その時点で一番古い依頼が入っている"};
};

// SimPanel を外から見張り、刻みごとに成り立つべきことを確かめる
class Watch {
 public:
  Watch(SimPanel& p, std::size_t n, SimProps& P) : p_(p), n_(n), P_(P) { look(); }
  void advance(double t) { p_.advance(t), look(); }
  void configure(const SimConfig& c) { p_.configure(c), changed_ = p_.now(), look(); }

  // 全部の記録がそろってから、待ちの順番と完了の回数を確かめる
  void finish() {
    struct Life {
      double t_in = 0;
      std::vector<std::size_t> tries;  // 入ったバッチ (メモリ不足で戻れば 2 つ以上)
    };
    std::map<uint64_t, Life> jobs;
    for (std::size_t i = 0; i < log_.size(); ++i)
      for (const Job& j : log_[i].jobs) jobs[j.id].t_in = j.t_in, jobs[j.id].tries.push_back(i);
    for (const Job& j : p_.scheduler().queue()) jobs[j.id].t_in = j.t_in;
    // 依頼がキューにいた区間 [入った時刻, 次に出たバッチ) を並べ、バッチごとに一番古い待ちを調べる
    struct Wait {
      double t_in, from;
      int device;  // メモリ不足で戻ってきたときの、そのデバイス
      std::size_t until;
    };
    std::vector<Wait> waits;
    for (const auto& [id, a] : jobs) {
      for (std::size_t k = 0; k <= a.tries.size(); ++k) {
        const BatchRecord* prev = k ? &log_[a.tries[k - 1]] : nullptr;
        if (prev && !prev->oom) {
          P_.once.expect(k == a.tries.size());  // 成功したあとに、もう一度出てはいけない
          break;
        }
        if (prev && prev->t1 > p_.now()) break;
        waits.push_back({a.t_in, prev ? prev->t1 : a.t_in, prev ? prev->device : -1, k < a.tries.size() ? a.tries[k] : log_.size()});
      }
    }
    std::sort(waits.begin(), waits.end(), [](const Wait& a, const Wait& b) { return a.t_in < b.t_in; });
    for (std::size_t i = 0; i < log_.size(); ++i) {
      const BatchRecord& r = log_[i];
      double first = 1e300;
      for (const Job& j : r.jobs) first = std::min(first, j.t_in);
      bool ok = true;
      for (const Wait& w : waits) {
        if (w.t_in >= first) break;
        ok = ok && !(w.until > i && (w.from < r.t0 || (w.from == r.t0 && w.device == r.device)));
      }
      P_.oldest.expect(ok);
    }
  }

 private:
  void look() {
    const double now = p_.now();
    const SimConfig& c = p_.config();
    const std::vector<BatchRecord> fresh = p_.take_started();
    for (const BatchRecord& r : fresh) {
      if (static_cast<std::size_t>(r.device) >= last_.size()) last_.resize(r.device + 1, -1);
      const BatchRecord* prev = last_[r.device] >= 0 ? &log_[last_[r.device]] : nullptr;
      const bool retry = prev && prev->oom && prev->t1 == r.t0;
      P_.overlap.expect((!prev || r.t0 >= prev->t1) && r.t1 >= r.t0 && r.id == log_.size() + 1);
      P_.removed.expect(r.device < c.devices);
      P_.split.expect(r.oom == (r.edges > c.mem_edges && r.jobs.size() > 1) && (!retry || r.jobs.size() <= std::max<std::size_t>(1, prev->jobs.size() / 2)));
      ooms_ += r.oom;
      last_[r.device] = static_cast<int>(log_.size());
      open_.push_back(log_.size());
      log_.push_back(r);
    }
    std::erase_if(open_, [&](std::size_t i) {
      const BatchRecord& r = log_[i];
      if (r.t1 > now) return false;
      busy_ += r.t1 - r.t0, ++batches_, requests_ += r.oom ? 0 : static_cast<long>(r.jobs.size());
      return true;
    });
    P_.totals.expect(batches_ == p_.batches && ooms_ == p_.ooms && requests_ == p_.requests && std::abs(busy_ - p_.busy_ms) <= 1e-9 * (1 + busy_));

    std::vector<int> queued(n_), running(n_);
    for (const Job& j : p_.scheduler().queue()) ++queued[j.session];
    for (std::size_t i : open_)
      for (const Job& j : log_[i].jobs) ++running[j.session];
    bool ok = true;
    for (std::size_t k = 0; k < n_; ++k) {
      const Phase f = p_.phase(static_cast<int>(k));
      ok = ok && queued[k] == (f == Phase::Queued) && running[k] == (f == Phase::Running);
    }
    P_.phase.expect(ok);

    // 空いたデバイスと待っている依頼が同居し始めた時刻。そこからバッチが 1 つも始まらないまま、許した待ちを過ぎてはいけない。
    double arrived = 1e300, freed = 1e300;
    for (const Job& j : p_.scheduler().queue()) arrived = std::min(arrived, j.t_in);
    for (int d = 0; d < c.devices; ++d) {
      const int k = d < static_cast<int>(last_.size()) ? last_[d] : -1;
      freed = std::min(freed, k < 0 ? 0 : log_[k].t1 > now ? 1e300 : log_[k].t1);
    }
    const double since = std::max({arrived, freed, changed_, log_.empty() ? 0 : log_.back().t0});
    const double allow = c.sched.policy == Policy::Fifo ? 0 : c.sched.policy == Policy::Count ? c.sched.max_wait_ms : std::max(c.sched.max_wait_ms, p_.scheduler().cost.alpha_ms);
    P_.idle.expect(now - since <= allow + 1e-6);
  }

  SimPanel& p_;
  std::size_t n_;
  SimProps& P_;
  std::vector<BatchRecord> log_;
  std::vector<std::size_t> open_;  // 実行中のバッチ
  std::vector<int> last_;          // デバイスごとの最後のバッチ
  double busy_ = 0, changed_ = 0;  // 終わったバッチの所要時間の合計、最後に設定を変えた時刻
  long batches_ = 0, ooms_ = 0, requests_ = 0;
};

struct Outcome {
  std::vector<BatchRecord> log;
  std::vector<float> lat;
  std::vector<long> steps;
  double busy = 0, atoms = 0;
  bool operator==(const Outcome& o) const {
    const auto job = [](const Job& a, const Job& b) { return a.id == b.id && a.session == b.session && a.t_in == b.t_in; };
    const auto rec = [&](const BatchRecord& a, const BatchRecord& b) {
      return a.id == b.id && a.device == b.device && a.t0 == b.t0 && a.t1 == b.t1 && a.oom == b.oom && std::equal(a.jobs.begin(), a.jobs.end(), b.jobs.begin(), b.jobs.end(), job);
    };
    return lat == o.lat && steps == o.steps && busy == o.busy && atoms == o.atoms && std::equal(log.begin(), log.end(), o.log.begin(), o.log.end(), rec);
  }
};
enum class Pace { Leap, Small, Pause };
static Outcome play(const Plan& plan, Pace pace) {
  std::mt19937 g(plan.seed);
  SimPanel p(hollow(plan.users), plan.first, nullptr);
  const auto go = [&](double t) {
    if (pace == Pace::Small)
      for (double x = p.now(); x < t; x += logu(g, 1e-3, 0.3) * plan.end) p.advance(x);
    if (pace == Pace::Pause)
      while (p.advance(t, 0) < t) {}
    p.advance(t);
  };
  for (const auto& [t, c] : plan.change) go(t), p.configure(c);
  go(plan.end);
  Outcome o{p.take_started(), p.take_latencies(), {}, p.busy_ms, p.atom_steps};
  for (std::size_t k = 0; k < plan.users.size(); ++k) o.steps.push_back(p.steps(static_cast<int>(k)));
  return o;
}

static void watch(const Plan& plan, SimProps& P) {
  std::mt19937 g(plan.seed);
  SimPanel p(hollow(plan.users), plan.first, nullptr);
  Watch w(p, plan.users.size(), P);
  const auto go = [&](double t) {
    for (double x = p.now(); x < t;) w.advance(x = std::min(t, x + logu(g, 1e-4, 1e-1) * plan.end));
  };
  for (const auto& [t, c] : plan.change) go(t), w.configure(c);
  go(plan.end);
  if (plan.change.empty()) P.busy.expect(p.busy_ms <= p.now() * plan.first.devices * (1 + 1e-9));

  // 最後の設定のまま、全員があと 2 ステップ進むまで待つ。1 件ずつ順に、しかも毎回メモリ不足で割れても終わる時間を上限にする。
  const SimConfig c = p.config();
  double work = 0, left = 0;
  for (const Size& u : plan.users) work += u.edges * c.ns_per_edge * 1e-6;
  for (const auto& [t, d] : plan.change) left = std::max(left, d.alpha_ms + work / c.ns_per_edge * d.ns_per_edge + d.rtt_ms + d.client_ms);  // 前の設定で始まったぶん
  const double n = static_cast<double>(plan.users.size()), round = 7 * n * (c.alpha_ms + work) + c.rtt_ms + c.client_ms + c.sched.max_wait_ms;
  std::vector<long> goal;
  for (std::size_t k = 0; k < plan.users.size(); ++k) goal.push_back(p.steps(static_cast<int>(k)) + 2);
  const auto all = [&] {
    for (std::size_t k = 0; k < goal.size(); ++k)
      if (p.steps(static_cast<int>(k)) < goal[k]) return false;
    return true;
  };
  for (const double limit = p.now() + 2 * left + 100 + 4 * round; !all() && p.now() < limit;) w.advance(p.now() + 0.02 * round);
  P.progress.expect(all());
  w.finish();
}
static void simulate(const Plan& plan, SimProps& P) {
  watch(plan, P);
  const Outcome a = play(plan, Pace::Leap);
  P.again.expect(a == play(plan, Pace::Leap)), P.steps.expect(a == play(plan, Pace::Small)), P.pause.expect(a == play(plan, Pace::Pause));
}

static void test_sim(double scale, unsigned seed) {
  SimProps P;
  std::vector<Plan> tried;
  std::mt19937 g(seed);
  const int n = static_cast<int>(400 * scale);
  for (int i = 0; i < n; ++i) {
    tried.push_back(random_plan(g, static_cast<double>(i) / n, i % 4 != 0));
    g_case = i;
    simulate(tried.back(), P);
  }
  std::printf("\n[7] シミュレータ\n");
  using S = SimProps;
  report(P, tried, plan_moves(), simulate,
         {&S::again, &S::steps, &S::pause, &S::phase, &S::overlap, &S::busy, &S::removed, &S::totals, &S::idle, &S::progress, &S::split, &S::once, &S::oldest});

  // メモリ不足が続く負荷。割り直しで遅くはなるが、順番は全員に同じように回ってこなければならない。
  double worst = 0;
  std::string where;
  for (int n : {6, 11, 16, 32})
    for (int count : {4, 8, 32})
      for (int devices : {2, 4}) {
        SimConfig c;
        c.devices = devices, c.alpha_ms = 10, c.ns_per_edge = 100, c.mem_edges = 1500;
        c.sched.policy = Policy::Count, c.sched.max_count = count;
        const double span = 20000;
        SimPanel p(hollow(std::vector<Size>(n, {10, 1000})), c, nullptr);
        p.advance(span);
        std::vector<double> last(n), longest(n);
        for (const BatchRecord& r : p.take_started())
          if (!r.oom && r.t1 <= span)
            for (const Job& j : r.jobs) longest[j.session] = std::max(longest[j.session], r.t1 - last[j.session]), last[j.session] = r.t1;
        for (int k = 0; k < n; ++k) longest[k] = std::max(longest[k], span - last[k]);
        const double most = *std::max_element(longest.begin(), longest.end()), ratio = most / (span * n / static_cast<double>(p.requests));
        if (ratio > worst) worst = ratio, where = fmt("%d 人 (全員 1000 辺), %s: %.0f 秒のうち %.1f 秒も 1 歩も進まない人がいる", n, describe(c).c_str(), span / 1000, most / 1000);
      }
  check(worst < 4, "メモリ不足が続いても、取り残される人が出ない (最長の待ち / 平均の 1 巡)", worst, 4, where);
}

// ---------------------------------------------------------------- 8: 軌跡
static void test_physics(const std::string& dir, double scale, unsigned seed) {
  std::printf("\n[8] バッチの組み方と軌跡\n");
  static Weights w;
  if (!load_weights(dir + "/weights.bin", w)) {
    ++g_fail;
    return;
  }
  const auto engine = make_engine(Kernel::TableF32, w);
  std::vector<std::pair<const char*, SimConfig>> how;
  const auto add = [&](const char* name, Policy p, int count, int devices, bool resident, int64_t mem = kNoLimit, double cap = 60) {
    SimConfig c;
    c.sched.policy = p, c.sched.max_count = count, c.sched.cap_ms = cap, c.devices = devices, c.resident = resident, c.mem_edges = mem;
    how.push_back({name, c});
  };
  add("fifo", Policy::Fifo, 1, 1, false), add("count 3 件", Policy::Count, 3, 2, false);
  add("count 64 件でメモリ不足", Policy::Count, 64, 2, false, 12000), add("cost", Policy::Cost, 0, 2, false);
  add("cost 常駐", Policy::Cost, 0, 1, true), add("cost 上限 3 ms", Policy::Cost, 0, 4, false, kNoLimit, 3);
  for (const double gamma : {0.0, 0.002}) {
    std::vector<Tenant> users = make_workload(Mix::Mixed, 6, seed);
    for (Tenant& t : users) t.md.gamma = gamma, t.md.skin = 0.2;  // 近傍リストの作り直しも何度か起きるように、スキンを薄くする
    // 基準: 待ち行列もバッチもなしに、1 系ずつ進めたもの
    struct Frame {
      double energy;
      std::vector<double> x, v, f;
      bool operator==(const Frame& o) const {
        const auto same = [](const std::vector<double>& a, const std::vector<double>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(double)); };
        return !std::memcmp(&energy, &o.energy, sizeof energy) && same(x, o.x) && same(v, o.v) && same(f, o.f);
      }
    };
    Gang one(1);
    std::vector<MdSession> solo;
    std::vector<std::vector<Frame>> ref(users.size());
    for (const Tenant& t : users) solo.push_back(t.md), update_neighbors(solo.back().s, kCutoff, solo.back().skin, solo.back().nl);
    const auto frame = [&](std::size_t k, long n) -> const Frame& {
      MdSession& m = solo[k];
      while (static_cast<long>(ref[k].size()) < n) {
        EvalItem it{&m.s, &m.nl, m.f.data(), 0};
        engine->eval(&it, 1, one, nullptr);
        m.end_step(it.energy), m.begin_step(), update_neighbors(m.s, kCutoff, m.skin, m.nl);
        ref[k].push_back({m.energy, m.s.pos, m.v, m.f});
      }
      return ref[k][n - 1];
    };
    Prop same(gamma > 0 ? "熱浴つき (gamma = 0.002) でも同じ" : "どの方式でも、軌跡は 1 系ずつ進めたものと 1 ビットも違わない");
    std::mt19937 g(seed);
    long rebuilt = 0, together = 0;
    for (std::size_t h = 0; h <= how.size(); ++h) {
      const bool mixed = h == how.size();  // 最後の 1 回は、方式を次々に切り替えながら進める
      SimPanel p(users, how[mixed ? 0 : h].second, engine.get());
      std::vector<long> seen(users.size());
      const auto slowest = [&] {
        long n = 1L << 40;
        for (std::size_t k = 0; k < users.size(); ++k) n = std::min(n, p.steps(static_cast<int>(k)));
        return n;
      };
      while (slowest() < 25 * scale) {
        if (mixed) p.configure(how[pick(g, static_cast<int>(how.size()))].second);
        p.advance(p.now() + 5 + 30 * unit(g));
        for (std::size_t k = 0; k < users.size(); ++k) {
          const long n = p.steps(static_cast<int>(k));
          if (n == seen[k]) continue;
          seen[k] = n;
          const MdSession& m = p.tenants()[k].md;
          same.expect(Frame{m.energy, m.s.pos, m.v, m.f} == frame(k, n), [&] { return fmt("%s, %zu 人目 (%s), %ld ステップ目", mixed ? "切り替えながら" : how[h].first, k + 1, users[k].name.c_str(), n); });
        }
        for (const BatchRecord& r : p.take_started()) together += r.jobs.size() > 1;
      }
      for (const Tenant& t : p.tenants()) rebuilt += t.md.nl.builds - 1;
    }
    same.report();
    if (gamma == 0) std::printf("  計測 2 件以上のバッチ %ld 個, 近傍リストの作り直し %ld 回を含む\n", together, rebuilt);
  }
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "model";
  const double scale = argc > 2 ? std::atof(argv[2]) : 1;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atol(argv[3])) : 1;
  const double t0 = now_us();
  test_scheduler(scale, seed);
  test_cost(scale, seed);
  test_formula(seed);
  test_sim(scale, seed);
  test_physics(dir, scale, seed);
  std::printf("\n%d 件成功, %d 件失敗 (%.1f 秒)\n", g_pass, g_fail, (now_us() - t0) * 1e-6);
  return g_fail ? 1 : 0;
}
