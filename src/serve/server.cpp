// 推論サーバ。
//
//   クライアント --HTTP--> IO スレッド --Job--> Scheduler --Batch--> デバイススレッド x D
//                              ^                                           |
//                              +------- 完了キューと自己パイプ <-----------+
//
// デバイスは CPU の数スレッドか、NVIDIA の GPU (make cuda で作り、--kernel cuda-f32 で選ぶ)。運転中に切り替えられる。
// 1 台に載らない系は、空間で切り分けて全部のデバイスで同時に計算する (together と split.hpp)。
//
// IO スレッド       1 本だけ。接続、入力の解析と検査、応答の整形、画面への配信 (SSE) を受け持つ。計算はしない。
// デバイススレッド  GPU 1 台の役。空いたらスケジューラからバッチを 1 つ受け取り、近傍リストと推論をまとめて行う。
// Session           系 1 つぶんの状態。計算中はデバイススレッドだけ、それ以外は IO スレッドだけが触る。
//                   受け渡しは必ず mu_ の中で行うので、セッションごとのロックは要らない。
//
// 試し方:
//   build/server --port 8080
//   curl localhost:8080/v1/predict -d '{"numbers":[78,78],"positions":[[0,0,0],[2.7,0,0]]}'
#include <array>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "../core/engine.hpp"
#include "../core/io.hpp"
#include "../core/md.hpp"
#include "../core/split.hpp"
#ifdef MLIP_CUDA
#include "../cuda/model.hpp"
#endif
#include "http.hpp"
#include "scheduler.hpp"
#include "wire.hpp"

using namespace mlip;

namespace {

constexpr double kSkin = 0.5;          // 近傍リストの余裕 [A]
constexpr double kMaxCoord = 1e5;      // 受け付ける座標の範囲 [A]
constexpr int kMaxEdges = 2'000'000;   // 1 台が一度に計算する辺の上限 (メモリの保護)
constexpr int kMaxSplit = 30'000;      // --split の上限。一番詰まった Ni の結晶でも、辺が kMaxEdges に収まる (190 万本ほど)
constexpr int kGpuAtoms = 100'000;     // GPU で一度に計算する原子の上限。GPU のメモリを 0.3 GB ほど使う
constexpr const char* kTooDense = "原子が密集しすぎています。座標の単位が A かどうか確かめてください";
constexpr const char* kTooManyEdges = "近傍の対が多すぎます (上限は 1 台あたり 200 万)";
constexpr const char* kNotFinite = "エネルギーか力が有限の数になりません。原子が重なっていないか確かめてください";
constexpr double kForgetMs = 3000;     // 依頼が途絶えた系を忘れるまで
constexpr double kFrameMs = 50;        // 画面に送る間隔
constexpr std::size_t kSlowWatcher = 4 << 20;  // 送り残しがこれを超えた画面には、追いつくまでフレームを送らない

enum class Neighbor { Skin, Cells, Brute };
constexpr const char* kNeighborId[] = {"skin", "cells", "brute"};

struct Emulate {
  double alpha_ms = 0, ns_per_edge = 0;
  bool operator==(const Emulate&) const = default;
};

// 運転中に変えられる設定。デバイススレッドはバッチの先頭で写しを取るので、計算の途中で変わることはない。
struct Runtime {
  Kernel kernel = Kernel::TableF32;
  Neighbor neighbor = Neighbor::Skin;
  std::optional<Emulate> emulate;
  bool operator==(const Runtime&) const = default;
};

struct Options {
  std::string host = "127.0.0.1", model = "model/weights.bin", web = "web", results = "results";
  int port = 8080, devices = 1, lanes = 3;
  int stride = 10;  // GPU 版の /v1/md で、1 バッチに続けて進める歩数
  int split = 20000;  // 1 台で受け持つ原子の上限。超える系は、全部のデバイスで分担する
  Runtime rt;
  SchedConfig sched;
};

// ---------------------------------------------------------------- 設定値の検査 (起動オプションと /api/control で共用)

const char* id_of(Kernel k) { return kKernelId[static_cast<int>(k)]; }
const char* id_of(Neighbor n) { return kNeighborId[static_cast<int>(n)]; }
const char* id_of(Policy p) { return kPolicyId[static_cast<int>(p)]; }

template <class Enum, std::size_t N>
Enum pick(const char* const (&names)[N], const std::string& what, const std::string& v) {
  std::string known;
  for (std::size_t k = 0; k < N; ++k) {
    if (v == names[k]) return static_cast<Enum>(k);
    known += std::string(k ? " " : "") + names[k];
  }
  throw Bad(what + " は次のどれかです: " + known);
}
// 使える GPU の数。0 なら why に理由が入る
int gpus(std::string* why = nullptr) {
#ifdef MLIP_CUDA
  static std::string reason;
  static const int n = gpu::count(&reason);
  if (why) *why = reason;
  return n;
#else
  if (why) *why = "このサーバは CUDA なしでビルドしてあります。make cuda で作った build/cuda/server を使ってください";
  return 0;
#endif
}
std::string gpu_name(int k) {
#ifdef MLIP_CUDA
  return gpu::describe(k).name;
#else
  return std::to_string(k);
#endif
}
bool kernel_available(Kernel k) {
  if (k == Kernel::CudaF32) return gpus() > 0;
#ifdef MLIP_HAS_FP16
  return true;
#else
  return k != Kernel::TableMixed && k != Kernel::TableF16;
#endif
}
Kernel pick_kernel(const std::string& v) {
  const Kernel k = pick<Kernel>(kKernelId, "kernel", v);
  std::string why;
  if (k == Kernel::CudaF32 && !gpus(&why)) throw Bad("GPU を使えません: " + why);
  if (!kernel_available(k)) throw Bad("この CPU では使えないカーネルです: " + v);
  return k;
}
double in_range(const std::string& what, double x, double lo, double hi) {
  if (x >= lo && x <= hi) return x;  // NaN はここを通らない
  throw Bad(what + " は " + Json().num(lo).s + " から " + Json().num(hi).s + " までの数で指定してください");
}
double cap_ms_of(double x) { return in_range("cap_ms", x, 0.01, 60000); }
Emulate emulate_of(double alpha_ms, double ns_per_edge) {
  return {in_range("alpha_ms", alpha_ms, 0, 10000), in_range("ns_per_edge", ns_per_edge, 0, 100000)};
}

// ---------------------------------------------------------------- 入力の検査

// 書式は正しい依頼が、計算してよい中身かどうか。だめなら理由を付けて Bad を投げる。
void check(const Request& r) {
  const System& s = r.sys;
  const std::size_t n = s.z.size();
  auto beyond = [](const std::vector<double>& v, double lim) {
    return std::any_of(v.begin(), v.end(), [=](double x) { return !(std::abs(x) <= lim); });  // NaN も引っかかる
  };
  if (n == 0) throw Bad("原子がありません");
  if (s.pos.size() != 3 * n) throw Bad("元素と座標の数が合いません (" + std::to_string(n) + " と " + std::to_string(s.pos.size() / 3) + ")");
  if (beyond(s.pos, kMaxCoord)) throw Bad("座標が有限の数でないか、大きすぎます (絶対値 1e5 A まで)");
  for (int d = 0; d < 3; ++d)
    if (!(s.box[d] >= 0 && s.box[d] <= kMaxCoord)) throw Bad("cell は 0 から 1e5 A までです");
  if (!box_ok(s, kCutoff + kSkin)) throw Bad("周期方向の cell が小さすぎます (カットオフ + 余裕 = 5.5 A 以上にしてください)");
  if (r.session.size() > 128 || r.name.size() > 128) throw Bad("session と name は 128 バイトまでです");
  if (!r.md) return;
  if (r.steps < 1) throw Bad("steps を指定してください");
  if (!r.vel.empty() && r.vel.size() != 3 * n) throw Bad("元素と速度の数が合いません");
  if (beyond(r.vel, 100)) throw Bad("速度が有限の数でないか、大きすぎます (絶対値 100 A/fs まで)");
  in_range("dt_fs", r.dt, 1e-6, 100);
  in_range("temperature_K", r.temperature, 0, 1e5);
  in_range("friction_per_fs", r.friction, 0, 10);
}

// 一辺 5 A の立方体に 64 個より多く詰まっていないか (常圧の金属なら 14 個ほど)。
// 全原子が 1 点に重なったような入力では辺が原子数の 2 乗になり、メモリを使い切ってしまう。
bool too_dense(const System& s) {
  constexpr int kLimit = 64;
  const int n = s.size();
  if (n <= kLimit) return false;
  thread_local std::vector<uint64_t> cell;
  cell.resize(n);
  for (int i = 0; i < n; ++i) {
    uint64_t key = 0;
    for (int d = 0; d < 3; ++d) key = key << 21 | static_cast<uint64_t>(std::floor(s.pos[3 * i + d] / 5.0) + (1 << 20));
    cell[i] = key;
  }
  std::sort(cell.begin(), cell.end());
  for (int i = kLimit; i < n; ++i)
    if (cell[i] == cell[i - kLimit]) return true;
  return false;
}

// 名前を付けずに来た系は組成式で呼ぶ (例: Cu54Au54)
std::string formula(const System& s) {
  int count[kSpecies] = {};
  for (uint8_t z : s.z) ++count[z];
  std::string f;
  for (int k = 0; k < kSpecies; ++k)
    if (count[k]) f += kElement[k] + (count[k] > 1 ? std::to_string(count[k]) : "");
  return f;
}

// ---------------------------------------------------------------- 系 1 つぶんの状態

enum Phase { kClient, kQueued, kRunning };

struct Session {
  int id = 0;                // スケジューラに渡す番号
  std::string key, name;     // クライアントが付けた識別子と、画面に出す名前

  // 計算の中身。submit() から deliver() までのあいだはデバイススレッドが触る
  Request req;               // 依頼の条件 (座標と速度は md に移してある)
  Reply out;
  std::string error;         // 空でなければ、理由としてこれを返す
  int status = 400;          // そのときの状態コード。依頼のせいでない失敗は 503
  uint64_t seed = 0;         // 初速度と、GPU 版の熱浴の乱数の種
  MdSession md;              // クライアントの座標系での状態と、使い回す近傍リスト。predict で使うのは s と nl だけ
  System at;                 // 近傍リストと同じ周期像に寄せた座標。推論に渡すのはこちら
  std::unique_ptr<Split> plan;  // 1 台に載らない系の切り分け方
  bool more = false;         // MD の次のステップがある
  int ran = 1, found = 0;    // このバッチで行った推論の回数 (GPU 版の MD では何歩か続けて進める) と、1 回あたりの辺の数
  std::vector<double> trace; // GPU 版の MD が書く、1 回ごとのポテンシャルと運動エネルギー
  int evals = 0;             // この依頼で行った推論の回数
  double share = 0;          // ran / バッチ件数 の合計。evals / share が平均バッチ件数になる

  // IO スレッドだけが触る
  HttpServer::Id conn = 0;   // 応答を待っている接続。切れたら 0
  bool busy = false, binary = false, f64 = true;

  // 依頼が終わるまでに、あと何回の推論が要るか。MD は最初の 1 回が初期構造の力なので、歩数より 1 回多い
  long left() const { return req.md ? static_cast<long>(req.steps) - static_cast<long>(md.step) + !md.has_force : 1; }

  // 両方が触るので mu_ で守る
  Phase phase = kClient;
  long steps = 0;            // これまでに終えた推論の回数
  int edges = 0;             // 直近の辺の数 (次のバッチの見積もりに使う)
  double t_in = 0, seen = 0; // キューに入った時刻、最後に動きがあった時刻
  std::vector<double> view;  // 画面に出す座標

  std::atomic<bool> cancel{false};  // 接続が切れた。MD は次のステップの境目でやめる
};

bool blown_up(Session& s) {
  const auto far = [](double x) { return !(std::abs(x) <= kMaxCoord); };
  if (std::none_of(s.md.s.pos.begin(), s.md.s.pos.end(), far)) return false;
  s.error = "MD が " + std::to_string(s.md.step + 1) + " ステップ目で発散しました。dt_fs を小さくするか、初期構造を見直してください";
  return true;
}

// 計算に渡す座標 s.at を用意する。クライアントが座標をどう折り返して送ってきても、リストを作ったときの座標 ref に
// 一番近い周期像を選べば、原子が実際に動いた距離だけで使い回せるかどうかを決められる。使い回せる見込みがなければ false
bool follow(Session& s, const std::vector<double>& ref) {
  const System& y = s.md.s;
  const bool same_cell = s.at.box == y.box && s.at.periodic == y.periodic;
  s.at = y;
  if (!same_cell || ref.size() != y.pos.size()) return false;
  for (int d = 0; d < 3; ++d) {
    if (!y.periodic[d]) continue;
    const double box = y.box[d];
    for (std::size_t i = d; i < y.pos.size(); i += 3) s.at.pos[i] -= box * std::nearbyint((s.at.pos[i] - ref[i]) / box);
  }
  return true;
}

// 計算に渡す座標を用意し、必要なら近傍リストを作り直す。
void prepare(Session& s, Neighbor mode) {
  NeighborList& nl = s.md.nl;
  s.ran = 1;
  if (blown_up(s)) return;
  if (follow(s, nl.ref_pos) && mode == Neighbor::Skin && nl.skin == kSkin && !needs_rebuild(s.at, nl)) return;
  nl.skin = -1;  // 作り終わるまでは使い回せない印
  wrap(s.at);
  if (too_dense(s.at)) {
    s.error = kTooDense;
    return;
  }
  if (mode == Neighbor::Brute) build_brute(s.at, kCutoff, 0, nl);
  else build_cells(s.at, kCutoff, mode == Neighbor::Skin ? kSkin : 0, nl);
  if (nl.edges() > kMaxEdges) {
    s.error = kTooManyEdges;
    nl.skin = -1;
  }
}

// 推論 1 回ぶんの後始末。MD に続きがあれば座標を次へ進めて true を返す。
bool advance(Session& s) {
  auto finite = [](double x) { return std::isfinite(x); };
  if (!finite(s.out.energy) || !std::all_of(s.out.force.begin(), s.out.force.end(), finite)) {
    s.error = kNotFinite;
    return false;
  }
  if (!s.req.md) return false;
  MdSession& m = s.md;
  m.end_step(s.out.energy);
  if (m.step > 0 && m.step % s.req.report_every == 0) {
    s.out.energies.push_back(m.energy);
    s.out.kinetic.push_back(m.kinetic());
  }
  if (m.step >= static_cast<uint64_t>(s.req.steps) || s.cancel) return false;
  m.begin_step();
  return true;
}

// ---------------------------------------------------------------- サーバ

struct BatchLog {
  uint64_t id = 0;
  int dev = 0, atoms = 0;
  int64_t edges = 0;
  double t0 = 0, t1 = 0, overhead = 0;
  std::vector<std::array<int, 3>> items;  // セッションの id, 原子数, 辺の数
};

// 起動してからの累積
struct Stats {
  double atom_steps = 0, busy_ms = 0, overhead_ms = 0;
  long requests = 0, batches = 0;  // requests は推論の件数。/v1/md は 1 ステップを 1 件と数える
  StageTimes stage;
};

class Server {
 public:
  Server(const Options& o, const Weights& w) : opt_(o), weights_(w), rt_(o.rt) {
    sched_.cfg = o.sched;
    sched_.cfg.devices = o.devices;
    reset_cost();
    http_.on_request = [this](Conn c, const HttpRequest& q) { route(c, q); };
    http_.on_close = [this](Conn c) { closed(c); };
  }
  bool listen() { return http_.listen(opt_.host, opt_.port); }
  int port() const { return http_.port(); }
  void wake() { http_.wake(); }

  // quit が立つまで動き続ける。呼んだスレッドがそのまま IO スレッドになる。
  void run(const volatile std::sig_atomic_t& quit) {
    std::vector<std::thread> devices;
    for (int d = 0; d < opt_.devices; ++d) devices.emplace_back([this, d] { device_loop(d); });
    double next_frame = 0;
    while (!quit) {
      http_.turn(watchers_.empty() ? 200 : next_frame - now());
      launch();
      deliver();
      if (const double t = now(); t >= next_frame) publish(t), next_frame = std::max(next_frame + kFrameMs, t + kFrameMs / 2);
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
    }
    work_cv_.notify_all(), stop_cv_.notify_all();
    for (auto& t : devices) t.join();
  }
  const Stats& stats() const { return stats_; }

 private:
  using Conn = HttpServer::Id;

  double now() const { return (now_us() - start_us_) * 1e-3; }  // 起動からの時刻 [ms]

  // ================================================================ ここから IO スレッド

  void route(Conn c, const HttpRequest& q) {
    const bool post = q.path.starts_with("/v1/") || q.path == "/api/control";
    if (post ? q.method != "POST" : q.method != "GET" && q.method != "HEAD") {
      const std::string need = post ? "POST" : "GET";
      return http_.reply(c, 405, kJsonType, error_json("このパスは " + need + " で呼んでください"), "Allow: " + need + "\r\n");
    }
    try {
      if (q.path == "/v1/predict" || q.path == "/v1/md") submit(c, q);
      else if (q.path == "/api/info") http_.reply(c, 200, kJsonType, info());
      else if (q.path == "/api/control") control(q.body), http_.reply(c, 200, kJsonType, info());
      else if (q.path == "/events") http_.stream(c, "text/event-stream"), watchers_[c] = 0;
      else send_file(c, q.path);
    } catch (const Bad& e) {
      http_.reply(c, 400, kJsonType, error_json(e.what()));
    } catch (const std::exception& e) {  // メモリ不足など。この依頼だけをあきらめて動き続ける
      http_.reply(c, 503, kJsonType, error_json(std::string("処理できませんでした: ") + e.what()));
    }
  }

  void submit(Conn c, const HttpRequest& q) {
    const bool md = q.path == "/v1/md", binary = q.type == kBinaryType;
    bool f64 = true;
    Request r = binary ? read_binary_request(q.body, md, f64) : read_json_request(q.body, md);
    check(r);
    if (r.sys.size() > most_atoms()) throw Bad("原子が多すぎます。このサーバが受け付けるのは " + std::to_string(most_atoms()) + " 原子までです");

    Session& s = session_for(c, r.session);
    const std::string name = r.name.empty() ? formula(r.sys) : r.name;
    MdSession& m = s.md;
    if (s.name != name || m.s.z != r.sys.z || m.s.box != r.sys.box || m.s.periodic != r.sys.periodic) layout_changed_ = true;
    s.name = name;
    s.conn = c, s.busy = true, s.binary = binary, s.f64 = f64;
    s.out = {}, s.error.clear(), s.status = 400, s.evals = 0, s.share = 0, s.cancel = false;
    if (m.s.box != r.sys.box || m.s.periodic != r.sys.periodic) m.nl.skin = -1;  // 箱が変われば、近傍リストは使い回せない
    m.s = std::move(r.sys);  // 同じ箱なら、前回の近傍リスト (m.nl) を使い回せるかもしれない
    s.view = m.s.pos;
    if (md) {
      m.dt = r.dt, m.temperature = r.temperature, m.gamma = r.friction;
      m.step = 0, m.has_force = false;
      // 種を省いた依頼には毎回違う種を使う。同じ乱数を使い回すと、別々のはずの系の揺らぎがそろってしまう。
      s.seed = r.seed ? r.seed : random_();
      m.init_velocities(static_cast<unsigned>(s.seed ^ s.seed >> 32));
      if (!r.vel.empty()) m.v = std::move(r.vel);
    } else {
      s.out.force.resize(m.s.pos.size());
    }
    s.req = std::move(r);
    waiting_[c] = &s;
    arrivals_.push_back(&s);
  }

  // session の指定がなければ接続ごとに 1 つ作る。
  // 同じ session がまだ計算中なら "名前#2" のように別の席を用意する。1 つの状態を 2 つの計算で取り合わないため。
  Session& session_for(Conn c, const std::string& wanted) {
    const std::string base = wanted.empty() ? "conn:" + std::to_string(c) : wanted;
    std::string key = base;
    for (int k = 2;; ++k) {
      const auto it = by_key_.find(key);
      if (it == by_key_.end()) break;
      if (!it->second->busy) return *it->second;
      key = base + "#" + std::to_string(k);
    }
    auto made = std::make_unique<Session>();
    Session& s = *made;
    s.id = ++last_session_;
    s.key = key;
    s.seen = now();
    by_key_[key] = &s;
    layout_changed_ = true;
    std::lock_guard<std::mutex> g(mu_);
    sessions_[s.id] = std::move(made);
    return s;
  }

  // この 1 周で届いた依頼をまとめてキューに入れる。1 件ずつ入れると、デバイスが最初の 1 件だけで走り出してしまう。
  void launch() {
    if (arrivals_.empty()) return;
    {
      std::lock_guard<std::mutex> g(mu_);
      const double t = now();
      for (Session* s : arrivals_) enqueue(*s, t);
    }
    arrivals_.clear();
    work_cv_.notify_all();
  }

  // 計算の終わった依頼を応答にする。文字列への変換は IO スレッドで行い、デバイスを待たせない。
  void deliver() {
    std::vector<Session*> done;
    {
      std::lock_guard<std::mutex> g(mu_);
      done.swap(finished_);
    }
    for (Session* s : done) {
      s->busy = false;
      if (!s->conn) continue;  // 待っている間に切断された
      waiting_.erase(s->conn);
      if (!s->error.empty()) {
        http_.reply(s->conn, s->status, kJsonType, error_json(s->error));
        continue;
      }
      const bool md = s->req.md;
      s->out.batch_size = s->evals / s->share;
      if (md) s->out.pos = s->md.s.pos, s->out.vel = s->md.v;
      if (s->binary) http_.reply(s->conn, 200, kBinaryType, write_binary_reply(s->out, md, s->f64));
      else http_.reply(s->conn, 200, kJsonType, write_json_reply(s->out, md));
    }
  }

  void closed(Conn c) {
    watchers_.erase(c);
    waiting_.erase(c);
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, s] : sessions_) {
      if (s->conn != c) continue;
      s->conn = 0, s->cancel = true;
      // 待っているだけの依頼は、受け取る人がいないので計算しない。スケジューラにも、もう戻ってこないと伝える。
      if (sched_.leave(id) || std::erase(wide_, s.get())) s->phase = kClient, s->busy = false;
    }
    work_cv_.notify_all();  // 大きい系のために集まっていたデバイスを、解散させるかもしれない
  }

  std::string info() const {
    const SchedConfig& q = sched_.cfg;
    Json j;
    j.open('{').key("name").str("mlip-serving-demo").key("simd").str(simd_name()).key("cores").num(std::thread::hardware_concurrency());
    j.key("devices").num(opt_.devices).key("lanes").num(opt_.lanes).key("max_atoms").num(most_atoms());
    j.key("kernel").str(id_of(rt_.kernel)).key("neighbor").str(id_of(rt_.neighbor));
    j.key("policy").str(id_of(q.policy)).key("max_count").num(q.max_count).key("cap_ms").num(q.cap_ms).key("emulate_gpu");
    if (rt_.emulate) j.open('{').key("alpha_ms").num(rt_.emulate->alpha_ms).key("ns_per_edge").num(rt_.emulate->ns_per_edge).close('}');
    else j.raw("null");
    j.key("gpus").open('[');
    for (int k = 0; k < gpus(); ++k) j.str(gpu_name(k));
    j.close(']').key("elements").open('[');
    for (const char* e : kElement) j.str(e);
    j.close(']').key("cutoff").num(kCutoff).key("kernels").open('[');  // 画面の選択肢に使えるように、この CPU で動くカーネルも返す
    for (std::size_t k = 0; k < std::size(kKernelId); ++k)
      if (kernel_available(static_cast<Kernel>(k))) j.str(kKernelId[k]);
    return j.close(']').close('}').s;
  }

  // 全項目を検査してから一度に反映する。1 つでもおかしければ何も変えない。
  void control(std::string_view body) {
    Runtime rt = rt_;
    SchedConfig q = sched_.cfg;
    JsonReader in(body);
    in.object([&](const std::string& k) {
      if (k == "policy") q.policy = pick<Policy>(kPolicyId, k, in.string());
      else if (k == "max_count") q.max_count = static_cast<int>(in.integer(k, 1, 100000));
      else if (k == "cap_ms") q.cap_ms = cap_ms_of(in.number());
      else if (k == "kernel") rt.kernel = pick_kernel(in.string());
      else if (k == "neighbor") rt.neighbor = pick<Neighbor>(kNeighborId, k, in.string());
      else if (k == "emulate_gpu") {
        rt.emulate.reset();
        if (in.null()) return;
        double a = -1, b = -1;
        in.object([&](const std::string& e) {
          if (e == "alpha_ms") a = in.number();
          else if (e == "ns_per_edge") b = in.number();
          else throw Bad("emulate_gpu に知らない項目があります");
        });
        rt.emulate = emulate_of(a, b);
      } else throw Bad("知らない設定です。使えるのは policy max_count cap_ms kernel neighbor emulate_gpu");
    });
    in.finish();
    {
      std::lock_guard<std::mutex> g(mu_);
      sched_.cfg = q;
      if (!(rt == rt_)) rt_ = rt, reset_cost();
    }
    work_cv_.notify_all();  // 方針が変われば、待たせていたバッチをすぐ出せることがある
  }

  // 画面のファイル、重み、計測結果を配る。読み出し専用。
  void send_file(Conn c, const std::string& path) {
    static constexpr std::pair<std::string_view, const char*> kMime[] = {
        {".html", "text/html; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"}, {".css", "text/css; charset=utf-8"},
        {".json", kJsonType},                  {".wasm", "application/wasm"},             {".svg", "image/svg+xml"},
        {".png", "image/png"},                 {".ico", "image/x-icon"},                  {".md", "text/plain; charset=utf-8"},
        {".txt", "text/plain; charset=utf-8"}};
    std::string real;
    if (path == "/model/weights.bin") real = opt_.model;
    else if (path.starts_with("/results/") && path.ends_with(".json") && path.find('/', 9) == std::string::npos) real = opt_.results + path.substr(8);
    else real = opt_.web + path + (path.back() == '/' ? "index.html" : "");
    // '.' で始まる名前を断れば、".." で上の階層へ抜ける経路も .git のような隠しファイルもまとめて防げる
    const bool odd = path.find("/.") != std::string::npos || path.find('\\') != std::string::npos || path.find('\0') != std::string::npos;
    std::error_code ec;
    if (odd || !std::filesystem::is_regular_file(real, ec)) return http_.reply(c, 404, kJsonType, error_json("見つかりません"));
    const char* type = "application/octet-stream";
    for (auto [ext, t] : kMime)
      if (real.ends_with(ext)) type = t;
    http_.reply(c, 200, type, slurp(real));
  }

  // ---- 画面への配信

  // 画面に送る 1 コマぶんの写し。ログと累積値が食い違わないように、1 回のロックの中でまとめて取る。
  struct Snapshot {
    double t = 0;
    std::vector<BatchLog> log;  // 前のコマからあとに終わったバッチ
    std::vector<double> lat;    // 前のコマからあとに終わった推論の待ち時間 [ms]
    std::vector<int16_t> pos;
    Json state, stats;
  };

  void publish(double t) {
    Snapshot p;
    p.t = t;
    {
      std::lock_guard<std::mutex> g(mu_);
      forget(t);
      p.log.swap(log_), p.lat.swap(lat_);  // 誰も見ていなくても、たまらないように捨てる
      if (watchers_.empty()) return;
      p.state.open('[');
      for (const auto& [id, s] : sessions_) {
        quantize(*s, p.pos);
        p.state.num(static_cast<int>(s->phase)).num(s->steps);
      }
      p.state.close(']');
      write_stats(p.stats);
    }
    if (layout_changed_) write_layout();
    const std::string frame = write_frame(p);
    for (auto& [c, rev] : watchers_) {
      if (http_.unsent(c) > kSlowWatcher) continue;
      if (rev != rev_) http_.send(c, layout_), rev = rev_;
      http_.send(c, frame);
    }
  }

  // 依頼が途絶えた系を捨てる。毎回つなぎ直すクライアントで増えすぎたときは、休んでいる系をすぐ捨てる。(mu_ の中で呼ぶ)
  void forget(double t) {
    const double limit = sessions_.size() > 512 ? 0 : kForgetMs;
    for (auto it = sessions_.begin(); it != sessions_.end();) {
      const Session& s = *it->second;
      if (s.busy || t - s.seen < limit) {
        ++it;
        continue;
      }
      by_key_.erase(s.key);
      it = sessions_.erase(it);
      layout_changed_ = true;
    }
  }

  void write_layout() {
    layout_changed_ = false;
    index_.clear();
    std::vector<uint8_t> species;
    Json j;
    j.open('{').key("rev").num(++rev_).key("sessions").open('[');
    for (const auto& [id, s] : sessions_) {
      const System& y = s->md.s;
      index_[id] = static_cast<int>(index_.size());
      species.insert(species.end(), y.z.begin(), y.z.end());
      j.open('{').key("id").str(s->key).key("name").str(s->name).key("n").num(y.size()).key("box").open('[');
      for (double b : y.box) j.num(b);
      j.close(']').key("pbc").open('[');
      for (bool p : y.periodic) j.num(p ? 1 : 0);
      j.close(']').close('}');
    }
    j.close(']').key("species").str(base64(species.data(), species.size())).close('}');
    layout_ = "event: layout\ndata: " + j.s + "\n\n";
  }

  void write_stats(Json& j) const {
    j.open('{').key("atom_steps").num(stats_.atom_steps).key("requests").num(stats_.requests).key("batches").num(stats_.batches);
    j.key("busy_ms").ms(stats_.busy_ms).key("overhead_ms").ms(stats_.overhead_ms).key("queued").num(sched_.queued() + wide_.size());
    j.key("alpha_ms").num(sched_.cost.alpha_ms).key("ns_per_edge").num(sched_.cost.ns_per_edge);
    j.key("gap_ms").ms(sched_.gap_ms()).key("groups").num(sched_.groups()).key("stage_us").open('{');
    for (int k = 0; k < kStageCount; ++k) j.key(kStageName[k]).ms(stats_.stage.us[k]);
    j.close('}').close('}');
  }

  std::string write_frame(const Snapshot& p) const {
    Json j;
    j.open('{').key("rev").num(rev_).key("now").ms(p.t).key("pos").str(base64(p.pos.data(), p.pos.size() * 2));
    j.key("state").raw(p.state.s).key("batches").open('[');
    for (const BatchLog& b : p.log) {
      j.open('{').key("id").num(b.id).key("dev").num(b.dev).key("t0").ms(b.t0).key("t1").ms(b.t1).key("overhead").ms(b.overhead);
      j.key("oom").num(0).key("atoms").num(b.atoms).key("edges").num(b.edges).key("items").open('[');
      for (const auto& [id, atoms, edges] : b.items)
        if (const auto it = index_.find(id); it != index_.end()) j.open('[').num(it->second).num(atoms).num(edges).close(']');
      j.close(']').close('}');
    }
    j.close(']').key("lat").open('[');
    for (double x : p.lat) j.ms(x);
    j.close(']').key("stats").raw(p.stats.s).close('}');
    return "event: frame\ndata: " + j.s + "\n\n";
  }

  // 座標を 1/64 A 単位の int16 に落とす (512 A まで表せる)。周期方向は箱の中へ折り返し、それ以外は重心を原点に置く。
  static void quantize(const Session& s, std::vector<int16_t>& out) {
    const std::size_t at = out.size(), n3 = s.view.size();
    out.resize(at + n3);
    for (std::size_t d = 0; d < 3; ++d) {
      const bool periodic = s.md.s.periodic[d];
      const double box = s.md.s.box[d];
      double center = 0;
      if (!periodic)
        for (std::size_t i = d; i < n3; i += 3) center += s.view[i];
      center *= 3.0 / static_cast<double>(n3);
      for (std::size_t i = d; i < n3; i += 3) {
        const double x = periodic ? s.view[i] - box * std::floor(s.view[i] / box) : s.view[i] - center;
        out[at + i] = static_cast<int16_t>(std::lrint(std::clamp(x * 64, -32768.0, 32767.0)));
      }
    }
  }

  // ================================================================ ここからデバイススレッド

  using Engines = std::map<Kernel, std::unique_ptr<Engine>>;  // 一度使ったカーネルは残し、切り替えがすぐ効くようにする
  Engine& engine_for(Engines& engines, Kernel k) {
    auto& e = engines[k];
    if (!e) e = make_engine(k, weights_);
    return *e;
  }

  void device_loop(int dev) {
    Gang gang(opt_.lanes);
    Engines engines;
#ifdef MLIP_CUDA
    Card card;
#endif
    std::vector<Session*> group;
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      if (!small_turn()) {
        together(lk, dev, engines, gang);
        continue;
      }
      Batch b;
      double wake_at = 0;
      if (!sched_.next(now(), b, wake_at)) {
        // まだ出せない。次の依頼が届くか、スケジューラの指定した時刻か、大きい系の番になるまで眠る。
        if (!wide_.empty()) wake_at = std::min(wake_at, small_until_);
        if (wake_at > 1e200) work_cv_.wait(lk);
        else work_cv_.wait_for(lk, milliseconds(wake_at - now()));
        continue;
      }
      ++small_busy_;
      if (sched_.queued()) work_cv_.notify_one();  // 残りは、空いているほかのデバイスに任せる
      const Runtime rt = rt_;
      BatchLog log;
      log.dev = dev;
      group.clear();
      for (const Job& j : b.jobs) {
        group.push_back(sessions_.at(j.session).get());
        group.back()->phase = kRunning;
      }
      lk.unlock();

      StageTimes stage;
#ifdef MLIP_CUDA
      if (rt.kernel == Kernel::CudaF32) {
        open_card(card, dev);  // 初回だけ何百 ms かかる。所要時間の見積もりに混ざらないように、時計を見る前に済ませる
        log.t0 = now();
        compute_gpu(group, card, log);
        stage.us[kNetwork] = (now() - log.t0) * 1e3;
      } else
#endif
      {
        Engine& engine = engine_for(engines, rt.kernel);
        log.t0 = now();
        compute(group, rt, engine, gang, log, stage);
      }
      log.t1 = now();

      lk.lock();
      --small_busy_;
      log.overhead = std::min(log.t1 - log.t0, rt.emulate ? rt.emulate->alpha_ms : sched_.cost.alpha_ms);
      if (log.edges > 0 && rt == rt_) sched_.cost.observe(static_cast<double>(log.edges), log.t1 - log.t0);  // 設定が変わる前の計測は混ぜない
      for (int k = 0; k < kStageCount; ++k) stats_.stage.us[k] += stage.us[k];
      settle(lk, group, log);
#ifdef MLIP_CUDA
      if (!card.dead.empty() && crew_ > 1) return --crew_, work_cv_.notify_all();  // 使えない GPU の係は、すぐ失敗してまた取りに来る。残すと、ほかの GPU のぶんまで断ってしまう
#endif
    }
  }

  // いまは小さい系の番か。大きい系を計算したら、次の同じ長さの時間は小さい系に回す。途中で依頼が途切れたら、そこで終わる。
  // (mu_ の中で呼ぶ)
  bool small_turn() const { return wide_.empty() || (now() < small_until_ && (sched_.queued() || small_busy_)); }

  // 1 台に載らない系を、全部のデバイスで分担する。全員がそろうのを待ち、cap_ms のあいだ進めたら番を譲る。(mu_ を持って呼ぶ)
  void together(std::unique_lock<std::mutex>& lk, int dev, Engines& engines, Gang& gang) {
    crowd_.push_back(dev);
    work_cv_.notify_all();  // 小さい系の依頼を待って眠っているデバイスも呼ぶ
    for (const uint64_t round = round_; round_ == round;) {
      if (stop_ || small_turn()) return void(std::erase(crowd_, dev));  // 終了か、小さい系が届いたか、頼んだ人がいなくなった
      if (static_cast<int>(crowd_.size()) >= crew_) muster();
      else work_cv_.wait(lk);
    }
    const int rank = static_cast<int>(std::find(big_.dev.begin(), big_.dev.end(), dev) - big_.dev.begin());
    Session& s = *big_.s;
    SplitTeam& team = *big_.team;
    lk.unlock();

    Engine& engine = engine_for(engines, big_.rt.kernel);
    BatchLog log;
    log.dev = dev, log.t0 = now();
    if (rank == 0) big_.go = ready(s);
    team.sync();
    while (big_.go) {  // go と系の状態を書くのは rank 0 だけ。ほかは sync のあとに読む
      const double t = now();
      const bool done = team.part(rank, *s.plan, engine, gang, s.at, (s.req.md ? s.md.f : s.out.force).data(), kMaxEdges);
      if (done) pretend(big_.rt, t, s.plan->zone(rank).nl.edges());
      if (rank == 0) {
        if (done) ++s.ran, s.out.energy = team.energy, s.more = advance(s);
        else s.error = kTooManyEdges;
        const double spent = now() - log.t0;
        big_.go = !stop_ && s.more && spent + spent / s.ran < big_.cap && ready(s);
      }
      team.sync();
    }
    log.t1 = now();
    const Zone& z = s.plan->zone(rank);
    log.atoms = z.own * s.ran, log.edges = static_cast<int64_t>(z.nl.edges()) * s.ran;
    log.items.push_back({s.id, z.own, z.nl.edges() * s.ran});
    if (big_.rt.emulate) log.overhead = std::min(log.t1 - log.t0, s.ran * big_.rt.emulate->alpha_ms);  // 固定費は 1 ステップごとにかかる
    if (rank == 0) {
      std::lock_guard<std::mutex> g(mu_);
      small_until_ = log.t1 + (log.t1 - log.t0);
    }
    team.sync();
    lk.lock();
    std::vector<Session*> mine;
    if (rank == 0) mine.push_back(&s);
    settle(lk, mine, log);
  }
  // 全員がそろった。最後に来たデバイスが次の系を取り出し、始まりを知らせる。(mu_ の中で呼ぶ)
  void muster() {
    ++round_;
    big_.dev = std::exchange(crowd_, {});
    big_.s = wide_.front(), wide_.pop_front();
    big_.rt = rt_, big_.cap = sched_.cfg.cap_ms;
    // 分担できるのは、パスの境目で行をやり取りできる融合版だけ。ほかを選んでいるときは表引き版を使う
    if (const Kernel k = rt_.kernel; k == Kernel::RefF64 || k == Kernel::RefF32 || k == Kernel::CudaF32) big_.rt.kernel = Kernel::TableF32;
    const int n = static_cast<int>(big_.dev.size());
    if (!big_.team || big_.team->devices() != n) big_.team = std::make_unique<SplitTeam>(n);
    Session& s = *big_.s;
    if (!s.plan || s.plan->zones() != n) s.plan = std::make_unique<Split>(n, Halo::Swap, Cut::Work, kSkin);
    s.phase = kRunning, s.ran = 0, s.found = 0, s.more = false;
    work_cv_.notify_all();
  }
  // 分担する系の座標を用意する。計算できなければ false
  static bool ready(Session& s) {
    s.more = false;
    if (blown_up(s)) return false;
    if (follow(s, s.plan->reference()) && !s.plan->stale(s.at)) return true;
    wrap(s.at);
    if (too_dense(s.at)) s.error = kTooDense;
    return s.error.empty();
  }

  // GPU のふり。計算は終わっているが、モデルの言う終了時刻まではデバイスを離さない
  void pretend(const Runtime& rt, double t0, int64_t edges) {
    if (!rt.emulate) return;
    const double until = t0 + rt.emulate->alpha_ms + rt.emulate->ns_per_edge * static_cast<double>(edges) * 1e-6;
    std::unique_lock<std::mutex> lk(mu_);
    stop_cv_.wait_for(lk, milliseconds(until - now()), [&] { return stop_.load(); });
  }

  // バッチ 1 つぶんの計算: 近傍リスト、推論、MD の積分。
  void compute(const std::vector<Session*>& group, const Runtime& rt, Engine& engine, Gang& gang, BatchLog& log, StageTimes& stage) {
    // 近傍リストと積分は系ごとに独立なので、手の空いたレーンから順に 1 系ずつ取っていく。
    auto each = [&](bool heavy, auto&& fn) {
      std::atomic<std::size_t> next{0};
      auto work = [&](int) {
        for (std::size_t k; (k = next.fetch_add(1)) < group.size();) fn(*group[k]);
      };
      if (heavy && group.size() > 1) gang.run(work);
      else work(0);  // レーンの足並みをそろえるのにも数 us かかる。軽い仕事なら 1 本で済ませるほうが速い
    };
    const double t = now_us();
    each(true, [&](Session& s) { prepare(s, rt.neighbor); });
    stage.us[kNeighbor] = now_us() - t;

    std::vector<EvalItem> items;
    for (Session* s : group) {
      if (!s->error.empty()) continue;
      items.push_back({&s->at, &s->md.nl, (s->req.md ? s->md.f : s->out.force).data(), 0});
      s->found = s->md.nl.edges();
      log.atoms += s->at.size(), log.edges += s->found;
      log.items.push_back({s->id, s->at.size(), s->found});
    }
    try {
      // 件数だけで組んだバッチには、大きな系がいくつも入ることがある。作業領域が膨らみすぎないように、辺の数で区切って評価する。
      for (std::size_t a = 0, b = 0; a < items.size(); a = b) {
        int64_t edges = 0;
        while (b < items.size() && (b == a || edges + items[b].nl->edges() <= kMaxEdges)) edges += items[b++].nl->edges();
        engine.eval(&items[a], static_cast<int>(b - a), gang, &stage);
      }
    } catch (const std::bad_alloc&) {
      for (Session* s : group) s->error = "メモリが足りません。系を小さくするか、同時に送る数を減らしてください";
    }
    std::size_t k = 0;
    for (Session* s : group)
      if (s->error.empty()) s->out.energy = items[k++].energy;
    const bool any_md = std::any_of(group.begin(), group.end(), [](const Session* s) { return s->req.md; });
    each(any_md, [](Session& s) { s.more = s.error.empty() && advance(s); });

    pretend(rt, log.t0, log.edges);
  }

#ifdef MLIP_CUDA
  struct Card {
    std::unique_ptr<gpu::Engine> engine;
    std::string dead;  // 空でなければ、GPU はもう使えない
    std::string told;  // 最後に端末へ書いた失敗の理由
  };
  void open_card(Card& card, int dev) {
    if (card.engine || !card.dead.empty()) return;
    static const gpu::Model model = gpu::make_model(weights_);
    try {
      card.engine = gpu::Engine::create(model, dev % gpus());
    } catch (const std::exception& e) {
      card.dead = std::string("GPU を使えません。サーバを起動し直してください (") + e.what() + ")";
    }
  }

  // GPU で行うバッチ 1 つぶんの計算。近傍探索も MD の積分も GPU の中で済むので、CPU がするのは座標の検査と折り返しだけ。
  // MD は 1 バッチに stride 歩まで続けて進め、その切れ目で系が出入りする。固定費を何歩かで割り勘にするため。
  void compute_gpu(const std::vector<Session*>& group, Card& card, BatchLog& log) {
    std::vector<gpu::Task> tasks;
    std::vector<Session*> who;
    for (Session* s : group) {
      MdSession& m = s->md;
      s->ran = 1, s->more = false;
      if (blown_up(*s)) continue;
      s->at = m.s;
      wrap(s->at);
      if (too_dense(s->at)) {
        s->error = kTooDense;
        continue;
      }
      gpu::Task t;
      t.n = m.s.size(), t.z = m.s.z.data(), t.pos = m.s.pos.data(), t.box = m.s.box, t.periodic = m.s.periodic;
      t.force = (s->req.md ? m.f : s->out.force).data();
      if (s->req.md) {
        s->ran = static_cast<int>(std::min<long>(opt_.stride, s->left()));
        s->trace.resize(2 * static_cast<std::size_t>(s->ran));
        t.vel = m.v.data(), t.fresh = !m.has_force, t.stop = s->ran == s->left(), t.steps = s->ran;
        t.dt = m.dt, t.temperature = m.temperature, t.gamma = m.gamma, t.seed = s->seed, t.step = m.step;
        t.energies = s->trace.data(), t.kinetics = t.energies + s->ran;
      }
      tasks.push_back(t), who.push_back(s);
    }
    std::string failed = card.dead;
    if (failed.empty()) try {
        for (std::size_t a = 0, b = 0; a < tasks.size(); a = b) {  // GPU のメモリを使い切らないように、原子の数で区切る
          int atoms = 0;
          while (b < tasks.size() && (b == a || atoms + tasks[b].n <= kGpuAtoms)) atoms += tasks[b++].n;
          card.engine->run(&tasks[a], static_cast<int>(b - a));
        }
      } catch (const std::bad_alloc&) {
        failed = "GPU のメモリが足りません。系を小さくするか、同時に送る数を減らしてください";
      } catch (const gpu::Lost& e) {
        failed = card.dead = std::string("GPU が止まりました。サーバを起動し直してください (") + e.what() + ")";
        card.engine.reset();
      } catch (const std::exception& e) {
        failed = e.what();
      }
    if (!failed.empty()) {
      if (failed != card.told) std::fprintf(stderr, "デバイス %d: %s\n", log.dev, failed.c_str()), card.told = failed;
      for (Session* s : who) s->error = failed, s->status = 503, s->ran = 0;
      return;
    }
    for (std::size_t i = 0; i < who.size(); ++i) {
      Session& s = *who[i];
      const gpu::Task& t = tasks[i];
      s.found = t.edges, s.out.energy = t.energy;
      log.atoms += t.n * s.ran, log.edges += static_cast<int64_t>(t.edges) * s.ran;
      log.items.push_back({s.id, t.n, t.edges * s.ran});
      if (!std::isfinite(t.energy) || !std::all_of(t.force, t.force + 3 * static_cast<std::size_t>(t.n), [](double x) { return std::isfinite(x); })) {
        s.error = kNotFinite;
        continue;
      }
      if (!s.req.md) continue;
      MdSession& m = s.md;
      if (t.blown) {
        s.error = "MD が " + std::to_string(m.step + 1) + " ステップ目のあたりで発散しました。dt_fs を小さくするか、初期構造を見直してください";
        continue;
      }
      for (int k = 0; k < s.ran; ++k) {
        const uint64_t done = m.step + k + !t.fresh;  // この回で終わったステップの番号
        if (done > 0 && done % s.req.report_every == 0) s.out.energies.push_back(t.energies[k]), s.out.kinetic.push_back(t.kinetics[k]);
      }
      m.step += s.ran - t.fresh, m.has_force = true, m.energy = t.energy;
      s.more = !t.stop && !s.cancel;
    }
  }
#endif

  // 結果を記録し、終わった依頼は IO スレッドへ、続きのある MD はすぐキューへ戻す。(mu_ を持って呼ぶ)
  // MD の系がステップの境目ごとに並び直すので、走っている集団に新しい系が途中から加わり、終わった系は抜けていく。
  void settle(std::unique_lock<std::mutex>& lk, const std::vector<Session*>& group, BatchLog& log) {
    const double took = log.t1 - log.t0;
    const bool was_empty = finished_.empty();
    log.id = ++last_batch_;
    for (const Session* s : group) stats_.requests += s->ran;
    stats_.atom_steps += log.atoms, stats_.batches += !group.empty();
    stats_.busy_ms += took, stats_.overhead_ms += log.overhead;

    for (Session* s : group) {
      const double queued = log.t0 - s->t_in;
      s->out.queue_ms += queued, s->out.compute_ms += took;
      s->share += static_cast<double>(s->ran) / static_cast<double>(group.size()), s->evals += s->ran;
      s->edges = s->found, s->seen = log.t1, s->steps += s->ran;
      lat_.push_back((queued + took) / std::max(1, s->ran));
      sched_.replied(s->id, log.t1);
      if (s->more) {
        s->view = s->md.s.pos;
        enqueue(*s, log.t1);
      } else {
        s->phase = kClient;
        finished_.push_back(s);
      }
    }
    log_.push_back(std::move(log));
    if (!was_empty || finished_.empty()) return;
    lk.unlock();
    http_.wake();
    lk.lock();
  }

  // ================================================================ 両方から、mu_ の中で呼ぶ

  // 受け付ける系の大きさ。GPU 版は、まだ 1 つの系を何台かに分けられない
  int most_atoms() const { return rt_.kernel == Kernel::CudaF32 ? opt_.split : std::min(kMaxAtoms, opt_.split * opt_.devices); }

  void enqueue(Session& s, double t) {
    const int atoms = s.md.s.size();
    const bool known = s.edges > 0 && s.at.size() == atoms;
    const int runs = rt_.kernel == Kernel::CudaF32 ? static_cast<int>(std::min<long>(opt_.stride, s.left())) : 1;
    if (atoms > opt_.split) {
      sched_.leave(s.id);  // 前は小さい系を送ってきていたかもしれない。スケジューラには、もう待たなくていいと伝える
      wide_.push_back(&s);
      work_cv_.notify_all();  // 眠っているデバイスも全員起こす
    } else {
      sched_.push({++last_job_, s.id, atoms, (known ? s.edges : 60 * atoms) * runs, t});
    }
    s.phase = kQueued;
    s.t_in = s.seen = t;
  }

  // 所要時間の見積もりを白紙に戻す。GPU のふりをするときは答えが分かっているので、それを初期値にする。
  void reset_cost() {
    sched_.cost = CostModel{};
    if (rt_.emulate) sched_.cost.alpha_ms = rt_.emulate->alpha_ms, sched_.cost.ns_per_edge = rt_.emulate->ns_per_edge;
    sched_.cfg.mem_edges = static_cast<int64_t>(kMaxEdges) * (rt_.kernel == Kernel::CudaF32 ? opt_.stride : 1);  // GPU 版の依頼は、辺の数 x 歩数で数える
  }

  static std::chrono::duration<double, std::milli> milliseconds(double x) { return std::chrono::duration<double, std::milli>(x); }

  const Options opt_;
  const Weights& weights_;
  const double start_us_ = now_us();
  HttpServer http_;

  // IO スレッドだけが触る
  std::unordered_map<std::string, Session*> by_key_;
  std::unordered_map<Conn, Session*> waiting_;    // 応答待ちの接続
  std::vector<Session*> arrivals_;                // この 1 周で届いた依頼
  std::unordered_map<Conn, uint64_t> watchers_;   // 画面の接続と、最後に送った layout の版
  std::unordered_map<int, int> index_;            // セッションの id から layout での順番へ
  bool layout_changed_ = true;
  uint64_t rev_ = 0;
  std::string layout_;
  int last_session_ = 0;
  std::random_device random_;

  // mu_ で守る。rt_ と sched_.cfg と sessions_ の構成を書き換えるのは IO スレッドだけなので、IO スレッドはロックなしで読んでよい
  std::mutex mu_;
  std::condition_variable work_cv_, stop_cv_;
  int crew_ = opt_.devices;  // 残っているデバイススレッドの数
  // 1 台に載らない系の分担
  std::deque<Session*> wide_;  // 待っている系
  std::vector<int> crowd_;     // 集まってきたデバイス
  uint64_t round_ = 0;         // 分担を始めた回数
  int small_busy_ = 0;         // 小さい系を計算しているデバイスの数
  double small_until_ = 0;     // この時刻まで、小さい系の番
  struct {
    Session* s = nullptr;
    std::vector<int> dev;
    Runtime rt;
    double cap = 0;
    bool go = false;  // まだ続ける
    std::unique_ptr<SplitTeam> team;
  } big_;                      // いまの分担。全員がそろったときに決める
  std::atomic<bool> stop_{false};  // together は、ロックなしでも読む
  Runtime rt_;
  Scheduler sched_;
  std::map<int, std::unique_ptr<Session>> sessions_;  // id (作った順) に並べ、画面での並びを安定させる
  std::vector<Session*> finished_;
  std::vector<BatchLog> log_;
  std::vector<double> lat_;
  Stats stats_;
  uint64_t last_batch_ = 0, last_job_ = 0;
};

// ---------------------------------------------------------------- 起動

constexpr const char* kUsage =
    "使い方: server [オプション]\n"
    "  --host 127.0.0.1     待ち受けるアドレス。ほかの機械からも使うなら 0.0.0.0\n"
    "  --port 8080          0 なら空いている番号を使う\n"
    "  --devices 1          デバイス (GPU の役) の台数\n"
    "  --lanes 3            1 台あたりのスレッド数 (CPU 版)\n"
    "  --gpu-steps 10       cuda-f32 の /v1/md で、1 バッチに続けて進める歩数\n"
    "  --split 20000        1 台で受け持つ原子の上限 (30000 まで)。超える系は、全部のデバイスで分担する\n"
    "  --policy cost        バッチの組み方: fifo count cost\n"
    "  --count 8            count のときの最大件数\n"
    "  --cap-ms 20          cost のときの 1 バッチの計算時間の上限 [ms]。1 台に載らない系を続けて進める時間も、これで決まる\n"
    "  --kernel table-f32   ref-f64 ref-f32 simd-f32 table-f64 table-f32 table-mixed table-f16 cuda-f32\n"
    "  --neighbor skin      近傍リスト: skin (使い回す) cells (毎回作る) brute (総当たり)\n"
    "  --emulate-gpu a,b    1 バッチに a ms + 辺の数 x b ns かかる GPU のふりをする\n"
    "  --model model/weights.bin  --web web  --results results\n";

double number_of(const std::string& key, const std::string& v) {
  char* end = nullptr;
  const double x = std::strtod(v.c_str(), &end);
  if (v.empty() || *end) throw Bad(key + " には数が必要です: " + v);
  return x;
}

Options parse_options(int argc, char** argv) {
  Options o;
  o.sched.cap_ms = 20;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--help" || k == "-h") std::fputs(kUsage, stdout), std::exit(0);
    if (i + 1 >= argc) throw Bad(k + " の値がありません\n\n" + kUsage);
    const std::string v = argv[++i];
    auto whole = [&](int lo, int hi) {
      const double x = in_range(k, number_of(k, v), lo, hi);
      if (x != std::floor(x)) throw Bad(k + " は整数で指定してください: " + v);
      return static_cast<int>(x);
    };
    if (k == "--host") o.host = v;
    else if (k == "--port") o.port = whole(0, 65535);
    else if (k == "--devices") o.devices = whole(1, 64);
    else if (k == "--lanes") o.lanes = whole(1, 256);
    else if (k == "--gpu-steps") o.stride = whole(1, 100);
    else if (k == "--split") o.split = whole(1, kMaxSplit);
    else if (k == "--policy") o.sched.policy = pick<Policy>(kPolicyId, k, v);
    else if (k == "--count") o.sched.max_count = whole(1, 100000);
    else if (k == "--cap-ms") o.sched.cap_ms = cap_ms_of(number_of(k, v));
    else if (k == "--kernel") o.rt.kernel = pick_kernel(v);
    else if (k == "--neighbor") o.rt.neighbor = pick<Neighbor>(kNeighborId, k, v);
    else if (k == "--model") o.model = v;
    else if (k == "--web") o.web = v;
    else if (k == "--results") o.results = v;
    else if (k == "--emulate-gpu") {
      const std::size_t at = v.find(',');
      if (at == std::string::npos) throw Bad(k + " には固定費 [ms] と 1 辺あたりの時間 [ns] をコンマでつないで渡してください (例: 10,600)");
      o.rt.emulate = emulate_of(number_of(k, v.substr(0, at)), number_of(k, v.substr(at + 1)));
    } else throw Bad("知らないオプションです: " + k + "\n\n" + kUsage);
  }
  return o;
}

volatile std::sig_atomic_t g_quit = 0;
Server* g_server = nullptr;

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Options o;
  try {
    o = parse_options(argc, argv);
  } catch (const Bad& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
  static Weights weights;
  if (!load_weights(o.model, weights)) return 1;
  Server server(o, weights);
  if (!server.listen()) {
    std::fprintf(stderr, "%s:%d で待ち受けられません: %s\n", o.host.c_str(), o.port, std::strerror(errno));
    return 1;
  }
  g_server = &server;
  for (int sig : {SIGINT, SIGTERM})
    std::signal(sig, [](int) { g_quit = 1, g_server->wake(); });
  std::signal(SIGPIPE, SIG_IGN);  // 相手が先に閉じた接続へ書いても落ちないように

  if (o.host == "0.0.0.0") std::printf("推論サーバ http://localhost:%d/ (ほかのマシンからは、localhost をこのマシンの名前か IP アドレスに変える)\n", server.port());
  else std::printf("推論サーバ http://%s:%d/\n", o.host.c_str(), server.port());
  std::printf("  デバイス %d 台 x %d レーン (%s), カーネル %s, 近傍リスト %s, バッチ %s\n", o.devices, o.lanes, simd_name(),
              id_of(o.rt.kernel), id_of(o.rt.neighbor), id_of(o.sched.policy));
  for (int k = 0; k < gpus(); ++k) std::printf("  GPU %d: %s\n", k, gpu_name(k).c_str());
  if (o.rt.emulate) std::printf("  GPU のふり: 1 バッチ %g ms + 1 辺 %g ns\n", o.rt.emulate->alpha_ms, o.rt.emulate->ns_per_edge);
  server.run(g_quit);

  const Stats& s = server.stats();
  const double mean = s.batches ? static_cast<double>(s.requests) / static_cast<double>(s.batches) : 0;
  std::printf("終了しました。推論 %ld 回, バッチ %ld 個 (1 個に平均 %.1f 回ぶん)\n", s.requests, s.batches, mean);
  return 0;
}
