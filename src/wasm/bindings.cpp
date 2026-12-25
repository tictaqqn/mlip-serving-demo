// ブラウザ用の入り口。スケジューラ、シミュレータ、推論エンジンはネイティブ版と同じソースを使う。
#include <algorithm>
#include <memory>

#include "../core/split.hpp"
#include "../serve/sim.hpp"

// 単一スレッドで終了処理もしないので、thread_local のデストラクタ登録は何もしなくてよい
extern "C" int __cxa_thread_atexit(void (*)(void*), void*, void*) { return 0; }

using namespace mlip;

#define API extern "C" __attribute__((visibility("default"), used))

namespace {
Weights g_w;
std::unique_ptr<Engine> g_engine;

struct Slot {
  std::unique_ptr<SimPanel> sim;
  std::vector<int> begin;       // 系ごとの原子の開始位置
  std::vector<uint8_t> species;
  std::vector<float> pos;       // 箱に折り返した座標
  std::vector<float> box;       // [Lx Ly Lz px py pz] x 系
  std::vector<int> state;       // [phase, steps] x 系
  std::vector<double> batches;  // [id, dev, t0, t1, overhead, oom, atoms, edges, item_begin, item_count] x バッチ
  std::vector<int> items;       // [session, atoms, edges] x 依頼
  std::vector<float> lat;
  double stats[12] = {};
  std::string names;
};
Slot g_slot[2];

SimConfig g_cfg[2];

void refresh_positions(Slot& s) {
  auto& ts = s.sim->tenants();
  for (std::size_t k = 0; k < ts.size(); ++k) {
    const System& y = ts[k].md.s;
    float* p = &s.pos[3 * s.begin[k]];
    for (int i = 0; i < y.size(); ++i)
      for (int d = 0; d < 3; ++d) p[3 * i + d] = static_cast<float>(y.pos[3 * i + d]);
    s.state[2 * k] = static_cast<int>(s.sim->phase(static_cast<int>(k)));
    s.state[2 * k + 1] = static_cast<int>(s.sim->steps(static_cast<int>(k)));
  }
}
}  // namespace

API void* wasm_alloc(int n) { return std::malloc(n); }
API void wasm_free(void* p) { std::free(p); }

API int init(const void* weights, int size, int intervals) {
  if (!parse_weights(weights, size, g_w)) return 0;
  g_engine = make_engine(Kernel::TableF32, g_w, intervals);
  return 1;
}

// policy: 0 = 1 件ずつ, 1 = 件数, 2 = 計算量
API void configure(int slot, int policy, int max_count, double cap_ms, int resident, int devices, double alpha_ms, double ns_per_edge,
                   double mem_edges, double gap_ms) {
  SimConfig& c = g_cfg[slot];
  c.sched.policy = static_cast<Policy>(policy);
  c.sched.max_count = max_count;
  c.sched.cap_ms = cap_ms;
  c.resident = resident != 0;
  c.devices = devices;
  c.alpha_ms = alpha_ms;
  c.ns_per_edge = ns_per_edge;
  c.mem_edges = static_cast<int64_t>(mem_edges);
  c.rtt_ms = gap_ms;  // 応答から次の依頼までの間隔。通信の往復と、利用者の手元の処理をまとめたもの
  c.client_ms = 0;
  c.jitter = 0.1;     // ぴったり同じ間隔だと全員の足並みがそろい、実際には起きない状態が固定される
  c.spread_ms = 100;
  if (g_slot[slot].sim) g_slot[slot].sim->configure(c);
}

// 利用者を作り直す。戻り値は総原子数。
API int reset(int slot, int mix, int sessions, int seed) {
  Slot& s = g_slot[slot];
  s = Slot{};
  s.sim = std::make_unique<SimPanel>(make_workload(static_cast<Mix>(mix), sessions, seed), g_cfg[slot], g_engine.get());
  int n = 0;
  for (auto& t : s.sim->tenants()) {
    s.begin.push_back(n);
    n += t.md.s.size();
    s.species.insert(s.species.end(), t.md.s.z.begin(), t.md.s.z.end());
    for (int d = 0; d < 3; ++d) s.box.push_back(static_cast<float>(t.md.s.box[d]));
    for (int d = 0; d < 3; ++d) s.box.push_back(t.md.s.periodic[d] ? 1.f : 0.f);
    s.names += t.name;
    s.names += '\n';
  }
  s.begin.push_back(n);
  s.pos.resize(3 * n);
  s.state.resize(2 * sessions);
  refresh_positions(s);
  return n;
}

// 仮想時刻 until [ms] まで進める。計算に wall_ms 以上かかりそうなら途中で戻る。
API double advance(int slot, double until, double wall_ms) {
  Slot& s = g_slot[slot];
  const double t = s.sim->advance(until, wall_ms * 1000);
  s.batches.clear();
  s.items.clear();
  for (const BatchRecord& b : s.sim->take_started()) {
    const double rec[10] = {double(b.id), double(b.device), b.t0, b.t1, b.overhead_ms, b.oom ? 1.0 : 0.0, double(b.atoms), double(b.edges), double(s.items.size() / 3), double(b.jobs.size())};
    s.batches.insert(s.batches.end(), rec, rec + 10);
    for (const Job& j : b.jobs) s.items.insert(s.items.end(), {j.session, j.atoms, j.edges});
  }
  s.lat = s.sim->take_latencies();
  refresh_positions(s);
  const Scheduler& q = s.sim->scheduler();
  const double st[12] = {t, s.sim->atom_steps, double(s.sim->requests), double(s.sim->batches), double(s.sim->ooms), s.sim->busy_ms, s.sim->overhead_ms,
                         double(s.sim->queued()), q.cost.alpha_ms, q.cost.ns_per_edge, q.gap_ms(), double(q.groups())};
  std::copy(st, st + 12, s.stats);
  return t;
}

API int session_count(int k) { return static_cast<int>(g_slot[k].begin.size()) - 1; }
API const int* session_begin(int k) { return g_slot[k].begin.data(); }
API const uint8_t* species(int k) { return g_slot[k].species.data(); }
API const float* positions(int k) { return g_slot[k].pos.data(); }
API const float* boxes(int k) { return g_slot[k].box.data(); }
API const int* states(int k) { return g_slot[k].state.data(); }
API int batch_count(int k) { return static_cast<int>(g_slot[k].batches.size() / 10); }
API const double* batch_data(int k) { return g_slot[k].batches.data(); }
API const int* item_data(int k) { return g_slot[k].items.data(); }
API int latency_count(int k) { return static_cast<int>(g_slot[k].lat.size()); }
API const float* latency_data(int k) { return g_slot[k].lat.data(); }
API const double* stats(int k) { return g_slot[k].stats; }
API const char* names(int k) { return g_slot[k].names.c_str(); }

// この端末の CPU での推論速度 [us/原子]。kernel は Kernel の番号、系は Cu の FCC 結晶 (cells^3 x 4 原子)。
API double bench(int kernel, int cells, double min_ms) {
  auto en = make_engine(static_cast<Kernel>(kernel), g_w);
  if (!en) return -1;
  std::mt19937 rng(1);
  std::normal_distribution<double> g(0, 0.08);
  System y = fcc_bulk(cells, cells, cells, kLattice[1]);
  for (auto& z : y.z) z = 1;
  for (double& x : y.pos) x += g(rng);
  wrap(y);
  NeighborList nl;
  build_cells(y, kCutoff, 0.5, nl);
  std::vector<double> f(y.pos.size());
  EvalItem it{&y, &nl, f.data(), 0};
  Gang one(1);
  en->eval(&it, 1, one, nullptr);
  // ブラウザの時計は粗い (Safari は 1 ms 刻み)。1 回ずつ測ると刻みに丸められるので、50 ms 以上かかる回数をまとめて測る
  double best = 1e300;
  int reps = 1;
  const double t0 = now_us();
  do {
    const double a = now_us();
    for (int r = 0; r < reps; ++r) en->eval(&it, 1, one, nullptr);
    const double d = now_us() - a;
    if (d < 50e3) reps *= 2;
    else best = std::min(best, d / reps);
  } while (best > 1e299 || now_us() - t0 < min_ms * 1000);
  return best / y.size();
}

// WebGPU 版に渡す重みと表を 1 本の float32 配列に詰める。並びは web/gpu.js と一致させること。
//   x0[S][F] h0[S][F] | G0[S][F] U1_0[F][H] c0[H] U2_0[H][F] | V1[F][F] | G1[S][F] U1_1[F][H] c1[H] U2_1[H][F]
//   | R[F][H] r[H] w[H] e0[S] | 表 [L][knots+1][2F] (各行は y[F], D[F]。D = h ds/du, u = r^2)
API int gpu_blob(int intervals, float* out, double* meta) {
  std::vector<float> v;
  auto put = [&](const auto& a) {
    using Q = std::remove_all_extents_t<std::remove_reference_t<decltype(a)>>;
    const Q* q = reinterpret_cast<const Q*>(&a);
    for (std::size_t i = 0; i < sizeof a / sizeof(Q); ++i) v.push_back(static_cast<float>(q[i]));
  };
  double x0[kSpecies][F] = {};
  for (int z = 0; z < kSpecies; ++z)
    for (int f = 0; f < F; ++f)
      for (int k = 0; k < F; ++k) x0[z][f] += g_w.emb[z][k] * g_w.layer[0].V[k][f];
  put(x0), put(g_w.emb);
  put(g_w.layer[0].G), put(g_w.layer[0].U1), put(g_w.layer[0].c), put(g_w.layer[0].U2);
  put(g_w.layer[1].V);
  put(g_w.layer[1].G), put(g_w.layer[1].U1), put(g_w.layer[1].c), put(g_w.layer[1].U2);
  put(g_w.R), put(g_w.r), put(g_w.w), put(g_w.e0);
  const std::size_t head = v.size();
  FilterTable<float> t;
  t.build(g_w, intervals);
  for (int l = 0; l < L; ++l) v.insert(v.end(), t.row[l].begin(), t.row[l].end());
  if (out) std::copy(v.begin(), v.end(), out);
  if (meta) meta[0] = double(head), meta[1] = t.knots, meta[2] = t.inv_h, meta[3] = FilterTable<float>::kUMin, meta[4] = kCutoff;
  return static_cast<int>(v.size());
}

// ---- 大きい系の分割。1 スレッドで全区画を順に計算し、所要時間だけを画面側で「同時に動いたら」と計算し直す
namespace {
struct Big {
  MdSession md;
  std::unique_ptr<Split> plan;
  std::vector<float> pos;        // 原子の座標
  std::vector<uint8_t> meta;     // [受け持つ区画, 境目の原子か] x 原子
  std::vector<float> copies;     // [写しの座標 (借りている区画から見た場所) 3, 持ち主の座標 3] x 写し
  std::vector<uint8_t> about;    // [持ち主, 借りている区画] x 写し
  std::vector<double> zones;     // [境目の原子, 自分の原子, + 内側の写し, 全部, それぞれの辺の数 4, 箱の下端 3, 上端 3] x 区画
  std::vector<int> links;        // [借りている区画, 持ち主, 写しの数] x まとまり
};
std::unique_ptr<Big> g_big;

void show(Big& b) {
  const System& s = b.md.s;
  const Split& p = *b.plan;
  b.pos.assign(s.pos.begin(), s.pos.end());
  b.meta.assign(2 * b.pos.size() / 3, 0);
  b.copies.clear(), b.about.clear(), b.zones.clear(), b.links.clear();
  for (int k = 0; k < p.zones(); ++k) {
    const Zone& z = p.zone(k);
    for (int i = 0; i < z.own; ++i) b.meta[2 * z.id[i]] = static_cast<uint8_t>(k), b.meta[2 * z.id[i] + 1] = i < z.early;
    const int upto[] = {z.early, z.own, z.inner, z.sys.size()};
    b.zones.insert(b.zones.end(), upto, upto + 4);
    for (int i : upto) b.zones.push_back(z.nl.begin[i]);
    b.zones.insert(b.zones.end(), z.lo.begin(), z.lo.end()), b.zones.insert(b.zones.end(), z.hi.begin(), z.hi.end());
    for (const Zone::Part& q : z.from) {
      b.links.insert(b.links.end(), {k, q.zone, q.end - q.begin});
      for (int i = q.begin; i < q.end; ++i) {
        b.copies.insert(b.copies.end(), &z.sys.pos[3 * i], &z.sys.pos[3 * i] + 3), b.copies.insert(b.copies.end(), &b.pos[3 * z.id[i]], &b.pos[3 * z.id[i]] + 3);
        b.about.insert(b.about.end(), {static_cast<uint8_t>(q.zone), static_cast<uint8_t>(k)});
      }
    }
  }
}
}  // namespace

// scene: 0 = 銅の結晶, 1 = 銅の表面の隅に金の粒子。戻り値は原子数
API int big_reset(int scene) {
  g_big = std::make_unique<Big>();
  MdSession& m = g_big->md;
  if (scene == 0) {
    m.s = fcc_bulk(16, 16, 16, kLattice[1] * 1.01);
    for (auto& z : m.s.z) z = 1;
  } else {
    m.s = deposit(28, 6, 4500, 1, 5);
  }
  m.temperature = 600, m.gamma = 0.01;
  m.init_velocities(1);
  return m.s.size();
}
API void big_split(int zones, int halo, int cut) { g_big->plan = std::make_unique<Split>(zones, static_cast<Halo>(halo), static_cast<Cut>(cut)); }
API void big_step(int steps) {
  Big& b = *g_big;
  for (int k = 0; k < steps; ++k) {
    b.md.begin_step();
    b.md.end_step(b.plan->eval(*g_engine, b.md.s, b.md.f.data()));
  }
  show(b);
}
// いまの構造の力を、分割しない計算と比べる。戻り値は一番大きい差 [eV/A]
API double big_check() {
  Big& b = *g_big;
  System s = b.md.s;
  std::vector<double> f(s.pos.size()), g(s.pos.size());
  Split whole(1);
  b.plan->eval(*g_engine, s, f.data()), whole.eval(*g_engine, s, g.data());
  double worst = 0;
  for (std::size_t i = 0; i < f.size(); ++i) worst = std::max(worst, std::abs(f[i] - g[i]));
  return worst;
}
API int big_cuts() { return g_big->plan->cuts(); }
API const float* big_pos() { return g_big->pos.data(); }
API const uint8_t* big_meta() { return g_big->meta.data(); }
API int big_copy_count() { return static_cast<int>(g_big->about.size() / 2); }
API const float* big_copies() { return g_big->copies.data(); }
API const uint8_t* big_about() { return g_big->about.data(); }
API const double* big_zones() { return g_big->zones.data(); }
API int big_link_count() { return static_cast<int>(g_big->links.size() / 3); }
API const int* big_links() { return g_big->links.data(); }

// 検証用: 1 系を評価してエネルギーを返す。力は f に書く。
API double evaluate(int kernel, int n, const double* pos, const uint8_t* z, const double* box, const int* periodic, double* f) {
  auto en = make_engine(static_cast<Kernel>(kernel), g_w);
  System y;
  y.pos.assign(pos, pos + 3 * n);
  y.z.assign(z, z + n);
  for (int d = 0; d < 3; ++d) y.box[d] = box[d], y.periodic[d] = periodic[d] != 0;
  wrap(y);
  NeighborList nl;
  build_cells(y, kCutoff, 0.5, nl);
  EvalItem it{&y, &nl, f, 0};
  Gang one(1);
  en->eval(&it, 1, one, nullptr);
  return it.energy;
}
