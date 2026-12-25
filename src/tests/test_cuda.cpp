// CUDA 版の検証。実 GPU でも、CPU 上のエミュレーションでも、同じ検査を流す。
//  1. JAX (FP64) の自動微分と一致するか
//  2. CPU 版 (同じ表、FP32) と一致するか。近傍の数は総当たりと同じか
//  3. 何と一緒に計算しても 1 ビットも変わらないか。何度やっても同じか
//  4. MD: CPU 版の軌跡と合うか、まとめ方によらないか、エネルギーが保存するか、熱浴が温度を守るか
//  5. 端の場合: 重なった原子、密な系、1 原子、空
// 使い方: test_cuda [model のフォルダ] [GPU の番号] [流す節の番号 (例: 124)]
#include <cstdlib>
#include <numeric>
#include <random>

#include "../core/engine.hpp"
#include "../core/io.hpp"
#include "../core/structures.hpp"
#include "../cuda/model.hpp"
#include "../serve/workload.hpp"
#include "cases.hpp"

using namespace mlip;

// 系 1 つと、その計算結果の置き場
struct Work {
  System s;
  std::vector<double> f, v;
  double e = 0;
  int edges = 0;
  bool blown = false;
  std::vector<double> es, ks;

  explicit Work(System a) : s(std::move(a)), f(3 * s.z.size()) { wrap(s); }
  gpu::Task task() {
    gpu::Task t;
    t.n = s.size(), t.z = s.z.data(), t.pos = s.pos.data(), t.box = s.box, t.periodic = s.periodic, t.force = f.data();
    return t;
  }
};
static void eval(gpu::Engine& en, std::vector<Work*> w) {
  std::vector<gpu::Task> t;
  for (Work* x : w) t.push_back(x->task());
  en.run(t.data(), static_cast<int>(t.size()));
  for (std::size_t k = 0; k < w.size(); ++k) w[k]->e = t[k].energy, w[k]->edges = t[k].edges;
}

struct Md {
  double dt = 2, temperature = 300, gamma = 0;
  uint64_t seed = 1;
};
// steps 歩進める。stride 歩ずつに分けて頼む
static void move(gpu::Engine& en, std::vector<Work*> w, const Md& md, int steps, int stride) {
  for (Work* x : w) x->es.clear(), x->ks.clear();
  for (int done = -1; done < steps;) {
    const bool fresh = done < 0;
    const int k = std::min(stride, steps - done);
    std::vector<gpu::Task> t;
    for (Work* x : w) {
      gpu::Task q = x->task();
      const std::size_t at = x->es.size();
      x->es.resize(at + k), x->ks.resize(at + k);
      q.vel = x->v.data(), q.fresh = fresh, q.stop = done + k == steps, q.steps = k, q.step = fresh ? 0 : done;
      q.dt = md.dt, q.temperature = md.temperature, q.gamma = md.gamma, q.seed = md.seed + t.size();  // 揺らぎは系ごとに独立
      q.energies = &x->es[at], q.kinetics = &x->ks[at];
      t.push_back(q);
    }
    en.run(t.data(), static_cast<int>(t.size()));
    for (std::size_t i = 0; i < w.size(); ++i) w[i]->e = t[i].energy, w[i]->blown |= t[i].blown;
    done += k;
  }
}
static std::vector<double> velocities(const System& s, double kelvin, unsigned seed) {
  MdSession m;
  m.s = s, m.temperature = kelvin;
  m.init_velocities(seed);
  return m.v;
}
static System shaken(System s, double amp, std::mt19937& rng, int species = -1) {
  std::normal_distribution<double> g(0, amp);
  for (double& x : s.pos) x += g(rng);
  for (auto& z : s.z) z = static_cast<uint8_t>(species < 0 ? rng() % kSpecies : species);
  return s;
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "model";
  const int device = argc > 2 ? std::atoi(argv[2]) : 0;
  const std::string want = argc > 3 ? argv[3] : "12345";
  auto section = [&](char id, const char* title) {
    const bool on = want.find(id) != std::string::npos;
    if (on) std::printf("\n[%c] %s\n", id, title);
    return on;
  };
  static Weights w;
  if (!load_weights(dir + "/weights.bin", w)) return 1;
  std::string why;
  if (const int n = gpu::count(&why); n <= device) {
    std::printf("GPU %d を使えません: %s\n", device, n ? "その番号の GPU はありません" : why.c_str());
    return 2;
  }
  const gpu::Info info = gpu::describe(device);
  const bool slow = info.emulated;  // エミュレーションでは回数と大きさを減らす
  std::printf("GPU %d: %s, %.1f GB\n", device, info.name.c_str(), static_cast<double>(info.memory) / 1e9);

  const auto cases = load_cases(dir + "/reference.txt");
  const gpu::Model model = gpu::make_model(w);
  auto en = gpu::Engine::create(model, device);
  auto cpu = make_engine(Kernel::TableF32, w);
  Gang one(1);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(0, 1);

  if (section('1', "JAX の自動微分との比較")) {
    std::vector<Work> ws;
    for (const Case& c : cases) ws.emplace_back(c.s);
    std::vector<Work*> all;
    for (Work& x : ws) all.push_back(&x);
    eval(*en, all);
    double de = 0, df = 0;
    for (std::size_t k = 0; k < cases.size(); ++k) de = std::max(de, std::abs(ws[k].e - cases[k].e) / ws[k].s.size()), df = std::max(df, max_diff(ws[k].f, cases[k].f));
    check(de < 2e-6, "エネルギー/原子の最大差 [eV]", de, 2e-6);
    check(df < 2e-4, "力の最大差 [eV/A]", df, 2e-4);
  }

  std::vector<Work> many;
  for (const System& s : {fcc_bulk(3, 3, 3, 3.9), fcc_bulk(2, 2, 2, 3.7), fcc_bulk(2, 3, 4, 4.0), fcc_slab(3, 3, 4, 3.9), icosahedron(1, 3.6), icosahedron(2, 3.9), icosahedron(3, 4.1), fcc_ball(37, 4.0)})
    many.emplace_back(shaken(s, 0.1, rng));
  for (int t = 0; t < 24; ++t) {  // 箱の広さも周期の向きもばらばらの、隙間のある系。5.5 A に近い狭い箱では、同じ相手の像を何個も数える
    System s;
    for (int d = 0; d < 3; ++d) s.periodic[d] = rng() % 3 != 0, s.box[d] = 5.5 + (t % 3 ? 14 : 5) * U(rng);
    for (int tries = 0; tries < 400 && s.size() < 90; ++tries) {
      double p[3];
      for (int d = 0; d < 3; ++d) p[d] = U(rng) * s.box[d];
      bool ok = true;
      for (int i = 0; i < s.size() && ok; ++i) {
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
          double x = p[d] - s.pos[3 * i + d];
          if (s.periodic[d]) x -= s.box[d] * std::nearbyint(x / s.box[d]);
          r2 += x * x;
        }
        ok = r2 > 4;
      }
      if (ok) s.pos.insert(s.pos.end(), p, p + 3), s.z.push_back(static_cast<uint8_t>(rng() % kSpecies));
    }
    many.emplace_back(s);
  }
  if (!slow) many.emplace_back(shaken(fcc_bulk(8, 8, 8, 3.65), 0.08, rng, 1)), many.emplace_back(shaken(fcc_bulk(5, 5, 5, 3.65), 0.08, rng, 1));
  std::vector<Work*> all;
  for (Work& x : many) all.push_back(&x);
  eval(*en, all);
  if (section('2', "CPU 版との比較")) {
    double de = 0, df = 0;
    long wrong = 0, edges = 0;
    for (Work& x : many) {
      NeighborList nl;
      build_brute(x.s, kCutoff, 0, nl);
      std::vector<double> f(x.f.size());
      EvalItem it{&x.s, &nl, f.data(), 0};
      cpu->eval(&it, 1, one, nullptr);
      double big = 10;  // 無作為に置いた系では力が 100 eV/A を超えることがあり、FP32 の丸めもそれに比例する
      for (double q : f) big = std::max(big, std::abs(q));
      de = std::max(de, std::abs(it.energy - x.e) / x.s.size()), df = std::max(df, max_diff(f, x.f) / big);
      wrong += std::abs(nl.edges() - x.edges), edges += x.edges;
    }
    char m[96];
    std::snprintf(m, sizeof m, "近傍の数が総当たりと違う対 (%zu 系, %ld 本)", many.size(), edges);
    check(wrong == 0, m, static_cast<double>(wrong), 0);
    check(de < 1e-5, "エネルギー/原子の最大差 [eV]", de, 1e-5);
    check(df < 1e-5, "力の最大差 / その系の最大の力 (10 eV/A 以上)", df, 1e-5);
  }

  if (section('3', "再現性")) {
    auto differs = [&](std::vector<Work>& a) {
      int d = 0;
      for (std::size_t k = 0; k < many.size(); ++k) d += a[k].e != many[k].e || a[k].f != many[k].f || a[k].edges != many[k].edges;
      return d;
    };
    std::vector<Work> alone;
    for (const Work& x : many) alone.emplace_back(x.s);
    for (Work& x : alone) eval(*en, {&x});
    int d = differs(alone);
    check(d == 0, "1 系ずつ計算しても 1 ビットも変わらない", d, 0);
    std::vector<Work*> order;
    for (Work& x : alone) order.push_back(&x);
    d = 0;
    const int rounds = slow ? 3 : 300;
    for (int r = 0; r < rounds; ++r) {
      std::shuffle(order.begin(), order.end(), rng);
      for (Work& x : alone) std::fill(x.f.begin(), x.f.end(), 1e9), x.e = 1e9;
      eval(*en, order);
      d += differs(alone);
    }
    char m[96];
    std::snprintf(m, sizeof m, "並べ替えて %d 回計算しても変わらない", rounds);
    check(d == 0, m, d, 0);
    auto other = gpu::Engine::create(model, device);  // 同じ GPU をもう 1 本のストリームで使う
    eval(*other, order);
    d = differs(alone);
    check(d == 0, "別のエンジンでも同じ", d, 0);
  }

  if (section('4', "MD")) {
    std::vector<Work> a;
    for (const System& s : {shaken(fcc_bulk(3, 3, 3, 3.65), 0.03, rng, 1), shaken(icosahedron(2, 3.92), 0.03, rng, 4), shaken(fcc_slab(3, 3, 4, 4.1), 0.03, rng, 5)}) a.emplace_back(s);
    for (Work& x : a) x.v = velocities(x.s, 600, 11);
    std::vector<Work> b = a, c = a;
    auto ptr = [](std::vector<Work>& q) {
      std::vector<Work*> p;
      for (Work& x : q) p.push_back(&x);
      return p;
    };
    const int steps = slow ? 20 : 50;
    move(*en, ptr(a), {}, steps, steps + 1);
    double dx = 0, dv = 0, de = 0;
    for (std::size_t k = 0; k < b.size(); ++k) {  // CPU 版で同じ軌跡をたどる
      MdSession m;
      m.s = b[k].s, m.v = b[k].v, m.f.resize(m.v.size()), m.skin = 0.5;
      std::vector<double> es;
      for (int s = 0; s <= steps; ++s) {
        m.begin_step();
        update_neighbors(m.s, kCutoff, m.skin, m.nl);
        EvalItem it{&m.s, &m.nl, m.f.data(), 0};
        cpu->eval(&it, 1, one, nullptr);
        m.end_step(it.energy);
        de = std::max(de, std::abs(it.energy - a[k].es[s]) / m.s.size());
        if (s) de = std::max(de, std::abs(m.kinetic() - a[k].ks[s]) / m.s.size());
      }
      for (std::size_t i = 0; i < m.v.size(); ++i) {
        const int d = static_cast<int>(i % 3);
        double x = m.s.pos[i] - a[k].s.pos[i];
        if (m.s.periodic[d]) x -= m.s.box[d] * std::nearbyint(x / m.s.box[d]);
        dx = std::max(dx, std::abs(x)), dv = std::max(dv, std::abs(m.v[i] - a[k].v[i]));
      }
    }
    char t[96];
    std::snprintf(t, sizeof t, "%d 歩後の座標の CPU 版との差 [A]", steps);
    check(dx < 1e-5, t, dx, 1e-5);
    check(dv < 1e-7, "速度の差 [A/fs]", dv, 1e-7);
    check(de < 1e-6, "途中のエネルギーの差 [eV/原子]", de, 1e-6);

    // 1 度に頼む歩数を変えても、熱浴の乱数も含めて同じ軌跡になるか
    const Md hot{2, 600, 0.02, 42};
    std::vector<Work> e = c;
    move(*en, ptr(c), hot, steps, steps + 1);
    move(*en, ptr(e), hot, steps, 7);
    int d = 0;
    for (std::size_t k = 0; k < c.size(); ++k) d += c[k].s.pos != e[k].s.pos || c[k].v != e[k].v || c[k].es != e[k].es || c[k].ks != e[k].ks;
    check(d == 0, "まとめて頼んでも 7 歩ずつ頼んでも同じ (熱浴つき)", d, 0);

    // 歩数も条件も違う MD と、1 点だけの計算を 1 つのバッチに混ぜる。先に終わった系は、そこで止まっていなければならない
    std::vector<Work> mixed = e, single = e;
    auto tasks = [&](std::vector<Work>& q) {
      std::vector<gpu::Task> t;
      for (std::size_t k = 0; k < q.size(); ++k) {
        gpu::Task x = q[k].task();
        if (k != 1) {
          x.vel = q[k].v.data(), x.steps = 3 + 4 * static_cast<int>(k), x.stop = k == 0, x.step = 5 * k, x.seed = k;
          x.dt = 1.0 + 0.5 * static_cast<double>(k), x.temperature = 400, x.gamma = k ? 0.05 : 0;
        }
        t.push_back(x);
      }
      return t;
    };
    std::vector<gpu::Task> together = tasks(mixed), apart = tasks(single);
    en->run(together.data(), static_cast<int>(together.size()));
    for (gpu::Task& x : apart) en->run(&x, 1);
    d = 0;
    for (std::size_t k = 0; k < mixed.size(); ++k) d += mixed[k].s.pos != single[k].s.pos || mixed[k].v != single[k].v || mixed[k].f != single[k].f || together[k].energy != apart[k].energy;
    check(d == 0, "歩数の違う系を混ぜても、別々に計算したのと同じ", d, 0);

    a.clear();
    a.emplace_back(shaken(fcc_bulk(3, 3, 3, 3.65), 0.03, rng, 1));
    a[0].v = velocities(a[0].s, 600, 3);
    const int long_run = slow ? 60 : 5000;
    move(*en, {&a[0]}, {}, long_run, slow ? 61 : 100);
    double lo = 1e300, hi = -1e300;
    for (int s = 1; s <= long_run; ++s) lo = std::min(lo, a[0].es[s] + a[0].ks[s]), hi = std::max(hi, a[0].es[s] + a[0].ks[s]);
    std::snprintf(t, sizeof t, "熱浴なし %d 歩の全エネルギーの幅 [eV/原子]", long_run);
    check((hi - lo) / a[0].s.size() < 2e-4, t, (hi - lo) / a[0].s.size(), 2e-4);

    // 摩擦を極端に強くすると、速度は毎回引き直しになる。運動エネルギーの平均が温度と合うはず
    a.clear();
    for (int k = 0; k < 6; ++k) a.emplace_back(shaken(icosahedron(2, 3.92), 0.02, rng, 4));
    std::vector<Work*> p;
    for (Work& x : a) x.v = velocities(x.s, 300, 5), p.push_back(&x);
    const int draws = slow ? 12 : 200;
    move(*en, p, {0.1, 500, 1e3, 9}, draws, draws + 1);
    double k = 0;
    for (Work& x : a) k += std::accumulate(x.ks.begin() + 1, x.ks.end(), 0.0);
    const double dof = 3.0 * 55 * static_cast<double>(a.size()) * draws, kelvin = 2 * k / (dof * kBoltzmann), lim = 5 * std::sqrt(2 / dof);
    check(std::abs(kelvin / 500 - 1) < lim, "熱浴の温度のずれ (統計誤差の 5 倍まで)", std::abs(kelvin / 500 - 1), lim);
  }

  if (section('5', "端の場合")) {
    int silent = 0;
    for (double r : {0.0, 0.3, 0.9}) {
      System s;
      s.z = {4, 4, 4}, s.pos = {0, 0, 0, r, 0, 0, 2.7, 0.4, 0};
      Work x(s), y(cases[0].s);
      eval(*en, {&x, &y});
      silent += std::isfinite(x.e) + !std::isfinite(y.e);  // 同じバッチのほかの系は巻き添えにしない
    }
    check(silent == 0, "重なった原子にだけ NaN を返す", silent, 0);

    // 固定小数点は NaN を表せず、大きすぎる値は桁あふれする。わざと壊した重みで、どちらももっともらしい値に化けないかを見る
    silent = 0;
    for (float w5 : {std::nanf(""), 1e30f, 3e5f}) {
      gpu::Model bad = model;
      bad.net.w[5] = w5;
      Work x(cases[1].s);
      eval(*gpu::Engine::create(bad, device), {&x});
      silent += std::isfinite(x.e);
    }
    check(silent == 0, "計算の途中で NaN や大きすぎる値が出たら NaN を返す", silent, 0);

    Work dense(shaken(fcc_bulk(4, 4, 4, 2.6), 0.02, rng, 0));  // 近傍が 100 個を超え、置き場があふれる
    auto fresh = gpu::Engine::create(model, device);
    eval(*fresh, {&dense});
    NeighborList nl;
    build_brute(dense.s, kCutoff, 0, nl);
    std::vector<double> f(dense.f.size());
    EvalItem it{&dense.s, &nl, f.data(), 0};
    cpu->eval(&it, 1, one, nullptr);
    double big = 0;
    for (double q : f) big = std::max(big, std::abs(q));
    check(nl.edges() == dense.edges, "密な系では置き場を広げてやり直す (近傍の数の差)", std::abs(nl.edges() - dense.edges), 0);
    check(max_diff(f, dense.f) < 1e-5 * big, "そのときの力の差 / 最大の力", max_diff(f, dense.f) / big, 1e-5);

    System lone;
    lone.z = {5}, lone.pos = {1, 2, 3};
    Work x(lone);
    eval(*en, {&x});
    check(std::abs(x.e) < 1e-6 && x.f[0] == 0 && x.f[1] == 0 && x.f[2] == 0, "1 原子だけならエネルギーも力も 0", std::abs(x.e), 1e-6);
    en->run(nullptr, 0);
    check(true, "空のバッチでも止まらない");

    if (slow) {  // 実 GPU のメモリを使い切るのは迷惑なので、エミュレーションのときだけ
      en.reset(), fresh.reset();
      setenv("MLIP_EMULATE_MB", "12", 1);
      auto tight = gpu::Engine::create(model, device);
      std::vector<Work> crowd(200, Work(cases[1].s));
      std::vector<Work*> p;
      for (Work& q : crowd) p.push_back(&q);
      bool refused = false;
      try {
        eval(*tight, p);
      } catch (const std::bad_alloc&) {
        refused = true;
      }
      Work after(cases[1].s);
      eval(*tight, {&after});
      check(refused && std::abs(after.e - cases[1].e) < 1e-4, "メモリが足りなければ断り、次の計算には響かない", std::abs(after.e - cases[1].e), 1e-4);

      // 密な系を計算すると近傍の置き場が広がり、入るはずのバッチが入らなくなる。1 度断ったら、元の広さに戻っているか
      eval(*tight, {&dense});
      p.resize(60);
      int failures = 0;
      for (int k = 0; k < 3; ++k) try {
          eval(*tight, p);
        } catch (const std::bad_alloc&) {
          ++failures;
        }
      unsetenv("MLIP_EMULATE_MB");
      check(failures == 1, "密な系のあとでも、断るのは 1 度だけ", failures, 1);

      setenv("MLIP_EMULATE_FAIL", "3", 1);
      refused = false;
      try {
        eval(*tight, {&after});
      } catch (const std::runtime_error&) {
        refused = true;
      }
      unsetenv("MLIP_EMULATE_FAIL");
      after.e = 0;
      eval(*tight, {&after});
      check(refused && std::abs(after.e - cases[1].e) < 1e-4, "途中の起動に失敗しても、次の計算には響かない", std::abs(after.e - cases[1].e), 1e-4);
    }
  }

  std::printf("\n%d 件成功, %d 件失敗%s\n", g_pass, g_fail, slow ? " (エミュレーション)" : "");
  return g_fail ? 1 : 0;
}
