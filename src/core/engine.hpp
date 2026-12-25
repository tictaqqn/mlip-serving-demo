// 推論エンジン。同じモデルを、最適化の段階が違う 3 通りの書き方で評価する。
//
//   RefEngine<T>            式をそのまま書いた版。演算ごとに辺の数だけ配列を作る (フレームワークの eager 実行に近い)
//   FusedEngine<..., false> 融合 + SIMD。フィルタの MLP は毎回計算する
//   FusedEngine<..., true>  融合 + SIMD + フィルタの表引き
//
// 力は E の解析的な逆伝播で求める。隣接は対称 (i が j の近傍 <=> j が i の近傍) で、フィルタは距離だけの
// 関数なので、逆伝播のメッセージも「自分の近傍から集める」形で書ける。書き込み先が自分の原子だけになり、
// レーン間 (GPU ならスレッド間) の競合が起きない。
#pragma once
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gang.hpp"
#include "model.hpp"
#include "neighbor.hpp"

namespace mlip {

struct EvalItem {
  const System* sys = nullptr;
  const NeighborList* nl = nullptr;
  double* force = nullptr;  // [3n] 出力
  double energy = 0;        // 出力
  // ここから下は、大きい系を分割するとき (split.hpp) だけ使う。RefEngine は扱わない
  int upto[4] = {-1, -1, -1, -1};  // パス 1〜4 を、先頭の何原子について行うか。それより後ろは、隣の区画から借りた原子の写し。-1 なら全原子
  int early = 0;                   // 先頭の何原子を先に計算するか。隣の区画が待っている、境目の原子
  double* atom_energy = nullptr;   // [n] 原子ごとのエネルギー。ほしいときだけ
};

// パス 1〜3 (pass = 0, 1, 2) のたびに 2 度呼ばれる。パスが書いた特徴は rows に、原子ごとに bytes バイトの行で入っている。
//   ready:  境目の原子の行ができた。隣の区画へ送り始めていい (残りの原子は、いま計算している)。系を 1 つだけ渡したときに呼ぶ
//   !ready: パスが終わった。借りた原子の行を、持ち主の値で埋めてから返す。次のパスは区画の外を気にせずに読める
using Swap = std::function<void(int pass, bool ready, char* rows, std::size_t bytes)>;

class Engine {
 public:
  virtual ~Engine() = default;
  virtual const char* name() const = 0;
  // 複数の系をまとめて評価する。グラフの直和なので、パディングは要らない。
  virtual void eval(EvalItem* items, int n, Gang& gang, StageTimes* st, const Swap* swap = nullptr) = 0;
};

// ---------------------------------------------------------------- 素直な実装
template <class T>
class RefEngine final : public Engine {
 public:
  explicit RefEngine(const Weights& w) : p_(std::make_unique<Params<T>>(w)) {}
  const char* name() const override { return sizeof(T) == 8 ? "ref-f64" : "ref-f32"; }

  void eval(EvalItem* items, int n, Gang&, StageTimes* st, const Swap* swap) override {
    StageTimes dummy;
    for (int k = 0; k < n; ++k) {
      assert(!swap && !items[k].atom_energy);
      one(items[k], st ? *st : dummy);
    }
  }

 private:
  using Buf = std::vector<T>;
  // out[n][C] = in[n][B] * M[B][C]
  template <int B, int C>
  static void matmul(const Buf& in, const T (&M)[B][C], Buf& out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
      for (int b = 0; b < B; ++b)
        for (int c = 0; c < C; ++c) out[i * C + c] += in[i * B + b] * M[b][c];
  }

  void one(EvalItem& it, StageTimes& st) {
    const Params<T>& p = *p_;
    const System& s = *it.sys;
    const NeighborList& nl = *it.nl;
    const std::size_t n = s.size();
    double t0 = now_us();
    auto lap = [&](Stage k) {
      const double t = now_us();
      st.us[k] += t - t0;
      t0 = t;
    };

    // 辺の幾何
    std::vector<int> src, dst;
    Buf rx, ry, rz, d;
    for (std::size_t i = 0; i < n; ++i)
      for (int e = nl.begin[i]; e < nl.begin[i + 1]; ++e) {
        double sh[3];
        shift_vector(s, nl.shift[e], sh);
        const int j = nl.j[e];
        const double x = s.pos[3 * j] + sh[0] - s.pos[3 * i];
        const double y = s.pos[3 * j + 1] + sh[1] - s.pos[3 * i + 1];
        const double z = s.pos[3 * j + 2] + sh[2] - s.pos[3 * i + 2];
        const double r = std::sqrt(x * x + y * y + z * z);
        if (r >= kCutoff) continue;
        dst.push_back(static_cast<int>(i)), src.push_back(j);
        rx.push_back(T(x)), ry.push_back(T(y)), rz.push_back(T(z)), d.push_back(T(r));
      }
    const std::size_t E = d.size();
    lap(kGeometry);

    // 基底関数と、層ごとのフィルタ s, ds/dd
    Buf phi(E * K), dphi(E * K), fc(E), dfc(E);
    for (std::size_t e = 0; e < E; ++e) {
      for (int k = 0; k < K; ++k) {
        const T om = T((k + 1) * M_PI / kCutoff);
        const T sn = std::sin(om * d[e]), cs = std::cos(om * d[e]);
        phi[e * K + k] = sn / d[e];
        dphi[e * K + k] = (om * cs - sn / d[e]) / d[e];
      }
      const T u = d[e] / T(kCutoff), q = 1 - u * u;
      fc[e] = q * q * q;
      dfc[e] = -6 * u * q * q / T(kCutoff);
    }
    Buf fs[L], dfs[L];
    for (int l = 0; l < L; ++l) {
      const auto& y = p.layer[l];
      Buf t(E * H), dt(E * H), raw(E * F), draw(E * F);
      for (std::size_t e = 0; e < E; ++e)
        for (int h = 0; h < H; ++h) t[e * H + h] = y.b1[h];
      matmul(phi, y.W1, t, E);
      matmul(dphi, y.W1, dt, E);
      for (std::size_t k = 0; k < E * H; ++k) {
        dt[k] *= act_grad(t[k]);
        t[k] = act(t[k]);
      }
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) raw[e * F + f] = y.b2[f];
      matmul(t, y.W2, raw, E);
      matmul(dt, y.W2, draw, E);
      fs[l].resize(E * F), dfs[l].resize(E * F);
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) {
          fs[l][e * F + f] = raw[e * F + f] * fc[e];
          dfs[l][e * F + f] = draw[e * F + f] * fc[e] + raw[e * F + f] * dfc[e];
        }
    }
    lap(kFilter);

    // 順伝播
    Buf h(n * F), x[L], t[L];
    for (std::size_t i = 0; i < n; ++i)
      for (int f = 0; f < F; ++f) h[i * F + f] = p.emb[s.z[i]][f];
    for (int l = 0; l < L; ++l) {
      const auto& y = p.layer[l];
      x[l].assign(n * F, 0);
      matmul(h, y.V, x[l], n);
      Buf msg(E * F), m(n * F, 0);
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) msg[e * F + f] = fs[l][e * F + f] * x[l][src[e] * F + f];
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) m[dst[e] * F + f] += msg[e * F + f];
      t[l].resize(n * H);
      for (std::size_t i = 0; i < n; ++i) {
        for (int f = 0; f < F; ++f) m[i * F + f] *= y.G[s.z[i]][f];
        for (int k = 0; k < H; ++k) t[l][i * H + k] = y.c[k];
      }
      matmul(m, y.U1, t[l], n);
      Buf a(n * H);
      for (std::size_t k = 0; k < n * H; ++k) a[k] = act(t[l][k]);
      matmul(a, y.U2, h, n);
    }
    Buf q(n * H);
    for (std::size_t i = 0; i < n; ++i)
      for (int k = 0; k < H; ++k) q[i * H + k] = p.r[k];
    matmul(h, p.R, q, n);
    it.energy = 0;
    Buf gq(n * H), g(n * F, 0);
    for (std::size_t i = 0; i < n; ++i) {
      double ei = -p.e0[s.z[i]];
      for (int k = 0; k < H; ++k) {
        ei += double(act(q[i * H + k])) * double(p.w[k]);
        gq[i * H + k] = act_grad(q[i * H + k]) * p.w[k];
      }
      it.energy += ei;
    }

    // 逆伝播
    matmul(gq, p.Rt, g, n);
    Buf a[L];
    for (int l = L - 1; l >= 0; --l) {
      const auto& y = p.layer[l];
      Buf gt(n * H, 0);
      matmul(g, y.U2t, gt, n);
      for (std::size_t k = 0; k < n * H; ++k) gt[k] *= act_grad(t[l][k]);
      a[l].assign(n * F, 0);
      matmul(gt, y.U1t, a[l], n);
      for (std::size_t i = 0; i < n; ++i)
        for (int f = 0; f < F; ++f) a[l][i * F + f] *= y.G[s.z[i]][f];
      if (l == 0) break;
      Buf msg(E * F), back(n * F, 0);
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) msg[e * F + f] = fs[l][e * F + f] * a[l][src[e] * F + f];
      for (std::size_t e = 0; e < E; ++e)
        for (int f = 0; f < F; ++f) back[dst[e] * F + f] += msg[e * F + f];
      matmul(back, y.Vt, g, n);
    }
    lap(kNetwork);

    std::vector<double> fo(3 * n, 0.0);
    Buf de(E);
    for (int l = 0; l < L; ++l)
      for (std::size_t e = 0; e < E; ++e) {
        T v = 0;
        for (int f = 0; f < F; ++f)
          v += dfs[l][e * F + f] * (a[l][dst[e] * F + f] * x[l][src[e] * F + f] + a[l][src[e] * F + f] * x[l][dst[e] * F + f]);
        de[e] += v;
      }
    for (std::size_t e = 0; e < E; ++e) {
      const T c = de[e] / d[e];
      fo[3 * dst[e]] += c * rx[e];
      fo[3 * dst[e] + 1] += c * ry[e];
      fo[3 * dst[e] + 2] += c * rz[e];
    }
    std::copy(fo.begin(), fo.end(), it.force);
    lap(kForce);
  }

  std::unique_ptr<Params<T>> p_;
};

// ---------------------------------------------------------------- 融合 + SIMD (+ 表引き)
// 演算を 4 つのパスに融合する。パスの中では原子ごとに独立で、パスの境目だけ同期が要る。
//   パス1: 幾何 → (フィルタ) → 1 段目のメッセージ → 更新
//   パス2: 2 段目のメッセージ → 更新 → 読み出し → 2 段目の逆伝播
//   パス3: 逆向きメッセージ → 1 段目の逆伝播
//   パス4: 力
template <class ST, class CT, bool kTable>
class FusedEngine final : public Engine {
  using S = Simd<ST, CT>;
  using V = typename S::V;
  static constexpr int W = S::W;
  static_assert(F % W == 0 && H % W == 0);
  static constexpr int NV = F / W;
  // 幾何の型。FP16 では座標の差すら表せないので、特徴量を FP16 にしても幾何は FP32 を下回らせない。
  using GT = std::conditional_t<sizeof(CT) == 8, double, float>;

 public:
  FusedEngine(const Weights& w, int intervals, const char* name) : p_(std::make_unique<Params<CT>>(w)), name_(name) {
    if constexpr (kTable) tab_.build(w, intervals);
    // 1 段目の送信特徴は元素だけで決まるので、元素ごとに 1 行だけ持つ
    for (int z = 0; z < kSpecies; ++z)
      for (int f = 0; f < F; ++f) {
        double v = 0;
        for (int k = 0; k < F; ++k) v += w.emb[z][k] * w.layer[0].V[k][f];
        x0_[z][f] = static_cast<ST>(v);
      }
  }
  const char* name() const override { return name_; }
  std::size_t table_bytes() const { return kTable ? tab_.bytes() : 0; }

  void eval(EvalItem* items, int nsys, Gang& gang, StageTimes* st, const Swap* swap) override {
    // 原子と候補辺の通し番号を割り当てる
    sys_.resize(nsys + 1);
    int n = 0;
    std::size_t cand = 0;
    for (int k = 0; k < nsys; ++k) {
      sys_[k] = {n, cand};
      n += items[k].sys->size();
      cand += items[k].nl->used;
    }
    sys_[nsys] = {n, cand};
    ebeg_.resize(n), ecnt_.resize(n), z_.resize(n), close_.resize(n), eatom_.resize(n);
    ej_.resize(cand), et_.resize(cand), ex_.resize(cand * 3);
    if constexpr (!kTable) cache_.resize(cand * 4 * F);
    x1_.resize(std::size_t(n) * F), a1_.resize(std::size_t(n) * F), a0_.resize(std::size_t(n) * F);
    h1_.resize(std::size_t(n) * F), g1_.resize(std::size_t(n) * F), t0_.resize(std::size_t(n) * H);
    if (!n) return;
    // 元素はパス 1 がほかのレーンの原子の分まで読むので、並列に入る前に埋めておく (幾何パスで書くと同期がもう 1 回要る)
    for (int k = 0; k < nsys; ++k) std::copy(items[k].sys->z.begin(), items[k].sys->z.end(), z_.begin() + sys_[k].atom);

    for (auto& k : busy_) k.store(gang.lanes(), std::memory_order_relaxed);
    Off edge{0, 0};  // 先に計算する、境目の原子の終わり
    if (swap && nsys == 1) edge = {items[0].early, static_cast<std::size_t>(items[0].nl->begin[items[0].early])};
    gang.run([&](int lane) {
      // 候補辺の数がそろうように原子を分ける。境目の原子 [0, edge.atom) と残りは、別々に等分する。
      // 境目が 1 本のレーンに偏ると、それが片付くのはパスの終わりになってしまう
      const int lanes = gang.lanes();
      const int lo0 = split(items, nsys, {0, 0}, edge, lane, lanes), hi0 = split(items, nsys, {0, 0}, edge, lane + 1, lanes);
      const int lo = split(items, nsys, edge, sys_[nsys], lane, lanes), hi = split(items, nsys, edge, sys_[nsys], lane + 1, lanes);
      double t = lane == 0 && st ? now_us() : 0;
      auto lap = [&](Stage k) {
        if (lane == 0 && st) {
          const double u = now_us();
          st->us[k] += u - t;
          t = u;
        }
      };
      geometry(items, nsys, lo0, hi0), geometry(items, nsys, lo, hi);
      lap(kGeometry);
      if constexpr (!kTable) {
        for (int i = lo0; i < hi0; ++i) filters(i);
        for (int i = lo; i < hi; ++i) filters(i);
        lap(kFilter);
      }
      // 受け持ちの原子のうち、このパスで計算するものに run を、しないものに skip を呼ぶ。rows は、次のパスが隣の原子の分まで読む行
      auto pass = [&](int p, AVec<ST>* rows, auto&& run, auto&& skip) {
        for (int i = lo0; i < hi0; ++i) run(i, 0);
        const auto tell = [&](bool ready) { (*swap)(p, ready, reinterpret_cast<char*>(rows->data()), F * sizeof(ST)); };
        if (edge.atom && rows && busy_[p].fetch_sub(1, std::memory_order_acq_rel) == 1) tell(true);  // 境目を片付けた最後のレーンが知らせる
        for (int k = 0; k < nsys; ++k) {
          const int first = sys_[k].atom, last = items[k].upto[p] < 0 ? sys_[k + 1].atom : first + items[k].upto[p];
          const int a = std::max(lo, first), b = std::min(hi, sys_[k + 1].atom);
          for (int i = a; i < std::min(b, last); ++i) run(i, k);
          for (int i = std::max(a, last); i < b; ++i) skip(i);
        }
        gang.barrier();
        if (!swap || !rows) return;
        if (lane == 0) tell(false);
        gang.barrier();
      };
      auto zero = [](AVec<ST>& rows, int i) { std::fill_n(&rows[std::size_t(i) * F], F, ST(0)); };
      pass(0, &x1_, [&](int i, int) { pass1(i); }, [&](int i) { zero(x1_, i); });
      pass(1, &a1_, [&](int i, int) { pass2(i); }, [&](int i) { zero(a1_, i), zero(g1_, i), eatom_[i] = 0; });
      pass(2, &a0_, [&](int i, int) { pass3(i); }, [&](int i) { zero(a0_, i); });
      lap(kNetwork);
      pass(3, nullptr, [&](int i, int k) { pass4(i, items[k].force + 3 * (i - sys_[k].atom)); }, [](int) {});
      lap(kForce);
    });
    for (int k = 0; k < nsys; ++k) {
      const double *a = &eatom_[sys_[k].atom], *b = eatom_.data() + sys_[k + 1].atom;
      double e = 0;
      for (const double* p = a; p < b; ++p) e += *p;
      items[k].energy = e;
      if (items[k].atom_energy) std::copy(a, b, items[k].atom_energy);
    }
  }

 private:
  struct Off {
    int atom;
    std::size_t edge;
  };

  // a から b までの原子を、候補辺の数がそろうように lanes 個に分けたときの、lane 番目の始まり
  int split(EvalItem* items, int nsys, Off a, Off b, int lane, int lanes) const {
    if (lane <= 0) return a.atom;
    if (lane >= lanes) return b.atom;
    if (a.edge == b.edge) return a.atom + static_cast<int>(static_cast<long long>(b.atom - a.atom) * lane / lanes);
    const std::size_t want = a.edge + (b.edge - a.edge) * lane / lanes;
    int k = 0;
    while (k + 1 < nsys && sys_[k + 1].edge <= want) ++k;
    const auto& c = items[k].nl->begin;
    const int local = static_cast<int>(std::lower_bound(c.begin(), c.end(), static_cast<int>(want - sys_[k].edge)) - c.begin());
    return std::clamp(sys_[k].atom + std::min(local, items[k].sys->size()), a.atom, b.atom);
  }

  // geometry と pass4 は、呼び出し元に展開させない。展開されると、GCC では力のパスが 4〜9% 遅くなる
  [[gnu::noinline]] void geometry(EvalItem* items, int nsys, int lo, int hi) {
    constexpr GT rc2 = static_cast<GT>(kCutoff * kCutoff);
    for (int k = 0; k < nsys; ++k) {
      const int a = std::max(lo, sys_[k].atom), b = std::min(hi, sys_[k + 1].atom);
      if (a >= b) continue;
      const System& s = *items[k].sys;
      const NeighborList& nl = *items[k].nl;
      const int base = sys_[k].atom;
      double sh[27][3];
      for (int c = 0; c < 27; ++c) shift_vector(s, c, sh[c]);
      for (int i = a; i < b; ++i) {
        const int il = i - base;
        const double* pi = &s.pos[3 * il];
        std::size_t o = sys_[k].edge + nl.begin[il];
        ebeg_[i] = o;
        const std::size_t o0 = o;
        bool close = false;
        for (int e = nl.begin[il]; e < nl.begin[il + 1]; ++e) {
          const int j = nl.j[e];
          const double* c = sh[nl.shift[e]];
          const GT x = static_cast<GT>(s.pos[3 * j] + c[0] - pi[0]);
          const GT y = static_cast<GT>(s.pos[3 * j + 1] + c[1] - pi[1]);
          const GT z = static_cast<GT>(s.pos[3 * j + 2] + c[2] - pi[2]);
          const GT u = x * x + y * y + z * z;
          ej_[o] = base + j;
          ex_[3 * o] = x, ex_[3 * o + 1] = y, ex_[3 * o + 2] = z;
          if constexpr (kTable) et_[o] = std::max(GT(0), (u - static_cast<GT>(FilterTable<ST>::kUMin)) * static_cast<GT>(tab_.inv_h));
          else et_[o] = u;
          close |= u < static_cast<GT>(FilterTable<ST>::kUMin);
          o += u < rc2;
        }
        close_[i] = close;
        ecnt_[i] = static_cast<int>(o - o0);
      }
    }
  }

  // フィルタ MLP を辺ごとに評価して溜める (表引きを使わない版だけ)。cache: [s0, ds0/du, s1, ds1/du]
  void filters(int i) {
    const Params<CT>& p = *p_;
    for (std::size_t e = ebeg_[i]; e < ebeg_[i] + ecnt_[i]; ++e) {
      const CT d = std::sqrt(static_cast<CT>(et_[e])), inv = CT(1) / d;
      // sin(k w d), cos(k w d) を漸化式で作る
      alignas(64) CT phi[K], dphi[K];
      const CT om = CT(M_PI / kCutoff), s1 = std::sin(om * d), c1 = std::cos(om * d);
      CT sk = s1, ck = c1;
      for (int k = 0; k < K; ++k) {
        phi[k] = sk * inv;
        dphi[k] = (om * CT(k + 1) * ck - sk * inv) * inv;
        const CT sn = sk * c1 + ck * s1;
        ck = ck * c1 - sk * s1;
        sk = sn;
      }
      const CT u = d * CT(1 / kCutoff), q = 1 - u * u, fc = q * q * q, dfc = CT(-6 / kCutoff) * u * q * q;
      const CT half_inv = CT(0.5) * inv;  // ds/du = ds/dd / (2d)
      for (int l = 0; l < L; ++l) {
        const auto& y = p.layer[l];
        alignas(64) CT t[H], dt[H], raw[F], draw[F];
        std::memcpy(t, y.b1, sizeof t);
        std::memset(dt, 0, sizeof dt);
        std::memset(draw, 0, sizeof draw);
        std::memcpy(raw, y.b2, sizeof raw);
        matvec<K, H>(phi, y.W1, t);
        matvec<K, H>(dphi, y.W1, dt);
        for (int h = 0; h < H; ++h) {
          const CT r = std::sqrt(t[h] * t[h] + CT(4));
          dt[h] *= CT(0.5) * (CT(1) + t[h] / r);
          t[h] = CT(0.5) * (t[h] + r) - CT(1);
        }
        matvec<H, F>(t, y.W2, raw);
        matvec<H, F>(dt, y.W2, draw);
        ST* c = &cache_[(e * 4 + 2 * l) * F];
        for (int f = 0; f < F; ++f) {
          c[f] = static_cast<ST>(raw[f] * fc);
          c[F + f] = static_cast<ST>((draw[f] * fc + raw[f] * dfc) * half_inv);
        }
      }
    }
  }

  // y[C] += x[B] * M[B][C]。行を U 本ずつ別の累積変数に足し、加算の待ちが 1 本の鎖に並ばないようにする。
  template <int B, int C>
  static inline void matvec(const CT* __restrict x, const CT (&M)[B][C], CT* __restrict y) {
    using SC = Simd<CT, CT>;
    using VC = typename SC::V;
    constexpr int N = C / SC::W, U = N <= 2 ? 4 : 2;
    static_assert(B % U == 0);
    VC a[U][N] = {};
    for (int k = 0; k < B; k += U)
      for (int u = 0; u < U; ++u)
        for (int v = 0; v < N; ++v) a[u][v] += x[k + u] * SC::load(&M[k + u][v * SC::W]);
    for (int v = 0; v < N; ++v) {
      VC s = SC::load(y + v * SC::W);
      for (int u = 0; u < U; u += 2) s += a[u][v] + a[u + 1][v];
      std::memcpy(y + v * SC::W, &s, sizeof s);
    }
  }

  static inline double hsum8(const double* p) { return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])); }

  static inline CT root(CT x) {
    if constexpr (sizeof(CT) == 2) return static_cast<CT>(std::sqrt(static_cast<float>(x)));
    else return std::sqrt(x);
  }
  static inline CT act_of(CT t) { return CT(0.5) * (t + root(t * t + CT(4))) - CT(1); }
  static inline CT dact_of(CT t) { return CT(0.5) * (CT(1) + t / root(t * t + CT(4))); }

  // 補間の係数は辺をまたいでベクトル化できるので、kBlock 本ぶんずつ先に作っておく。
  // 辺ごとのループの中でスカラー計算すると、肝心の SIMD 演算と実行ポートを取り合ってしまう。
  static constexpr int kBlock = 64;
  struct Lookup {
    alignas(64) CT c[4][kBlock];
    alignas(64) int row[kBlock];
  };
  // kSlope = false: フィルタの値, true: ds/du (表引き版は 1/inv_h 倍の値)
  template <bool kSlope>
  inline void lookup(std::size_t first, int n, Lookup& q) const {
    if constexpr (kTable) {
      const GT* __restrict t = &et_[first];
      CT *__restrict c0 = q.c[0], *__restrict c1 = q.c[1], *__restrict c2 = q.c[2], *__restrict c3 = q.c[3];
      int* __restrict row = q.row;
      for (int i = 0; i < n; ++i) {
        const int k = static_cast<int>(t[i]);
        const GT f = t[i] - static_cast<GT>(k), g = 1 - f;
        row[i] = k * 2 * F;
        if constexpr (kSlope) {
          const GT d = 6 * f * (f - 1);
          c0[i] = static_cast<CT>(d), c1[i] = static_cast<CT>((3 * f - 4) * f + 1), c2[i] = static_cast<CT>(-d), c3[i] = static_cast<CT>((3 * f - 2) * f);
        } else {
          c0[i] = static_cast<CT>((1 + 2 * f) * g * g), c1[i] = static_cast<CT>(f * g * g), c2[i] = static_cast<CT>(f * f * (3 - 2 * f)), c3[i] = static_cast<CT>(-f * f * g);
        }
      }
    }
  }
  // 辺 first + i の、l 段目のフィルタ (または傾き) の v 番目のベクトル
  template <bool kSlope>
  inline V filter(int l, std::size_t first, int i, const Lookup& q, int v) const {
    if constexpr (kTable) {
      const ST* p = tab_.row[l].data() + q.row[i] + v * W;
      return q.c[0][i] * S::load(p) + q.c[1][i] * S::load(p + F) + q.c[2][i] * S::load(p + 2 * F) + q.c[3][i] * S::load(p + 3 * F);
    } else {
      return S::load(&cache_[((first + i) * 4 + 2 * l + kSlope) * F + v * W]);
    }
  }

  // out = sum_j s_l(d_ij) * X[j]。row(j) が送信側の特徴の行を返す。
  template <class Row>
  inline void gather(int l, int i, Row&& row, CT* out) const {
    V acc[NV] = {};
    Lookup q;
    const std::size_t end = ebeg_[i] + ecnt_[i];
    for (std::size_t e = ebeg_[i]; e < end; e += kBlock) {
      const int n = static_cast<int>(std::min<std::size_t>(kBlock, end - e));
      lookup<false>(e, n, q);
      for (int k = 0; k < n; ++k) {
        const ST* x = row(ej_[e + k]);
        for (int v = 0; v < NV; ++v) acc[v] += filter<false>(l, e, k, q, v) * S::load(x + v * W);
      }
    }
    std::memcpy(out, acc, sizeof acc);
  }
  static inline void put(ST* dst, const CT* src, int n) {
    for (int k = 0; k < n; ++k) dst[k] = static_cast<ST>(src[k]);
  }

  void pass1(int i) {
    const auto& p = *p_;
    const auto& y = p.layer[0];
    alignas(64) CT m[F], t[H], a[H], h[F], x[F] = {};
    gather(0, i, [&](int j) { return x0_[z_[j]]; }, m);
    for (int f = 0; f < F; ++f) m[f] *= y.G[z_[i]][f];
    std::memcpy(t, y.c, sizeof t);
    matvec<F, H>(m, y.U1, t);
    for (int k = 0; k < H; ++k) a[k] = act_of(t[k]);
    std::memcpy(h, p.emb[z_[i]], sizeof h);
    matvec<H, F>(a, y.U2, h);
    matvec<F, F>(h, p.layer[1].V, x);
    put(&t0_[std::size_t(i) * H], t, H);
    put(&h1_[std::size_t(i) * F], h, F);
    put(&x1_[std::size_t(i) * F], x, F);
  }

  void pass2(int i) {
    const auto& p = *p_;
    const auto& y = p.layer[1];
    alignas(64) CT m[F], t[H], a[H], h[F], q[H], g[F] = {}, gt[H] = {}, ga[F] = {};
    gather(1, i, [&](int j) { return &x1_[std::size_t(j) * F]; }, m);
    for (int f = 0; f < F; ++f) m[f] *= y.G[z_[i]][f];
    std::memcpy(t, y.c, sizeof t);
    matvec<F, H>(m, y.U1, t);
    for (int k = 0; k < H; ++k) a[k] = act_of(t[k]);
    for (int f = 0; f < F; ++f) h[f] = static_cast<CT>(h1_[std::size_t(i) * F + f]);
    matvec<H, F>(a, y.U2, h);
    std::memcpy(q, p.r, sizeof q);
    matvec<F, H>(h, p.R, q);
    double part[8] = {};  // 和は FP64 で取る。8 本に分けて足すとベクトル化できる
    for (int k = 0; k < H; k += 8)
      for (int u = 0; u < 8; ++u) part[u] += static_cast<double>(act_of(q[k + u])) * static_cast<double>(p.w[k + u]);
    for (int k = 0; k < H; ++k) q[k] = dact_of(q[k]) * p.w[k];
    // 表は 1 A より内側を持たない。端の値で済ませると、重なった原子にもっともらしいエネルギーを返してしまうので、NaN で知らせる
    eatom_[i] = kTable && close_[i] ? std::nan("") : hsum8(part) - p.e0[z_[i]];
    matvec<H, F>(q, p.Rt, g);
    matvec<F, H>(g, y.U2t, gt);
    for (int k = 0; k < H; ++k) gt[k] *= dact_of(t[k]);
    matvec<H, F>(gt, y.U1t, ga);
    for (int f = 0; f < F; ++f) ga[f] *= y.G[z_[i]][f];
    put(&g1_[std::size_t(i) * F], g, F);
    put(&a1_[std::size_t(i) * F], ga, F);
  }

  void pass3(int i) {
    const auto& y = p_->layer[0];
    alignas(64) CT b[F], g[F], gt[H] = {}, ga[F] = {};
    gather(1, i, [&](int j) { return &a1_[std::size_t(j) * F]; }, b);
    for (int f = 0; f < F; ++f) g[f] = static_cast<CT>(g1_[std::size_t(i) * F + f]);
    matvec<F, F>(b, p_->layer[1].Vt, g);
    matvec<F, H>(g, y.U2t, gt);
    for (int k = 0; k < H; ++k) gt[k] *= dact_of(static_cast<CT>(t0_[std::size_t(i) * H + k]));
    matvec<H, F>(gt, y.U1t, ga);
    for (int f = 0; f < F; ++f) ga[f] *= y.G[z_[i]][f];
    put(&a0_[std::size_t(i) * F], ga, F);
  }

  [[gnu::noinline]] void pass4(int i, double* out) {
    const ST *a0i = &a0_[std::size_t(i) * F], *x0i = x0_[z_[i]], *a1i = &a1_[std::size_t(i) * F], *x1i = &x1_[std::size_t(i) * F];
    V a0[NV], x0[NV], a1[NV], x1[NV];
    for (int v = 0; v < NV; ++v)
      a0[v] = S::load(a0i + v * W), x0[v] = S::load(x0i + v * W), a1[v] = S::load(a1i + v * W), x1[v] = S::load(x1i + v * W);
    // 辺ごとに和を取ってから向きを掛けるのではなく、レーンに分かれたまま向きを掛けて溜め、最後に 1 度だけ和を取る。
    // FP16 では溜める途中で桁が足りなくなるので、辺ごとに FP32 へ直して足す。
    constexpr bool kPerEdge = sizeof(CT) == 2;
    V fx{}, fy{}, fz{};
    GT sx = 0, sy = 0, sz = 0;
    Lookup q;
    const std::size_t end = ebeg_[i] + ecnt_[i];
    for (std::size_t e = ebeg_[i]; e < end; e += kBlock) {
      const int n = static_cast<int>(std::min<std::size_t>(kBlock, end - e));
      lookup<true>(e, n, q);
      for (int k = 0; k < n; ++k) {
        const std::size_t j = ej_[e + k];
        const GT* r = &ex_[3 * (e + k)];
        const ST *a0j = &a0_[j * F], *x0j = x0_[z_[j]], *a1j = &a1_[j * F], *x1j = &x1_[j * F];
        V acc{};
        for (int v = 0; v < NV; ++v) {
          acc += filter<true>(0, e, k, q, v) * (a0[v] * S::load(x0j + v * W) + S::load(a0j + v * W) * x0[v]) +
                 filter<true>(1, e, k, q, v) * (a1[v] * S::load(x1j + v * W) + S::load(a1j + v * W) * x1[v]);
        }
        if constexpr (kPerEdge) {
          const GT c = static_cast<GT>(S::hsum(acc));
          sx += c * r[0], sy += c * r[1], sz += c * r[2];
        } else {
          fx += acc * static_cast<CT>(r[0]);
          fy += acc * static_cast<CT>(r[1]);
          fz += acc * static_cast<CT>(r[2]);
        }
      }
    }
    if constexpr (!kPerEdge) sx = S::hsum(fx), sy = S::hsum(fy), sz = S::hsum(fz);
    const double c = 2.0 * (kTable ? tab_.inv_h : 1.0);
    out[0] = c * sx, out[1] = c * sy, out[2] = c * sz;
  }

  std::unique_ptr<Params<CT>> p_;
  const char* name_;
  FilterTable<ST> tab_;
  alignas(64) ST x0_[kSpecies][F];
  // 作業領域。バッチをまたいで使い回し、毎回の確保をなくす。
  std::vector<Off> sys_;
  AVec<std::size_t> ebeg_;
  AVec<int> ecnt_, ej_;
  AVec<uint8_t> z_, close_;  // close_: 1 A より近い相手がいる
  AVec<GT> et_, ex_;
  AVec<double> eatom_;
  AVec<ST> cache_, x1_, a1_, a0_, h1_, g1_, t0_;
  std::array<std::atomic<int>, 3> busy_{};  // パスごとの、境目の原子をまだ計算しているレーンの数
};

enum class Kernel { RefF64, RefF32, SimdF32, TableF64, TableF32, TableMixed, TableF16, CudaF32 };
// 最後の cuda-f32 はここの Engine ではなく、src/cuda/ の gpu::Engine が受け持つ
inline constexpr const char* kKernelId[] = {"ref-f64", "ref-f32", "simd-f32", "table-f64", "table-f32", "table-mixed", "table-f16", "cuda-f32"};
inline constexpr int kDefaultIntervals = 512;

inline std::unique_ptr<Engine> make_engine(Kernel k, const Weights& w, int intervals = kDefaultIntervals) {
  switch (k) {
    case Kernel::RefF64: return std::make_unique<RefEngine<double>>(w);
    case Kernel::RefF32: return std::make_unique<RefEngine<float>>(w);
    case Kernel::SimdF32: return std::make_unique<FusedEngine<float, float, false>>(w, 0, "simd-f32");
    case Kernel::TableF64: return std::make_unique<FusedEngine<double, double, true>>(w, intervals, "table-f64");
    case Kernel::TableF32: return std::make_unique<FusedEngine<float, float, true>>(w, intervals, "table-f32");
#ifdef MLIP_HAS_FP16
    case Kernel::TableMixed: return std::make_unique<FusedEngine<half, float, true>>(w, intervals, "table-mixed");
    case Kernel::TableF16: return std::make_unique<FusedEngine<half, half, true>>(w, intervals, "table-f16");
#endif
    default: return nullptr;
  }
}

}  // namespace mlip
