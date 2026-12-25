// 小型 GNN ポテンシャルの重みと、フィルタの表引き化。数式は train/model.py と同じ。
#pragma once
#include <string>

#include "simd.hpp"
#include "types.hpp"

namespace mlip {

struct Weights {
  struct Layer {
    double W1[K][H], b1[H], W2[H][F], b2[F];  // 距離 -> フィルタ
    double V[F][F];                           // 送信側の射影
    double G[kSpecies][F];                    // 受信側の元素ごとのゲート
    double U1[F][H], c[H], U2[H][F];          // 更新 MLP
  };
  double emb[kSpecies][F];
  double R[F][H], r[H], w[H];
  double e0[kSpecies];  // 孤立原子の値 (差し引く)
  Layer layer[L];
};

// ファイル形式: "MLIP" + int32 x6 (版, 元素数, F, H, K, L) + Weights の並びどおりの float64
inline bool parse_weights(const void* data, std::size_t size, Weights& w) {
  const char* p = static_cast<const char*>(data);
  int32_t head[6];
  if (size != 4 + sizeof head + sizeof(Weights) || std::memcmp(p, "MLIP", 4)) return false;
  std::memcpy(head, p + 4, sizeof head);
  if (head[0] != 1 || head[1] != kSpecies || head[2] != F || head[3] != H || head[4] != K || head[5] != L) return false;
  std::memcpy(&w, p + 4 + sizeof head, sizeof w);
  return true;
}

template <class T>
inline T act(T x) {
  return T(0.5) * (x + std::sqrt(x * x + T(4))) - T(1);
}
template <class T>
inline T act_grad(T x) {
  return T(0.5) * (T(1) + x / std::sqrt(x * x + T(4)));
}

// フィルタ s_l(d) とその微分 ds/dd を定義どおりに計算する (表を作るときの基準値)
inline void filter_exact(const Weights& w, int l, double d, double* s, double* ds) {
  const Weights::Layer& y = w.layer[l];
  const double u = d / kCutoff;
  if (u >= 1.0) {
    for (int f = 0; f < F; ++f) s[f] = ds[f] = 0;
    return;
  }
  const double q = 1 - u * u, fc = q * q * q, dfc = -6 * u * q * q / kCutoff;
  double t[H], dt[H];
  for (int h = 0; h < H; ++h) t[h] = y.b1[h], dt[h] = 0;
  for (int k = 0; k < K; ++k) {
    const double om = (k + 1) * M_PI / kCutoff;
    const double sn = std::sin(om * d), cs = std::cos(om * d);
    const double phi = sn / d, dphi = (om * cs - sn / d) / d;
    for (int h = 0; h < H; ++h) t[h] += phi * y.W1[k][h], dt[h] += dphi * y.W1[k][h];
  }
  double raw[F], draw[F];
  for (int f = 0; f < F; ++f) raw[f] = y.b2[f], draw[f] = 0;
  for (int h = 0; h < H; ++h) {
    const double a = act(t[h]), da = act_grad(t[h]) * dt[h];
    for (int f = 0; f < F; ++f) raw[f] += a * y.W2[h][f], draw[f] += da * y.W2[h][f];
  }
  for (int f = 0; f < F; ++f) {
    s[f] = raw[f] * fc;
    ds[f] = draw[f] * fc + raw[f] * dfc;
  }
}

// フィルタは距離だけの関数なので、u = r^2 の等間隔表 + 3 次エルミート補間に置き換えられる
// (DeePMD-kit の model compression と同じ考え方)。r^2 を引数にすると sqrt も要らない。
// 1 区間を引くのに触るのは連続した 4F 要素だけ: [y_k, D_k, y_{k+1}, D_{k+1}], D = h ds/du
template <class T>
struct FilterTable {
  static constexpr double kUMin = 1.0;  // r = 1 A より内側は外挿 (物理的に到達しない)
  int knots = 0;
  double inv_h = 0;
  AVec<T> row[L];

  void build(const Weights& w, int intervals) {
    knots = intervals + 1;
    const double h = (kCutoff * kCutoff - kUMin) / intervals;
    inv_h = 1.0 / h;
    double s[F], ds[F];
    for (int l = 0; l < L; ++l) {
      row[l].resize(static_cast<std::size_t>(knots + 1) * 2 * F);
      for (int k = 0; k <= knots; ++k) {
        const double u = kUMin + k * h, d = std::sqrt(u);
        filter_exact(w, l, d, s, ds);
        T* p = &row[l][static_cast<std::size_t>(k) * 2 * F];
        for (int f = 0; f < F; ++f) {
          p[f] = static_cast<T>(s[f]);
          p[F + f] = static_cast<T>(ds[f] / (2 * d) * h);
        }
      }
    }
  }
  std::size_t bytes() const { return (row[0].size() + row[1].size()) * sizeof(T); }
};

// 計算型に変換した重み
template <class T>
struct Params {
  struct Layer {
    alignas(64) T W1[K][H], b1[H], W2[H][F], b2[F], V[F][F], G[kSpecies][F], U1[F][H], c[H], U2[H][F];
    alignas(64) T Vt[F][F], U1t[H][F], U2t[F][H];  // 逆伝播用の転置
  };
  alignas(64) T emb[kSpecies][F], R[F][H], r[H], w[H], Rt[H][F];
  double e0[kSpecies];
  Layer layer[L];

  explicit Params(const Weights& a) {
    auto cp = [](auto& dst, const auto& src) {
      using D = std::remove_all_extents_t<std::remove_reference_t<decltype(dst)>>;
      using Q = std::remove_all_extents_t<std::remove_reference_t<decltype(src)>>;
      static_assert(sizeof dst / sizeof(D) == sizeof src / sizeof(Q));
      D* d = reinterpret_cast<D*>(&dst);
      const Q* s = reinterpret_cast<const Q*>(&src);
      for (std::size_t i = 0; i < sizeof dst / sizeof(D); ++i) d[i] = static_cast<D>(s[i]);
    };
    cp(emb, a.emb), cp(R, a.R), cp(r, a.r), cp(w, a.w), cp(e0, a.e0);
    for (int f = 0; f < F; ++f)
      for (int h = 0; h < H; ++h) Rt[h][f] = R[f][h];
    for (int l = 0; l < L; ++l) {
      Layer& y = layer[l];
      const Weights::Layer& x = a.layer[l];
      cp(y.W1, x.W1), cp(y.b1, x.b1), cp(y.W2, x.W2), cp(y.b2, x.b2), cp(y.V, x.V), cp(y.G, x.G);
      cp(y.U1, x.U1), cp(y.c, x.c), cp(y.U2, x.U2);
      for (int i = 0; i < F; ++i)
        for (int k = 0; k < F; ++k) y.Vt[k][i] = y.V[i][k];
      for (int i = 0; i < F; ++i)
        for (int h = 0; h < H; ++h) y.U1t[h][i] = y.U1[i][h], y.U2t[i][h] = y.U2[h][i];
    }
  }
};

}  // namespace mlip
