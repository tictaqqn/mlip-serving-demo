// CPU 版と同じ重みと表を、GPU に送る形に詰め直す (ホスト側だけで使う)
#pragma once
#include "../core/model.hpp"
#include "gpu.hpp"

namespace mlip::gpu {

inline Model make_model(const Weights& w, int intervals = 512) {
  Model m;
  Net& t = m.net;
  const Params<float> p(w);
  auto cp = [](auto& dst, const auto& src) {
    static_assert(sizeof dst == sizeof src);
    std::memcpy(&dst, &src, sizeof dst);
  };
  for (int l = 0; l < L; ++l) {
    auto& a = t.layer[l];
    const auto& y = p.layer[l];
    cp(a.gate, y.G), cp(a.u1, y.U1), cp(a.c, y.c), cp(a.u2, y.U2), cp(a.u1t, y.U1t), cp(a.u2t, y.U2t);
  }
  cp(t.emb, p.emb), cp(t.v1, p.layer[1].V), cp(t.v1t, p.layer[1].Vt);
  cp(t.r, p.R), cp(t.rb, p.r), cp(t.w, p.w), cp(t.rt, p.Rt);
  for (int z = 0; z < kSpecies; ++z) {
    t.e0[z] = std::llrint(w.e0[z] * static_cast<double>(kFix));
    t.accel[z] = static_cast<float>(kAcc / kMass[z]), t.thermal[z] = static_cast<float>(std::sqrt(kAcc / kMass[z]));
    for (int f = 0; f < F; ++f) {
      double v = 0;
      for (int k = 0; k < F; ++k) v += w.emb[z][k] * w.layer[0].V[k][f];
      t.x0[z][f] = static_cast<float>(v);
    }
  }
  // CPU 版の表は、区間の両端の値 y と傾き D (区間の幅を掛けたもの) で 3 次式を表す。同じ 3 次式を係数の形に直す
  FilterTable<double> tab;
  tab.build(w, intervals);
  static_assert(FilterTable<double>::kUMin == 1.0);  // kernels.hpp の spot() も 1 A^2 から始まる前提
  t.inv_h = static_cast<float>(tab.inv_h);
  m.rows = intervals + 1;  // カットオフの手前で丸めが上に転んでも読める行を 1 つ足す。そこではフィルタは 0
  m.table.assign(static_cast<std::size_t>(L) * m.rows, Poly{});
  for (int l = 0; l < L; ++l)
    for (int k = 0; k < intervals; ++k)
      for (int f = 0; f < F; ++f) {
        const double *p = &tab.row[l][static_cast<std::size_t>(k) * 2 * F], y0 = p[f], d0 = p[F + f], y1 = p[2 * F + f], d1 = p[3 * F + f];
        float* c = m.table[static_cast<std::size_t>(l) * m.rows + k].c[f];
        c[0] = static_cast<float>(y0), c[1] = static_cast<float>(d0);
        c[2] = static_cast<float>(3 * (y1 - y0) - 2 * d0 - d1), c[3] = static_cast<float>(2 * (y0 - y1) + d0 + d1);
      }
  return m;
}

}  // namespace mlip::gpu
