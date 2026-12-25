// 近傍リスト。総当たり版とセルリスト版、それに Verlet スキンによる使い回し判定。
#pragma once
#include <algorithm>
#include <cassert>

#include "types.hpp"

namespace mlip {

// CSR 形式の全リスト (i->j と j->i の両方を持つ)。
// 半リストのほうが対の計算は半分で済むが、GPU では j 側への書き込みが競合するので全リストにする。
struct NeighborList {
  std::vector<int> begin;       // [n+1]
  std::vector<int> j;           // 近傍原子 (先頭 used 個が有効。領域は使い回す)
  std::vector<uint8_t> shift;   // 周期像の番号 (sx+1)*9 + (sy+1)*3 + (sz+1)
  std::size_t used = 0;
  std::vector<double> ref_pos;  // 構築時の座標 (スキン判定用)
  double skin = 0;
  int builds = 0;               // 作り直した回数
  int edges() const { return static_cast<int>(used); }
};

inline constexpr int kZeroShift = 13;

inline void shift_vector(const System& s, int code, double out[3]) {
  out[0] = (code / 9 - 1) * s.box[0];
  out[1] = (code / 3 % 3 - 1) * s.box[1];
  out[2] = (code % 3 - 1) * s.box[2];
}

// 周期方向の座標を [0, L) に折り返す。リストを作る直前に呼ぶ。
inline void wrap(System& s) {
  for (int d = 0; d < 3; ++d) {
    if (!s.periodic[d]) continue;
    const double L = s.box[d];
    for (std::size_t i = d; i < s.pos.size(); i += 3) {
      double x = s.pos[i] - L * std::floor(s.pos[i] / L);
      s.pos[i] = x >= L ? 0.0 : x;
    }
  }
}

// カットオフ + スキンが箱より大きいと同じ像を数え切れない。そういう入力は受け付けない。
inline bool box_ok(const System& s, double rlist) {
  for (int d = 0; d < 3; ++d)
    if (s.periodic[d] && s.box[d] < rlist) return false;
  return true;
}

// O(N^2)。答え合わせと「素朴な実装」の計測に使う。
inline void build_brute(const System& s, double rcut, double skin, NeighborList& nl) {
  const int n = s.size();
  const double rl = rcut + skin, rl2 = rl * rl;
  nl.begin.assign(1, 0);
  nl.j.clear();
  nl.shift.clear();
  nl.skin = skin;
  for (int i = 0; i < n; ++i) {
    const double* pi = &s.pos[3 * i];
    for (int j = 0; j < n; ++j) {
      const double* pj = &s.pos[3 * j];
      // 箱がカットオフの 2 倍以上ある軸は一番近い像だけ、それより狭い軸は前後の像も調べる
      int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
      for (int d = 0; d < 3; ++d) {
        if (!s.periodic[d]) continue;
        const double L = s.box[d], x = pj[d] - pi[d];
        if (L >= 2 * rl) lo[d] = hi[d] = x > L / 2 ? -1 : x < -L / 2 ? 1 : 0;
        else lo[d] = -1, hi[d] = 1;
      }
      for (int a = lo[0]; a <= hi[0]; ++a)
        for (int b = lo[1]; b <= hi[1]; ++b)
          for (int c = lo[2]; c <= hi[2]; ++c) {
            if (i == j && !a && !b && !c) continue;
            const double x = pj[0] + a * s.box[0] - pi[0];
            const double y = pj[1] + b * s.box[1] - pi[1];
            const double z = pj[2] + c * s.box[2] - pi[2];
            if (x * x + y * y + z * z < rl2) {
              nl.j.push_back(j);
              nl.shift.push_back(static_cast<uint8_t>((a + 1) * 9 + (b + 1) * 3 + c + 1));
            }
          }
    }
    nl.begin.push_back(static_cast<int>(nl.j.size()));
  }
  nl.used = nl.j.size();
  nl.ref_pos = s.pos;
  ++nl.builds;
}

// O(N)。空間を一辺 rlist/2 以上のセルに切り、前後 2 セル (5^3 = 125 セル) を調べる。
// 一辺 rlist で 27 セルを見る方法より探索体積が小さく、100 原子前後の小さな周期系で特に効く。
// own: 近傍を調べる原子の数 (-1 なら全部)。それより後ろの原子は、近傍として見つかるだけで、自分のリストは空になる。
inline void build_cells(const System& s, double rcut, double skin, NeighborList& nl, int own = -1) {
  constexpr int R = 2;
  const int n = s.size();
  if (own < 0) own = n;
  const double rl = rcut + skin;
  const float rl2 = static_cast<float>(rl * rl);
  int nc[3];
  double lo[3], width[3], inv[3];
  for (int d = 0; d < 3; ++d) {
    double w;
    if (s.periodic[d]) {
      lo[d] = 0;
      w = s.box[d];
    } else {
      double hi = -1e30;
      lo[d] = 1e30;
      for (int i = 0; i < n; ++i) {
        lo[d] = std::min(lo[d], s.pos[3 * i + d]);
        hi = std::max(hi, s.pos[3 * i + d]);
      }
      if (n == 0) lo[d] = hi = 0;
      w = hi - lo[d] + 1e-6;
    }
    nc[d] = std::clamp(static_cast<int>(w * R / rl), 1, 256);
    width[d] = w;
  }
  // 原子がまばらに散った系では、体積に比例して空のマスだらけになる。原子数の 8 倍程度に収まるまでマスを大きくする。
  // マスは大きいぶんには答えが変わらない (調べる候補が増えるだけ)。
  while (nc[0] * nc[1] * nc[2] > 8 * n + 64) {
    int& most = *std::max_element(nc, nc + 3);
    most = (most + 1) / 2;
  }
  for (int d = 0; d < 3; ++d) {
    inv[d] = nc[d] / width[d];
    width[d] /= nc[d];
  }
  const int ncell = nc[0] * nc[1] * nc[2];

  // 計数ソートでセル順に並べ替え、座標を連続領域に置く (距離判定をベクトル化するため)
  thread_local std::vector<int> cell_of, cbegin, fill, order;
  thread_local std::vector<float> sx, sy, sz;
  cell_of.resize(n), order.resize(n);
  sx.resize(n), sy.resize(n), sz.resize(n);
  cbegin.assign(ncell + 1, 0);
  auto coord = [&](int i, int d) {
    return std::clamp(static_cast<int>((s.pos[3 * i + d] - lo[d]) * inv[d]), 0, nc[d] - 1);
  };
  for (int i = 0; i < n; ++i) {
    cell_of[i] = (coord(i, 0) * nc[1] + coord(i, 1)) * nc[2] + coord(i, 2);
    ++cbegin[cell_of[i] + 1];
  }
  for (int c = 0; c < ncell; ++c) cbegin[c + 1] += cbegin[c];
  fill.assign(cbegin.begin(), cbegin.end() - 1);
  for (int i = 0; i < n; ++i) {
    const int k = fill[cell_of[i]]++;
    order[k] = i;
    sx[k] = static_cast<float>(s.pos[3 * i] - lo[0]);
    sy[k] = static_cast<float>(s.pos[3 * i + 1] - lo[1]);
    sz[k] = static_cast<float>(s.pos[3 * i + 2] - lo[2]);
  }

  // 1 軸ぶんの隣接セル: 折り返し後の番号、像のずれ、原子からセルまでの最短距離の 2 乗
  struct Axis {
    int cell, img;
    float off, dist2;
  };
  auto axis = [&](int d, int c, float x, Axis* out) {
    int m = 0;
    for (int a = -R; a <= R; ++a) {
      const int u = c + a;
      int img = 0, w = u;
      if (u < 0 || u >= nc[d]) {
        if (!s.periodic[d]) continue;
        img = u >= 0 ? u / nc[d] : -((-u + nc[d] - 1) / nc[d]);
        w = u - img * nc[d];
        if (img < -1 || img > 1) continue;  // 箱 >= rlist なので 2 つ先の像は届かない
      }
      const float left = static_cast<float>(u * width[d]), right = static_cast<float>((u + 1) * width[d]);
      const float g = x < left ? left - x : x > right ? x - right : 0.0f;
      if (g * g < rl2 * 1.0001f) out[m++] = {w, img, x - static_cast<float>(img * s.box[d]), g * g * 0.9999f};
    }
    return m;
  };

  nl.begin.resize(n + 1);
  nl.begin[0] = 0;
  if (nl.j.size() < static_cast<std::size_t>(own) * 90 + 256) {
    nl.j.resize(static_cast<std::size_t>(own) * 90 + 256);
    nl.shift.resize(nl.j.size());
  }
  std::size_t m = 0;
  thread_local std::vector<float> r2;
  for (int i = 0; i < own; ++i) {
    const int cz = cell_of[i] % nc[2], cy = cell_of[i] / nc[2] % nc[1], cx = cell_of[i] / (nc[1] * nc[2]);
    Axis ax[5], ay[5], az[5];
    const int na = axis(0, cx, static_cast<float>(s.pos[3 * i] - lo[0]), ax);
    const int nb = axis(1, cy, static_cast<float>(s.pos[3 * i + 1] - lo[1]), ay);
    const int nk = axis(2, cz, static_cast<float>(s.pos[3 * i + 2] - lo[2]), az);
    for (int a = 0; a < na; ++a)
      for (int b = 0; b < nb; ++b) {
        const float dxy = ax[a].dist2 + ay[b].dist2;
        if (dxy > rl2) continue;
        for (int c = 0; c < nk; ++c) {
          if (dxy + az[c].dist2 > rl2) continue;
          const int cell = (ax[a].cell * nc[1] + ay[b].cell) * nc[2] + az[c].cell;
          const int k0 = cbegin[cell], cnt = cbegin[cell + 1] - k0;
          if (!cnt) continue;
          const float ox = ax[a].off, oy = ay[b].off, oz = az[c].off;
          if (r2.size() < static_cast<std::size_t>(cnt)) r2.resize(cnt * 2);
          float* __restrict q = r2.data();
          const float *px = &sx[k0], *py = &sy[k0], *pz = &sz[k0];
          for (int k = 0; k < cnt; ++k) {
            const float x = px[k] - ox, y = py[k] - oy, z = pz[k] - oz;
            q[k] = x * x + y * y + z * z;
          }
          if (m + cnt > nl.j.size()) {
            nl.j.resize((m + cnt) * 3 / 2);
            nl.shift.resize(nl.j.size());
          }
          const uint8_t code = static_cast<uint8_t>((ax[a].img + 1) * 9 + (ay[b].img + 1) * 3 + az[c].img + 1);
          int* jo = nl.j.data();
          uint8_t* so = nl.shift.data();
          const int self = code == kZeroShift ? i : -1;
          for (int k = 0; k < cnt; ++k) {  // 分岐なしの詰め込み
            const int jj = order[k0 + k];
            jo[m] = jj;
            so[m] = code;
            m += (q[k] < rl2) & (jj != self);
          }
        }
      }
    nl.begin[i + 1] = static_cast<int>(m);
  }
  std::fill(nl.begin.begin() + own + 1, nl.begin.end(), static_cast<int>(m));
  nl.used = m;
  nl.skin = skin;
  nl.ref_pos = s.pos;
  ++nl.builds;
}

// どれか 1 原子でもスキンの半分より動いたら作り直す。
// 2 原子が向かい合って動いても、リスト外の対がカットオフ内に入らないことが保証できる。
inline bool needs_rebuild(const System& s, const NeighborList& nl) {
  if (nl.begin.size() != s.z.size() + 1 || nl.ref_pos.size() != s.pos.size()) return true;
  const double lim = 0.25 * nl.skin * nl.skin;
  const std::size_t n = s.z.size();
  double worst = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = s.pos[3 * i] - nl.ref_pos[3 * i];
    const double y = s.pos[3 * i + 1] - nl.ref_pos[3 * i + 1];
    const double z = s.pos[3 * i + 2] - nl.ref_pos[3 * i + 2];
    worst = std::max(worst, x * x + y * y + z * z);
  }
  return worst >= lim;
}

// 必要なときだけ作り直す。作り直したら true。
inline bool update_neighbors(System& s, double rcut, double skin, NeighborList& nl) {
  if (nl.skin == skin && !needs_rebuild(s, nl)) return false;
  wrap(s);
  build_cells(s, rcut, skin, nl);
  return true;
}

}  // namespace mlip
