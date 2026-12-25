// GPU で動く部分。式と手順は src/core/engine.hpp の FusedEngine (表引き) と同じ。
//
//   1 ワープ (32 スレッド) = 1 原子、1 レーン (スレッド) = 特徴量 1 つ
//
// 特徴量が 32 次元なので、ワープの 32 レーンにちょうど 1 つずつ割り当たる。近傍 1 つのメッセージで触るのは 128 バイトの行が
// 6 本 (辺が 1 本、表の係数が 4 本、送信側の特徴が 1 本) で、係数と特徴の行は 32 レーンで隙間なく分け合う。1 スレッドに 1 原子を
// 持たせると (web/gpu.js の書き方)、32 スレッドがばらばらの近傍を見て、同じ行を 16 バイトずつ 8 回に分けて読むので、行に触る
// 回数が延べ 5〜6 倍になる。近傍の数が原子ごとに違っても、ほかのレーンを待って遊ぶことがないのも利点。
//
// パスは「近傍の原子が書いた値を読む直前」で切る。カーネルの起動の境目が、そのまま同期になる。
//   pass1  近傍探索 → 1 段目のメッセージ → 更新                   x1 を書く
//   pass2  2 段目のメッセージ → 更新 → 読み出し → 2 段目の逆伝播    a1 とエネルギーを書く
//   pass3  逆向きのメッセージと、2 段目の力 → 1 段目の逆伝播      a0 を書く
//   pass4  1 段目の力。MD なら続けて速度と座標も進める
//
// FP64 は使わない。GeForce では FP32 の 1/32 から 1/64 の速さしか出ないので、精度が要る座標とエネルギーの和は整数で持つ。
#pragma once
#include "gpu.hpp"
#include "portable.hpp"

namespace mlip::gpu {

inline constexpr int kWarps = 4;              // 1 ブロックのワープ数。1 だと、同時に載るワープの数がブロック数の上限で頭打ちになる
inline constexpr unsigned kAll = 0xffffffffu; // 合流する相手はいつも全レーン。そのため、途中で抜けるときは必ずワープごと抜ける
static_assert(F == 32 && H == 32, "特徴量の次元とワープの幅が同じであることを前提にしている");

// 系 1 つぶんの条件
struct Cell {
  float step[3], ticks[3]; // 整数座標の 1 目盛り [A] と、その逆数
  float box[3];            // 箱 [A]。周期でない軸は 0
  int reach[3];            // 1 なら、その軸は前後の周期像も順に調べる (箱がカットオフの 2 倍に満たないとき)
  int begin, end;          // 原子の範囲
  long long most;          // 1 原子のエネルギーの上限 (固定小数点)。全原子がこれでも、系の和は桁あふれしない
  int steps;               // 力を計算する回数。これを終えた系は、残りの起動では何もしない
  int moves, fresh, stop;  // MD で動かすか。残り 2 つは Task と同じ
  float dt, keep, noise;   // 時間刻み、熱浴で速度に残す割合、揺らぎの大きさ (質量を除く)
  unsigned long long seed, step0;  // 乱数の種と、このバッチの前までに終えたステップ数
};

struct Batch {
  int n, nsys, cap, rows;  // 原子数、系の数、1 原子の近傍の置き場、表の 1 段あたりの行数
  const Net* net;
  const Poly* table;       // [段][行]
  const Cell* cell;        // [nsys]
  const int* sys;          // [n] 原子が属する系
  // 座標は、箱の 1 辺を 2^32 等分した整数。桁あふれが周期境界の折り返しと一致するので、引き算をするだけで一番近い像との差に
  // なる。どこにいても目の粗さが同じで、FP32 の座標のように原点から離れると粗くなることもない。w は元素の番号
  int4* pos;               // [n]
  long long* walk;         // [3n] 出発点から動いた目盛りの数。折り返さないので、ホストが座標の続きを求められる
  float *vel, *force;      // [3n]
  float4* edge;            // [n][cap] (r_ij, 相手)
  int* count;              // [n] 近傍の数
  float *t0, *h1, *x1, *g1, *a1, *a0;  // [n][F]
  unsigned long long *energy, *kinetic;  // [回][系] 固定小数点。負の数は 2 の補数 (64 ビットの atomicAdd は符号なししかない)
  int *edges, *flags, *need;           // [系] 辺の数、[系] 異常の印、[1] 見つかった近傍の最大数
};

enum Flag {
  kClose = 1,   // 1 A より近い相手がいる。表はその内側を持たないので、もっともらしい値を返してはいけない
  kBroken = 2,  // 有限でない値か、固定小数点に収まらない値が出た
  kBlown = 4,   // MD が発散した
};

// ---------------------------------------------------------------- 部品

struct Me {
  int lane, atom;
  float* shared;  // 自分のワープの共有メモリ [32]
};
__device__ __forceinline__ Me whoami(float (*all)[32]) {
  const int w = threadIdx.x / 32;
  return {static_cast<int>(threadIdx.x % 32), static_cast<int>(blockIdx.x) * kWarps + w, all[w]};
}

__device__ __forceinline__ float act(float x) { return 0.5f * (x + sqrtf(x * x + 4.0f)) - 1.0f; }
__device__ __forceinline__ float dact(float x) { return 0.5f * (1.0f + x / sqrtf(x * x + 4.0f)); }

// y = x M。x[b] はレーン b が持っている。いったん共有メモリに並べ、レーン c が M の c 列目との内積を取る
__device__ __forceinline__ float times(const Me& me, float x, const float (*m)[32]) {
  me.shared[me.lane] = x;
  __syncwarp();  // 32 個そろうまで待つ
  float y = 0;
  for (int b = 0; b < 32; ++b) y += me.shared[b] * m[b][me.lane];
  __syncwarp();  // 全員が読み終わるまで、次の書き込みをさせない
  return y;
}

// 32 レーンの和
template <class T>
__device__ __forceinline__ T sum(T v) {
  for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(kAll, v, k);
  return v;
}
__device__ __forceinline__ bool any(bool p) { return __ballot_sync(kAll, p) != 0; }

// エネルギーは固定小数点で足す。整数の和は順番によらないので、何と同じバッチに入っても 1 ビットも変わらない。
// 固定小数点は NaN を表せないので、範囲を外れた値は ok を偽にして知らせる (NaN との比較は必ず偽になる)
__device__ __forceinline__ long long fixed(float e, bool& ok) {
  ok = fabsf(e) < 262144.0f;  // 32 レーンぶん足しても int64 に収まる
  return ok ? llrintf(e * kFix) : 0;
}

// 辺の相手。通し番号と元素を 1 つの整数に詰めてある
__device__ __forceinline__ float peer(int atom, int z) { return __int_as_float(static_cast<int>(static_cast<unsigned>(atom) << 3 | static_cast<unsigned>(z))); }
__device__ __forceinline__ unsigned atom_of(float4 e) { return static_cast<unsigned>(__float_as_int(e.w)) >> 3; }
__device__ __forceinline__ int z_of(float4 e) { return __float_as_int(e.w) & 7; }

// ---------------------------------------------------------------- 近傍探索

__device__ __forceinline__ float apart(int a, int b, float step) {
  const unsigned gap = static_cast<unsigned>(a) - static_cast<unsigned>(b);
  return static_cast<float>(static_cast<int>(gap)) * step;
}

// 自分の系の全原子を 32 個ずつ、32 レーンで同時に調べる。当たったレーンは、自分より前にいる当たりの数だけずらして詰める。
// 総当たりだが、500 原子でも推論全体の 1 割ほどの仕事にしかならない。数千原子を超える系には、マスに切って探す工夫が要る。
__device__ inline int search(const Batch& b, const Cell& c, const Me& me, bool& close) {
  constexpr float rc2 = static_cast<float>(kCutoff * kCutoff);
  const int4 here = b.pos[me.atom];
  float4* const out = b.edge + static_cast<size_t>(me.atom) * b.cap;
  const unsigned before = (1u << me.lane) - 1;
  int found = 0;
  bool inside = false;
  for (int sx = -c.reach[0]; sx <= c.reach[0]; ++sx)
    for (int sy = -c.reach[1]; sy <= c.reach[1]; ++sy)
      for (int sz = -c.reach[2]; sz <= c.reach[2]; ++sz) {
        const bool home = !(sx | sy | sz);
        for (int first = c.begin; first < c.end; first += 32) {
          const int j = first + me.lane;
          bool hit = false;
          float4 e = make_float4(0, 0, 0, 0);
          if (j < c.end) {
            const int4 p = b.pos[j];
            e.x = apart(p.x, here.x, c.step[0]) + sx * c.box[0];
            e.y = apart(p.y, here.y, c.step[1]) + sy * c.box[1];
            e.z = apart(p.z, here.z, c.step[2]) + sz * c.box[2];
            e.w = peer(j, p.w);
            const float u = e.x * e.x + e.y * e.y + e.z * e.z;
            hit = u < rc2 && !(home && j == me.atom);
            inside |= hit && u < 1.0f;
          }
          const unsigned hits = __ballot_sync(kAll, hit);
          const int at = found + __popc(hits & before);
          if (hit && at < b.cap) out[at] = e;
          found += __popc(hits);
        }
      }
  // 辺は 4 本ずつ処理する。端数は、カットオフちょうど (フィルタが 0 になる距離) に置いた自分自身で埋める
  const int at = found + me.lane;
  if (at < (found + 3) / 4 * 4 && at < b.cap) out[at] = make_float4(static_cast<float>(kCutoff), 0, 0, peer(me.atom, 0));
  close = any(inside);
  __syncwarp();  // 詰めた辺は、このあとほかのレーンも読む
  return found;
}

// ---------------------------------------------------------------- 辺のループ

// フィルタは距離だけの関数なので、u = r^2 を等分した区間ごとの 3 次式にしてある。自分のレーンの係数と、区間の中の位置
struct Cubic {
  float4 c;
  float f;
};
__device__ __forceinline__ float value(const Cubic& s) { return s.c.x + s.f * (s.c.y + s.f * (s.c.z + s.f * s.c.w)); }
__device__ __forceinline__ float slope(const Cubic& s) { return s.c.y + s.f * (2 * s.c.z + 3 * s.f * s.c.w); }

// 自分の辺を回る。fetch(辺) が相手の特徴を読み、use(辺, フィルタ, 読んだもの) が計算する。
// 先に 4 本ぶんの読み出しを全部出してから計算に入る。1 本ずつだと、表の行が L1 になければ、ワープは辺のたびに 200 クロックほど止まる
template <class Fetch, class Use>
__device__ __forceinline__ void each_edge(const Batch& b, const Me& me, int layer, int count, Fetch fetch, Use use) {
  const float4* const edge = b.edge + static_cast<size_t>(me.atom) * b.cap;
  const Poly* const table = b.table + layer * b.rows;
  const float inv_h = b.net->inv_h;
  for (int q = 0; q < count; q += 4) {
    float4 e[4];
    for (int k = 0; k < 4; ++k) e[k] = edge[q + k];
    __syncwarp();  // この 2 つの合流は、コンパイラが読み出しを計算の合間に散らすのを止めるためのもの。待ち合わせの意味はない
    Cubic s[4];
    decltype(fetch(e[0])) x[4];
    for (int k = 0; k < 4; ++k) {
      const float t = fmaxf(0.0f, (e[k].x * e[k].x + e[k].y * e[k].y + e[k].z * e[k].z - 1.0f) * inv_h);
      const int row = static_cast<int>(t);
      s[k] = {*reinterpret_cast<const float4*>(table[row].c[me.lane]), t - row};
      x[k] = fetch(e[k]);
    }
    __syncwarp();
    for (int k = 0; k < 4; ++k) use(e[k], s[k], x[k]);
  }
}

// m_i = sum_j s(r_ij) x_j。sent(辺) が送信側の特徴を返す
template <class Sent>
__device__ __forceinline__ float gather(const Batch& b, const Me& me, int layer, int count, Sent sent) {
  float m = 0;
  each_edge(b, me, layer, count, sent, [&](float4, const Cubic& s, float x) { m += value(s) * x; });
  return m;
}

// 逆伝播で辺を回る。逆向きのメッセージ sum_j s(r_ij) a_j と、この段の力 sum_j s'(r_ij) (a_i x_j + a_j x_i) r_ij を 1 度に求める。
// どちらも同じ係数と a_j を使うので、別々に回るより読み出しが少ない。pair(辺) は {a_j, x_j} を返す
struct Pair {
  float a, x;
};
struct Back {
  float message;  // レーンごと
  float force;    // レーン 0, 1, 2 が x, y, z
};
template <class Fetch>
__device__ __forceinline__ Back backward(const Batch& b, const Me& me, int layer, Pair i, Fetch pair) {
  float m = 0, fx = 0, fy = 0, fz = 0;
  each_edge(b, me, layer, b.count[me.atom], pair, [&](float4 e, const Cubic& s, Pair j) {
    const float v = slope(s) * (i.a * j.x + j.a * i.x);  // 32 レーンの和は、辺ごとではなく最後に 1 度だけ取る
    m += value(s) * j.a, fx += v * e.x, fy += v * e.y, fz += v * e.z;
  });
  fx = sum(fx), fy = sum(fy), fz = sum(fz);
  return {m, me.lane == 0 ? fx : me.lane == 1 ? fy : fz};
}

// ---------------------------------------------------------------- パス
// step は、このバッチの中で何回目の計算か

__global__ void pass1(const Batch b, int step) {
  MLIP_SHARED(shared, kWarps);
  const Me me = whoami(shared);
  if (me.atom >= b.n) return;
  const int home = b.sys[me.atom], lane = me.lane;
  const Cell c = b.cell[home];  // 参照のままだと、探索のループが 1 周ごとに読み直す
  if (step >= c.steps) return;
  const Net& net = *b.net;
  const int z = b.pos[me.atom].w;

  bool close;
  const int found = search(b, c, me, close), count = min(found, b.cap);
  if (lane == 0) {
    b.count[me.atom] = count;
    atomicAdd(b.edges + home, count);
    if (found > b.cap) atomicMax(b.need, found);  // あふれた。ホストが置き場を広げて、最初からやり直す
    if (close) atomicOr(b.flags + home, kClose);
  }

  const Net::Layer& y = net.layer[0];
  const float m = gather(b, me, 0, count, [&](float4 e) { return net.x0[z_of(e)][lane]; });
  const float t = y.c[lane] + times(me, m * y.gate[z][lane], y.u1);
  const float h = net.emb[z][lane] + times(me, act(t), y.u2);
  const float x = times(me, h, net.v1);
  const size_t at = static_cast<size_t>(me.atom) * F + lane;
  b.t0[at] = t, b.h1[at] = h, b.x1[at] = x;
}

__global__ void pass2(const Batch b, int step) {
  MLIP_SHARED(shared, kWarps);
  const Me me = whoami(shared);
  if (me.atom >= b.n) return;
  const int home = b.sys[me.atom], lane = me.lane;
  const Cell& c = b.cell[home];
  if (step >= c.steps) return;
  const Net& net = *b.net;
  const Net::Layer& y = net.layer[1];
  const int z = b.pos[me.atom].w;
  const size_t at = static_cast<size_t>(me.atom) * F + lane;

  const float m = gather(b, me, 1, b.count[me.atom], [&](float4 e) { return b.x1[static_cast<size_t>(atom_of(e)) * F + lane]; });
  const float t = y.c[lane] + times(me, m * y.gate[z][lane], y.u1);
  const float h = b.h1[at] + times(me, act(t), y.u2);
  const float q = net.rb[lane] + times(me, h, net.r);
  bool ok;
  const long long e = sum(fixed(act(q) * net.w[lane], ok)) - net.e0[z];
  const bool broken = any(!ok);
  if (lane == 0) {
    atomicAdd(b.energy + step * b.nsys + home, static_cast<unsigned long long>(e));
    if (broken || e > c.most || e < -c.most) atomicOr(b.flags + home, kBroken);
  }

  const float g = times(me, dact(q) * net.w[lane], net.rt);
  const float gt = times(me, g, y.u2t) * dact(t);
  b.g1[at] = g, b.a1[at] = times(me, gt, y.u1t) * y.gate[z][lane];
}

__global__ void pass3(const Batch b, int step) {
  MLIP_SHARED(shared, kWarps);
  const Me me = whoami(shared);
  if (me.atom >= b.n) return;
  const int lane = me.lane;
  if (step >= b.cell[b.sys[me.atom]].steps) return;
  const Net& net = *b.net;
  const Net::Layer& y = net.layer[0];
  const int z = b.pos[me.atom].w;
  const size_t at = static_cast<size_t>(me.atom) * F + lane;

  const Back p = backward(b, me, 1, {b.a1[at], b.x1[at]}, [&](float4 e) {
    const size_t j = static_cast<size_t>(atom_of(e)) * F + lane;
    return Pair{b.a1[j], b.x1[j]};
  });
  if (lane < 3) b.force[3 * static_cast<size_t>(me.atom) + lane] = p.force;  // 残りは pass4 が足す
  const float g = b.g1[at] + times(me, p.message, net.v1t);
  const float gt = times(me, g, y.u2t) * dact(b.t0[at]);
  b.a0[at] = times(me, gt, y.u1t) * y.gate[z][lane];
}

// ---- MD の乱数。カウンタ (種, ステップ, 原子, 軸) だけで決まるので、どのバッチのどこに入っても同じ揺らぎになる (Philox4x32-10)
__device__ __forceinline__ uint4 philox(uint4 c, uint2 key) {
  for (int k = 0; k < 10; ++k) {
    const unsigned long long p = 0xD2511F53ull * c.x, q = 0xCD9E8D57ull * c.z;
    c = make_uint4(static_cast<unsigned>(q >> 32) ^ c.y ^ key.x, static_cast<unsigned>(q), static_cast<unsigned>(p >> 32) ^ c.w ^ key.y, static_cast<unsigned>(p));
    key.x += 0x9E3779B9u, key.y += 0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ float normal(uint4 r) {  // Box-Muller
  constexpr float unit = 2.3283064365386963e-10f;   // 2^-32
  return sqrtf(-2 * logf(fminf((r.x + 0.5f) * unit, 1.0f))) * cospif(2 * (r.y * unit));
}

__global__ void pass4(const Batch b, int step) {
  MLIP_SHARED(shared, kWarps);
  const Me me = whoami(shared);
  if (me.atom >= b.n) return;
  const int home = b.sys[me.atom], lane = me.lane;
  const Cell& c = b.cell[home];
  if (step >= c.steps) return;
  const Net& net = *b.net;
  const int z = b.pos[me.atom].w;
  const float a0 = b.a0[static_cast<size_t>(me.atom) * F + lane];
  const Back p = backward(b, me, 0, {a0, net.x0[z][lane]}, [&](float4 e) { return Pair{b.a0[static_cast<size_t>(atom_of(e)) * F + lane], net.x0[z_of(e)][lane]}; });

  // ここから先はレーン 0, 1, 2 が x, y, z を受け持つ
  const size_t axis = 3 * static_cast<size_t>(me.atom) + lane;
  float f = 0;
  if (lane < 3) b.force[axis] = f = 2 * net.inv_h * (b.force[axis] + p.force);  // d/du を d/dr に直す
  if (!c.moves) return;

  // 速度 Verlet と熱浴。src/core/md.hpp の end_step と begin_step を続けて行う。
  // ここで座標を書いてよいのは、pass4 が近傍の座標を読まないから (辺の向きは pass1 が書いたものを使う)
  long long moving = 0;
  bool ok = true;
  if (lane < 3) {
    const float kick = 0.5f * c.dt * net.accel[z] * f;
    float v = b.vel[axis];
    if (!c.fresh || step) {
      v += kick;
      if (c.keep < 1) {
        const unsigned long long k = c.step0 + step - c.fresh;
        const uint4 r = philox(make_uint4(static_cast<unsigned>(k), static_cast<unsigned>(k >> 32), static_cast<unsigned>(me.atom - c.begin), static_cast<unsigned>(lane)),
                               make_uint2(static_cast<unsigned>(c.seed), static_cast<unsigned>(c.seed >> 32)));
        v = c.keep * v + c.noise * net.thermal[z] * normal(r);
      }
    }
    moving = fixed(0.5f / net.accel[z] * v * v, ok);
    if (step + 1 < c.steps || !c.stop) {
      v += kick;
      const float go = c.dt * v;
      ok &= fabsf(go) < 2.5f;  // 1 歩でカットオフの半分も動くなら、もう計算になっていない
      if (ok) {
        const int ticks = static_cast<int>(rintf(go * c.ticks[lane]));
        reinterpret_cast<unsigned*>(b.pos + me.atom)[lane] += static_cast<unsigned>(ticks);
        b.walk[axis] += ticks;
      }
    }
    b.vel[axis] = v;
  }
  moving = sum(moving);
  const bool blown = any(!ok);
  if (lane == 0) {
    atomicAdd(b.kinetic + step * b.nsys + home, static_cast<unsigned long long>(moving));
    if (blown || moving > c.most) atomicOr(b.flags + home, kBlown);
  }
}

}  // namespace mlip::gpu
