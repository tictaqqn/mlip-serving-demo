// CUDA 版の窓口。サーバやテストはこのヘッダだけを読み、CUDA のヘッダには触れない。
//
// 実装は engine.cu (ホスト側) と kernels.hpp (GPU 側)。nvcc が訳すのはその 2 つだけにして、CPU 版のヘッダは混ぜない。
// CPU 版は -march=native で訳すので、同じインライン関数を nvcc でも訳すと、中身の違う 2 つの定義がリンク時に混ざってしまう。
#pragma once
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/types.hpp"

namespace mlip::gpu {

inline constexpr float kFix = 1099511627776.0f;  // エネルギーの固定小数点の倍率 2^40。1 目盛りは 1e-12 eV

// ---- GPU に送る重み。行列は y[c] = sum_b x[b] m[b][c] の向きにそろえ、逆伝播で使う転置も並べておく
struct Net {
  struct Layer {
    float gate[kSpecies][F], u1[F][H], c[H], u2[H][F], u1t[H][F], u2t[F][H];
  } layer[L];
  float emb[kSpecies][F], x0[kSpecies][F];  // x0: 1 段目で送る特徴。元素だけで決まる
  float v1[F][F], v1t[F][F], r[F][H], rb[H], w[H], rt[H][F];
  float accel[kSpecies];    // 力から加速度への係数 kAcc / 質量 [A^2 / (eV fs^2)]
  float thermal[kSpecies];  // その平方根 (熱揺らぎの速さに使う)
  long long e0[kSpecies];   // 孤立原子のエネルギー (固定小数点)
  float inv_h;              // 表の区間の幅の逆数
};
// フィルタの表の 1 行 (u = r^2 の 1 区間): 特徴量ごとの 3 次式の係数。1 レーンが 16 バイトを 1 度に読めるように並べる
struct Poly {
  alignas(16) float c[F][4];
};
struct Model {
  Net net;
  int rows = 0;              // 1 段あたりの行数
  std::vector<Poly> table;   // [段 x rows]
};

// ---- 依頼。系 1 つぶん
struct Task {
  int n = 0;
  const uint8_t* z = nullptr;
  double* pos = nullptr;     // [3n] 箱の外にあってもよい。MD なら、折り返さずに進めた座標で上書きする
  std::array<double, 3> box{};     // 周期軸では 5 A (カットオフ) 以上
  std::array<bool, 3> periodic{};
  double* force = nullptr;   // [3n] 出力
  double energy = 0;         // 最後に計算した座標でのエネルギー [eV]。途中で 1 A より近い対や有限でない値が出たら NaN
  int edges = 0;             // カットオフ内の近傍の延べ数 (1 回の計算あたり)
  int steps = 1;             // 力を計算する回数

  // MD をするときだけ。1 回ごとに「力を計算 → MdSession::end_step → begin_step」を GPU の中で行う。入力も出力も、CPU 版が
  // 力を待っているときと同じ状態 (速度は半分蹴り、座標は進めた後) なので、途中で CPU 版と交代しても続きから計算できる。
  double* vel = nullptr;     // [3n] nullptr なら座標は動かさない
  bool fresh = false;        // まだ 1 度も力を計算していない (MdSession::has_force が偽)
  bool stop = false;         // 最後の計算のあとは begin_step をせず、そのステップの終わりの状態で返す
  bool blown = false;        // 出力: MD が発散した
  double dt = 0, temperature = 0, gamma = 0;
  uint64_t seed = 0, step = 0;             // 乱数の種と、これまでに終えたステップ数
  double *energies = nullptr, *kinetics = nullptr;  // [steps] 1 回ごとのポテンシャルと運動エネルギー。要らなければ nullptr
};

struct Info {
  std::string name;
  std::size_t memory = 0;    // [バイト]
  bool emulated = false;     // CPU の上でまねているだけ (emulate.hpp)
};

// GPU が止まり、プロセスを起動し直すまで使えなくなった (カーネルが不正な番地を触った、長すぎて打ち切られた、など)
struct Lost : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// 使える GPU の数。0 なら、why に理由を書く
int count(std::string* why = nullptr);
Info describe(int device);

// GPU 1 台ぶん。1 つのスレッドから使う (スレッドごとに別々に作れば、同じ GPU を何本かで使ってもよい)
class Engine {
 public:
  static std::unique_ptr<Engine> create(const Model& model, int device);
  virtual ~Engine() = default;
  // まとめて計算する。GPU のメモリが足りなければ std::bad_alloc、GPU が止まれば Lost、そのほかの失敗は std::runtime_error を投げる。
  // Lost 以外は、そのまま次の計算に使ってよい。
  virtual void run(Task* tasks, int n) = 0;
};

}  // namespace mlip::gpu
