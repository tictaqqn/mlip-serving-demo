// CUDA 版のホスト側。系をつなげて 1 つのバッチにし、送って、起動して、受け取る。
//
// 1 回の計算で GPU とやり取りするのは、上りと下りの 1 回ずつ。途中の起動は投げっぱなしにして、最後に 1 度だけ待つ。
// 送るものも受け取るものも、あらかじめ 1 本のページ固定メモリに並べておく。
#include <algorithm>
#include <cstdio>
#include <limits>
#include <new>
#include <stdexcept>

#include "kernels.hpp"

namespace mlip::gpu {
namespace {

struct Full : std::bad_alloc {  // 標準の what() は "std::bad_alloc" だけで、GPU のメモリのことだと分からない
  const char* what() const noexcept override { return "GPU のメモリが足りません。ほかのプログラムが使っていないか、nvidia-smi で確かめてください"; }
};
void check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  cudaGetLastError();  // 失敗の記録は、読むまで残る。消しておかないと、次のバッチの起動まで失敗したことになる
  if (e == cudaErrorMemoryAllocation) throw Full();
  const std::string text = std::string("CUDA: ") + what + ": " + cudaGetErrorString(e);
  const int code = static_cast<int>(e);
  if ((code >= 700 && code < 800) || code == 214 || code == 226) throw Lost(text);  // 多くは、プロセスを終えるしかないと文書にある
  throw std::runtime_error(text);
}

// 起動に失敗したら、残りは起動しない。後のパスが、書かれていない近傍の番号をたどって範囲外に出てしまう
void launched() { check(cudaGetLastError(), "カーネルの起動"); }

std::string version(int v) { return std::to_string(v / 1000) + "." + std::to_string(v / 10 % 100); }

// 足りなくなったときだけ取り直すメモリ
class Buffer {
 public:
  explicit Buffer(bool on_host) : host_(on_host) {}
  ~Buffer() { release(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  char* reserve(std::size_t bytes) {
    if (bytes > size_) {
      release();
      const std::size_t want = bytes + bytes / 4;  // 少しずつ大きくなる依頼のたびに取り直さないように
      check(host_ ? cudaHostAlloc(&p_, want, cudaHostAllocDefault) : cudaMalloc(&p_, want), "メモリの確保");
      size_ = want;
    }
    return static_cast<char*>(p_);
  }
  void release() {
    if (p_) host_ ? cudaFreeHost(p_) : cudaFree(p_);
    p_ = nullptr, size_ = 0;
  }

 private:
  bool host_;
  void* p_ = nullptr;
  std::size_t size_ = 0;
};

// 1 本のメモリを配列に切り分ける。先頭をキャッシュ行の 2 倍 (256 バイト) にそろえるので、[原子][32] の行は必ず 1 本の行に収まる
class Slicer {
 public:
  template <class T>
  std::size_t add(std::size_t count) {
    const std::size_t at = end_;
    end_ += (count * sizeof(T) + 255) / 256 * 256;
    return at;
  }
  std::size_t end() const { return end_; }

 private:
  std::size_t end_ = 0;
};

struct Base {
  char* p;
  template <class T>
  T* at(std::size_t offset) const { return reinterpret_cast<T*>(p + offset); }
};

class Cuda final : public Engine {
 public:
  Cuda(const Model& m, int device) : device_(device), rows_(m.rows) {
    check(cudaSetDevice(device), "GPU の選択");
    check(cudaStreamCreate(&stream_), "ストリームの作成");
    Slicer s;
    const std::size_t net = s.add<Net>(1), table = s.add<Poly>(m.table.size());
    char *const h = stage_.reserve(s.end()), *const d = model_.reserve(s.end());
    std::memcpy(h + net, &m.net, sizeof m.net);
    std::memcpy(h + table, m.table.data(), m.table.size() * sizeof(Poly));
    check(cudaMemcpyAsync(d, h, s.end(), cudaMemcpyHostToDevice, stream_), "重みの転送");
    check(cudaStreamSynchronize(stream_), "重みの転送");
    net_ = reinterpret_cast<const Net*>(d + net), table_ = reinterpret_cast<const Poly*>(d + table);

    // カーネルは最初の起動のときに読み込まれるので、1 回目だけ遅い。サーバの見積もりが狂わないように、ここで済ませておく
    double x[6] = {0, 0, 0, 2.7, 0, 0}, v[6] = {}, f[6];
    const uint8_t z[2] = {};
    Task t;
    t.n = 2, t.z = z, t.pos = x, t.force = f, t.vel = v, t.fresh = true;
    run(&t, 1);
  }
  ~Cuda() override {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
  }

  void run(Task* tasks, int count) override {
    check(cudaSetDevice(device_), "GPU の選択");
    int n = 0, steps = 0;
    bool moves = false;
    for (int k = 0; k < count; ++k) {
      const Task& t = tasks[k];
      n += t.n, steps = std::max(steps, t.steps), moves |= t.vel != nullptr;
      for (int d = 0; d < 3; ++d)
        if (t.periodic[d] && !(t.box[d] >= kCutoff)) throw std::runtime_error("周期方向の箱は、カットオフ (5 A) 以上でなければなりません");
    }
    if (!n) return;
    try {
      while (!attempt(tasks, count, n, steps, moves)) {}
    } catch (...) {
      cudaStreamSynchronize(stream_);  // 投げてしまった転送や起動が、まだメモリを使っているかもしれない
      cudaGetLastError();
      work_.release(), cap_ = kRoom;  // 密な系のために広げた近傍の置き場も元に戻す。残すと、入るはずのバッチまで断り続ける
      throw;
    }
  }

 private:
  // 1 回ぶん。近傍の置き場が足りなかったら、広げて false を返す
  bool attempt(Task* tasks, int nsys, int n, int steps, bool moves) {
    const std::size_t N = n, S = nsys, R = steps;
    // 送るもの。足し込む先はゼロで上書きして一緒に送る (cudaMemset を呼ぶより起動が少なくて済む)
    Slicer up;
    const auto cell = up.add<Cell>(S), sys = up.add<int>(N), pos = up.add<int4>(N);
    const auto vel = up.add<float>(moves ? 3 * N : 0), walk = up.add<long long>(moves ? 3 * N : 0);
    const auto energy = up.add<unsigned long long>(R * S), kinetic = up.add<unsigned long long>(R * S);
    const auto edges = up.add<int>(S), flags = up.add<int>(S), need = up.add<int>(1);
    // GPU の中だけで使うもの。力は、受け取るものがひと続きになるように先頭に置く
    Slicer all = up;
    const auto force = all.add<float>(3 * N);
    const std::size_t down = all.end();
    const auto edge = all.add<float4>(N * static_cast<std::size_t>(cap_)), number = all.add<int>(N);
    std::size_t feature[6];
    for (std::size_t& f : feature) f = all.add<float>(N * F);

    Base h{stage_.reserve(down)}, d{work_.reserve(all.end())};
    std::memset(h.p + walk, 0, up.end() - walk);
    for (int k = 0, at = 0; k < nsys; at += tasks[k++].n) pack(tasks[k], k, at, h.at<Cell>(cell)[k], h.at<int>(sys) + at, h.at<int4>(pos) + at, h.at<float>(vel) + 3 * std::size_t(at));

    Batch b{};
    b.n = n, b.nsys = nsys, b.cap = cap_, b.rows = rows_, b.net = net_, b.table = table_;
    b.cell = d.at<Cell>(cell), b.sys = d.at<int>(sys), b.pos = d.at<int4>(pos), b.walk = d.at<long long>(walk);
    b.vel = d.at<float>(vel), b.force = d.at<float>(force), b.edge = d.at<float4>(edge), b.count = d.at<int>(number);
    float** const row[6] = {&b.t0, &b.h1, &b.x1, &b.g1, &b.a1, &b.a0};
    for (int k = 0; k < 6; ++k) *row[k] = d.at<float>(feature[k]);
    b.energy = d.at<unsigned long long>(energy), b.kinetic = d.at<unsigned long long>(kinetic);
    b.edges = d.at<int>(edges), b.flags = d.at<int>(flags), b.need = d.at<int>(need);

    const int blocks = (n + kWarps - 1) / kWarps, threads = 32 * kWarps;
    check(cudaMemcpyAsync(d.p, h.p, up.end(), cudaMemcpyHostToDevice, stream_), "座標の転送");
    for (int k = 0; k < steps; ++k) {
      MLIP_LAUNCH(pass1, blocks, threads, stream_, b, k), launched();
      MLIP_LAUNCH(pass2, blocks, threads, stream_, b, k), launched();
      MLIP_LAUNCH(pass3, blocks, threads, stream_, b, k), launched();
      MLIP_LAUNCH(pass4, blocks, threads, stream_, b, k), launched();
    }
    const std::size_t from = moves ? vel : energy;
    check(cudaMemcpyAsync(h.p + from, d.p + from, down - from, cudaMemcpyDeviceToHost, stream_), "結果の転送");
    check(cudaStreamSynchronize(stream_), "計算");

    if (const int most = *h.at<int>(need); most > cap_) {
      cap_ = (most + most / 8 + 31) / 32 * 32;
      return false;
    }
    for (int k = 0, at = 0; k < nsys; at += tasks[k++].n) {
      const std::size_t o = 3 * std::size_t(at);
      unpack(tasks[k], h.at<long long>(energy) + k, h.at<long long>(kinetic) + k, S, h.at<int>(edges)[k], h.at<int>(flags)[k], h.at<float>(force) + o, h.at<float>(vel) + o, h.at<long long>(walk) + o);
    }
    return true;
  }

  // 整数座標の 1 目盛り [A]。周期軸は箱の 2^32 分の 1。周期でない軸は、桁あふれで反対側とつながって見えないだけの広さを取る
  static double grid(const Task& t, int d) {
    if (t.periodic[d]) return t.box[d] / 4294967296.0;
    double lo = 0, hi = 0;
    for (int i = 0; i < t.n; ++i) {
      const double x = t.pos[3 * std::size_t(i) + d];
      lo = i ? std::min(lo, x) : x, hi = i ? std::max(hi, x) : x;
    }
    double span = 1024;  // 2 の累乗にしておくと、座標が目盛りの整数倍に誤差なく直る。500 A 以下の系なら 1 目盛りは 2.4e-7 A
    while (span < hi - lo + 520) span *= 2;
    return span / 4294967296.0;
  }

  static void pack(const Task& t, int index, int first, Cell& c, int* sys, int4* pos, float* vel) {
    c = Cell{};
    c.begin = first, c.end = first + t.n, c.steps = t.steps;
    c.most = std::numeric_limits<long long>::max() / std::max(1, t.n);
    double ticks[3];  // 1 A あたりの目盛りの数
    for (int d = 0; d < 3; ++d) {
      const double step = grid(t, d);
      ticks[d] = 1 / step;
      c.step[d] = static_cast<float>(step), c.ticks[d] = static_cast<float>(ticks[d]);
      if (t.periodic[d]) c.box[d] = static_cast<float>(t.box[d]), c.reach[d] = t.box[d] < 2 * kCutoff + 1e-3;
    }
    for (int i = 0; i < t.n; ++i) {
      const double* x = t.pos + 3 * std::size_t(i);
      const auto tick = [&](int d) { return static_cast<int>(static_cast<unsigned>(std::llrint(x[d] * ticks[d]))); };  // 下の 32 ビットだけ残す
      sys[i] = index;
      pos[i] = {tick(0), tick(1), tick(2), t.z[i]};
    }
    if (!t.vel) return;
    std::copy(t.vel, t.vel + 3 * std::size_t(t.n), vel);
    const double keep = static_cast<float>(std::exp(-t.gamma * t.dt));  // 揺らぎは丸めたあとの値に合わせる。摩擦が弱いとき、温度がずれないように
    c.moves = 1, c.fresh = t.fresh, c.stop = t.stop, c.seed = t.seed, c.step0 = t.step;
    c.dt = static_cast<float>(t.dt), c.keep = static_cast<float>(keep), c.noise = static_cast<float>(std::sqrt((1 - keep * keep) * kBoltzmann * t.temperature));
  }

  static void unpack(Task& t, const long long* energy, const long long* kinetic, std::size_t stride, int edges, int flags, const float* force, const float* vel, const long long* walk) {
    constexpr double unit = 1.0 / kFix;
    for (int s = 0; s < t.steps; ++s) {
      if (t.energies) t.energies[s] = static_cast<double>(energy[s * stride]) * unit;
      if (t.kinetics) t.kinetics[s] = static_cast<double>(kinetic[s * stride]) * unit;
    }
    t.energy = flags & (kClose | kBroken) ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(energy[(t.steps - 1) * stride]) * unit;
    t.blown = flags & kBlown;
    t.edges = edges / std::max(1, t.steps);
    const std::size_t n3 = 3 * std::size_t(t.n);
    std::copy(force, force + n3, t.force);
    if (!t.vel) return;
    std::copy(vel, vel + n3, t.vel);
    for (int d = 0; d < 3; ++d) {
      const double step = grid(t, d), ticks = 1 / step;
      for (std::size_t k = d; k < n3; k += 3) t.pos[k] = static_cast<double>(std::llrint(t.pos[k] * ticks) + walk[k]) * step;
    }
  }

  static constexpr int kRoom = 96;  // 1 原子の近傍の置き場の、最初の広さ。常圧の金属なら 40〜60 個
  static_assert(kRoom % 4 == 0, "カーネルは辺を 4 本ずつ読む");
  int device_, rows_, cap_ = kRoom;
  cudaStream_t stream_{};
  Buffer model_{false}, work_{false}, stage_{true};
  const Net* net_ = nullptr;
  const Poly* table_ = nullptr;
};

}  // namespace

int count(std::string* why) {
  int n = 0, driver = 0;
  const cudaError_t e = cudaGetDeviceCount(&n);
  if (e == cudaSuccess && n > 0) return n;
  cudaGetLastError();
  if (!why) return 0;
  if (e == cudaErrorNoDevice || e == cudaSuccess) {
    *why = "NVIDIA の GPU が見つかりません (環境変数 CUDA_VISIBLE_DEVICES で隠れていないかも確かめてください)";
  } else if (e != cudaErrorInsufficientDriver) {
    *why = cudaGetErrorString(e);
  } else if (cudaDriverGetVersion(&driver) != cudaSuccess || !driver) {
    *why = "NVIDIA のドライバが見つかりません";
  } else {
    *why = "ドライバが古すぎます (ドライバは CUDA " + version(driver) + " まで、このビルドは " + version(CUDART_VERSION) + ")。ドライバを新しくするか、古い CUDA Toolkit でビルドし直してください";
  }
  return 0;
}

Info describe(int device) {
  cudaDeviceProp p;
  check(cudaGetDeviceProperties(&p, device), "GPU の情報");
#ifdef __CUDACC__
  return {p.name, p.totalGlobalMem, false};
#else
  return {p.name, p.totalGlobalMem, true};
#endif
}

std::unique_ptr<Engine> Engine::create(const Model& model, int device) { return std::make_unique<Cuda>(model, device); }

}  // namespace mlip::gpu
