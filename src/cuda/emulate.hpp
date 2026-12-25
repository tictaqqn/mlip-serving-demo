// CUDA のカーネルを CPU の上で動かすための、テスト用の代用品。GPU も CUDA も要らない。速さの目安にはならない。
//
// 1 レーンを 1 本のファイバにして、合流点 (__syncwarp など) まで順に進める。GPU で動かす前に見つけたいのは競合と合流の
// 間違いなので、そこは本物より厳しくしてある。
//   - レーンを進める順番を合流点ごとに入れ替える。順番に頼ったカーネルは、答えが変わるので分かる
//   - 32 レーンが同じ行の合流点にそろわなければ、その場で止める (本物では未定義の動作になる)
//   - 共有メモリと GPU のメモリは、確保したときに NaN になるビット列で埋める
//   - GPU のメモリは、カーネルと転送の最中以外は読み書きできない。ホストが触れば落ちる
//   - 転送と起動は、cudaStreamSynchronize が呼ばれるまで実行しない。待たずに結果を読めば、古い値が見える
// -fsanitize=thread で訳すと、レーンどうしの競合を直接検出する (実際には 1 本ずつ動いていても、合流点をはさまない
// 書き込みと読み出しが重なれば報告される)。-fsanitize=address では範囲外の読み書きを検出する。
#pragma once
#include <setjmp.h>
#include <sys/mman.h>
#include <ucontext.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define __SANITIZE_THREAD__ 1
#endif
#if __has_feature(address_sanitizer)
#define __SANITIZE_ADDRESS__ 1
#endif
#endif
#ifdef __SANITIZE_THREAD__
#include <sanitizer/tsan_interface.h>
extern "C" void AnnotateIgnoreWritesBegin(const char*, int);
extern "C" void AnnotateIgnoreWritesEnd(const char*, int);
#endif
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#endif

// エミュレータ自身の帳簿は、レーンどうしが合流せずに触る。検査の対象から外す
#define MLIP_QUIET __attribute__((no_sanitize("thread")))

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wclobbered"  // setjmp をまたいで使う変数は、値を変えないものだけにしてある
#endif

#define __global__ static
#define __device__ static
#define __forceinline__ inline __attribute__((always_inline))

struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

inline thread_local uint3 threadIdx, blockIdx, blockDim;

namespace emu {

[[noreturn]] inline void die(const char* what, int a = 0, int b = 0) {
  std::fprintf(stderr, "エミュレータ: %s (%d, %d)、ブロック %u、レーン %u\n", what, a, b, blockIdx.x, threadIdx.x);
  std::abort();
}

// ---- 1 ブロックぶんのファイバ
constexpr int kLanes = 32, kMaxThreads = 256;
constexpr std::size_t kStack = 64 << 10, kShared = 32 << 10;

struct Warp {
  int arrived = 0, line = 0;
  unsigned epoch = 0;
  alignas(8) unsigned char slot[kLanes][8];  // __ballot_sync や __shfl_xor_sync で受け渡す値
  char gate[2];                              // TSan に合流を教えるための目印
};

struct Block {
  struct Fiber {
    ucontext_t first;
    jmp_buf at;
    bool started = false, done = false;
    void* tsan = nullptr;
    void* asan = nullptr;
  };
  Fiber fiber[kMaxThreads];
  Warp warp[kMaxThreads / kLanes];
  struct Stacks {  // 触ったページだけが実メモリになる
    char* p;
    Stacks() {
#ifdef __SANITIZE_THREAD__
      AnnotateIgnoreWritesBegin(__FILE__, __LINE__);  // TSan は確保を全体への書き込みと数える。16 MB ぶんの記録はいらない
#endif
      p = static_cast<char*>(mmap(nullptr, kMaxThreads * kStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
#ifdef __SANITIZE_THREAD__
      AnnotateIgnoreWritesEnd(__FILE__, __LINE__);
#endif
    }
    ~Stacks() { munmap(p, kMaxThreads * kStack); }
    char* get() const { return p; }
  } stacks;
  std::unique_ptr<char[]> room{new char[kShared + 64]};
  char* const shared = reinterpret_cast<char*>((reinterpret_cast<std::uintptr_t>(room.get()) + 63) / 64 * 64);  // 共有メモリ
  std::size_t used = 0;  // そのうち、カーネルが宣言した大きさ
  ucontext_t main;
  const void* floor = nullptr;  // まとめ役のスタックの範囲 (ASan に教える)
  std::size_t depth = 0;
  jmp_buf back;
  void* main_tsan = nullptr;
  int now = 0, count = 0;
  const std::function<void()>* body = nullptr;
};
inline thread_local Block* self = nullptr;

MLIP_QUIET inline void yield() {  // 持ち場を離れて、まとめ役 (run_block) に戻る
  Block& b = *self;
  auto& f = b.fiber[b.now];
#if defined(__SANITIZE_THREAD__)
  __tsan_switch_to_fiber(b.main_tsan, 1);
  swapcontext(&f.first, &b.main);
#elif defined(__SANITIZE_ADDRESS__)
  __sanitizer_start_switch_fiber(f.done ? nullptr : &f.asan, b.floor, b.depth);
  swapcontext(&f.first, &b.main);
  __sanitizer_finish_switch_fiber(f.asan, nullptr, nullptr);
#else
  if (!_setjmp(f.at)) _longjmp(b.back, 1);
#endif
}

MLIP_QUIET inline void trampoline() {
  Block& b = *self;
#ifdef __SANITIZE_ADDRESS__
  __sanitizer_finish_switch_fiber(nullptr, &b.floor, &b.depth);
#endif
  (*b.body)();
#ifdef __SANITIZE_THREAD__
  __tsan_release(&b.main);  // 起動の終わりは、ホストから見た同期点になる
#endif
  b.fiber[b.now].done = true;
  for (;;) yield();
}

MLIP_QUIET inline void resume(int k) {
  Block& b = *self;
  auto& f = b.fiber[k];
  b.now = k, threadIdx = {static_cast<unsigned>(k), 0, 0};
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#ifdef __SANITIZE_THREAD__
  __tsan_switch_to_fiber(f.tsan, 1);  // 1 = 切り替えを同期とみなさない
#else
  void* fake = nullptr;
  __sanitizer_start_switch_fiber(&fake, b.stacks.get() + k * kStack, kStack);
#endif
  swapcontext(&b.main, &f.first);
#ifdef __SANITIZE_ADDRESS__
  __sanitizer_finish_switch_fiber(fake, nullptr, nullptr);
#endif
#else
  // ucontext の切り替えは毎回システムコールを呼ぶので、使うのは最初の 1 回だけにする
  if (!_setjmp(b.back)) {
    if (f.started) _longjmp(f.at, 1);
    f.started = true;
    setcontext(&f.first);
  }
#endif
}

MLIP_QUIET inline void run_block(unsigned index, const int threads, const std::function<void()>& body) {
  Block& b = *self;
  blockIdx = {index, 0, 0}, blockDim = {static_cast<unsigned>(threads), 1, 1};
  b.count = threads, b.body = &body;
#ifdef __SANITIZE_ADDRESS__
  __asan_unpoison_memory_region(b.shared, kShared);
#endif
  std::memset(b.shared, 0xff, kShared);
  b.used = kShared;
#ifdef __SANITIZE_THREAD__
  b.main_tsan = __tsan_get_current_fiber();
#endif
  for (int k = 0; k < threads; ++k) {
    auto& f = b.fiber[k];
    f.started = f.done = false;
    getcontext(&f.first);
    f.first.uc_stack.ss_sp = b.stacks.get() + k * kStack, f.first.uc_stack.ss_size = kStack, f.first.uc_link = nullptr;
    makecontext(&f.first, trampoline, 0);
#ifdef __SANITIZE_THREAD__
    f.tsan = __tsan_create_fiber(0);
#endif
  }
  for (int w = 0; w < threads / kLanes; ++w) b.warp[w].arrived = 0;
  for (unsigned turn = index;; ++turn) {
    int alive = 0;
    const unsigned stride = 2 * (turn * 7 % 61) + 1;  // 奇数なら、2 のべき乗の本数を 1 巡で漏れなく回れる
    for (int k = 0; k < threads; ++k) {
      const int t = static_cast<int>((k * stride + turn * 5) % threads);
      if (b.fiber[t].done) continue;
      resume(t);
      alive += !b.fiber[t].done;
    }
    if (!alive) {
#ifndef __SANITIZE_ADDRESS__
      for (std::size_t k = b.used; k < kShared; ++k)
        if (static_cast<unsigned char>(b.shared[k]) != 0xff) die("共有メモリの、宣言した大きさの外に書き込みました (先頭からのバイト数)", static_cast<int>(k));
#endif
      break;
    }
    // 1 巡しても合流が開かなければ、同じワープの中に、先に抜けたレーンがいる
    for (int w = 0; w < threads / kLanes; ++w) {
      int gone = 0;
      for (int l = 0; l < kLanes; ++l) gone += b.fiber[w * kLanes + l].done;
      if (gone && gone < kLanes) die("合流を待っているワープから、抜けたレーンがいます (抜けた数, 行)", gone, b.warp[w].line);
    }
  }
}

// 自分のワープの 32 レーンがそろうまで待つ。line は呼び出した行で、全員が同じ場所にいるかを確かめるのに使う。
// fence: メモリの順序も保証するか。本物でそうなのは __syncwarp だけで、__ballot_sync や __shfl_xor_sync は値を受け渡すだけ
MLIP_QUIET inline Warp& meet(int line, [[maybe_unused]] bool fence) {
  Block& b = *self;
  Warp& w = b.warp[b.now / kLanes];
  const unsigned e = w.epoch;
  if (w.arrived && w.line != line) die("同じワープのレーンが、別々の合流点で待っています (行, 行)", w.line, line);
  w.line = line;
#ifdef __SANITIZE_THREAD__
  if (fence) __tsan_release(&w.gate[e & 1]);
#endif
  if (++w.arrived == kLanes) w.arrived = 0, ++w.epoch;
  do yield();  // 最後に来たレーンも 1 度は譲り、合流のあとの順番を入れ替える
  while (w.epoch == e);
#ifdef __SANITIZE_THREAD__
  if (fence) __tsan_acquire(&w.gate[e & 1]);
#endif
  return w;
}

template <class T>
MLIP_QUIET T* shared(std::size_t count) {
  const std::size_t bytes = count * sizeof(T);
  if (bytes > kShared) die("共有メモリが大きすぎます", static_cast<int>(bytes));
  self->used = bytes;
#ifdef __SANITIZE_ADDRESS__
  __asan_poison_memory_region(self->shared + (bytes + 7) / 8 * 8, kShared - (bytes + 7) / 8 * 8);  // 宣言した大きさの外を触れば報告される
#endif
  return reinterpret_cast<T*>(self->shared);
}

}  // namespace emu

// ---------------------------------------------------------------- カーネルから呼ぶもの

#define MLIP_SHARED(name, warps) float (*const name)[32] = emu::shared<float[32]>(warps)

MLIP_QUIET inline void __syncwarp(unsigned mask = ~0u, int line = __builtin_LINE()) {
  if (mask != ~0u) emu::die("ワープの一部だけの合流には対応していません");
  emu::meet(line, true);
}
MLIP_QUIET inline unsigned __ballot_sync(unsigned mask, bool p, int line = __builtin_LINE()) {
  if (mask != ~0u) emu::die("ワープの一部だけの合流には対応していません");
  // 値を書いてから集まり、読み終わるまでもう 1 度集まる
  emu::Block& b = *emu::self;
  b.warp[b.now / 32].slot[b.now % 32][0] = p;
  emu::Warp& w = emu::meet(line, false);
  unsigned m = 0;
  for (int k = 0; k < 32; ++k) m |= static_cast<unsigned>(w.slot[k][0]) << k;
  emu::meet(line, false);
  return m;
}
template <class T>
MLIP_QUIET inline T __shfl_xor_sync(unsigned mask, T v, int offset, int line = __builtin_LINE()) {
  if (mask != ~0u) emu::die("ワープの一部だけの合流には対応していません");
  static_assert(sizeof(T) <= 8);
  emu::Block& b = *emu::self;
  const int me = b.now % 32;
  std::memcpy(b.warp[b.now / 32].slot[me], &v, sizeof v);
  emu::Warp& w = emu::meet(line, false);
  std::memcpy(&v, w.slot[me ^ offset], sizeof v);
  emu::meet(line, false);
  return v;
}

inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline int atomicOr(int* p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
inline int atomicMax(int* p, int v) {
  int o = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
  return o;
}
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __float_as_int(float x) {
  int i;
  std::memcpy(&i, &x, sizeof i);
  return i;
}
inline float __int_as_float(int x) {
  float f;
  std::memcpy(&f, &x, sizeof f);
  return f;
}
inline float cospif(float x) { return static_cast<float>(std::cos(M_PI * static_cast<double>(x))); }
inline int min(int a, int b) { return a < b ? a : b; }

// ---------------------------------------------------------------- ホストから呼ぶもの

enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInsufficientDriver = 35, cudaErrorNoDevice = 100, cudaErrorInvalidDevice = 101 };
#define CUDART_VERSION 12000
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
constexpr unsigned cudaHostAllocDefault = 0;
struct cudaDeviceProp {
  char name[256];
  std::size_t totalGlobalMem;
};

namespace emu {

struct Stream {
  std::vector<std::function<void()>> todo;
  std::mutex mu;
};

inline int env(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : fallback;
}
inline int devices() { return env("MLIP_EMULATE_GPUS", 1); }
inline std::size_t capacity() { return static_cast<std::size_t>(env("MLIP_EMULATE_MB", 4096)) << 20; }

// 確保したメモリの台帳。GPU 側のものは、使っていないあいだ mprotect で閉じておく
struct Memory {
  std::mutex mu;
  std::map<char*, std::size_t> gpu, pinned;
  std::size_t total = 0;
  int open = 0;

  static std::size_t pages(std::size_t bytes) { return (bytes + 4095) / 4096 * 4096; }
  void gate(int delta) {
    std::lock_guard<std::mutex> g(mu);
    const bool was = open > 0;
    open += delta;
    if (was != (open > 0))
      for (auto& [p, n] : gpu) mprotect(p, n, open > 0 ? PROT_READ | PROT_WRITE : PROT_NONE);
  }
  bool holds(const std::map<char*, std::size_t>& m, const void* p, std::size_t bytes) {
    std::lock_guard<std::mutex> g(mu);
    auto it = m.upper_bound(const_cast<char*>(static_cast<const char*>(p)));
    if (it == m.begin()) return false;
    --it;
    return static_cast<const char*>(p) + bytes <= it->first + it->second;
  }
};
inline Memory memory;

inline thread_local cudaError_t last = cudaSuccess;  // 本物と同じく、cudaGetLastError が読むまで残る
inline cudaError_t fail(cudaError_t e) { return last = e; }
inline std::atomic<int> launched{0};

struct Open {
  Open() { memory.gate(1); }
  ~Open() { memory.gate(-1); }
};

template <class... P, class... A>
void launch(void (*kernel)(P...), int blocks, int threads, Stream* stream, A&&... args) {
  if (threads % kLanes || threads > kMaxThreads) die("ブロックの大きさは 32 の倍数にしてください", threads);
  if (const int k = env("MLIP_EMULATE_FAIL", 0); k && ++launched % k == 0) {  // 後始末の試験用に、k 回に 1 回は起動に失敗する
    fail(cudaErrorInvalidValue);
    return;
  }
  std::tuple<std::decay_t<P>...> keep(std::forward<A>(args)...);
  std::lock_guard<std::mutex> g(stream->mu);
  stream->todo.push_back([=] {
    Open open;
    const std::function<void()> body = [&] { std::apply(kernel, keep); };
    std::atomic<int> next{0};
    auto work = [&] {
#ifdef __SANITIZE_THREAD__
      // TSan は合流点とスタックを番地で覚えていて、終わったファイバの記録はすぐに捨てる。どれかを次のブロックで使い回すか、
      // すぐに片付けると、ブロックどうしの競合が報告されなくなる。だから直近の 16 ブロックは残しておく
      std::deque<std::unique_ptr<Block>> kept;
      auto drop = [&](Block& b) {
        __tsan_acquire(&b.main);  // このブロックより後に始まったものとだけ、順序がつく
        for (int k = 0; k < threads; ++k) __tsan_destroy_fiber(b.fiber[k].tsan);
      };
      for (int k; (k = next.fetch_add(1)) < blocks;) {
        kept.push_back(std::make_unique<Block>());
        self = kept.back().get();
        run_block(static_cast<unsigned>(k), threads, body);
        if (kept.size() > 16) drop(*kept.front()), kept.pop_front();
      }
      for (auto& b : kept) drop(*b);
#else
      auto block = std::make_unique<Block>();
      self = block.get();
      for (int k; (k = next.fetch_add(1)) < blocks;) run_block(static_cast<unsigned>(k), threads, body);
#endif
      self = nullptr;
    };
#ifdef __SANITIZE_THREAD__
    work();  // ブロックどうしの競合も見つけたいので、1 本のスレッドの上で「同期していない別々のファイバ」として並べる
#else
    std::vector<std::thread> crew;
    const int lanes = static_cast<int>(std::min<std::size_t>(std::thread::hardware_concurrency(), static_cast<std::size_t>((blocks + 7) / 8)));
    for (int t = 1; t < lanes; ++t) crew.emplace_back(work);
    work();
    for (auto& t : crew) t.join();
#endif
  });
}

}  // namespace emu

using cudaStream_t = emu::Stream*;
#define MLIP_LAUNCH(kernel, blocks, threads, stream, ...) emu::launch(kernel, blocks, threads, stream, __VA_ARGS__)

inline const char* cudaGetErrorString(cudaError_t e) {
  return e == cudaSuccess ? "no error" : e == cudaErrorMemoryAllocation ? "out of memory" : e == cudaErrorNoDevice ? "no CUDA-capable device is detected" : e == cudaErrorInvalidDevice ? "invalid device ordinal" : "invalid argument";
}
inline cudaError_t cudaGetDeviceCount(int* n) { return (*n = emu::devices()) ? cudaSuccess : emu::fail(cudaErrorNoDevice); }
inline cudaError_t cudaDriverGetVersion(int* v) { return *v = CUDART_VERSION, cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { return d >= 0 && d < emu::devices() ? cudaSuccess : emu::fail(cudaErrorInvalidDevice); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
  std::snprintf(p->name, sizeof p->name, "CPU でのエミュレーション");
  p->totalGlobalMem = emu::capacity();
  return cudaSetDevice(d);
}
inline cudaError_t cudaGetLastError() {
  const cudaError_t e = emu::last;
  return emu::last = cudaSuccess, e;
}

inline cudaError_t cudaMalloc(void** p, std::size_t bytes) {
  const std::size_t n = emu::Memory::pages(bytes);
  std::lock_guard<std::mutex> g(emu::memory.mu);
  if (emu::memory.total + n > emu::capacity()) return emu::fail(cudaErrorMemoryAllocation);
  char* q = static_cast<char*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (q == MAP_FAILED) return emu::fail(cudaErrorMemoryAllocation);
  std::memset(q, 0xff, n);
  if (!emu::memory.open) mprotect(q, n, PROT_NONE);
  emu::memory.gpu[q] = n, emu::memory.total += n;
  *p = q;
  return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
  std::lock_guard<std::mutex> g(emu::memory.mu);
  const auto it = emu::memory.gpu.find(static_cast<char*>(p));
  if (it == emu::memory.gpu.end()) return emu::fail(cudaErrorInvalidValue);
  munmap(p, it->second);
  emu::memory.total -= it->second, emu::memory.gpu.erase(it);
  return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p, std::size_t bytes, unsigned) {
  char* q = static_cast<char*>(std::malloc(bytes));
  if (!q) return emu::fail(cudaErrorMemoryAllocation);
  std::memset(q, 0xff, bytes);
  std::lock_guard<std::mutex> g(emu::memory.mu);
  emu::memory.pinned[q] = bytes;
  *p = q;
  return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) {
  std::lock_guard<std::mutex> g(emu::memory.mu);
  if (!emu::memory.pinned.erase(static_cast<char*>(p))) return emu::fail(cudaErrorInvalidValue);
  std::free(p);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* to, const void* from, std::size_t n, cudaMemcpyKind kind, cudaStream_t s) {
  const bool up = kind == cudaMemcpyHostToDevice;
  if (!emu::memory.holds(emu::memory.gpu, up ? to : from, n)) return emu::fail(cudaErrorInvalidValue);
  if (!emu::memory.holds(emu::memory.pinned, up ? from : to, n)) emu::die("ページ固定されていないメモリとは、非同期に転送できません");
  std::lock_guard<std::mutex> g(s->mu);
  s->todo.push_back([=] {
    emu::Open open;
    std::memcpy(to, from, n);
  });
  return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return *s = new emu::Stream, cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  std::vector<std::function<void()>> todo;
  {
    std::lock_guard<std::mutex> g(s->mu);
    todo.swap(s->todo);
  }
  for (auto& f : todo) f();
  return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { return cudaStreamSynchronize(s), delete s, cudaSuccess; }
