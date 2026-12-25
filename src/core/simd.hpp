// GCC/Clang のベクトル拡張だけで書く薄い SIMD 層。
// AVX-512 / AVX2 / SSE / NEON / WASM simd128 のどれでも同じソースが通る。
#pragma once
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__AVX512F__)
#define MLIP_VBYTES 64
#elif defined(__AVX2__)
#define MLIP_VBYTES 32
#else
#define MLIP_VBYTES 16
#endif

#if defined(__AVX512FP16__) && !defined(__wasm__)
#define MLIP_HAS_FP16 1
#include <immintrin.h>
#endif

namespace mlip {

#ifdef MLIP_HAS_FP16
using half = _Float16;
#endif

inline const char* simd_name() {
#if defined(__AVX512F__)
  return "AVX-512";
#elif defined(__AVX2__)
  return "AVX2";
#elif defined(__wasm_simd128__)
  return "WASM SIMD128";
#elif defined(__ARM_NEON)
  return "NEON";
#else
  return "SSE2";
#endif
}

template <class T, int N>
struct VecOf {
  typedef T type __attribute__((vector_size(N * sizeof(T))));
};

// 全レーンの和。半分に割って足していく。
// 先頭から順に足すと「加算の待ち時間 x レーン数」が直列に並び、AVX-512 では 1 回で 60 サイクル近くかかる。
template <class T, int N>
inline T hsum_n(typename VecOf<T, N>::type v) {
  if constexpr (N == 2) {
    return v[0] + v[1];
  } else {
    typename VecOf<T, N / 2>::type a, b;
    std::memcpy(&a, &v, sizeof a);
    std::memcpy(&b, reinterpret_cast<const char*>(&v) + sizeof a, sizeof b);
    return hsum_n<T, N / 2>(a + b);
  }
}

// ST: メモリ上の型、CT: 計算に使う型。ST = half, CT = float なら「保存は FP16、計算は FP32」。
template <class ST, class CT>
struct Simd {
  static constexpr int W = MLIP_VBYTES / static_cast<int>(sizeof(CT));
  using V = typename VecOf<CT, W>::type;

  static inline V load(const ST* p) {
    if constexpr (std::is_same_v<ST, CT>) {
      V v;
      std::memcpy(&v, p, sizeof v);
      return v;
#ifdef MLIP_HAS_FP16
    } else if constexpr (std::is_same_v<ST, half> && std::is_same_v<CT, float>) {
      // __builtin_convertvector だと GCC 13 は要素ごとに変換してしまうので、専用命令を使う
      return reinterpret_cast<V>(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))));
#endif
    } else {
      typename VecOf<ST, W>::type s;
      std::memcpy(&s, p, sizeof s);
      return __builtin_convertvector(s, V);
    }
  }
  static inline V set1(CT x) { return V{} + x; }
  static inline CT hsum(V v) { return hsum_n<CT, W>(v); }
};

template <class T>
struct AlignedAlloc {
  using value_type = T;
  AlignedAlloc() = default;
  template <class U>
  AlignedAlloc(const AlignedAlloc<U>&) {}
  T* allocate(std::size_t n) {
    std::size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
    void* p = std::aligned_alloc(64, bytes ? bytes : 64);
#ifdef __cpp_exceptions
    if (!p) throw std::bad_alloc();
#else
    if (!p) std::abort();  // WASM 版は例外なしでビルドしている
#endif
    return static_cast<T*>(p);
  }
  void deallocate(T* p, std::size_t) { std::free(p); }
  template <class U>
  bool operator==(const AlignedAlloc<U>&) const { return true; }
  // resize() でゼロ埋めしない (毎バッチの作業領域を無駄に触らないため)
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    if constexpr (sizeof...(A) == 0) ::new (static_cast<void*>(p)) U;
    else ::new (static_cast<void*>(p)) U(static_cast<A&&>(a)...);
  }
};
template <class T>
using AVec = std::vector<T, AlignedAlloc<T>>;

}  // namespace mlip
