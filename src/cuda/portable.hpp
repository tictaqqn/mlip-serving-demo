// 同じカーネルを、nvcc でも普通の C++ コンパイラでも訳せるようにする薄い層。
// GPU のない環境では emulate.hpp が 32 レーンを CPU の上で 1 本ずつ動かす (テスト用。速さの目安にはならない)。
#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define MLIP_SHARED(name, warps) __shared__ float name[warps][32]
#define MLIP_LAUNCH(kernel, blocks, threads, stream, ...) kernel<<<(blocks), (threads), 0, (stream)>>>(__VA_ARGS__)
#else
#include "emulate.hpp"
#endif
