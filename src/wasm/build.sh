#!/bin/sh
# C++ のコアを WebAssembly にする。emcc でも通るが、ここでは pip で入る zig (clang + libc++ 同梱) を使う。
#   pip install ziglang
set -e
cd "$(dirname "$0")/../.."
ZIG="${ZIG:-python3 -m ziglang}"
$ZIG c++ -target wasm32-wasi -mexec-model=reactor -std=c++20 -O3 -msimd128 \
  -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -ffp-contract=fast -DMLIP_NO_THREADS \
  -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=33554432 \
  -o web/core.wasm src/wasm/bindings.cpp
ls -l web/core.wasm
