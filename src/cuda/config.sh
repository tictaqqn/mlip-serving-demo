#!/bin/sh
# この環境で使える nvcc、ホストコンパイラ、GPU の世代の組み合わせを探し、Makefile の変数として書き出す。
#   使い方: config.sh 出力先      指定したいとき: NVCC=/場所/bin/nvcc HOSTCXX=g++-12 GPU_ARCH=sm_86 make cuda
out=${1:?使い方: config.sh 出力先}
mkdir -p "$out"
cat > "$out/probe.cu" <<'EOF'
#include <algorithm>
#include <string>
#include <vector>
#include <cuda_runtime.h>
__global__ void probe(int* p) { p[threadIdx.x] = __ballot_sync(0xffffffffu, p[threadIdx.x]); }
std::string name(const std::vector<int>& v) { return std::to_string(v.size()); }
EOF

nvcc=
for n in "$NVCC" "$(command -v nvcc)" "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" /opt/cuda/bin/nvcc "$CONDA_PREFIX/bin/nvcc"; do
  [ -n "$n" ] && command -v "$n" > /dev/null && nvcc=$n && break
done
if [ -z "$nvcc" ]; then
  echo "nvcc が見つかりません。CUDA Toolkit (11.8 以降) を入れるか、NVCC=/場所/bin/nvcc make cuda のように指定してください" >&2
  exit 1
fi

# nvcc ごとに、受け付ける gcc の上限がある (11.8 は 11、12.6 は 13、12.9 は 14 まで)。標準のものがだめなら、入っている古い版を試す
host=none
rm -f "$out/probe.log"
for c in ${HOSTCXX:-default g++-15 g++-14 g++-13 g++-12 g++-11 g++-10 clang++}; do
  flag=
  if [ "$c" != default ]; then
    command -v "$c" > /dev/null || { echo "error: $c が見つかりません" >> "$out/probe.log"; continue; }
    flag="-ccbin $c"
  fi
  if "$nvcc" $flag -std=c++17 -c "$out/probe.cu" -o "$out/probe.o" >> "$out/probe.log" 2>&1; then
    host=$flag
    break
  fi
done
if [ "$host" = none ]; then
  echo "$nvcc と組み合わせられる C++ コンパイラがありません (CUDA Toolkit は 11.8 以降が要ります)。最初の理由:" >&2
  grep -m 1 -E 'error|fatal' "$out/probe.log" >&2
  exit 1
fi

# この機械の GPU 向けに訳す。GPU が見つからないか、nvcc が知らない世代なら、どの世代でも動く形にする
arch=$GPU_ARCH
if [ -z "$arch" ]; then
  arch='all-major -Wno-deprecated-gpu-targets'
  if "$nvcc" $host -arch=native -dryrun -c "$out/probe.cu" -o "$out/probe.o" > "$out/arch.log" 2>&1 && ! grep -q 'Cannot find valid GPU' "$out/arch.log"; then arch=native; fi
fi
echo "CUDACC = $nvcc $host -arch=$arch" > "$out/config.new"
# ホスト側も同じコンパイラで作る。新しい g++ で作ったものを古い g++ でつなぐと、標準ライブラリの関数が足りないことがある
[ -z "$host" ] || echo "CXX = ${host#-ccbin }" >> "$out/config.new"
[ "$(cat "$out/config.new")" = "$(cat "$out/config.mk" 2> /dev/null)" ] && exit 0  # 前と同じなら触らない。触ると全部作り直しになる
cp "$out/config.new" "$out/config.mk"
echo "CUDA $("$nvcc" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p') ($nvcc)、ホストコンパイラ ${host:-標準}、GPU の世代 $arch" >&2
