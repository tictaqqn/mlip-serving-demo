# 使い方: make && ./run_demo.sh          (NVIDIA の GPU で動かすなら: ./run_demo.sh --cuda)
# make は CXX を g++ と決め打ちしているので、指定がなければその環境の標準のコンパイラ (c++) に差し替える
ifeq ($(origin CXX),default)
CXX      := c++
endif
ARCH     := $(shell uname -m)
# x86 は -march=native、arm (Apple Silicon など) は -mcpu=native
NATIVE   := $(if $(filter x86_64 amd64,$(ARCH)),-march=native,-mcpu=native)
CXXFLAGS := -O3 $(NATIVE) -fno-math-errno -fno-trapping-math -Wall -Wextra
BUILD     = $(CXX) -std=c++20 $(CXXFLAGS) -pthread -o $@ $<
CORE     := $(wildcard src/core/*.hpp src/serve/*.hpp src/bench/*.hpp)
APPS     := build/server build/loadgen
TESTS    := build/test_core build/test_split build/test_sched
BENCH    := build/bench_kernel build/bench_lanes build/bench_split build/bench_nve build/bench_policy

all: $(APPS)
build/server build/loadgen: build/%: src/serve/%.cpp $(CORE)
	@mkdir -p build
	$(BUILD)
$(TESTS): build/%: src/tests/%.cpp $(CORE) src/tests/cases.hpp
	@mkdir -p build
	$(BUILD)
$(BENCH): build/%: src/bench/%.cpp $(CORE)
	@mkdir -p build
	$(BUILD)

# ---- CUDA 版。nvcc などの場所は src/cuda/config.sh が探して build/cuda/config.mk に書く (Toolkit や GPU を入れ替えたら make clean)
#   make cuda                                       この機械の GPU 向けに、build/cuda/ にサーバなどを作る
#   GPU_ARCH=all-major NVCC=/場所/bin/nvcc make cuda  ほかの機械でも動く形にする、nvcc の場所を指定する
ifneq ($(filter cuda test-cuda bench-cuda,$(MAKECMDGOALS)),)
include build/cuda/config.mk
endif
build/cuda/config.mk: src/cuda/config.sh $(if $(NVCC)$(HOSTCXX)$(GPU_ARCH),FORCE)
	@sh $< build/cuda
GPU      := $(wildcard src/cuda/*)
SERVED   := server test_cuda bench_cuda

cuda: $(SERVED:%=build/cuda/%) build/cuda/loadgen
$(SERVED:%=build/cuda/%.o) build/cuda/engine.o: build/cuda/config.mk
build/cuda/engine.o: $(GPU) src/core/types.hpp
	$(CUDACC) -std=c++17 -O3 -c -o $@ src/cuda/engine.cu
$(SERVED:%=build/cuda/%): build/cuda/%: build/cuda/%.o build/cuda/engine.o
	$(CUDACC) -o $@ $^ -lpthread

# ---- GPU をまねる版 (Linux 用)。CUDA も GPU も要らない。同じカーネルを CPU で動かして、答えと競合を確かめるためのもの (遅い)
emulated: $(SERVED:%=build/emulated/%) build/emulated/loadgen
build/emulated/engine.o: $(GPU) src/core/types.hpp
	@mkdir -p build/emulated
	$(CXX) -std=c++17 -O2 -U_FORTIFY_SOURCE -Wall -Wextra -pthread -x c++ -c -o $@ src/cuda/engine.cu
$(SERVED:%=build/emulated/%): build/emulated/%: build/emulated/%.o build/emulated/engine.o
	$(CXX) -pthread -o $@ $^

HOSTED    = $(CXX) -std=c++20 $(CXXFLAGS) -DMLIP_CUDA -pthread -c -o $@ $<
build/cuda/server.o build/emulated/server.o: src/serve/server.cpp $(CORE) $(GPU)
	@mkdir -p $(@D)
	$(HOSTED)
build/cuda/test_cuda.o build/emulated/test_cuda.o: src/tests/test_cuda.cpp src/tests/cases.hpp $(CORE) $(GPU)
	@mkdir -p $(@D)
	$(HOSTED)
build/cuda/bench_cuda.o build/emulated/bench_cuda.o: src/bench/bench_cuda.cpp $(CORE) $(GPU)
	@mkdir -p $(@D)
	$(HOSTED)
build/cuda/loadgen build/emulated/loadgen: build/loadgen
	@mkdir -p $(@D)
	cp $< $@

test: $(TESTS) $(APPS)
	./build/test_core model
	./build/test_split model
	./build/test_sched
	python3 src/tests/test_server.py
test-cuda: cuda
	./build/cuda/test_cuda model
	python3 src/tests/test_server.py build/cuda/server
test-emulated: emulated
	./build/emulated/test_cuda model
	python3 src/tests/test_server.py build/emulated/server
# 系の分割で受け渡す行の競合と、CUDA のカーネルの競合 (ThreadSanitizer)、範囲外の読み書きなど (AddressSanitizer と UBSan) を調べる。4 分ほど。
# 分割の受け渡しで順序の指定を間違えても、x86 では答えが合ってしまう。これでしか見つからない。カーネルは、まねる版の上で動かす。
# 途中で出る "ASan doesn't fully support makecontext/swapcontext" は、ファイバの切り替えを ASan に伝えてあるので気にしなくてよい
test-races: build/split_races build/emulated/races build/emulated/bounds
	./build/split_races model 40
	./build/emulated/races model 0 15
	./build/emulated/bounds model 0 125
build/split_races: src/tests/test_split.cpp $(CORE)
	@mkdir -p build
	$(CXX) -std=c++20 -O1 -g -fsanitize=thread -pthread -o $@ $<
build/emulated/races:  SANITIZE = -fsanitize=thread
build/emulated/bounds: SANITIZE = -fsanitize=address,undefined -fno-sanitize-recover=all
build/emulated/races build/emulated/bounds: src/tests/test_cuda.cpp src/tests/cases.hpp $(CORE) $(GPU)
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O1 -g $(SANITIZE) -U_FORTIFY_SOURCE -pthread -x c++ -c -o $@.o src/cuda/engine.cu
	$(CXX) -std=c++20 -O1 -g $(SANITIZE) -pthread -o $@ $< $@.o

bench: $(BENCH) $(APPS)
	./build/bench_kernel model/weights.bin results/kernel.json
	./build/bench_lanes  model/weights.bin results/lanes.json
	./build/bench_split  model/weights.bin results/split.json
	./build/bench_nve    model/weights.bin results/nve.json 50
	./build/bench_policy 10 625 32 2 120000
	python3 src/bench/bench_server.py results/server.json
	cp results/*.json web/data/
bench-cuda: cuda
	./build/cuda/bench_cuda model/weights.bin results/cuda.json
	cp results/cuda.json web/data/

# ブラウザ版。C++ を直したら作り直す (web/core.wasm が古いままだと、画面だけ前の版で動いてしまう)
wasm: web/core.wasm web/weights.json
web/core.wasm: src/wasm/bindings.cpp src/wasm/build.sh $(wildcard src/core/*.hpp src/serve/*.hpp)
	./src/wasm/build.sh
web/weights.json: model/weights.bin
	python3 -c "import base64,json; json.dump({'about':'model/weights.bin を base64 にしたもの','data':base64.b64encode(open('model/weights.bin','rb').read()).decode()}, open('web/weights.json','w'), ensure_ascii=False)"

clean:
	rm -rf build

.PHONY: FORCE all cuda emulated test test-cuda test-emulated test-races bench bench-cuda wasm clean
