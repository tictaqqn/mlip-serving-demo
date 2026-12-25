#!/bin/sh
# サーバと、32 人ぶんの MD クライアントを起動する。止めるときは Ctrl-C。
#   ./run_demo.sh [サーバの引数]        例: ./run_demo.sh --emulate-gpu 10,600
#   ./run_demo.sh --cuda                NVIDIA の GPU で推論する (CUDA Toolkit が要る)
#   PORT=8090 CLIENTS=16 ./run_demo.sh  ポートや人数を変えるとき
#   MODE=step か MODE=resident          1 ステップごとに HTTP で頼むか、MD ごとサーバに預けるか
#   HUGE=30000 ./run_demo.sh --devices 3 --lanes 1
#                                       1 台に載らない大きさの結晶を回す人を 1 人足す。3 台で分担する
set -e
cd "$(dirname "$0")"
PORT="${PORT:-8080}"
DIR=build GOAL=all MODE="${MODE:-}"
if [ "$1" = --cuda ]; then
  shift
  DIR=build/cuda GOAL=cuda MODE="${MODE:-resident}"  # 1 ステップずつ頼むと、GPU より先に HTTP のやり取りが詰まる
  set -- --kernel cuda-f32 "$@"
fi
[ -x $DIR/server ] || echo "ビルドしている (最初の1回だけ。20秒ほど、--cuda なら1分ほど)"
make -s $GOAL
./$DIR/server --port "$PORT" "$@" &
SERVER=$!
LOAD=
stop() {
  trap - INT TERM EXIT
  kill $LOAD $SERVER 2>/dev/null || true
  wait 2>/dev/null || true
}
trap stop EXIT
trap 'stop; exit 130' INT TERM
sleep 1
# ポートが使われていると、サーバは理由を書いて終わっている。そのまま進むと、別のプログラムに依頼を送ってしまう。
if ! kill -0 $SERVER 2>/dev/null; then
  wait $SERVER && exit 0   # --help のように、正常に終わったとき
  echo "サーバを起動できなかった。理由は上に出ている。ポートが使われているだけなら、先頭に PORT=8090 を付けて起動する" >&2
  exit 1
fi
./$DIR/loadgen --port "$PORT" --clients "${CLIENTS:-32}" --mode "${MODE:-step}" --chunk 200 --huge "${HUGE:-0}" --seconds 86400 --warmup 0 > /dev/null &
LOAD=$!
echo "http://localhost:$PORT を開く (Ctrl-C で終了)"
wait $SERVER
