#!/usr/bin/env python3
"""推論サーバを構成を変えて起動し、32 人ぶんの MD クライアントで負荷をかけて測る。

使い方: python3 src/bench/bench_server.py results/server.json [1 回の秒数] [周回数]

どの構成も、推論に使うスレッドの数は同じ (コア数 - 1)。各構成を順番に何周も測り、処理量が中央値の周を採用する
(ある構成だけが混んだ時間帯に当たるのを避けるため)。最後の組では、サーバに「GPU のまね」をさせて、画面と同じ条件の
シミュレータ (bench_policy) の予測と比べる。
"""
import json, os, re, socket, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THREADS = max(1, (os.cpu_count() or 4) - 1)
CLIENTS, CHUNK = 32, 50

NAIVE = ["--kernel", "ref-f64", "--neighbor", "brute", "--policy", "fifo"]
FAST = ["--kernel", "table-f32", "--neighbor", "skin"]
FIFO, COST = ["--policy", "fifo"], ["--policy", "cost"]
MANY = ["--devices", str(THREADS), "--lanes", "1"]   # 1 コアに 1 件ずつ (CPU で普通のやり方)
ONE = ["--devices", "1", "--lanes", str(THREADS)]    # 全スレッドで 1 バッチを分担する (GPU 風)
JSON, BIN = ["--format", "json"], ["--format", "bin"]
RESIDENT = BIN + ["--mode", "resident", "--chunk", str(CHUNK)]
ALPHA, NS, GAP = 10, 625, 7
GPU = ["--devices", "2", "--lanes", "1", "--cap-ms", "500", "--emulate-gpu", f"{ALPHA},{NS}"] + FAST
AWAY = BIN + ["--gap-ms", str(GAP)]                  # 応答から次の依頼まで間を空ける (通信の往復のまね)
# 組 -> (id, 表示, 説明, サーバの引数, 負荷生成の引数)
CONFIGS = {
    "percore": [
        ("naive", "何もしない", "式をそのまま書いた推論、JSON", MANY + NAIVE, JSON),
        ("kernel", "+ 推論の高速化", "表引き、SIMD、近傍リストの使い回し", MANY + FAST + FIFO, JSON),
        ("binary", "+ バイナリ通信", "座標と力をテキストにしない", MANY + FAST + FIFO, BIN),
    ],
    "shared": [
        ("fifo", "1件ずつ", "", ONE + FAST + FIFO, BIN),
        ("cost", "計算量でまとめる", "", ONE + FAST + COST, BIN),
        ("resident", "まとめて常駐", f"MDをサーバ側で{CHUNK}ステップずつ回す", ONE + FAST + COST, RESIDENT),
    ],
    "gpu": [
        ("fifo", "1件ずつ", "", GPU + FIFO, AWAY),
        ("count", "件数 16", "", GPU + ["--policy", "count", "--count", "16"], AWAY),
        ("cost", "計算量", "", GPU + COST, AWAY),
        ("resident", "常駐", "", GPU + COST, RESIDENT),
    ],
}
SIMULATED = {"fifo": "1件ずつ", "count": "件数バッチ 16", "cost": "計算量で自動", "resident": "常駐 + 自動"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(sargs, largs, seconds, warmup):
    port = free_port()
    srv = subprocess.Popen([f"{ROOT}/build/server", "--port", str(port), *sargs], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=1).read()
                break
            except OSError:
                time.sleep(0.05)
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            subprocess.run([f"{ROOT}/build/loadgen", "--port", str(port), "--clients", str(CLIENTS), "--mix", "mixed", "--warmup", str(warmup),
                            "--seconds", str(seconds), "--json", f.name, *largs], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            r = json.load(open(f.name))
    finally:
        srv.terminate()
        srv.wait(10)
    if r["errors"]:
        raise SystemExit(f"エラーが {r['errors']} 件出たので中止します")
    # 常駐の依頼は 1 件で何十ステップも進む。1 ステップあたりの平均には直せるが、1 ステップごとの遅れ (p99) は分からない
    resident = "resident" in largs
    return {"atom_steps_per_s": r["atom_steps_per_s"], "steps_per_s_per_client": r["steps_per_s_per_client"],
            "p50_ms": r["p50_ms"] / (CHUNK if resident else 1), "p99_ms": None if resident else r["p99_ms"], "mean_batch": r["mean_batch"]}


def simulate():
    out = subprocess.run([f"{ROOT}/build/bench_policy", str(ALPHA), str(NS), str(CLIENTS), "2", "120000", str(GAP)], capture_output=True, text=True, check=True).stdout
    mixed = out.split("[小さい系だけ]")[0]
    return {m[1].strip(): float(m[2]) for m in re.finditer(r"^  (\S.*?)\s+\d+ 原子ステップ/s .*?step/s/人\s+([\d.]+)", mixed, re.M)}


if __name__ == "__main__":
    out, seconds, rounds = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 3
    got = {}
    for k in range(rounds):
        for group, configs in CONFIGS.items():
            for c in configs:
                got.setdefault((group, c[0]), []).append(run(c[3], c[4], seconds, 2 if group == "gpu" or c[0] == "naive" else 1))
        print(f"{k + 1} 周目が終わった", flush=True)
    rows = {}
    for (group, cid), rs in got.items():
        _, label, note, *_ = next(c for c in CONFIGS[group] if c[0] == cid)
        rows.setdefault(group, []).append({"id": cid, "label": label, "note": note, **sorted(rs, key=lambda r: r["atom_steps_per_s"])[len(rs) // 2]})
    sim = simulate()
    for r in rows["gpu"]:
        r["simulated"] = sim[SIMULATED[r["id"]]]
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "") if os.path.exists("/proc/cpuinfo") else ""
    json.dump({"cpu": cpu, "cores": os.cpu_count(), "threads": THREADS, "clients": CLIENTS, "atoms": 2385, "seconds": seconds, "rounds": rounds,
               "percore": rows["percore"], "shared": rows["shared"], "gpu": {"alpha_ms": ALPHA, "ns_per_edge": NS, "gap_ms": GAP, "devices": 2, "rows": rows["gpu"]}},
              open(out, "w"), ensure_ascii=False, indent=1)
    for group in ("percore", "shared"):
        print({"percore": "1 コアに 1 件ずつ", "shared": f"{THREADS} スレッドで 1 バッチを分担"}[group])
        for r in rows[group]:
            p99 = f"{r['p99_ms']:7.2f}" if r["p99_ms"] else "      -"
            print(f"  {r['label']:　<10s} {r['atom_steps_per_s']:>10,.0f} 原子ステップ/s  {r['steps_per_s_per_client']:7.1f} step/s/人  p50 {r['p50_ms']:7.2f}  p99 {p99} ms  {r['mean_batch']:.1f} 件")
    print(f"GPU のまね (2 台、間隔 {GAP} ms)")
    for r in rows["gpu"]:
        print(f"  {r['label']:　<10s} 実サーバ {r['steps_per_s_per_client']:5.1f} step/s/人, シミュレータ {r['simulated']:5.1f} ({r['steps_per_s_per_client'] / r['simulated'] - 1:+.0%})")
