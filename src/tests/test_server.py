#!/usr/bin/env python3
"""推論サーバを外から確かめる。標準ライブラリだけで動き、1 分もかからない。

    python3 src/tests/test_server.py [サーバの実行ファイル]     (省略すると build/server)

正解には model/reference.txt (JAX の FP64 で求めたエネルギーと力) を使う。
"""
import base64
import http.client
import json
import math
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build/server"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "client"))
import mlip_client as mc  # noqa: E402

mc.np = None  # numpy がない環境と同じ経路で確かめる

passed = failed = 0


def check(ok, what, note=""):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  [{note}]" if note else ""), flush=True)


# ---------------------------------------------------------------- 道具

class Case:
    """reference.txt の 1 件"""

    def __init__(self, lines):
        name, n, px, py, pz, *box, e = next(lines).split()
        rows = [next(lines).split() for _ in range(int(n))]
        atomic = {v: k for k, v in mc.SPECIES.items()}
        self.name, self.energy = name, float(e)
        self.pbc, self.cell = [p != "0" for p in (px, py, pz)], [float(b) for b in box]
        self.numbers = [atomic[int(r[0])] for r in rows]
        self.positions = [[float(x) for x in r[1:4]] for r in rows]
        self.forces = [[float(x) for x in r[4:7]] for r in rows]

    def ask(self, client, positions=None):
        return client.predict(self.numbers, positions or self.positions, self.cell, self.pbc)

    def error(self, r):
        """(1 原子あたりのエネルギーの差, 力の最大差)"""
        return abs(r["energy"] - self.energy) / len(self.numbers), largest_gap(r["forces"], self.forces)


def pairs(a, b):
    """長さが違ったら落ちる zip。Python 3.9 の zip には strict がない。"""
    if len(a) != len(b):
        raise ValueError(f"長さが違います: {len(a)} と {len(b)}")
    return zip(a, b)


def largest_gap(a, b):
    return max(abs(x - y) for p, q in pairs(a, b) for x, y in pairs(p, q))


def load_cases():
    lines = iter((ROOT / "model/reference.txt").read_text().splitlines())
    return [Case(lines) for _ in range(int(next(lines)))]


class Server:
    def __init__(self, *options):
        for self.port in random.sample(range(9100, 9900), 100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)):
                    break
        self.log = tempfile.TemporaryFile("w+")
        files = ["--model", ROOT / "model/weights.bin", "--web", ROOT / "web"]
        self.proc = subprocess.Popen([SERVER, "--port", str(self.port), *files, *options], stdout=self.log, stderr=subprocess.STDOUT)
        self.url = f"http://127.0.0.1:{self.port}"
        for _ in range(100):
            try:
                self.client().info()
                return
            except OSError:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.05)
        self.log.seek(0)
        sys.exit(f"サーバを起動できません:\n{self.log.read()}")

    def client(self, **kw):
        return mc.Client(self.url, timeout=120, **kw)

    def post(self, path, body, content_type="application/json", method="POST"):
        """(状態コード, 本文)"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request(method, path, body, {"Content-Type": content_type})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def raw(self, data, timeout=5.0):
        """生のバイト列を送り、相手が閉じるか timeout になるまでに返ってきたものを返す"""
        got = b""
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as s:
            try:
                s.sendall(data)
                while chunk := s.recv(65536):
                    got += chunk
            except (socket.timeout, ConnectionError):  # 3.9 では socket.timeout は TimeoutError ではない
                pass
        return got

    def stop(self, sig):
        self.proc.send_signal(sig)
        try:
            return self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return "時間切れ"


class Events:
    """/events を別スレッドで読みためる"""

    def __init__(self, server):
        self.items = []
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", "/events")
        self.sock = conn.sock  # getresponse() のあとは conn から取れなくなる
        self.reply = conn.getresponse()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        kind = None
        try:
            for line in self.reply:
                if line.startswith(b"event: "):
                    kind = line[7:].strip().decode()
                elif line.startswith(b"data: "):
                    self.items.append((kind, json.loads(line[6:])))
        except (OSError, ValueError, AttributeError):
            pass  # close() された

    def close(self):
        self.sock.shutdown(socket.SHUT_RDWR)
        self.thread.join()
        return self.items

    def frames(self):
        return [d for kind, d in self.items if kind == "frame"]


class Storm:
    """大勢のクライアントが、答えの分かっている系を休みなく問い合わせる。

    全体を少しずつずらしながら送るので、サーバの中では近傍リストの使い回しと作り直しの両方が起きる。
    周期方向には原子ごとに箱の整数倍も足す。どちらもエネルギーと力を変えないはずの操作。
    """

    def __init__(self, server, cases, clients, rounds=10**9, session=None):
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.worst, self.batches, self.trouble, self.count = [0.0, 0.0], [], [], 0
        self.session = session  # None なら 1 人ずつ別の session になる
        self.threads = [threading.Thread(target=self._run, args=(server, cases[k % len(cases)], k, rounds)) for k in range(clients)]
        for t in self.threads:
            t.start()

    def _run(self, server, case, k, rounds):
        rng, shift = random.Random(k), [0.0, 0.0, 0.0]
        with server.client(name=f"{case.name} {k}", binary=k % 2 == 0, session=self.session) as client:
            for _ in range(rounds):
                if self.stop.is_set():
                    return
                step = 3.0 if rng.random() < 0.1 else 0.05
                shift = [s + rng.uniform(-step, step) for s in shift]
                moved = [[x + s + (rng.randint(-2, 2) * b if p else 0) for x, s, b, p in zip(r, shift, case.cell, case.pbc)]
                         for r in case.positions]
                try:
                    r = case.ask(client, moved)
                except Exception as e:
                    with self.lock:
                        self.trouble.append(f"{type(e).__name__}: {e}")
                    return
                de, df = case.error(r)
                with self.lock:
                    self.worst = [max(self.worst[0], de), max(self.worst[1], df)]
                    self.batches.append(r["batch_size"])
                    self.count += 1

    def finish(self):
        for t in self.threads:
            t.join()
        return self

    def report(self, what, extra=True):
        de, df = self.worst
        size = self.count / sum(1 / b for b in self.batches) if self.batches else 0
        check(not self.trouble and self.count and de < 1e-5 and df < 1e-3 and extra, what,
              str(self.trouble[:2]) if self.trouble else f"{self.count} 件, 平均 {size:.1f} 件/バッチ, 誤差 {de:.0e} eV/原子 {df:.0e} eV/A")


# ---------------------------------------------------------------- 検証

def test_values(srv, cases):
    print("\n[1] 値が合うか")
    text, binary = srv.client(binary=False), srv.client(binary=True)
    for kernel, te, tf in (("table-f32", 1e-5, 1e-3), ("ref-f64", 1e-10, 1e-9)):
        text.control(kernel=kernel)
        for c in (text, binary):
            de, df = (max(v) for v in zip(*(case.error(case.ask(c)) for case in cases)))
            check(de < te and df < tf, f"{kernel} / {'バイナリ' if c.binary else 'JSON'} が JAX の値と一致", f"{de:.0e} eV/原子, {df:.0e} eV/A")
    text.control(kernel="table-f32")
    pairs = [(case.ask(text), case.ask(binary)) for case in cases]
    check(all(a["energy"] == b["energy"] and a["forces"] == b["forces"] for a, b in pairs), "JSON とバイナリは最後の桁まで同じ")

    case = cases[2]
    # float32 の要求。応答も float32 で返る
    n = len(case.numbers)
    head = struct.pack("<4sBBBBIHH3d", b"MLPQ", 1, 0, 0, 7, n, 0, 0, *case.cell)
    body = head + struct.pack(f"<{3 * n}f", *(x for r in case.positions for x in r)) + bytes(mc.SPECIES[z] for z in case.numbers)
    status, data = srv.post("/v1/predict", body, mc.BINARY)
    energy, forces = struct.unpack_from("<d", data, 16)[0], struct.unpack_from(f"<{3 * n}f", data, 40)
    gap = max(abs(a - b) for a, b in zip(forces, (x for r in case.forces for x in r)))
    check(status == 200 and len(data) == 40 + 12 * n and abs(energy - case.energy) < 1e-4 * n and gap < 1e-2,
          "float32 のバイナリ", f"力の差 {gap:.0e} eV/A")


def test_neighbor_reuse(srv, cases):
    """近傍リストを使い回せる動きと使い回せない動きを、同じ session で続けて送る。答えはまっさらな session と同じはず。

    全体の平行移動ではリストが古くても値が変わらないので、原子どうしの距離が変わる動かし方で確かめる。
    """
    ball, bulk, rng = cases[1], cases[2], random.Random(5)
    rattled = lambda size: [[x + rng.uniform(-size, size) for x in r] for r in ball.positions]
    grown = lambda k: [[x * k for x in r] for r in ball.positions]
    boxed = lambda k, numbers=bulk.numbers: (numbers, bulk.positions, [b * k for b in bulk.cell], bulk.pbc)
    walks = {
        "余白に収まる動きと、はみ出す動き": [(ball.numbers, rattled(size)) for size in (0, 0.05, 0.1, 0.14, 0.1, 0.3, 0.6, 0.1)],
        "膨らんだ粒子が縮む": [(ball.numbers, grown(k)) for k in (1.4, 1.0, 1.2, 0.95)],
        "座標はそのままで箱が縮む": [boxed(k) for k in (1.4, 1.0, 1.2, 0.97)],
        "座標も箱もそのままで元素が変わる": [boxed(1), boxed(1, bulk.numbers[::-1]), boxed(1)],
    }
    for what, asks in walks.items():
        same, worst = srv.client(), 0.0
        for ask in asks:
            a, b = same.predict(*ask), srv.client().predict(*ask)
            worst = max(worst, largest_gap(a["forces"], b["forces"]), abs(a["energy"] - b["energy"]) / len(ask[0]))
        check(worst < 1e-3, f"近傍リストの使い回し: {what}", f"差 {worst:.0e}")


def test_http(srv, cases):
    print("\n[2] HTTP")
    body = json.dumps({"numbers": [78, 78], "positions": [[0, 0, 0], [2.7, 0, 0]]}).encode()
    one = b"POST /v1/predict HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n" % len(body)
    last = one + b"Connection: close\r\n\r\n" + body
    got = srv.raw((one + b"\r\n" + body) * 3 + last)
    check(got.count(b"HTTP/1.1 200") == 4 and got.count(b'"energy"') == 4, "1 本の接続に続けて送った 4 件に、順に 4 件答える")
    with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for k in range(0, len(last), 3):
            s.sendall(last[k:k + 3])
        got = b"".join(iter(lambda: s.recv(65536), b""))
    check(got.startswith(b"HTTP/1.1 200"), "3 バイトずつ途切れ途切れに届いても読める")
    got = srv.raw(one + b"Expect: 100-continue\r\nConnection: close\r\n\r\n", timeout=0.5)
    check(got == b"HTTP/1.1 100 Continue\r\n\r\n", "Expect: 100-continue に答える")

    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    kinds = {}
    for path in ("/core.wasm", "/core.js", "/model/weights.bin"):
        c.request("GET", path)
        r = c.getresponse()
        kinds[path] = (r.status, r.getheader("Content-Type"), r.read())
    check(kinds["/core.wasm"][:2] == (200, "application/wasm") and kinds["/core.js"][1].startswith("text/javascript"),
          "静的ファイルの Content-Type")
    check(kinds["/model/weights.bin"][2] == (ROOT / "model/weights.bin").read_bytes(), "/model/weights.bin の中身")
    c.request("HEAD", "/core.wasm")
    r = c.getresponse()
    check(r.status == 200 and int(r.getheader("Content-Length")) == len(kinds["/core.wasm"][2]) and not r.read(), "HEAD は長さだけを返す")
    escapes = ["/../model/reference.txt", "/%2e%2e/model/reference.txt", "/..%2fmodel%2freference.txt", "/x/../../model/reference.txt",
               "/results/../model/reference.txt", "/results/..%2fmodel%2freference.txt", "/..\\model\\reference.txt",
               "//etc/passwd", "/.git/config", "/core.js%00.png"]
    got = [srv.raw(b"GET %s HTTP/1.1\r\nConnection: close\r\n\r\n" % p.encode()) for p in escapes]
    check(all(g.startswith(b"HTTP/1.1 4") and b"dimer" not in g and b"root:" not in g for g in got), f"web の外へ出る経路を断る ({len(escapes)} 通り)")


def refused(srv, path, bodies, content_type="application/json"):
    """400 と理由 (error) が返らなかった入力の一覧"""
    missed = []
    for name, body in bodies.items():
        status, reply = srv.post(path, json.dumps(body) if isinstance(body, dict) else body, content_type)
        if status != 400 or not json.loads(reply)["error"]:
            missed.append((name, status, reply[:80]))
    return missed


def test_bad_input(srv, cases):
    print("\n[3] おかしな入力を断り、動き続けるか")
    good = {"numbers": [78, 78], "positions": [[0, 0, 0], [2.7, 0, 0]]}
    crystal = {**good, "cell": [12, 12, 12], "pbc": [True, True, True]}
    text, most = json.dumps(good), srv.client().info()["max_atoms"]
    bodies = {
        # JSON として壊れている
        "途中で切れた JSON": text[:-9],
        "空の本文": "",
        "配列": "[]",
        "余分な文字": text + "}",
        "閉じない入れ子": "[" * 100000,
        "数値の代わりに深い入れ子": '{"numbers":' + "[" * 100000,
        "NaN": text.replace("2.7", "NaN"),
        "Infinity": text.replace("2.7", "Infinity"),
        "桁あふれ": text.replace("2.7", "1e999"),
        "16 進": text.replace("2.7", "0x10"),
        "壊れた UTF-8": text.encode()[:-1] + b',"name":"\xff\xfe"}',
        "片割れのサロゲート": text[:-1] + ',"name":"\\ud800"}',
        # 形が違う
        "原子の数が合わない": {**good, "numbers": [78]},
        "成分が 2 つの座標": {**good, "positions": [[0, 0], [2.7, 0]]},
        "成分が 4 つの座標": {**good, "positions": [[0, 0, 0, 0], [2.7, 0, 0, 0]]},
        "平らな座標": {**good, "positions": [0, 0, 0, 2.7, 0, 0]},
        "文字列の座標": {**good, "positions": [["0", 0, 0], [2.7, 0, 0]]},
        "原子なし": {"numbers": [], "positions": []},
        "座標なし": {"numbers": [78]},
        "pbc が 2 つ": {**crystal, "pbc": [True, True]},
        "斜めの箱": {**crystal, "cell": [[12, 0, 0], [0, 12, 0], [0, 0, 12]]},
        "綴り間違いの項目": {**good, "postions": []},
        "長すぎる名前": {**good, "name": "x" * 1000},
        # 計算できない中身
        "遠すぎる座標": {**good, "positions": [[0, 0, 0], [1e6, 0, 0]]},
        "未対応の元素": {**good, "numbers": [78, 6]},
        "小数の原子番号": {**good, "numbers": [78, 78.5]},
        "負の原子番号": {**good, "numbers": [78, -78]},
        "小さすぎる周期の箱": {**crystal, "cell": [3, 12, 12]},
        "大きさ 0 の周期の箱": {**good, "pbc": [True, False, False]},
        "負の箱": {**crystal, "cell": [-12, 12, 12]},
        "多すぎる原子": {"numbers": [78] * (most + 1), "positions": [[3 * (k % 30), 3 * (k // 30 % 30), 3 * (k // 900)] for k in range(most + 1)]},
        "1 点に重なった 5000 原子": {"numbers": [78] * 5000, "positions": [[0, 0, 0]] * 5000},
        "同じ点にある 2 原子": {**good, "positions": [[0, 0, 0], [0, 0, 0]]},
        "近すぎる 2 原子": {**good, "positions": [[0, 0, 0], [0.8, 0, 0]]},
        "周期の両端に重ねた原子": {**crystal, "positions": [[0, 0, 0], [12, 0, 0]]},
    }
    missed = refused(srv, "/v1/predict", bodies)
    check(not missed, f"/v1/predict の JSON ({len(bodies)} 通り) はすべて 400", str(missed) if missed else "")

    md = {**good, "steps": 10}
    bodies = {
        "steps なし": good,
        "steps = 0": {**md, "steps": 0},
        "steps が巨大": {**md, "steps": 10**12},
        "steps が小数": {**md, "steps": 1.5},
        "report_every = 0": {**md, "report_every": 0},
        "dt = 0": {**md, "dt_fs": 0},
        "負の温度": {**md, "temperature_K": -1},
        "負の摩擦": {**md, "friction_per_fs": -0.1},
        "速度の数が合わない": {**md, "velocities": [[0, 0, 0]]},
        "飛び散る MD": {**md, "steps": 1000, "dt_fs": 100, "velocities": [[90, 0, 0], [-90, 0, 0]]},
    }
    missed = refused(srv, "/v1/md", bodies)
    check(not missed, f"/v1/md の JSON ({len(bodies)} 通り) はすべて 400", str(missed) if missed else "")

    valid = mc.encode_request([78, 78], [[0, 0, 0], [2.7, 0, 0]], [0, 0, 0], [False] * 3, "s", "n")
    bodies = {
        "1 バイト足りない": valid[:-1],
        "1 バイト多い": valid + b"\0",
        "ヘッダの途中まで": valid[:20],
        "空": b"",
        "座標が NaN": mc.encode_request([78, 78], [[0, 0, 0], [math.nan, 0, 0]], [0, 0, 0], [False] * 3),
        "元素番号が範囲外": valid[:-1] + b"\x11",
        "magic が違う": b"XXXX" + valid[4:],
        "版が違う": valid[:4] + b"\x09" + valid[5:],
        "kind が違う": valid[:5] + b"\x01" + valid[6:],
        "原子数が巨大": valid[:8] + b"\xff" * 4 + valid[12:],
        "名前の長さが巨大": valid[:12] + b"\xff\xff" + valid[14:],
    }
    missed = refused(srv, "/v1/predict", bodies, mc.BINARY)
    check(not missed, f"壊れたバイナリ ({len(bodies)} 通り) はすべて 400", str(missed) if missed else "")

    before = srv.client().info()
    controls = ['{"policy":"best"}', '{"kernel":"gpu"}', '{"neighbor":1}', '{"max_count":0}', '{"max_count":2.5}', '{"cap_ms":-1}',
                '{"cap_ms":null}', '{"speed":9}', '{"policy":"fifo","cap_ms":"x"}', "{", '{"emulate_gpu":true}', '{"emulate_gpu":{}}',
                '{"emulate_gpu":{"alpha_ms":-1,"ns_per_edge":1}}']
    missed = refused(srv, "/api/control", {c: c for c in controls})
    check(not missed and srv.client().info() == before, f"/api/control のおかしな値 ({len(controls)} 通り) は 400 で、設定は変わらない",
          str(missed) if missed else "")
    wrong = {("GET", "/v1/predict"): 405, ("POST", "/"): 405, ("DELETE", "/v1/md"): 405, ("POST", "/v1/nothing"): 404, ("GET", "/nothing"): 404}
    check(all(srv.post(path, "", method=m)[0] == want for (m, path), want in wrong.items()), "違うメソッドは 405、ない場所は 404")

    lines = {
        b"Content-Length: 1000000000000": b"413",
        b"Content-Length: 99999999999999999999999": b"413",
        b"Content-Length: 67108865": b"413",
        b"Content-Length: -5": b"400",
        b"Content-Length: 5\r\nContent-Length: 6": b"400",
        b"Transfer-Encoding: chunked": b"501",
        b"no colon": b"400",
        b"X: " + b"y" * 40000: b"431",
    }
    # 本文も少し付けて送る。読み残しがあるまま閉じると、エラー応答が相手に届く前に消えることがある
    got = {k[:40]: srv.raw(b"POST /v1/predict HTTP/1.1\r\nHost: x\r\n" + k + b"\r\n\r\n" + b"z" * 2000)[9:12] for k in lines}
    ok = list(got.values()) == list(lines.values())
    check(ok, f"おかしなヘッダ ({len(lines)} 通り) に 4xx か 501 を返す", "" if ok else str(got))

    rng = random.Random(1)
    for _ in range(60):
        srv.raw(rng.randbytes(rng.choice((1, 40, 3000))) + rng.choice((b"", b"\r\n\r\n")), timeout=0.02)
    conn, codes = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10), {}
    for _ in range(600):
        kind = rng.choice((mc.BINARY, "application/json"))
        body = bytearray(valid if kind == mc.BINARY else text.encode())
        for _ in range(rng.randint(1, 4)):  # 数バイトを書き換え、消し、または挿し込む
            at = rng.randrange(len(body))
            body[at:at + rng.randint(0, 2)] = rng.randbytes(rng.randint(0, 2))
        conn.request("POST", "/v1/predict", bytes(body), {"Content-Type": kind})
        r = conn.getresponse()
        r.read()
        codes[r.status] = codes.get(r.status, 0) + 1
    check(set(codes) <= {200, 400}, "でたらめなバイト列 60 本と、壊した依頼 600 件", str(codes))
    de, df = cases[1].error(cases[1].ask(srv.client()))
    check(srv.proc.poll() is None and de < 1e-5 and df < 1e-3, "そのあとも正しい値を返す")


def test_neighbors_on_the_line(srv):
    print("\n[4] ほかの利用者に迷惑をかけないか")

    def ask():
        t = time.perf_counter()
        srv.client().info()
        return time.perf_counter() - t

    # 1 本の接続に依頼を詰め込み、応答を読まない相手がいても、ほかの人は待たされない
    with socket.create_connection(("127.0.0.1", srv.port), timeout=30) as s:
        s.setblocking(False)
        flood = b"GET /core.wasm HTTP/1.1\r\n\r\n" * 40000
        try:
            s.send(flood)
        except BlockingIOError:
            pass
        time.sleep(0.3)
        worst = max(ask() for _ in range(5))
    check(worst < 1, "依頼を詰め込んで応答を読まない接続があっても、ほかの人はすぐ返事をもらえる", f"最大 {worst * 1000:.0f} ms")

    edge = [[3.0 * i, 3.0 * j, 3.0 * k] for i in range(5) for j in range(5) for k in range(5)]
    kinds = [78] * len(edge)
    srv.client().control(emulate_gpu={"alpha_ms": 20, "ns_per_edge": 100})
    try:
        # 依頼のたびにつなぎ直す人を、もう戻ってこないのに待ってはいけない
        waits = []
        for _ in range(12):
            with srv.client() as c:
                waits.append(c.predict(kinds, edge)["queue_ms"])
        late = sorted(waits)[len(waits) // 2]
        check(late < 5, "毎回つなぎ直す人の依頼も、待たせずに計算を始める", f"待ちの中央値 {late:.2f} ms")
        # 依頼を出してすぐ切った人のぶんは計算しない
        body = json.dumps({"numbers": kinds, "positions": edge}).encode()
        head = b"POST /v1/predict HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
        srv.client().control(policy="fifo")
        gone = [socket.create_connection(("127.0.0.1", srv.port), timeout=30) for _ in range(60)]
        for s in gone:
            s.sendall(head + body)
        for s in gone:
            s.close()
        t = time.perf_counter()
        srv.client().predict(kinds, edge)
        took = time.perf_counter() - t
        check(took < 0.6, "依頼を出してすぐ切った 60 人ぶんを飛ばす", f"{took * 1000:.0f} ms (全部計算すれば 1200 ms 以上)")
    finally:
        srv.client().control(policy="cost", emulate_gpu=None)


def test_policies(srv, cases):
    print("\n[5] 24 人が同時に使う")
    for policy in ("fifo", "count", "cost"):
        srv.client().control(policy=policy, max_count=8)
        s = Storm(srv, cases, 24, rounds=12).finish()
        limit = {"fifo": 1, "count": 8, "cost": 24}[policy]
        s.report(f"{policy}: 全員に正しい値", bool(s.batches) and max(s.batches) <= limit and (policy == "fifo" or max(s.batches) > 1))
    s = Storm(srv, cases[1:2], 12, rounds=8, session="同じ名前").finish()
    s.report("12 人が同じ session を同時に使っても混ざらない")


def test_control(srv, cases):
    print("\n[6] 動かしながら設定を変える")
    admin, wrong = srv.client(), []
    s = Storm(srv, cases, 8)
    changes = [{"kernel": k} for k in ("simd-f32", "table-f64", "ref-f32", "ref-f64", "table-f32")]
    changes += [{"neighbor": n} for n in ("cells", "brute", "skin")]
    changes += [{"policy": "fifo"}, {"policy": "count", "max_count": 3}, {"emulate_gpu": {"alpha_ms": 3, "ns_per_edge": 100}},
                {"emulate_gpu": None}, {"policy": "cost", "cap_ms": 5}, {"cap_ms": 20, "max_count": 8}]
    for change in changes * 2:
        got = admin.control(**change)
        wrong += [change] if any(got[k] != v for k, v in change.items()) or got != admin.info() else []
        time.sleep(0.1)
    s.stop.set()
    s.finish().report(f"{len(changes) * 2} 回の変更の間も、全員に正しい値")
    check(not wrong, "変更はすぐ /api/info に出る", str(wrong) if wrong else "")


def test_md(srv, cases):
    print("\n[7] サーバ側の MD")
    c = srv.client()
    c.control(kernel="table-f64")
    for case, binary in ((cases[1], True), (cases[3], False)):
        x0, v0, steps = case.positions, mc.maxwell(case.numbers, 300), 40
        c.binary = binary

        def evaluate(x, case=case):
            r = case.ask(c, x)
            return r["energy"], r["forces"]

        track = list(mc.velocity_verlet(evaluate, case.numbers, x0, v0, steps, 2.0))
        r = c.md(case.numbers, x0, steps, case.cell, case.pbc, velocities=v0)
        de = max(abs(a - t[2]) for a, t in pairs(r["energies"], track))
        dk = max(abs(a - t[3]) for a, t in pairs(r["kinetic"], track))
        dx, dv = largest_gap(r["positions"], track[-1][0]), largest_gap(r["velocities"], track[-1][1])
        check(max(de, dk) < 1e-8 and dx < 1e-10 and dv < 1e-10,
              f"{case.name}: {steps} ステップすべてが手元の積分と一致 ({'バイナリ' if binary else 'JSON'})", f"エネルギー {de:.0e} eV, 座標 {dx:.0e} A")
        total = [a + b for a, b in zip(r["energies"], r["kinetic"])]
        check(max(total) - min(total) < 2e-3 * len(x0), "熱浴なしなら全エネルギーが保たれる", f"幅 {(max(total) - min(total)) / len(x0):.0e} eV/原子")
    half = c.md(case.numbers, x0, 20, case.cell, case.pbc, velocities=v0, report_every=7)
    rest = c.md(case.numbers, half["positions"], 20, case.cell, case.pbc, velocities=half["velocities"], report_every=50)
    check(len(half["energies"]) == 2 and not rest["energies"] and largest_gap(rest["positions"], r["positions"]) < 1e-10,
          "20 + 20 ステップに分けても同じ所に着く")
    a, b, d = (c.md(case.numbers, x0, 5, case.cell, case.pbc, friction_per_fs=0.01, seed=seed)["positions"] for seed in (7, 7, 0))
    # 使い回した近傍リストによって足し算の順番が変わるので、最後の桁までは一致しない
    check(largest_gap(a, b) < 1e-12 and largest_gap(a, d) > 1e-3, "熱浴の乱数は seed で決まり、省くと毎回変わる")

    # 長い MD が走っている横から 1 件ずつ頼む。count は先頭を少し待たせるので、ステップの境目で必ず同じバッチに合流する
    # (cost は起動の固定費が小さい CPU では、あえて別々のバッチにすることがある)
    c.control(kernel="table-f32", policy="count")
    runner = socket.create_connection(("127.0.0.1", srv.port))
    body = json.dumps({"numbers": [78, 78], "positions": [[0, 0, 0], [2.6, 0, 0]], "steps": 1000000, "report_every": 1000000}).encode()
    runner.sendall(b"POST /v1/md HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    time.sleep(0.2)
    sizes = [case.ask(c)["batch_size"] for _ in range(20)]
    check(sizes.count(2) >= 15, "走っている MD のバッチに、別の依頼が途中から加わる", f"20 件中 {sizes.count(2)} 件")
    ev = Events(srv)
    time.sleep(0.3)
    runner.close()  # 途中で切断。残りのステップは計算しないはず
    time.sleep(0.4)
    counts = [f["stats"]["requests"] for f in ev.frames()]
    time.sleep(0.4)
    ev.close()
    final = ev.frames()[-1]["stats"]["requests"]
    check(len(counts) > 3 and counts[0] < counts[-1] == final, "切断された MD はそこで止まる", f"{counts[0]:.0f} → {final:.0f} 件で停止")
    c.control(policy="cost")


def check_stream(items):
    """SSE の全イベントを順にたどり、(おかしな点の一覧, 系ごとの最後の座標 [1/64 A], 系ごとのステップ数) を返す"""
    layout, last, faults, shown, steps = None, None, [], {}, {}
    for kind, d in items:
        if kind == "layout":
            layout, total = d, sum(x["n"] for x in d["sessions"])
            if len(base64.b64decode(d["species"])) != total or len({x["id"] for x in d["sessions"]}) != len(d["sessions"]):
                faults.append("species の長さか id")
            continue
        sessions, pos, stats = layout["sessions"], base64.b64decode(d["pos"]), d["stats"]
        if d["rev"] != layout["rev"] or len(pos) != 6 * total or len(d["state"]) != 2 * len(sessions) or not set(d["state"][::2]) <= {0, 1, 2}:
            faults.append(f"rev {d['rev']} の長さか状態")
            continue
        at = 0
        for x, done in zip(sessions, d["state"][1::2]):
            if done < steps.get(x["id"], 0):
                faults.append("ステップ数が戻った")
            steps[x["id"]], shown[x["id"]] = done, struct.unpack_from(f"<{3 * x['n']}h", pos, 6 * at)
            at += x["n"]
        for b in d["batches"]:
            timed = b["t0"] <= b["t1"] <= d["now"] + 1 and 0 <= b["overhead"] <= b["t1"] - b["t0"] + 0.002
            if not timed or b["edges"] != sum(i[2] for i in b["items"]) or any(atoms != sessions[k]["n"] for k, atoms, _ in b["items"]):
                faults.append(f"バッチ {b['id']}")
        if last and (len(d["batches"]) != stats["batches"] - last["batches"] or len(d["lat"]) != stats["requests"] - last["requests"]):
            faults.append("差分と累積が合わない")
        last = stats
    return faults, shown, steps


def screen_gap(shown, positions, cell, pbc):
    """画面に送られた座標と、周期方向は箱に折り返し、それ以外は重心を原点に置いた座標との差 [A]"""
    mean = [sum(r[d] for r in positions) / len(positions) for d in range(3)]
    want = [r[d] % cell[d] if pbc[d] else r[d] - mean[d] for r in positions for d in range(3)]
    return max(abs(a / 64 - b) for a, b in pairs(shown, want))


def test_events(srv, cases):
    print("\n[8] 画面への配信 (SSE)")
    ev, still = Events(srv), cases[3]  # 動かさない系を 1 つ混ぜて座標を照合する
    time.sleep(0.15)
    s = Storm(srv, cases[:3], 6)
    me, md, plain = srv.client(session="check", name='"引用符" と\n改行'), srv.client(session=4242), srv.client(session="unnamed")
    ball, moved = cases[1], []
    worker = threading.Thread(target=lambda: moved.append(md.md(ball.numbers, ball.positions, 300, friction_per_fs=0.01)["positions"]))
    worker.start()
    plain.predict([29, 79, 79], [[0, 0, 0], [2.6, 0, 0], [0, 2.6, 0]])
    for _ in range(40):
        still.ask(me)
        time.sleep(0.02)
    s.stop.set()
    s.finish(), worker.join()
    time.sleep(3.6)  # 3 秒黙った系は消える
    items, frames = ev.close(), ev.frames()
    layouts = [d for kind, d in items if kind == "layout"]
    faults, shown, steps = check_stream(items)
    check(items[0][0] == "layout" and len({d["rev"] for d in layouts}) == len(layouts), "最初に layout、変わるたびに新しい版")
    check(not faults, f"{len(frames)} コマすべてが layout とつじつまが合う", ", ".join(faults[:3]) or f"バッチ {sum(len(d['batches']) for d in frames)} 個")
    gaps = screen_gap(shown["check"], still.positions, still.cell, still.pbc), screen_gap(shown["4242"], moved[0], ball.cell, ball.pbc)
    check(max(gaps) < 1.01 / 128, "座標を元に戻せる (止まっている系と、サーバ側の MD の最後の座標)", f"最大のずれ {max(gaps):.4f} A")
    names = {x["id"]: x["name"] for d in layouts for x in d["sessions"]}
    check(names.get("check") == me.name and names.get("unnamed") == "CuAu2" and steps.get("4242") == 301,
          "名前がそのまま届く。名前がなければ組成式。MD のステップ数も出る")
    pace = sorted(b["now"] - a["now"] for a, b in zip(frames, frames[1:]))[len(frames) // 2]
    check(40 < pace < 65, "毎秒 20 コマ", f"間隔の中央値 {pace:.0f} ms")
    want = {"atom_steps", "requests", "batches", "busy_ms", "overhead_ms", "queued", "alpha_ms", "ns_per_edge", "gap_ms", "groups", "stage_us"}
    stats = frames[-1]["stats"]
    check(set(stats) == want and set(stats["stage_us"]) == {"neighbor", "geometry", "filter", "network", "force"}, "stats の項目")
    check(layouts[-1]["sessions"] == [], "3 秒黙った系は画面から消える")


def test_emulation(cases):
    print("\n[10] GPU のふり (2 台, 起動時に指定)")
    srv = Server("--emulate-gpu", "12,1500", "--devices", "2", "--lanes", "1", "--policy", "count", "--count", "4")
    c = srv.client()
    check(c.info()["emulate_gpu"] == {"alpha_ms": 12, "ns_per_edge": 1500} and c.info()["devices"] == 2, "起動オプションが /api/info に出る")
    ev = Events(srv)
    Storm(srv, cases, 12, rounds=6).finish().report("デバイスを待たせても値は正しい")
    time.sleep(0.1)
    logs = [b for f in ev.frames() for b in f["batches"]]
    late = sorted(b["t1"] - b["t0"] - 12 - 1500e-6 * b["edges"] for b in logs)
    check(logs and late[0] > -0.01 and late[len(late) // 2] < 3, "各バッチがちょうど a + b x 辺の数 だけかかる", f"{len(logs)} 個, 超過の中央値 {late[len(late) // 2]:.2f} ms")
    check({b["dev"] for b in logs} == {0, 1} and all(b["overhead"] == 12 for b in logs), "2 台とも働き、固定費の内訳は指定どおり")
    c.control(emulate_gpu=None)
    took = min(cases[0].ask(c)["compute_ms"] for _ in range(20))
    check(took < 5, "運転中にやめられる", f"2 原子で {took:.2f} ms")
    c.control(emulate_gpu={"alpha_ms": 40, "ns_per_edge": 0})
    took = cases[0].ask(c)["compute_ms"]
    check(40 <= took < 60, "運転中に始められる", f"{took:.1f} ms")
    ev.close()

    # 計算と待ちの真っ最中に止める
    c.control(emulate_gpu={"alpha_ms": 5000, "ns_per_edge": 0})
    s = Storm(srv, cases, 6)
    time.sleep(0.3)
    s.stop.set()
    t = time.perf_counter()
    code = srv.stop(signal.SIGINT)
    check(code == 0 and time.perf_counter() - t < 2, "計算中でも SIGINT ですぐ終わる", f"終了コード {code}, {time.perf_counter() - t:.2f} 秒")
    s.finish()


def test_split(srv, cases):
    print("\n[11] 1 台に載らない系を 3 台で分担する")
    rng, k, a = random.Random(3), 5, 3.95
    sites = [(p + u, q + v, r + w) for p in range(k) for q in range(k) for r in range(k) for u, v, w in ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))]
    alloy, cell, pbc = [rng.choice((78, 79)) for _ in sites], [k * a] * 3, [True] * 3
    rattled = lambda size: [[x * a + rng.gauss(0, size) for x in r] for r in sites]
    still, n = rattled(0.1), len(sites)
    many = Server("--devices", "3", "--lanes", "1", "--split", "200", "--kernel", "table-f64")
    srv.client().control(kernel="table-f64")
    try:
        c = many.client()
        check(c.info()["max_atoms"] == 600, "受け付ける大きさは、1 台の上限 x 台数")
        ev = Events(many)
        # 同じ session で続けて送る。区画の使い回しを誤れば、どれかが 1 台で計算した答えからずれる
        asks = {"そのまま": (alloy, still, cell, pbc), "少し動く": (alloy, [[x + 0.02 * (-1) ** i for x in r] for i, r in enumerate(still)], cell, pbc),
                "元素だけ変わる": (alloy[::-1], still, cell, pbc), "箱だけ変わる": (alloy, still, [b * 1.03 for b in cell], pbc),
                "別の折り返し方": (alloy, [[x + rng.randint(-2, 2) * b for x, b in zip(r, cell)] for r in still], cell, pbc),
                "周期なし": (alloy, still, [0, 0, 0], [False] * 3), "大きく動く": (alloy, rattled(0.15), cell, pbc)}
        off = []
        for what, ask in asks.items():
            got, want = c.predict(*ask), srv.client().predict(*ask)
            gap = max(largest_gap(got["forces"], want["forces"]), abs(got["energy"] - want["energy"]) / n)
            off += [f"{what}: {gap:.0e}"] if gap > 1e-10 else []
        check(not off, f"{n} 原子を続けて {len(asks)} 通り送っても、1 台で計算した答えと一致", ", ".join(off))
        # 同じ session で、小さい系、大きい系、箱を付けた同じ小さい系と続ける。最初の近傍リストを使い回すと、箱をまたぐ対が抜ける
        c, some = many.client(), (alloy[:100], still[:100])
        c.predict(*some), c.predict(alloy, still, cell, pbc)
        gap = largest_gap(c.predict(*some, cell, pbc)["forces"], srv.client().predict(*some, cell, pbc)["forces"])
        check(gap < 1e-10, "大きい系をはさんで小さい系の箱を変えても、1 台で計算した答えと一致", f"差 {gap:.0e} eV/A")
        v0 = mc.maxwell(alloy, 600)
        run = lambda s, steps=60, **kw: s.client(**kw).md(alloy, still, steps, cell, pbc, velocities=v0)
        alone, want = run(many, session="wide"), run(srv)
        gap = max(largest_gap(alone["positions"], want["positions"]), max(abs(p - q) for p, q in pairs(alone["energies"], want["energies"])) / n)
        check(gap < 1e-9, "60 ステップの MD も一致", f"差 {gap:.0e}")
        time.sleep(0.1)
        logs, layout = [], {}
        for kind, d in ev.close():
            layout = d if kind == "layout" else layout
            logs += [(b["dev"], b["atoms"]) for b in d.get("batches", []) for i, *_ in b["items"] if layout["sessions"][i]["id"] == "wide"]
        done = [sum(atoms for dev, atoms in logs if dev == d) for d in range(3)]
        check(sum(done) == 61 * n and max(done) < 1.1 * min(done), "3 台が原子を分け合っている", f"原子 x 歩数 {done}")

        # 小さい系の大勢と、大きい系の 2 人が同時に使う。設定も変える
        big = []
        s = Storm(many, cases, 8)
        crowd = [threading.Thread(target=lambda: big.append(run(many, 150)["positions"])) for _ in range(2)]
        for t in crowd:
            t.start()
        before = s.count
        for change in ({"policy": "fifo"}, {"cap_ms": 1}, {"policy": "cost"}, {"cap_ms": 50}):
            many.client().control(**change)
            time.sleep(0.1)
        for t in crowd:
            t.join()
        s.stop.set()
        s.finish().report("大きい系と同時に使っても、小さい系に正しい値", s.count - before > 20)
        check(big[0] == big[1] and largest_gap(big[0], run(srv, 150)["positions"]) < 1e-7, "混んでいても、大きい系の MD は 1 ビットも変わらない")
        long = threading.Thread(target=run, args=(many, 1500))
        long.start()
        time.sleep(0.1)
        run(many, 30)
        check(long.is_alive(), "大きい系どうしも交代で進む")
        long.join()
        x, gaps = run(many, 5), []
        for kernel in ("ref-f32", "ref-f64"):
            many.client().control(kernel=kernel)
            gaps.append(largest_gap(run(many, 5)["positions"], x["positions"]))
        check(0 < min(gaps) <= max(gaps) < 1e-5, "分担できない ref-f32 と ref-f64 を選んでいるときは、表引き版で計算する", f"差 {max(gaps):.0e} A")
        many.client().control(kernel="table-f64")

        missed = refused(many, "/v1/predict", {
            "3 台でも足りない": {"numbers": [78] * 601, "positions": [[3 * k, 0, 0] for k in range(601)]},
            "1 点に重なった 500 原子": {"numbers": [78] * 500, "positions": [[0, 0, 0]] * 500},
            "同じ点に 2 つずつ": {"numbers": [78] * 500, "positions": [[3 * (k // 2), 0, 0] for k in range(500)]}})
        missed += refused(many, "/v1/md", {"飛び散る MD": {"numbers": alloy, "positions": still, "steps": 1000, "dt_fs": 100, "temperature_K": 9e4}})
        check(not missed, "計算できない大きい系を断る", str(missed or ""))

        # 大きい系を頼んだ人がいなくなったら、集まったデバイスは解散する
        body = json.dumps({"numbers": alloy, "positions": still, "steps": 1000000, "report_every": 1000000}).encode()
        many.client().control(emulate_gpu={"alpha_ms": 5, "ns_per_edge": 1000})
        for _ in range(6):
            with socket.create_connection(("127.0.0.1", many.port)) as gone:
                gone.sendall(b"POST /v1/md HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
                time.sleep(0.03 * rng.random())
        took = max(cases[0].ask(many.client())["queue_ms"] for _ in range(5))
        ev = Events(many)
        time.sleep(0.3)
        check(not any(ev.frames()[-1]["state"][::2]), "切断された大きい系は、計算待ちに残らない")
        ev.close()
        took_big = min(many.client().predict(alloy, still, cell, pbc)["compute_ms"] for _ in range(5))
        check(took < 500, "大きい系の途中で切断しても、ほかの人は待たされない", f"最大 {took:.0f} ms")
        edges = 2 * 1000e-6 * n * 55 / 3  # GPU のふりをしているときは、3 分の 1 ずつの辺を計算する時間がかかる
        check(5 + 0.5 * edges / 2 < took_big < 5 + 1.5 * edges + 20, "GPU のふりをする時間も 3 台で分け合う", f"{took_big:.0f} ms")

        with socket.create_connection(("127.0.0.1", many.port)) as last:
            last.sendall(b"POST /v1/md HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            time.sleep(0.2)
            t = time.perf_counter()
            code = many.stop(signal.SIGINT)
            check(code == 0 and time.perf_counter() - t < 2, "分担の途中でも SIGINT ですぐ終わる", f"終了コード {code}, {time.perf_counter() - t:.2f} 秒")
    finally:
        many.proc.poll() is None and many.proc.kill()
        srv.client().control(kernel="table-f32")


def test_cuda(srv, cases):
    """CUDA つきでビルドしたサーバ (build/cuda/server) か、GPU をまねる版 (build/emulated/server) のときだけ走る"""
    c = srv.client()
    if "cuda-f32" not in c.info()["kernels"]:
        return
    print(f"\n[12] CUDA 版 ({c.info()['gpus'][0]})")
    c.control(kernel="cuda-f32", policy="cost")
    text = srv.client(binary=False)
    for q in (text, c):
        de, df = (max(v) for v in zip(*(case.error(case.ask(q)) for case in cases)))
        check(de < 1e-5 and df < 1e-3, f"{'バイナリ' if q.binary else 'JSON'} が JAX の値と一致", f"{de:.0e} eV/原子, {df:.0e} eV/A")
    Storm(srv, cases, 24, rounds=6).finish().report("24 人が同時に使っても、全員に正しい値")

    # MD は GPU の中で何歩か続けて進む。CPU 版 (同じ表、FP32) と同じ軌跡になり、報告の間隔や歩数の端数も守られるか
    for case in (cases[1], cases[3]):
        v0 = mc.maxwell(case.numbers, 300)
        run = lambda **kw: c.md(case.numbers, case.positions, 43, case.cell, case.pbc, velocities=v0, **kw)
        c.control(kernel="table-f32")
        want = run()
        c.control(kernel="cuda-f32")
        got = run()
        de = max(abs(a - b) for k in ("energies", "kinetic") for a, b in pairs(got[k], want[k])) / len(v0)
        dx = largest_gap(got["positions"], want["positions"])
        check(len(got["energies"]) == 43 and de < 3e-6 and dx < 1e-5, f"{case.name}: 43 ステップの MD が CPU 版と一致", f"エネルギー {de:.0e} eV/原子, 座標 {dx:.0e} A")
        few = run(report_every=9)
        check(few["energies"] == got["energies"][8::9] and few["positions"] == got["positions"], "報告の間隔を変えても、同じ軌跡から抜き出すだけ")
    a, b, d = (c.md(case.numbers, case.positions, 25, case.cell, case.pbc, friction_per_fs=0.01, seed=seed) for seed in (7, 7, 8))
    check(a["positions"] == b["positions"] and largest_gap(a["positions"], d["positions"]) > 1e-3, "熱浴の乱数は seed だけで決まる")

    # MD を走らせたまま、CPU 版と GPU 版を行き来する。速度と座標の受け渡しがずれていれば、全エネルギーが跳ぶ
    case, result = cases[1], {}
    steps = 600 if "エミュレーション" in c.info()["gpus"][0] else 10000  # 本物の GPU なら、600 歩は切り替える間もなく終わってしまう
    v0 = mc.maxwell(case.numbers, 300)
    t = threading.Thread(target=lambda: result.update(srv.client().md(case.numbers, case.positions, steps, case.cell, case.pbc, velocities=v0)))
    t.start()
    for k in range(400):
        c.control(kernel=("table-f32", "cuda-f32")[k % 2])
        if not t.is_alive():
            break
        time.sleep(0.01)
    c.control(kernel="cuda-f32")
    t.join()
    total = [a + b for a, b in zip(result["energies"], result["kinetic"])]
    check(k > 5 and len(total) == steps and max(total) - min(total) < 2e-3 * len(v0), f"走っている MD を CPU 版と GPU 版で {k} 回切り替えても、全エネルギーが保たれる", f"幅 {(max(total) - min(total)) / len(v0):.0e} eV/原子")

    missed = refused(srv, "/v1/predict", {"重なった原子": {"numbers": [78, 78], "positions": [[0, 0, 0], [0, 0, 0]]}})
    missed += refused(srv, "/v1/md", {"飛び去る MD": {"numbers": [78, 78], "positions": [[0, 0, 0], [3, 0, 0]], "velocities": [[-99, 0, 0], [99, 0, 0]], "steps": 500, "dt_fs": 100}})
    check(not missed and max(cases[0].error(cases[0].ask(c))) < 1e-3, "重なった原子や飛び去る MD を断り、そのあとも普通に答える", str(missed or ""))
    c.control(kernel="table-f32")


def test_loadgen(srv):
    loadgen = SERVER.parent / "loadgen"
    if not loadgen.exists():
        return
    print("\n[9] 負荷生成")
    with tempfile.TemporaryDirectory() as tmp:
        for mode, fmt in (("step", "bin"), ("step", "json"), ("resident", "bin"), ("resident", "json")):
            out = os.path.join(tmp, "out.json")
            args = ["--port", str(srv.port), "--clients", "8", "--seconds", "0.8", "--warmup", "0.2", "--chunk", "10"]
            p = subprocess.run([loadgen, *args, "--mode", mode, "--format", fmt, "--json", out], capture_output=True, text=True)
            r = json.loads(Path(out).read_text()) if p.returncode == 0 else {}
            sane = r and r["errors"] == 0 and r["atom_steps_per_s"] > r["steps_per_s_per_client"] > 0 and r["mean_batch"] >= 1
            check(sane and 0 < r["p50_ms"] <= r["p90_ms"] <= r["p99_ms"], f"{mode} / {fmt}", p.stderr.strip() or f"{r.get('requests')} 件")


def main():
    start = time.perf_counter()
    cases, srv = load_cases(), Server()
    print(f"{SERVER} (ポート {srv.port}), {srv.client().info()['simd']}")
    try:
        test_values(srv, cases)
        test_neighbor_reuse(srv, cases)
        test_http(srv, cases)
        test_bad_input(srv, cases)
        test_neighbors_on_the_line(srv)
        test_policies(srv, cases)
        test_control(srv, cases)
        test_md(srv, cases)
        test_cuda(srv, cases)
        test_events(srv, cases)
        test_loadgen(srv)
        test_emulation(cases)
        test_split(srv, cases)
        code = srv.stop(signal.SIGTERM)
        check(code == 0, "SIGTERM で行儀よく終わる", f"終了コード {code}")
    finally:
        srv.proc.poll() is None and srv.proc.kill()
    print(f"\n{passed} 件成功, {failed} 件失敗 ({time.perf_counter() - start:.0f} 秒)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
