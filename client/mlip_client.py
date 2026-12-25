"""推論サーバの Python クライアント。標準ライブラリだけで動く。numpy があれば配列を numpy で返す。

    from mlip_client import Client, MLIPCalculator

    c = Client("http://127.0.0.1:8080")
    r = c.predict([78, 78], [[0, 0, 0], [2.7, 0, 0]])
    print(r["energy"], r["forces"])

    atoms.calc = MLIPCalculator("http://127.0.0.1:8080")  # ASE から使うとき

単位は A, eV, fs, amu。速度は A/fs (ASE の内部単位ではない)。

このファイルを実行すると、動いているサーバを相手に小さな Pt 粒子の MD を回す。

    python3 client/mlip_client.py --url http://127.0.0.1:8080
"""
import argparse
import http.client
import json
import random
import struct
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

try:
    import numpy as np
except ImportError:
    np = None

SPECIES = {28: 0, 29: 1, 46: 2, 47: 3, 78: 4, 79: 5}  # 原子番号 → 元素番号 (Ni Cu Pd Ag Pt Au)
MASS = {28: 58.693, 29: 63.546, 46: 106.42, 47: 107.868, 78: 195.084, 79: 196.967}  # [amu]
ACC = 9.648533e-3  # 力 / 質量 (eV/A/amu) を加速度 (A/fs^2) に直す係数

BINARY = "application/x-mlip"
FLOAT64, HAS_VELOCITY = 1, 2


class MLIPError(RuntimeError):
    """サーバが断った依頼。status は HTTP の状態コード。"""

    def __init__(self, status, message):
        super().__init__(f"{message} (HTTP {status})")
        self.status = status


# ---------------------------------------------------------------- バイナリ形式 (仕様は src/serve/wire.hpp)

_REQUEST = struct.Struct("<4sBBBBIHH3d")  # magic, 版, kind, flags, pbc, n, session の長さ, name の長さ, cell
_MD = struct.Struct("<3dQII")             # dt_fs, temperature_K, friction_per_fs, seed, steps, report_every
_REPLY = struct.Struct("<4sBBBBIId3fI")   # magic, 版, kind, flags, 予約, n, m, energy, queue_ms, compute_ms, batch_size, 予約


def _pack_rows(rows):
    """[[x, y, z], ...] を float64 の並びにする。戻り値は (バイト列, 行数)"""
    if np is not None:
        a = np.asarray(rows, "<f8")
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError("座標と速度は [[x, y, z], ...] の形で渡してください")
        return a.tobytes(), len(a)
    if any(len(r) != 3 for r in rows):
        raise ValueError("座標と速度は [[x, y, z], ...] の形で渡してください")
    flat = [x for r in rows for x in r]
    return struct.pack(f"<{len(flat)}d", *flat), len(rows)


def _unpack_rows(buf, at, n):
    if np is not None:
        return np.frombuffer(buf, "<f8", 3 * n, at).reshape(n, 3).copy()
    flat = struct.unpack_from(f"<{3 * n}d", buf, at)
    return [list(flat[i:i + 3]) for i in range(0, 3 * n, 3)]


def encode_request(numbers, positions, cell, pbc, session="", name="", md=None, velocities=None):
    """md は /v1/md のときだけ渡す: (dt_fs, temperature_K, friction_per_fs, seed, steps, report_every)"""
    try:
        species = bytes(SPECIES[int(z)] for z in numbers)
    except KeyError as e:
        raise ValueError(f"学習していない元素です: 原子番号 {e.args[0]}") from None
    pos, n = _pack_rows(positions)
    vel = _pack_rows(velocities)[0] if velocities is not None else b""
    if n != len(species) or len(vel) not in (0, len(pos)):
        raise ValueError("元素、座標、速度の数がそろっていません")
    flags = FLOAT64 | (HAS_VELOCITY if vel else 0)
    periodic = sum(1 << d for d in range(3) if pbc[d])
    sid, label = session.encode(), name.encode()
    head = _REQUEST.pack(b"MLPQ", 1, 1 if md else 0, flags, periodic, n, len(sid), len(label), *cell)
    if md:
        head += _MD.pack(*md)
    head += sid + label
    return head + bytes(-len(head) % 8) + pos + vel + species


def decode_reply(buf):
    magic, version, kind, _, _, n, m, energy, queue_ms, compute_ms, batch_size, _ = _REPLY.unpack_from(buf)
    if magic != b"MLPR" or version != 1:
        raise ValueError("応答を x-mlip 形式として読めません")
    r = {"energy": energy, "queue_ms": queue_ms, "compute_ms": compute_ms, "batch_size": batch_size}
    at = _REPLY.size
    if kind == 0:
        r["forces"] = _unpack_rows(buf, at, n)
        return r
    r["energies"] = list(struct.unpack_from(f"<{m}d", buf, at))
    r["kinetic"] = list(struct.unpack_from(f"<{m}d", buf, at + 8 * m))
    r["positions"] = _unpack_rows(buf, at + 16 * m, n)
    r["velocities"] = _unpack_rows(buf, at + 16 * m + 24 * n, n)
    return r


# ---------------------------------------------------------------- クライアント

def _box(cell):
    """ASE の 3x3 行列でも [Lx, Ly, Lz] でも受け取り、辺の長さ 3 つにする"""
    if cell is None:
        return [0.0, 0.0, 0.0]
    rows = list(cell)
    if all(hasattr(r, "__len__") for r in rows):
        if any(abs(rows[i][j]) > 1e-9 for i in range(3) for j in range(3) if i != j):
            raise ValueError("直方体の箱だけに対応しています")
        rows = [rows[i][i] for i in range(3)]
    return [float(x) for x in rows]


def _plain(rows):
    return [[float(x) for x in r] for r in rows]


class Client:
    """1 本の接続を使い続けるクライアント。スレッドごとに 1 つ作ること。

    session が同じ依頼は同じ系の続きとみなされ、サーバは近傍リストを使い回す。省略すると自動で付ける。
    """

    def __init__(self, url="http://127.0.0.1:8080", session=None, name="", binary=True, timeout=600):
        u = urlsplit(url if "//" in url else "//" + url)
        self._conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        self.session = str(session) if session is not None else str(random.getrandbits(48))
        self.name = name
        self.binary = binary

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def info(self):
        return json.loads(self._call("GET", "/api/info"))

    def control(self, **settings):
        """運転中の設定を変える。例: control(policy="count", max_count=16, emulate_gpu=None)"""
        return json.loads(self._call("POST", "/api/control", json.dumps(settings)))

    def predict(self, numbers, positions, cell=None, pbc=(False, False, False)):
        """エネルギー [eV] と力 [eV/A] を求める。戻り値は energy, forces, queue_ms, compute_ms, batch_size の辞書。"""
        if self.binary:
            body = encode_request(numbers, positions, _box(cell), pbc, self.session, self.name)
            return decode_reply(self._call("POST", "/v1/predict", body, BINARY))
        return self._json("/v1/predict", numbers, positions, cell, pbc, {})

    def md(self, numbers, positions, steps, cell=None, pbc=(False, False, False), *, dt_fs=2.0, temperature_K=300.0,
           friction_per_fs=0.0, velocities=None, report_every=1, seed=0):
        """MD をサーバ側で steps ステップ進める。1 ステップごとの通信がなくなるので、小さな系ほど効く。

        friction_per_fs = 0 なら熱浴なし。velocities を省くと temperature_K の分布から作る。seed = 0 なら乱数の種はサーバが決める。
        戻り値の positions と velocities を次の呼び出しに渡せば続きを計算できる。座標は折り返さずに返る。
        energies と kinetic は report_every ステップごとの位置エネルギーと運動エネルギー。
        """
        if self.binary:
            body = encode_request(numbers, positions, _box(cell), pbc, self.session, self.name,
                                  (dt_fs, temperature_K, friction_per_fs, seed, steps, report_every), velocities)
            return decode_reply(self._call("POST", "/v1/md", body, BINARY))
        more = {"steps": steps, "dt_fs": dt_fs, "temperature_K": temperature_K, "friction_per_fs": friction_per_fs,
                "report_every": report_every, "seed": seed}
        if velocities is not None:
            more["velocities"] = _plain(velocities)
        return self._json("/v1/md", numbers, positions, cell, pbc, more)

    def _json(self, path, numbers, positions, cell, pbc, more):
        body = {"session": self.session, "name": self.name, "numbers": [int(z) for z in numbers], "positions": _plain(positions),
                "cell": _box(cell), "pbc": [bool(p) for p in pbc], **more}
        r = json.loads(self._call("POST", path, json.dumps(body)))
        if np is not None:
            r.update({k: np.array(r[k]) for k in ("forces", "positions", "velocities") if k in r})
        return r

    def _call(self, method, path, body=None, content_type="application/json"):
        for last_try in (False, True):
            try:
                self._conn.request(method, path, body, {"Content-Type": content_type})
                reply = self._conn.getresponse()
                data = reply.read()
                break
            except (ConnectionError, http.client.HTTPException):
                # しばらく使わなかった接続は閉じられていることがある。計算に副作用はないので、つなぎ直して 1 度だけやり直す
                self._conn.close()
                if last_try:
                    raise
        if reply.status != 200:
            raise MLIPError(reply.status, json.loads(data)["error"])
        return data


# ---------------------------------------------------------------- ASE の Calculator

try:
    from ase.calculators.calculator import Calculator as _Calculator, all_changes as _all_changes
except ImportError:
    _all_changes = ()

    class _Calculator:
        """ASE がないときの代役。よく使う 2 つの入り口だけを同じ名前で用意し、同じ座標なら前の結果を返す。"""

        def __init__(self, **_):
            self.atoms, self.results, self._key = None, {}, None

        def get_potential_energy(self, atoms=None, force_consistent=False):
            return self.get_property("energy", atoms)

        def get_forces(self, atoms=None):
            return self.get_property("forces", atoms)

        def get_property(self, name, atoms=None):
            atoms = self.atoms if atoms is None else atoms
            key = ([int(z) for z in atoms.numbers], _plain(atoms.positions), _box(atoms.cell), [bool(p) for p in atoms.pbc])
            if key != self._key:
                self.calculate(atoms)
                self._key = key
            return self.results[name]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            self.atoms = atoms


class MLIPCalculator(_Calculator):
    """atoms.calc に入れて使う Calculator。

    ASE が入っていれば本物の ase.calculators.calculator.Calculator になる。入っていなければ、
    numbers, positions, cell, pbc を持つ物なら何でも get_potential_energy(atoms) と get_forces(atoms) に渡せる。
    """

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, url="http://127.0.0.1:8080", session=None, name="", **kwargs):
        super().__init__(**kwargs)
        self.client = Client(url, session, name)

    def calculate(self, atoms=None, properties=("energy",), system_changes=_all_changes):
        super().calculate(atoms, properties, system_changes)
        r = self.client.predict(self.atoms.numbers, self.atoms.positions, self.atoms.cell, self.atoms.pbc)
        self.results = {"energy": r["energy"], "free_energy": r["energy"], "forces": r["forces"]}


# ---------------------------------------------------------------- 手元で回す MD の例

def pt13():
    """中心の 1 個と、正二十面体の頂点 12 個"""
    phi, d = (1 + 5 ** 0.5) / 2, 2.70 / (1 + ((1 + 5 ** 0.5) / 2) ** 2) ** 0.5
    pos = [[0.0, 0.0, 0.0]]
    for p in (-d, d):
        for q in (-d * phi, d * phi):
            pos += [[0.0, p, q], [p, q, 0.0], [q, 0.0, p]]
    return [78] * 13, pos


def maxwell(numbers, kelvin, seed=1):
    """温度に合わせた乱数の速度 [A/fs]。全体の並進は除く。"""
    rng = random.Random(seed)
    v = [[rng.gauss(0, (8.617333e-5 * kelvin * ACC / MASS[z]) ** 0.5) for _ in range(3)] for z in numbers]
    total = sum(MASS[z] for z in numbers)
    drift = [sum(MASS[z] * w[d] for z, w in zip(numbers, v)) / total for d in range(3)]
    return [[w[d] - drift[d] for d in range(3)] for w in v]


def velocity_verlet(evaluate, numbers, x, v, steps, dt_fs):
    """evaluate(x) -> (エネルギー, 力) を毎ステップ呼ぶ MD。ステップごとに (x, v, 位置エネルギー, 運動エネルギー) を返す。"""
    half = [0.5 * dt_fs * ACC / MASS[z] for z in numbers]
    f = evaluate(x)[1]
    for _ in range(steps):
        v = [[a + c * b for a, b in zip(vi, fi)] for vi, fi, c in zip(v, f, half)]
        x = [[a + b * dt_fs for a, b in zip(xi, vi)] for xi, vi in zip(x, v)]
        e, f = evaluate(x)
        v = [[a + c * b for a, b in zip(vi, fi)] for vi, fi, c in zip(v, f, half)]
        yield x, v, e, sum(0.5 * MASS[z] / ACC * (a * a + b * b + c * c) for z, (a, b, c) in zip(numbers, v))


def main():
    parser = argparse.ArgumentParser(description="小さな Pt 粒子の MD をサーバの力で回す")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--kelvin", type=float, default=300)
    args = parser.parse_args()

    calc = MLIPCalculator(args.url, name="Pt 粒子 13 (Python)")
    info = calc.client.info()
    print(f"{info['name']}: {info['devices']} 台 x {info['lanes']} レーン, カーネル {info['kernel']}, バッチ {info['policy']}")
    numbers, x0 = pt13()
    # 0 K で摩擦だけをかけて MD を回すと、手近な安定構造に落ち着く
    r = calc.client.md(numbers, x0, 400, temperature_K=0, friction_per_fs=0.05, report_every=400)
    x0, v0 = r["positions"], maxwell(numbers, args.kelvin)
    print(f"Pt13 の構造を緩和: {r['energy']:.4f} eV")

    def evaluate(x):
        atoms = SimpleNamespace(numbers=numbers, positions=x, cell=None, pbc=(False, False, False))
        if hasattr(calc, "check_state"):  # 本物の ASE には本物の Atoms を渡す
            from ase import Atoms
            atoms = Atoms(numbers=numbers, positions=x)
        return calc.get_potential_energy(atoms), calc.get_forces(atoms)

    print(f"\n1) 積分は手元で行い、力だけを毎ステップ問い合わせる ({args.steps} ステップ, 2 fs)")
    t = time.perf_counter()
    for k, (x, _, e, kin) in enumerate(velocity_verlet(evaluate, numbers, x0, v0, args.steps, 2.0), 1):
        if k % max(1, args.steps // 5) == 0:
            print(f"   {2 * k:5d} fs  位置 {e:10.4f} eV  運動 {kin:7.4f} eV  合計 {e + kin:10.4f} eV")
    local = time.perf_counter() - t

    print("\n2) 同じ計算をサーバに丸ごと任せる (/v1/md)")
    t = time.perf_counter()
    r = calc.client.md(numbers, x0, args.steps, velocities=v0, report_every=args.steps)
    remote = time.perf_counter() - t
    gap = max(abs(a - b) for p, q in zip(x, r["positions"]) for a, b in zip(p, q))
    print(f"   位置エネルギー {r['energy']:.4f} eV, 1) との座標の差は最大 {gap:.1e} A")
    print(f"   1 ステップあたり: 1) {local / args.steps * 1000:.2f} ms, 2) {remote / args.steps * 1000:.2f} ms")


if __name__ == "__main__":
    main()
