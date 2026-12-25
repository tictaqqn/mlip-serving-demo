"""力とエネルギーのマッチングで GNN を学習する。

使い方: python train.py out.npz steps data1.npz [data2.npz ...] [--init prev.npz]
"""
import sys, time, functools
import numpy as np
import jax, jax.numpy as jnp, optax
import model, structures

NMAX, MMAX = 108, 72


def load(files):
    """全構造を固定サイズに詰める。近傍リストは最初に一度だけ作る"""
    P, Z, NB, SH, NM, A, E, F, N = [], [], [], [], [], [], [], [], []
    for f in files:
        q = np.load(f); d = {k: q[k] for k in q.files}      # npz は添字のたびに解凍するので先に展開する
        off = d["off"]
        for i in range(len(off) - 1):
            s = slice(off[i], off[i + 1]); n = off[i + 1] - off[i]
            box, per = d["box"][i], d["per"][i]
            r = structures.neighbors(d["pos"][s].astype(np.float64), box, per, model.RC, MMAX)
            if r is None or n < 1:
                continue
            nb, sh, nm = r
            code = np.round(sh / box).astype(np.int8)
            pad = lambda x, dt: np.concatenate([x, np.zeros((NMAX - n,) + x.shape[1:], x.dtype)]).astype(dt)
            P.append(pad(d["pos"][s], np.float32)); Z.append(pad(d["z"][s], np.int8)); NB.append(pad(nb, np.uint8))
            SH.append(pad(code, np.int8)); NM.append(nm.sum(1).astype(np.uint8) if n == NMAX else np.concatenate([nm.sum(1), np.zeros(NMAX - n, int)]).astype(np.uint8))
            E.append(d["E"][i]); F.append(pad(d["F"][s], np.float32)); N.append((n, *box))
    return [np.stack(x) for x in (P, Z, NB, SH, NM, E, F)] + [np.array(N, np.float32)]


# パディングの無駄を減らすための形状バケット (原子数の上限, 近傍数の上限)
BUCKETS = [(56, 48), (108, 48), (108, 58), (108, MMAX)]


def bucket_of(NM, N):
    out = np.zeros(len(N), int)
    for i, (n, m) in enumerate(zip(N[:, 0], NM.max(1))):
        out[i] = next(k for k, (a, b) in enumerate(BUCKETS) if n <= a and m <= b)
    return out


def take(data, idx, bk):
    n, m = BUCKETS[bk]
    P, Z, NB, SH, NM, E, F, N = [x[idx] for x in data]
    return P[:, :n], Z[:, :n], NB[:, :n, :m], SH[:, :n, :m], NM[:, :n], E, F[:, :n], N


def expand(b):
    P, Z, NB, SH, NM, E, F, N = b
    nm = jnp.arange(NB.shape[2])[None, None] < NM[..., None]
    am = (jnp.arange(P.shape[1])[None] < N[:, :1]).astype(jnp.float32)
    sh = SH.astype(jnp.float32) * N[:, None, None, 1:4]
    return P, Z.astype(jnp.int32), NB.astype(jnp.int32), sh, nm, am, E, F, N[:, 0]


def predict(p, P, Z, NB, SH, NM, A):
    f = lambda p, *x: model.energy(p, *x)
    e, g = jax.vmap(jax.value_and_grad(f, argnums=1), in_axes=(None, 0, 0, 0, 0, 0, 0))(p, P, Z, NB, SH, NM, A)
    return e, -g


def loss_fn(p, b, wE):
    P, Z, NB, SH, NM, A, E, F, n = expand(b)
    e, f = predict(p, P, Z, NB, SH, NM, A)
    # 大きな力の原子に引きずられないように、力の大きさで重みを落とす
    fn = jnp.sqrt(jnp.sum(F**2, -1) + 1e-12)
    w = A / (1 + (fn / 4.0)) ** 1.0
    d2 = jnp.sum((f - F) ** 2, -1)
    lf = jnp.sum(w * jnp.sqrt(d2 + 0.0025)) / jnp.sum(A)       # ほぼ L1
    le = jnp.mean(jnp.sqrt(((e - E) / n) ** 2 + 1e-6))
    return lf + wE * le, (jnp.sum(jnp.abs(f - F).sum(-1) * A) / (3 * jnp.sum(A)), jnp.mean(jnp.abs(e - E) / n))


def main():
    a = sys.argv[1:]
    init = None
    if "--init" in a:
        k = a.index("--init"); init = a[k + 1]; a = a[:k] + a[k + 2:]
    out, steps, files = a[0], int(a[1]), a[2:]
    t0 = time.time()
    data = load(files)
    n = len(data[0]); rng = np.random.default_rng(0)
    perm = rng.permutation(n); nv = min(512, n // 10)
    va, tr = perm[:nv], perm[nv:]
    bk = bucket_of(data[4], data[7])
    pools = [tr[bk[tr] == k] for k in range(len(BUCKETS))]
    prob = np.array([len(q) for q in pools], float); prob /= prob.sum()
    print(f"{n} configs loaded in {time.time()-t0:.0f}s, buckets {[len(q) for q in pools]}", flush=True)
    p = model.init(jax.random.PRNGKey(0))
    lr0 = 4e-3
    if init:
        q = np.load(init); p = {k: jnp.asarray(q[k], jnp.float32) for k in p}; lr0 = 1.5e-3
    B = 6
    sched = optax.warmup_cosine_decay_schedule(1e-4, lr0, min(300, steps // 10), steps, 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(sched))
    st = opt.init(p)
    ema = p

    @jax.jit
    def step(p, ema, st, b, i):
        wE = 2.0 + 18.0 * jnp.clip(i / steps, 0, 1)
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b, wE)
        u, st = opt.update(g, st, p)
        p = optax.apply_updates(p, u)
        ema = jax.tree.map(lambda e, q: 0.998 * e + 0.002 * q, ema, p)
        return p, ema, st, l, aux

    ev = jax.jit(lambda p, b: loss_fn(p, b, 1.0)[1])
    t0 = time.time(); acc = []
    for i in range(steps):
        k = rng.choice(len(BUCKETS), p=prob)
        idx = rng.choice(pools[k], B)
        p, ema, st, l, aux = step(p, ema, st, take(data, idx, k), i)
        acc.append([float(aux[0]), float(aux[1])])
        if (i + 1) % 250 == 0 or i == 9:
            m = np.mean(acc, 0); acc = []
            print(f"step {i+1:6d}  train F_MAE {m[0]*1e3:7.1f} meV/A  E_MAE {m[1]*1e3:6.1f} meV/atom  {(time.time()-t0)/(i+1)*1e3:.0f} ms/step", flush=True)
        if (i + 1) % 2000 == 0 or i + 1 == steps:
            v = np.mean([[float(q) for q in ev(ema, [x[va[j:j + 16]] for x in data])] for j in range(0, nv, 16)], 0)
            print(f"  == val(EMA) F_MAE {v[0]*1e3:.1f} meV/A  E_MAE {v[1]*1e3:.1f} meV/atom  {time.time()-t0:.0f}s", flush=True)
            np.savez(out, **{k: np.asarray(x) for k, x in ema.items()})


if __name__ == "__main__":
    main()
