"""教師ポテンシャルで Langevin MD を回し、学習データ (構造, エネルギー, 力) を作る"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
import teacher, structures
from teacher import MASS, R_CUT

NMAX, MMAX, SKIN = 108, 96, 0.6
KB = 8.617333e-5
ACC = 9648.533          # eV/A/amu -> A/ps^2


def one(p, z, nb, sh, nm, am):
    r = p[nb] + sh - p[:, None]
    # スキン付きリストなので、カットオフは teacher.energy の switch が 0 にする
    return teacher.energy(p, z, nb, sh, nm, am)


ef = jax.vmap(jax.value_and_grad(one))


@jax.jit
def md(p, v, z, nb, sh, nm, am, T, key, dt=0.003, gamma=5.0, steps=12):
    m = jnp.asarray(MASS)[z][..., None]
    def step(c, k):
        p, v, g = c
        v = v - 0.5 * dt * ACC * g / m
        p = p + 0.5 * dt * v
        a = jnp.exp(-gamma * dt)
        v = a * v + jnp.sqrt((1 - a * a) * KB * T[:, None, None] * ACC / m) * jax.random.normal(k, v.shape)
        v = v * am[..., None]
        p = p + 0.5 * dt * v
        _, g = ef(p, z, nb, sh, nm, am)
        v = v - 0.5 * dt * ACC * g / m
        return (p, v, g), None
    _, g = ef(p, z, nb, sh, nm, am)
    (p, v, g), _ = jax.lax.scan(step, (p, v, g), jax.random.split(key, steps))
    return p, v


def pack(p, z, box, per, rc):
    n = len(p)
    nb = structures.neighbors(p, box, per, rc, MMAX)
    if nb is None:
        return None
    P = np.zeros((NMAX, 3)); P[:n] = p; P[n:] = 0
    Z = np.zeros(NMAX, np.int32); Z[:n] = z
    a = np.zeros(NMAX); a[:n] = 1
    f = lambda x, s: np.concatenate([x, np.zeros((NMAX - n,) + s, x.dtype)])
    return P, Z, f(nb[0], (MMAX,)), f(nb[1], (MMAX, 3)), f(nb[2], (MMAX,)), a


def main(out, n_traj, n_snap, seed):
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    recs, t0 = [], time.time()
    B = 64
    for b in range(0, n_traj, B):
        S = [structures.make(rng, NMAX) for _ in range(B)]
        pos = [s[0] + rng.normal(size=s[0].shape) * rng.uniform(0, 0.12) for s in S]
        T = np.array([s[4] for s in S])
        vel = np.zeros((B, NMAX, 3))
        for k in range(n_snap * 2):
            pk = [pack(pos[i], S[i][1], S[i][2], S[i][3], R_CUT + SKIN) for i in range(B)]
            for i in range(B):                      # 近傍が溢れた/壊れた軌道は作り直す
                while pk[i] is None or not np.isfinite(pk[i][0]).all():
                    S[i] = structures.make(rng, NMAX); pos[i] = S[i][0]; T[i] = S[i][4]; vel[i] = 0
                    pk[i] = pack(pos[i], S[i][1], S[i][2], S[i][3], R_CUT + SKIN)
            P, Z, NB, SH, NM, A = [np.stack([q[j] for q in pk]) for j in range(6)]
            if k % 2 == 0:
                E, G = ef(P, Z, NB, SH, NM, A)
                E, F = np.asarray(E), -np.asarray(G)
                for i in range(B):
                    n = len(pos[i])
                    if np.isfinite(F[i]).all() and np.abs(F[i, :n]).max() < 60:
                        recs.append((pos[i].astype(np.float32), S[i][1].astype(np.int8), S[i][2], S[i][3], E[i], F[i, :n].astype(np.float32)))
            key, sk = jax.random.split(key)
            p, v = md(P, vel, Z, NB, SH, NM, A, T, sk)
            p, v = np.asarray(p), np.asarray(v)
            for i in range(B):
                n = len(pos[i]); pos[i] = p[i, :n].copy(); vel[i] = v[i]
        print(f"traj {b+B}/{n_traj} configs {len(recs)} {time.time()-t0:.0f}s", flush=True)
    off = np.cumsum([0] + [len(r[0]) for r in recs])
    np.savez_compressed(out, off=off, pos=np.concatenate([r[0] for r in recs]), z=np.concatenate([r[1] for r in recs]),
                        box=np.stack([r[2] for r in recs]), per=np.stack([r[3] for r in recs]),
                        E=np.array([r[4] for r in recs]), F=np.concatenate([r[5] for r in recs]))
    fn = np.concatenate([np.linalg.norm(r[5], axis=1) for r in recs])
    print("saved", out, len(recs), "configs; |F| median/99%/max", np.median(fn), np.quantile(fn, .99), fn.max())


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
