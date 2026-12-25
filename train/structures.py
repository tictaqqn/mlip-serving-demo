"""学習用構造の生成 (バルク・スラブ・クラスタ・空孔・ばらけた少数原子)"""
import numpy as np
from teacher import A0, R_CUT


def fcc(nx, ny, nz, a):
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 1, 3)
    return ((g + base[None]).reshape(-1, 3)) * a, np.array([nx, ny, nz]) * a


def icosahedron(shells, d):
    """Mackay 二十面体 (13, 55, 147, ... 原子)"""
    phi = (1 + 5**0.5) / 2
    v = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            v += [(0, s1, s2 * phi), (s1, s2 * phi, 0), (s2 * phi, 0, s1)]
    v = np.array(v) / np.sqrt(1 + phi**2)
    pts = [np.zeros(3)]
    edge = min(np.linalg.norm(v[0] - v[i]) for i in range(1, 12))
    faces = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
             if all(abs(np.linalg.norm(v[p] - v[q]) - edge) < 1e-6 for p, q in ((i, j), (j, k), (i, k)))]
    for s in range(1, shells + 1):
        seen = []
        for i, j, k in faces:
            for a in range(s + 1):
                for b in range(s + 1 - a):
                    p = (a * v[i] + b * v[j] + (s - a - b) * v[k])
                    if not any(np.linalg.norm(p - q) < 1e-6 for q in seen):
                        seen.append(p)
        pts += seen
    return np.array(pts) * d


def random_species(rng, n):
    r = rng.random()
    if r < 0.45:
        return np.full(n, rng.integers(6))
    k = 2 if r < 0.85 else 3
    els = rng.choice(6, k, replace=False)
    w = rng.dirichlet(np.ones(k) * 1.5)
    return rng.choice(els, n, p=w)


def make(rng, nmax=108):
    """-> pos, z, box, periodic(3), T_init"""
    kind = rng.choice(["bulk", "slab", "cluster", "vac", "gas"], p=[.34, .2, .3, .1, .06])
    if kind in ("bulk", "vac"):
        z = random_species(rng, 108)
        a = A0[z].mean() * rng.uniform(0.94, 1.09)
        p, box = fcc(3, 3, 3, a)
        T = rng.uniform(50, 3200)
        if kind == "vac":
            keep = rng.permutation(108)[: 108 - rng.integers(1, 16)]
            p, z = p[keep], z[keep]
        return p, z, box, np.array([1, 1, 1]), T
    if kind == "slab":
        z = random_species(rng, 108)
        a = A0[z].mean() * rng.uniform(0.96, 1.06)
        p, box = fcc(3, 3, 3, a)
        nl = rng.integers(2, 7)
        keep = p[:, 2] < (nl - 0.25) * a / 2
        box = box.copy(); box[2] = 60.0
        p = p[keep]; p[:, 2] += 20
        return p, z[keep], box, np.array([1, 1, 0]), rng.uniform(50, 2600)
    if kind == "cluster":
        if rng.random() < 0.4:
            sh = rng.integers(1, 3)
            z = random_species(rng, {1: 13, 2: 55}[int(sh)])
            p = icosahedron(int(sh), A0[z].mean() / 2**0.5 * rng.uniform(0.95, 1.06))
        else:
            n = rng.integers(8, nmax + 1)
            z = random_species(rng, n)
            p, _ = fcc(5, 5, 5, A0[z].mean() * rng.uniform(0.96, 1.06))
            c = p.mean(0) + rng.uniform(-1, 1, 3)
            p = p[np.argsort(np.linalg.norm(p - c, axis=1))[:n]]
        return p, z, np.array([200.0] * 3), np.array([0, 0, 0]), rng.uniform(50, 2800)
    n = rng.integers(2, 9)
    z = random_species(rng, n)
    p = [np.zeros(3)]
    while len(p) < n:
        q = p[rng.integers(len(p))] + rng.normal(size=3) * 2.2
        if min(np.linalg.norm(q - r) for r in p) > 1.75:
            p.append(q)
    return np.array(p), z, np.array([200.0] * 3), np.array([0, 0, 0]), rng.uniform(50, 1500)


def neighbors(pos, box, per, rc, mmax):
    """総当たり + 周期像。学習用なので単純さ優先"""
    n = len(pos)
    rng = [np.arange(-1, 2) if p else np.array([0]) for p in per]
    S = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3) * box
    d = pos[None, :, None, :] + S[None, None] - pos[:, None, None, :]
    r2 = (d**2).sum(-1)
    ok = (r2 < rc * rc) & (r2 > 1e-8)
    nbr = np.zeros((n, mmax), np.int32); sh = np.zeros((n, mmax, 3)); m = np.zeros((n, mmax), bool)
    i, j, k = np.nonzero(ok)
    cnt = np.bincount(i, minlength=n)
    if cnt.max(initial=0) > mmax:
        return None
    slot = np.concatenate([np.arange(c) for c in cnt]) if len(i) else np.zeros(0, int)
    nbr[i, slot] = j; sh[i, slot] = S[k]; m[i, slot] = True
    return nbr, sh, m
