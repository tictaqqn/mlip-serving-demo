"""教師ポテンシャル (DFT の代役)。

Sutton & Chen (1990) の多体ポテンシャルを 5 A で滑らかに打ち切ったもの。
打ち切りで平衡格子定数がずれるので、c と eps を「実験の格子定数で圧力ゼロ」
「実験の凝集エネルギー」を満たすように決め直している。
"""
import numpy as np
import jax.numpy as jnp

ELEMENTS = ["Ni", "Cu", "Pd", "Ag", "Pt", "Au"]
A0 = np.array([3.52, 3.61, 3.89, 4.09, 3.92, 4.08])      # 格子定数 [A]
M_EXP = np.array([6.0, 6.0, 7.0, 6.0, 8.0, 8.0])
N_EXP = np.array([9.0, 9.0, 12.0, 12.0, 10.0, 10.0])
E_COH = np.array([4.44, 3.49, 3.89, 2.95, 5.84, 3.81])   # 凝集エネルギー [eV/atom]
MASS = np.array([58.693, 63.546, 106.42, 107.868, 195.084, 196.967])

R_ON, R_CUT = 4.0, 5.0


def switch_np(r):
    t = np.clip((r - R_ON) / (R_CUT - R_ON), 0.0, 1.0)
    s = 1 - t**3 * (10 - 15 * t + 6 * t * t)
    ds = -30 * t**2 * (1 - t) ** 2 / (R_CUT - R_ON)
    return s, np.where((r > R_ON) & (r < R_CUT), ds, 0.0)


def _fcc_shell_distances(a, nmax=4):
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    g = np.arange(-nmax, nmax + 1)
    cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    p = (cells[:, None] + base[None]).reshape(-1, 3) * a
    d = np.linalg.norm(p, axis=1)
    return d[(d > 1e-9) & (d < R_CUT)]


def _refit():
    c, eps = np.zeros(6), np.zeros(6)
    for k in range(6):
        a, m, n = A0[k], M_EXP[k], N_EXP[k]
        r = _fcc_shell_distances(a)
        s, ds = switch_np(r)
        v, p = (a / r) ** n, (a / r) ** m
        V, rho = np.sum(v * s), np.sum(p * s)
        # d/dscale of the sums (r -> r*scale) at scale = 1
        dV = np.sum(r * (-n / r * v * s + v * ds))
        dR = np.sum(r * (-m / r * p * s + p * ds))
        c[k] = 0.5 * dV / (0.5 * dR / np.sqrt(rho))
        eps[k] = E_COH[k] / (c[k] * np.sqrt(rho) - 0.5 * V)
    return c, eps


C_FIT, EPS_FIT = _refit()


def energy(pos, z, nbr, shift, nmask, amask):
    """pos [N,3], nbr [N,M] int, shift [N,M,3], nmask [N,M], amask [N] -> 全エネルギー"""
    a0, me, ne = jnp.asarray(A0), jnp.asarray(M_EXP), jnp.asarray(N_EXP)
    c, eps = jnp.asarray(C_FIT), jnp.asarray(EPS_FIT)
    rij = pos[nbr] + shift - pos[:, None, :]
    r2 = jnp.sum(rij**2, -1)
    r = jnp.sqrt(jnp.where(nmask, r2, 1.0))
    t = jnp.clip((r - R_ON) / (R_CUT - R_ON), 0.0, 1.0)
    s = (1 - t**3 * (10 - 15 * t + 6 * t * t)) * nmask
    zi, zj = z[:, None], z[nbr]
    aij = 0.5 * (a0[zi] + a0[zj])
    mij = 0.5 * (me[zi] + me[zj])
    nij = 0.5 * (ne[zi] + ne[zj])
    eij = jnp.sqrt(eps[zi] * eps[zj])
    lr = jnp.log(aij / r)
    pair = 0.5 * jnp.sum(eij * jnp.exp(nij * lr) * s, 1)
    rho = jnp.sum(jnp.exp(mij * lr) * s, 1)
    emb = eps[z] * c[z] * (jnp.sqrt(rho + 1e-6) - 1e-3)
    return jnp.sum((pair - emb) * amask)


if __name__ == "__main__":
    print("el     c      eps[eV]")
    for e, c, p in zip(ELEMENTS, C_FIT, EPS_FIT):
        print(f"{e:2s} {c:8.3f} {p:.5e}")
