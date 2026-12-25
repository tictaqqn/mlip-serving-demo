"""小型 GNN ポテンシャル (SchNet 系、2 層メッセージパッシング)

  h0_i  = Emb[z_i]
  x_j   = V_l h_j
  m_i   = G_l[z_i] * sum_j s_l(d_ij) * x_j        s_l: 距離 -> F 次元フィルタ (Bessel 基底 + 2 層 MLP)
  h_i  += U2_l act(U1_l m_i + c_l)
  E_i   = w . act(R h_i + r)  -  (孤立原子での値)
  F_i   = -dE/dr_i

act(x) = (x + sqrt(x^2 + 4)) / 2 - 1。滑らかで sqrt しか使わないので、AVX/WASM/WGSL で同じ値になる。
"""
import jax, jax.numpy as jnp
import numpy as np

S, F, H, K, L, RC = 6, 32, 32, 16, 2, 5.0


def act(x):
    return 0.5 * (x + jnp.sqrt(x * x + 4.0)) - 1.0


def init(key):
    ks = iter(jax.random.split(key, 64))
    n = lambda shp, s: jax.random.normal(next(ks), shp) * s
    p = {"emb": n((S, F), 0.6), "R": n((F, H), 1 / F**.5), "r": n((H,), .3), "w": n((H,), .3)}
    for l in range(L):
        p |= {f"W1_{l}": n((K, H), .8), f"b1_{l}": n((H,), .5), f"W2_{l}": n((H, F), .25 / H**.5 * 2), f"b2_{l}": n((F,), .02),
              f"V_{l}": n((F, F), 1 / F**.5), f"G_{l}": 1 + n((S, F), .15),
              f"U1_{l}": n((F, H), 1 / F**.5), f"c_{l}": n((H,), .5), f"U2_{l}": n((H, F), .5 / H**.5)}
    return p


def rbf(d):
    """Bessel 基底 sin(k pi d/rc)/d に多項式カットオフ (1-(d/rc)^2)^3 を掛けたもの"""
    k = jnp.arange(1, K + 1) * jnp.pi / RC
    fc = jnp.where(d < RC, (1 - (d / RC) ** 2) ** 3, 0.0)
    return jnp.sin(k * d[..., None]) / d[..., None], fc


def filters(p, l, d):
    phi, fc = rbf(d)
    return (act(phi @ p[f"W1_{l}"] + p[f"b1_{l}"]) @ p[f"W2_{l}"] + p[f"b2_{l}"]) * fc[..., None]


def readout(p, h):
    return act(h @ p["R"] + p["r"]) @ p["w"]


def update(p, l, h, m):
    return h + act(m @ p[f"U1_{l}"] + p[f"c_{l}"]) @ p[f"U2_{l}"]


def e0(p):
    """孤立原子のエネルギー (差し引く定数)"""
    h = p["emb"]
    for l in range(L):
        h = update(p, l, h, jnp.zeros((S, F), h.dtype))
    return readout(p, h)


def energy(p, pos, z, nb, sh, nm, am):
    rij = pos[nb] + sh - pos[:, None]
    d = jnp.sqrt(jnp.where(nm, jnp.sum(rij**2, -1), 100.0))
    h = p["emb"][z]
    for l in range(L):
        s = filters(p, l, d) * nm[..., None]
        x = h @ p[f"V_{l}"]
        m = p[f"G_{l}"][z] * jnp.sum(s * x[nb], 1)
        h = update(p, l, h, m)
    return jnp.sum((readout(p, h) - e0(p)[z]) * am)
