"""学習済み重みを C++ 用のバイナリに変換し、答え合わせ用のデータ (JAX/FP64 の値) も書き出す。

使い方: python export.py w.npz ../model      (w.npz の代わりに random と書くと乱数の重み)
"""
import sys, struct
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import model, structures, teacher


def order(p):
    """Weights 構造体のメンバの並び"""
    out = [p["emb"], p["R"], p["r"], p["w"], np.asarray(model.e0(p))]
    for l in range(model.L):
        out += [p[f"{k}_{l}"] for k in ("W1", "b1", "W2", "b2", "V", "G", "U1", "c", "U2")]
    return out


def main(src, dst):
    if src == "random":
        p = model.init(jax.random.PRNGKey(3))
    else:
        q = np.load(src); p = {k: q[k] for k in q.files}
    p = {k: jnp.asarray(np.asarray(v), jnp.float64) for k, v in p.items()}
    with open(f"{dst}/weights.bin", "wb") as f:
        f.write(b"MLIP" + struct.pack("<6i", 1, model.S, model.F, model.H, model.K, model.L))
        for a in order(p):
            f.write(np.asarray(a, np.float64).tobytes())

    rng = np.random.default_rng(5)
    cases = []
    for name, z, pos, box, per in [
        ("dimer", [1, 5], np.array([[0, 0, 0], [2.4, .3, .1]]), [0, 0, 0], [0, 0, 0]),
        ("ico55_Pt", np.full(55, 4), structures.icosahedron(2, 2.72), [0, 0, 0], [0, 0, 0]),
        ("bulk_CuAu", rng.choice([1, 5], 108), *structures.fcc(3, 3, 3, 3.85), [1, 1, 1]),
        ("slab_NiPd", rng.choice([0, 2], 128), structures.fcc(4, 4, 2, 3.7)[0], [14.8, 14.8, 0], [1, 1, 0]),
        ("mix6", rng.integers(0, 6, 108), *structures.fcc(3, 3, 3, 3.95), [1, 1, 1]),
    ]:
        pos = pos + rng.normal(size=pos.shape) * 0.12
        z = np.asarray(z); box = np.asarray(box, float); per = np.asarray(per)
        pos = np.where(per > 0, pos % np.where(per > 0, box, 1), pos)
        nb, sh, nm = structures.neighbors(pos, box, per, model.RC, 120)
        a = (p, pos, z, nb, sh, nm, np.ones(len(z)))
        e, g = jax.value_and_grad(model.energy, argnums=1)(*a)
        et, gt = jax.value_and_grad(teacher.energy)(*a[1:])
        cases.append((name, pos, z, box, per, float(e), -np.asarray(g)))
        print(f"{name:10s} n={len(z):4d} E={float(e):12.6f}  teacher E={float(et):12.6f}  F_MAE(vs teacher)={np.abs(np.asarray(g)-np.asarray(gt)).mean():.4f} eV/A")
    with open(f"{dst}/reference.txt", "w") as f:
        f.write(f"{len(cases)}\n")
        for name, pos, z, box, per, e, fo in cases:
            f.write(f"{name} {len(z)} {per[0]} {per[1]} {per[2]} {box[0]:.17g} {box[1]:.17g} {box[2]:.17g} {e:.17g}\n")
            for k in range(len(z)):
                f.write(f"{z[k]} " + " ".join(f"{v:.17g}" for v in (*pos[k], *fo[k])) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
