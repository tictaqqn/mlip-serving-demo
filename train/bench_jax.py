"""参考: 同じ重みのモデルを JAX (XLA でコンパイル、CPU) で動かしたときの速さ。

使い方: XLA_FLAGS=--xla_cpu_multi_thread_eigen=false taskset -c 0 python bench_jax.py w.npz [1辺の格子数]
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
import model, structures

q = np.load(sys.argv[1]); p = {k: jnp.asarray(q[k], jnp.float32) for k in q.files}
c = int(sys.argv[2]) if len(sys.argv) > 2 else 5
pos, box = structures.fcc(c, c, c, 3.65)
pos = (pos + np.random.default_rng(0).normal(size=pos.shape) * 0.08) % box
nb, sh, nm = structures.neighbors(pos, box, np.ones(3), model.RC, 60)
m = int(nm.sum(1).max()); a = [jnp.asarray(x) for x in (np.float32(pos), np.full(len(pos), 1), nb[:, :m], np.float32(sh[:, :m]), nm[:, :m], np.ones(len(pos), np.float32))]
f = jax.jit(jax.value_and_grad(model.energy, argnums=1))
f(p, *a)[0].block_until_ready()
t = []
for _ in range(25):
    s = time.perf_counter(); jax.block_until_ready(f(p, *a)); t.append(time.perf_counter() - s)
print(f"JAX {jax.__version__} FP32 {len(pos)} 原子: {np.median(t) / len(pos) * 1e6:.1f} us/原子 (近傍探索は含まない)")
