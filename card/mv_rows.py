"""mv_rows.py: a 16-bit matrix times 32-bit rows on the card gives what 64-bit numbers give, for any size and layout, and gradients still work"""
import os, time
os.environ.setdefault("MLX_ENABLE_TF32", "0")
import mlx.core as mx, numpy as np
mx.set_default_device(mx.Device(mx.gpu, 1)); bad = n = 0; worst = 0; t0 = time.time()
N64 = lambda a: np.array(a.astype(mx.float32)).astype(np.float64)
def check(name, y, want):
    global bad, n, worst
    e = np.abs(np.array(y).astype(np.float64) - want).max() / np.abs(want).max(); n += 1; worst = max(worst, e)
    if y.dtype != mx.float32 or y.shape != want.shape or not e < 2e-6: bad += 1; print("wrong", name, y.dtype, y.shape, e, flush=True)
for dt in (mx.float16, mx.bfloat16):
    for K, N in ((640, 1003), (8, 5), (264, 64), (333, 70), (1, 9)):
        W = mx.random.normal((N, K), key=mx.random.key(K)).astype(dt); wide = mx.random.normal((N + 1, K + 8), key=mx.random.key(N)).astype(dt)
        for shape in ((1,), (1, 1), (2, 1), (1, 3), (7, 1), (33, 1), (65, 1)):
            x = mx.random.normal((*shape, K) if shape != (1,) else (K,), key=mx.random.key(3)); a = dt, K, N, shape; X = N64(x)
            check(("usual", *a), x @ W.T, X @ N64(W).T); check(("turned", *a), x @ mx.contiguous(W.T), X @ N64(W).T)
            for i, j in ((1, 0), (0, 8), (0, 3)): check(("piece", i, j, *a), x @ wide[i:i + N, j:j + K].T, X @ N64(wide)[i:i + N, j:j + K].T)
        x = mx.random.normal((3, K + 1)); check(("rows at an odd place", dt, K), x[:, 1:] @ W.T, N64(x)[:, 1:] @ N64(W).T)
        x = mx.random.normal((K, 3)); check(("rows turned", dt, K), x.T @ W.T, N64(x).T @ N64(W).T)
    x = mx.random.normal((1, K)); g, h = mx.grad(lambda x, W: (x @ W.T).sum(), (0, 1))(x, W); bad += g.dtype != mx.float32 or h.dtype != dt; n += 1
    check(("gradient", dt), g, N64(W).sum(0, keepdims=True)); check(("compiled", dt), mx.compile(lambda x: x @ W.T)(x), N64(x) @ N64(W).T)
    check(("many", dt), mx.vmap(lambda x: x @ W.T)(mx.random.normal((4, K), key=mx.random.key(1))), N64(mx.random.normal((4, K), key=mx.random.key(1))) @ N64(W).T)
print(f"16-bit matrix, 32-bit rows: {bad} wrong of {n}, furthest from 64 bits {worst:.0e}, {time.time() - t0:.0f} s"); raise SystemExit(bad > 0)
