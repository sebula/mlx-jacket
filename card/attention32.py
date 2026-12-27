"""attention32.py [speed]: attention in 32 bits on the card gives what 64-bit numbers give, for any lengths, heads, masks and layouts"""
import os, sys, time, itertools
os.environ.setdefault("MLX_ENABLE_TF32", "0")
import numpy as np, mlx.core as mx
card = mx.Device(mx.gpu, 1); mx.set_default_device(card); G = 2**30
A = mx.fast.scaled_dot_product_attention; R = lambda s, i: mx.random.normal(s, key=mx.random.key(i))
if "speed" in sys.argv:
    for H, L, S, D in ((24, 4160, 4160, 128), (30, 1100, 1100, 128), (12, 1500, 1500, 64), (8, 256, 256, 64), (8, 16, 4096, 128), (8, 16, 64, 64), (24, 16384, 16384, 128)):
        q, k, v = R((1, H, L, D), 1), R((1, H, S, D), 2), R((1, H, S, D), 3); mx.eval(q, k, v); r = []
        for f in (lambda: A(q, k, v, scale=D ** -.5), lambda: mx.softmax((q * D ** -.5) @ k.swapaxes(-1, -2), axis=-1, precise=True) @ v):
            if L > 9000 and r: continue
            mx.eval(f()); mx.eval(f()); mx.reset_peak_memory(); a = mx.get_active_memory(); t = []
            for _ in range(5): s = time.perf_counter(); mx.eval(f()); t.append(time.perf_counter() - s)
            r.append(f"{sorted(t)[2] * 1000:.2f} ms {(mx.get_peak_memory() - a) / G:.2f} GB")
        print(H, L, S, D, " | with the table ".join(r), flush=True); del q, k, v; mx.clear_cache()
    raise SystemExit
def want(q, k, v, scale, m, causal):
    q, k, v = (np.array(a).astype(np.float64) for a in (q, k, v)); n = q.shape[1] // k.shape[1]; k, v = (np.repeat(a, n, 1) for a in (k, v)); s = q @ k.swapaxes(-1, -2) * scale; L, S = s.shape[-2:]
    if causal: s = np.where(np.arange(S)[None] <= np.arange(L)[:, None] + S - L, s, -np.inf)
    if m is not None: m = np.array(m); s = np.where(m, s, -np.inf) if m.dtype == bool else s + m.astype(np.float64)
    e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True) @ v
def table(q, k, v, scale, m, name):
    g = q.shape[1] // k.shape[1]; k, v = (mx.repeat(a, g, 1) for a in (k, v)); s = q @ k.swapaxes(-1, -2) * scale; L, S = s.shape[-2:]
    if name == "causal": m = mx.arange(S)[None] <= mx.arange(L)[:, None] + S - L
    if m is not None: s = mx.where(m, s, -mx.inf) if m.dtype == mx.bool_ else s + m
    return mx.softmax(s, -1, precise=True) @ v
n = bad = 0; worst = 0
for D, (B, H, KH), (L, S) in itertools.product((4, 20, 64, 80, 128), ((1, 4, 4), (2, 6, 3)), ((64, 1), (64, 65), (65, 64), (130, 700), (200, 200))):
    q, k, v = R((B, H, L, D), 1) * 2, R((B, KH, S, D), 2) * 2, R((B, KH, S, D), 3)
    turned = [mx.contiguous(a.swapaxes(1, 2)).swapaxes(1, 2) for a in (q, k, v)]; big = mx.concatenate([k] * 2, 2)[:, :, S // 2:S // 2 + S] if S > 1 else k; mx.eval(turned, big)
    some = (R((B, 1, L, S), 4) > -.5) | (mx.arange(S) == S - 1); num = R((1, H, 1, S), 5) * 3; first = mx.arange(S) >= S - 1 if S > 64 else mx.ones(S, mx.bool_)
    for name, a, kw in (("plain", (q, k, v), {}), ("turned", turned, {}), ("a slice", (q, big, v), {}), ("yes/no", (q, k, v), dict(mask=some)), ("numbers", (q, k, v), dict(mask=num)), ("only the last key", (q, k, v), dict(mask=mx.broadcast_to(first, (B, 1, L, S)))), ("causal", (q, k, v), dict(mask="causal"))):
        if name == "causal" and L > S: continue
        m = kw.get("mask"); y = A(*a, scale=D ** -.5, **kw); mx.eval(y); w = want(*a, D ** -.5, None if isinstance(m, str) else m, isinstance(m, str)); e = np.abs(np.array(y) - w).max(); n += 1; worst = max(worst, e)
        t = max(1e-5, 3 * np.abs(np.array(table(*a, D ** -.5, m, name)) - w).max())
        if not e < t: bad += 1; print("wrong", name, D, B, H, KH, L, S, e)
q, k, v = (R((1, 4, 100, 64), i) for i in range(3)); g = mx.grad(lambda q: A(q, k, v, scale=.125).square().sum())(q); h = mx.grad(lambda q: (mx.softmax(q @ k.swapaxes(-1, -2) * .125, -1) @ v).square().sum())(q); n += 1; bad += not mx.allclose(g, h, 1e-3, 1e-3).item()
y = A(q, k, v, scale=1, mask=mx.zeros((100, 100), mx.bool_)); n += 1; bad += not mx.isnan(y).all().item()  # as the table gives
print(f"attention in 32 bits: {bad} wrong of {n}, furthest {worst:.0e}"); raise SystemExit(bool(bad))
