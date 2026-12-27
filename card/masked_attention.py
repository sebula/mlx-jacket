"""masked_attention.py: attention for a few words with a mask on the card gives what the CPU gives in 32 bits, for any head size, mask and layout"""
import itertools, os, sys, time
os.environ.setdefault("MLX_ENABLE_TF32", "0")  # as the add-on: MLX's matrix steps are otherwise only about 1e-3 exact in 32 bits
import mlx.core as mx
card = mx.Device(mx.gpu, 1); mx.set_default_device(card); bad = n = 0; worst = 0; t0 = time.time()
R = lambda s, i: mx.random.normal(s, key=mx.random.key(i))
for D, qL, (B, H, G), kL, dt in itertools.product((64, 80, 96, 128, 256), (1, 2, 3, 4), ((1, 4, 4), (3, 8, 2)), (7, 40, 1500), (mx.float16, mx.bfloat16, mx.float32)):
    if len(sys.argv) > 1 and str(D) not in sys.argv[1:]: continue
    if kL == 1500 and (D not in (64, 128) or qL > 2): continue
    q, k, v = R((B, H, qL, D), 1).astype(dt), R((B, G, kL + 3, D), 2).astype(dt)[:, :, 1:-2], R((B, G, kL, D), 3).astype(dt)
    keep = mx.random.uniform(shape=(B, 1, qL, kL), key=mx.random.key(4)) > .4; pad = mx.arange(kL) >= mx.arange(B)[:, None, None, None] * 2
    each = mx.random.uniform(shape=(B, H, qL, kL), key=mx.random.key(5)) > .4; none = mx.concatenate([keep[..., :1, :] & False, keep[..., 1:, :]], 2)
    masks = dict(keep=keep, pad=pad, heads=each, none=none, turned=mx.contiguous(each.swapaxes(-1, -2)).swapaxes(-1, -2), one=mx.array([True] * (kL - 1) + [False]),
                 numbers=R((B, 1, qL, kL), 6).astype(dt), inf=mx.where(keep | (mx.arange(kL) == 0), mx.array(0, dt), mx.array(-float("inf"), dt)), low=mx.where(keep | (mx.arange(kL) == 0), mx.array(0, dt), mx.finfo(dt).min))
    for name, m in masks.items():
        for sinks in (None, R((H,), 7).astype(dt)) if name in ("keep", "numbers") and D == 64 else (None,):
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -.5, mask=m, **({} if sinks is None else dict(sinks=sinks)))
            f = lambda a: mx.contiguous(a, stream=mx.cpu).astype(mx.float32, stream=mx.cpu)
            mx.eval(y); want = mx.fast.scaled_dot_product_attention(f(q), f(k), f(v), scale=D ** -.5, mask=f(m) if m.dtype != mx.bool_ else mx.contiguous(m, stream=mx.cpu), stream=mx.cpu, **({} if sinks is None else dict(sinks=f(sinks))))
            e = mx.abs(f(y) - want, stream=mx.cpu).max(stream=mx.cpu).item() ; n += 1; tol = 2e-5 if dt == mx.float32 else 2e-2 if dt == mx.bfloat16 else 3e-3
            if dt == mx.float32: worst = max(worst, e)
            if not e < tol: bad += 1; bad < 9 and print("wrong", name, D, qL, B, H, G, kL, dt, e, flush=True)
print(f"attention with a mask: {bad} wrong of {n}, furthest in 32 bits {worst:.0e}, {time.time() - t0:.0f} s"); raise SystemExit(bad > 0)
