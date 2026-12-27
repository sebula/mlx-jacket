"""gather_runs.py: rows sorted by their matrix (gather_qmm) give what 64-bit numbers give up to rounding
[float16|bfloat16|float32]; speed or few: times"""
import sys, time, os, mlx.core as mx, numpy as np
mx.set_default_device(mx.Device(mx.gpu, int(os.environ.get("GPU", 1))))
def case(E, N, K, B, bits, gs, dt, skew=False):
    w = mx.quantize(mx.random.normal((E, N, K), key=mx.random.key(bits)).astype(dt), group_size=gs, bits=bits)
    x = mx.random.normal((B, 1, K), key=mx.random.key(B)).astype(dt)
    u = mx.random.uniform(shape=(B,), key=mx.random.key(E)); i = mx.sort(((u ** 4 if skew else u) * E).astype(mx.uint32))
    mx.eval(w, x, i); return w, x, i, (lambda s=True: mx.gather_qmm(x, *w, rhs_indices=i, transpose=True, group_size=gs, bits=bits, sorted_indices=s))
if "few" in sys.argv:
    for N, K in ((512, 2048), (2048, 512)):
        for bits in (4, 5, 8):
            for B in (8, 16, 32, 64, 128):
                w, x, i, f = case(256, N, K, B, bits, 64, mx.bfloat16); mx.eval(f(False)); t0 = time.perf_counter()
                for _ in range(200): mx.eval(f(False))
                print(f"{N} x {K}, {bits} bits, {B} rows: {(time.perf_counter() - t0) * 5000:.0f} us")
    raise SystemExit
if "speed" in sys.argv:
    for E, N, K, B, bits, dt in ((256, 512, 2048, 16384, 5, mx.float16), (256, 512, 2048, 16384, 4, mx.float16), (256, 2048, 512, 16384, 4, mx.float16), (256, 512, 2048, 1024, 4, mx.float16), (256, 512, 2048, 256, 4, mx.float16), (256, 512, 2048, 64, 4, mx.float16), (256, 512, 2048, 16, 4, mx.float16), (8, 4096, 2048, 4096, 4, mx.float16), (64, 512, 2048, 4096, 8, mx.float16), (64, 512, 2048, 4096, 4, mx.float32)):
        w, x, i, f = case(E, N, K, B, bits, 64, dt); r = []
        for s in (True, False):
            if not s and B > 4096: continue
            mx.eval(f(s)); mx.eval(f(s)); t = []
            for _ in range(5): t0 = time.perf_counter(); mx.eval(f(s)); t.append(time.perf_counter() - t0)
            r.append(sorted(t)[2] * 1000)
        print(f"{E} x {N} x {K}, {B} rows, {bits} bits {str(dt)[9:]}: " + " / unsorted ".join(f"{t:.2f} ms" for t in r), flush=True)
    raise SystemExit
n = bad = 0; worst = {}
pick = [a for a in sys.argv[1:] if a != 'speed']; t0 = time.time(); first = []
for dt in [getattr(mx, a) for a in pick] or (mx.float16, mx.bfloat16, mx.float32):
    for bits in (2, 3, 4, 5, 6, 8):
        for gs in (32, 64, 128):
            for E, N, K, B, skew in ((5, 40, 128, 100, False), (16, 128, 384, 700, True), (3, 200, 256, 16, False)):
                if bits % 2 and gs == 128 and N == 200: continue
                w, x, i, f = case(E, N, K, B, bits, gs, dt, skew); t1 = time.time(); y = f(); mx.eval(y); first.append(time.time() - t1)
                full = np.array(mx.dequantize(w[0], *[a.astype(mx.float32) for a in w[1:]], group_size=gs, bits=bits)).astype(np.float64)
                want = np.einsum("bk,bnk->bn", np.array(x.astype(mx.float32)).astype(np.float64)[:, 0], full[np.array(i)])
                e = np.abs(np.array(y.astype(mx.float32))[:, 0] - want).max() / np.abs(want).max(); k = str(dt)[9:]
                worst[k] = max(worst.get(k, 0), e); n += 1; print(dt, bits, gs, E, f'{first[-1]:.1f} s {e:.0e}', file=sys.stderr, flush=True); bad += not e < dict(float16=2e-3, bfloat16=1.2e-2, float32=2e-6)[k]
# rows that start at an odd place
w, x, i, f = case(4, 64, 128, 64, 4, 64, mx.float16); z = mx.concatenate([mx.zeros((1,), mx.float16), x.flatten()]); mx.eval(z); y = mx.gather_qmm(z[1:].reshape(x.shape), *w, rhs_indices=i, transpose=True, group_size=64, bits=4, sorted_indices=True)
n += 1; bad += not mx.array_equal(y, f()).item()
print(f"rows sorted by matrix: {bad} wrong of {n}; furthest from 64 bits " + " ".join(f"{k}:{v:.0e}" for k, v in worst.items()), f"{time.time() - t0:.0f} s, longest first use {max(first):.1f} s"); raise SystemExit(bool(bad))
