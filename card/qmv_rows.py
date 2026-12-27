"""qmv_rows.py: a quantized matrix times several rows gives the same bits as row by row, and what 64-bit numbers give up to rounding"""
import sys, time, mlx.core as mx, numpy as np
card = mx.Device(mx.gpu, 1); mx.set_default_device(card); bad = n = 0; t0 = time.time(); worst = {}
for dt in (mx.float16, mx.bfloat16, mx.float32):
    for bits in (4, 8):
        print(bits, f'{time.time() - t0:.1f} s', file=sys.stderr, flush=True)
        for gs in (32, 64, 128):
            for K, N in ((640, 1003), (896, 40)):
                w = mx.quantize(mx.random.normal((N, K), key=mx.random.key(bits)).astype(dt), group_size=gs, bits=bits)
                full = np.array(mx.dequantize(w[0], *[a.astype(mx.float32) for a in w[1:]], group_size=gs, bits=bits)).astype(np.float64)
                f = lambda x: mx.quantized_matmul(x, *w, group_size=gs, bits=bits)
                for shape in ((1, 1), (2, 1), (1, 3), (7, 1), (33, 1)):
                    x = mx.random.normal((*shape, K), key=mx.random.key(N)).astype(dt); y = f(x)
                    if bits in (4, 8):
                        one = mx.concatenate([f(r) for r in mx.split(x.reshape(-1, K), x.size // K)]).reshape(*shape, N)
                        n += 1; bad += not mx.array_equal(y, one).item()
                    want = np.array(x.astype(mx.float32)).astype(np.float64) @ full.T
                    e = np.abs(np.array(y.astype(mx.float32)) - want).max() / np.abs(want).max(); k = str(dt)[9:], bits
                    worst[k] = max(worst.get(k, 0), e)
    print(str(dt), f'{time.time() - t0:.1f} s', file=sys.stderr, flush=True)
    # a row that starts at an odd place in memory
    x = mx.random.normal((1, 641)).astype(dt); mx.eval(x); w = mx.quantize(mx.random.normal((64, 640)).astype(dt)); a = mx.quantized_matmul(x[:, 1:], *w); b = mx.quantized_matmul(mx.contiguous(x[:, 1:] + 0), *w)
    mx.eval(a); print('odd place', f'{time.time() - t0:.1f} s', file=sys.stderr, flush=True)
    bad += not mx.allclose(a, b, 1e-2, 1e-2).item()
print(f"rows at once: {bad} wrong of {n + 3}; furthest from 64 bits " + " ".join(f"{a}/{b}:{v:.0e}" for (a, b), v in worst.items() if b in (4, 8))); raise SystemExit(bad)
