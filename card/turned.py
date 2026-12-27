"""turned.py: quantizing a turned matrix on the card gives the same as the matrix laid out plainly, for every type, mode and size"""
import mlx.core as mx, time
mx.set_default_device(mx.Device(mx.gpu, 1)); bad = n = 0; t = time.time()
for mode, dt, (K, N) in ((m, d, s) for m in ("mxfp8", "mxfp4", "nvfp4", "affine") for d in (mx.float16, mx.bfloat16, mx.float32) for s in ((512, 256), (64, 64), (128, 70), (96, 33), (1024, 1))):
    w = mx.random.normal((K, N), key=mx.random.key(K + N)).astype(dt).T; mx.eval(w)
    kw = dict(global_scale=mx.max(mx.abs(w)).astype(mx.float32)) if mode == "nvfp4" else dict(group_size=32, bits=4) if mode == "affine" else {}
    a, b = mx.quantize(w, mode=mode, **kw), mx.quantize(mx.contiguous(w), mode=mode, **kw); mx.eval(a, b); n += 1
    if not all(mx.array_equal(x, y).item() for x, y in zip(a, b)) or not mx.any(b[0] != 0).item(): bad += 1; print("wrong", mode, dt, K, N, [int((x != y).sum().item()) for x, y in zip(a, b)], flush=True)
print(f"turned matrices: {bad} wrong of {n}, {time.time() - t:.0f} s"); raise SystemExit(bad > 0)
