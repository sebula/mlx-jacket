"""conv32.py [SEED]: convolutions of all kinds (dilated, transposed, strides, groups) on the card against the CPU's, with MLX_ENABLE_TF32=0"""
import os, random, sys, time
os.environ.setdefault("MLX_ENABLE_TF32", "0")
import mlx.core as mx
card, cpu = mx.Device(mx.gpu, 1), mx.cpu
os.environ.setdefault("MLX_ENABLE_TF32", "0")
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 1); t0 = time.time(); wrong = n = 0; worst = {}
while n < 240 and time.time() - t0 < 60:
    nd = random.choice([1, 1, 2, 2, 3]); g = random.choice([1, 1, 1, 2, 4]) if nd < 3 else 1; big = {1: 700, 2: 40, 3: 14}[nd]
    k = [random.randint(1, {1: 7, 2: 4, 3: 3}[nd]) for _ in range(nd)]; d = [random.choice([1, 2, 3, 5]) for _ in range(nd)]
    st = [random.choice([1, 1, 1, 2]) for _ in range(nd)]; lo = [random.randint(0, 6) for _ in range(nd)]; hi = [random.choice([l, random.randint(0, 6)]) for l in lo]
    size = [random.randint(max(1, (a - 1) * b + 1), big) for a, b in zip(k, d)]; ci, co = g * random.randint(1, 24), g * random.randint(1, 24)
    ty = random.choice([mx.float32, mx.float32, mx.float32, mx.bfloat16, mx.float16]); fl = random.random() < .15; up = [1] * nd
    if random.random() < .3: up = [random.choice([1, 2, 3, 4]) for _ in range(nd)]; st = [1] * nd; fl = random.random() < .8
    mx.random.seed(n)
    with mx.stream(cpu):
        x = mx.random.normal((random.randint(1, 3), *size, ci)).astype(ty); w = mx.random.normal((co, *k, ci // g)).astype(ty); mx.eval(x, w)
        if random.random() < .2: x = x[:, ::-1]
    f = lambda s, a, b: mx.conv_general(a, b, stride=st, padding=(lo, hi), kernel_dilation=d, input_dilation=up, groups=g, flip=fl, stream=s)
    name = str(ty).split(".")[-1]
    try:
        want = f(cpu, x.astype(mx.float32), w.astype(mx.float32)); y1 = f(card, x, w); mx.eval(y1); y2 = f(card, x, w); mx.eval(want, y2)
        top = mx.max(mx.abs(want), stream=cpu).item() + 1e-9
        e = max(mx.max(mx.abs(y.astype(mx.float32, stream=cpu) - want, stream=cpu), stream=cpu).item() / top for y in (y1, y2)); ok = y1.shape == want.shape and e < (2e-2 if ty != mx.float32 else 3e-6)
    except Exception as err: e, ok = str(err)[-150:], False
    n += 1
    if ok: worst[name] = max(worst.get(name, 0), e)
    else: wrong += 1; print("WRONG", name, x.shape, w.shape, dict(d=d, up=up, st=st, lo=lo, hi=hi, g=g, flip=fl), e, flush=True)
print(f"convolutions: {wrong} wrong of {n}, furthest", {a: f"{b:.0e}" for a, b in worst.items()}, f"{time.time() - t0:.0f} s")
