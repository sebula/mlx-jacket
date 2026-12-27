"""full.py: a card that runs out of memory. The work goes on, the answer is the same, and some layers come back to the Mac"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__": os.environ["MLX_CARD_LAYERS"] = "0"
import mlx.core as mx, mlx.nn as nn
G = 2**30


class Ballast(nn.Module):
    """Takes all of the card's memory but `leave` bytes, on the card only."""
    def __call__(self, x, leave):
        global held
        if leave < 0: held = None; mx.clear_cache()
        else:
            held = []
            while (n := mx.device_info(mx.default_device())["free_memory"] - leave) > 1 << 21:
                try: a = mx.zeros((min(n, 1 << 26) // 4,), mx.int32) + 1; mx.eval(a); held.append(a); mx.synchronize(); mx.clear_cache()
                except RuntimeError: break
        return x


class Layer(nn.Module):
    """Needs 12 times its input for itself. With a cache it keeps what it has seen."""
    def __init__(self, d, looks=False): super().__init__(); self.n, self.a, self.b, self.looks = nn.RMSNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d), looks

    def __call__(self, x, cache=None):
        if self.looks and mx.isnan(self.a(x)).any().item(): raise ValueError("nan")
        y = self.b(nn.gelu(self.a(self.n(x))) * mx.sigmoid(self.a(x)))
        if cache is not None:
            cache.seen = mx.concatenate([cache.seen, y], 1) if cache.seen is not None else y; y = y + cache.seen.mean(1, keepdims=True)
        return x + .1 * y


class Cache:
    def __init__(self): self.seen = None


class Model(nn.Module):
    def __init__(self, d, looks=False): super().__init__(); self.d, self.layers = d, [Layer(d, looks) for _ in range(8)]

    def __call__(self, x, cache=None):
        for i, l in enumerate(self.layers): x = l(x, cache[i]) if cache else l(x)
        return x


if __name__ == "__main__":
    import mlx_jacket as J, full
    bad = 0; D = 2048; layer = 8 * D * D * 4
    b = nn.Module(); b.layers = [full.Ballast() for _ in range(4)]; J.place(b, 4); one = mx.zeros((1,))
    room = lambda leave: mx.eval(b.layers[0](one, leave))
    for what, layers, looks, chat, rows in [c for c in (("layers", 6, False, False, 4096), ("the whole model", 8, False, False, 4096), ("layers that look", 6, True, False, 4096), ("layers with caches", 6, False, True, 4096), ("the whole, caches", 8, False, True, 4096), ("short work", 6, False, True, 128), ("short work, whole", 8, False, True, 128)) if len(sys.argv) < 2 or c[0] in sys.argv[1:]]:
        done = []
        for leave in ((1200, 700, 500, 350, 250, 180) if rows > 999 else (60, 30, 16, 8, 4, 2)):
            m = full.Model(D, looks); mx.eval(m.parameters()); x = mx.random.normal((1, rows, D)); c, k = ([full.Cache() for _ in range(8)] if chat else None for _ in range(2))
            want = [m(x, c)] ; mx.eval(want); want += [m(want[0], c), m(x[:, :5], c)]; mx.eval(want); n = J.place(m, layers)[0]; t = time.time()
            try:
                room(leave << 20); got = [m(x, k)]; mx.eval(got); got += [m(got[0], k)]; mx.eval(got); got += [m(x[:, :5], k)]; mx.eval(got)
                e = max(mx.abs(a - b).max().item() for a, b in zip(want, got)); on = sum(map(J.on_card, m.layers)); ok = n == layers and e < 2e-3; done.append(f"{leave} MB: {on}/{n} stay, {e:.0e}, {time.time() - t:.1f} s")
            except RuntimeError as err: ok = False; done.append(f"{leave} MB: {str(err).strip()[-160:]}")
            bad += not ok; room(-1); del m, k; print(".", end="", flush=True)
        print(f"{what}: " + "; ".join(done), flush=True)
    if len(sys.argv) < 2 or "idle" in sys.argv[1:]:
        idle, m = full.Model(D), full.Model(D); mx.eval(idle.parameters(), m.parameters()); x = mx.random.normal((1, 4096, D)); want = m(x); mx.eval(want); w2 = idle(x[:, :9]); mx.eval(w2)
        J.place(idle, 6); mx.eval(idle(x[:, :9])); J.place(m, 6); room(350 << 20); got = m(x); mx.eval(got); a, b2 = (sum(map(J.on_card, k.layers)) for k in (idle, m)); room(-1)
        e = max(mx.abs(want - got).max().item(), mx.abs(w2 - idle(x[:, :9])).max().item()); ok = b2 == 6 and a < 6 and e < 2e-3; bad += not ok; print(f"an idle model goes first: {a}/6 of it stay, {b2}/6 of the running one, {e:.0e}", flush=True)
    print(bad, "wrong"); raise SystemExit(bool(bad))
