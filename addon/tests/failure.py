"""failure.py: an error on the card in the middle of a model. The Mac's program gets it, and a model loaded after that works"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__":
    os.environ["MLX_CARD_LAYERS"] = "0"
import mlx.core as mx, mlx.nn as nn


class Layer(nn.Module):
    """After `after` calls its kernel writes to a bad address, on the card only."""

    def __init__(self, after=None):
        super().__init__()
        self.l, self.after, self.n = nn.Linear(64, 64), after, 0

    def __call__(self, x, cache=None):
        self.n += 1
        x = x + self.l(x)
        if self.after is not None and self.n > self.after and mx.default_device() == mx.Device(mx.gpu, 1):
            k = mx.fast.cuda_kernel(name="bad", input_names=["a"], output_names=["o"], source="*(int*)((char*)o + 1 + 4 * threadIdx.x) = 1;")
            x = x + k(inputs=[x], output_shapes=[x.shape], output_dtypes=[x.dtype], grid=(32, 1, 1), threadgroup=(32, 1, 1))[0]
        return x


class Model(nn.Module):
    def __init__(self, after=None):
        super().__init__()
        self.layers = [Layer(after if i == 2 else None) for i in range(6)]

    def __call__(self, x):
        for l in self.layers:
            x = l(x)
        return x


if __name__ == "__main__":
    import mlx_jacket as J
    import failure  # the card's program finds the classes under this name
    x = mx.random.normal((4, 64)); bad = 0

    def raises(what, f):
        global bad; t = time.time()
        try: f(); ok, e = False, "NO ERROR"
        except RuntimeError as err: ok, e = "mlx_jacket" in str(err), str(err)
        bad += not ok; print("ok   " if ok else "WRONG", f"{what} ({time.time() - t:.1f} s): ...{e.strip()[-190:]!r}", flush=True)

    def works(what, layers):
        global bad
        m = failure.Model(); mx.eval(m.parameters()); a = m(x); mx.eval(a); n = J.place(m, layers); b = m(x)
        ok = n[0] == layers and mx.abs(a - b).max().item() < 1e-4; bad += not ok; print("ok   " if ok else "WRONG", what, n, flush=True)
        return m

    for layers in (4, 6):  # some of them, the whole model
        good = works(f"{layers} layers before", layers)
        m = failure.Model(2); mx.eval(m.parameters()); J.place(m, layers)
        for i in range(2): mx.eval(m(x))
        raises("the call that fails", lambda: mx.eval(m(x)))
        raises("a call after that", lambda: mx.eval(m(x)))
        raises("another model that was there", lambda: mx.eval(good(x)))
        raises("bringing it back", lambda: J.recall(m))
        works(f"{layers} layers in a new model", layers)
    print(bad, "wrong"); sys.exit(bool(bad))
