"""own.py: a model whose layers are written in the script itself, as in a notebook: they go to the card and come back"""
import copy, dataclasses, functools, gc, math, sys, traceback, warnings
import mlx.core as mx, mlx.nn as nn, mlx_jacket
from mlx_jacket import on_card, place, recall
warnings.simplefilter("error"); wrong = 0
def check(name, f):
    global wrong
    try: ok = f(); t = ""
    except Exception: ok, t = False, traceback.format_exc()
    wrong += not ok; print("ok   " if ok else "WRONG", name, t, flush=True)
near = lambda a, b: mx.abs(a - b).max().item() < 1e-5

SCALE = 0.5
@dataclasses.dataclass
class Args:
    dim: int = 64
    more: dict = dataclasses.field(default_factory=dict)
def helper(x, k=1.0): return deeper(x) * k
def deeper(x): return mx.tanh(x) * SCALE + math.pi / 100
@functools.partial(mx.compile, shapeless=True)
def gate(a, b): return a * mx.sigmoid(b)
class Cache:
    def __init__(s): s.k = None; s.n = 0
    def add(s, x): s.k = x if s.k is None else s.k + x; s.n += 1; return s.k
class Base(nn.Module):
    kind = "base"
    def extra(s, x): return x + 1
class Layer(Base):
    def __init__(s, a, act=lambda x: helper(x, k=0.9)):
        super().__init__(); s.args = a; s.up, s.down = nn.Linear(a.dim, 2 * a.dim), nn.Linear(2 * a.dim, a.dim); s.act = act
    @staticmethod
    def two(x): return x * 2
    @classmethod
    def name(c): return len(c.__name__)
    @property
    def width(s): return s.args.dim
    def extra(s, x): return super().extra(x) + (0.1 if isinstance(s, Layer) and s.kind == "base" else 9)
    def __call__(s, x, cache=None):
        h = s.act(s.up(s.two(x))); y = s.down(gate(h, h)) + s.extra(x) / s.width + s.name()
        return y if cache is None else y + cache.add(y)
class Model(nn.Module):
    def __init__(s, n=5, **k): super().__init__(); s.layers = [Layer(Args(), **k) for _ in range(n)]
    def __call__(s, x, cache=None):
        for l, c in zip(s.layers, cache or [None] * len(s.layers)): x = l(x, c)
        return x
x = mx.random.normal((3, 7, 64)); m = Model(); mx.eval(m.parameters()); want = m(x); mx.eval(want); first = type(m.layers[0])
def f(): return place(m) == (5, 5) and all(map(on_card, m.layers)) and near(m(x), want)
check("layers of the script on the card", f)
def f():
    a, b = [Cache() for _ in range(5)], [Cache() for _ in range(5)]; r = [m(x, a), m(x + 1, a)]; mx.eval(r); recall(m); s = [m(x, b), m(x + 1, b)]
    ok = a[2].n == 2 and isinstance(a[2], Cache) and all(near(u, v) for u, v in zip(r, s)); place(m); return ok
check("a cache of the script", f)
def f():
    recall(m); l = m.layers[0]; return type(l) is Layer and type(l.args) is Args and l.args == Args() and near(m(x), want) and not any(map(on_card, m.layers))
check("back on the Mac: the same classes", f)
def f(): place(m); place(m, 3); place(m); return sum(map(on_card, m.layers)) == 5 and near(m(x), want)
check("there again", f)
def make(k):
    class Inner(nn.Module):
        def __init__(s): super().__init__(); s.w = mx.ones((64,))
        def __call__(s, x): return x * s.w * k
    return nn.Sequential(*[Inner() for _ in range(4)])
def f():
    a, b = make(1.5), make(0.5); mx.eval(a.parameters(), b.parameters()); place(a); ok = near(a(x), x * 1.5**4); place(b); return ok and near(b(x), x * 0.5**4) and on_card(b.layers[0])
check("classes made in a function, two with one name", f)
count = 0
class Counts(nn.Module):
    def __init__(s): super().__init__(); s.w = mx.ones((64,))
    def __call__(s, x):
        global count; count += 1; return x * s.w
def f():
    c = nn.Sequential(*[Counts() for _ in range(4)]); mx.eval(c.parameters())
    with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); place(c)
    y = c(x); mx.eval(y); return not on_card(c.layers[0]) and count == 4 and "count" in str(w[0].message) and near(y, x)
check("a layer that changes the script's variable stays on the Mac", f)
class Bad(nn.Module):
    def __init__(s): super().__init__(); s.w = mx.ones((64,))
    def __call__(s, x): raise ValueError("on purpose")
def f():
    c = nn.Sequential(*[Bad() for _ in range(4)]); mx.eval(c.parameters()); place(c)
    try: mx.eval(c(x)); return False
    except RuntimeError as e: return "on purpose" in str(e) and near(m(x), want)
check("an error in such a layer, then on", f)
print("own layers:", wrong, "wrong"); sys.exit(wrong)
