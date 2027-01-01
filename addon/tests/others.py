"""others.py: a program that puts methods and weak references on MLX's caches and changes other people's layers, as servers do"""
import os, sys, tempfile, traceback, warnings
import mlx.core as mx, mlx_jacket
from mlx_jacket import on_card, place, recall, room, run_there
from mlx_lm.models import cache as C, llama
warnings.simplefilter("error"); wrong = 0
def check(name, f):
    global wrong
    try: ok = f(); t = ""
    except Exception: ok, t = False, traceback.format_exc()
    wrong += not ok; print("ok   " if ok else "WRONG", name, t, flush=True)
near = lambda a, b: mx.abs(a - b).max().item() < 1e-3
d = tempfile.mkdtemp(); open(d + "/jacket_test_server.py", "w").write('''
import weakref, mlx.core as mx
from mlx_lm.models import cache as C, llama
FACTOR = 0.5
def half(x): return x * FACTOR
def patch():
    before = C.BatchKVCache.update_and_fetch
    def update_and_fetch(self, k, v):
        k, v = before(self, k, v)
        return k, half(v)
    C.BatchKVCache.update_and_fetch = update_and_fetch
    C.BatchKVCache.twice = property(lambda self: self.offset * 2)
def layers():
    if getattr(llama.TransformerBlock, "changed", False): return
    before = llama.TransformerBlock.__call__
    def __call__(self, x, mask=None, cache=None, plus=0.0): return before(self, x, mask, cache) + plus
    llama.TransformerBlock.__call__ = __call__; llama.TransformerBlock.changed = True
class Held: pass
class Compiles(llama.TransformerBlock):
    def __init__(self, args): super().__init__(args); self.fast = mx.compile(self.slow)
    def slow(self, h): return h + self.mlp(self.post_attention_layernorm(h))
    def __call__(self, x, mask=None, cache=None): return self.fast(x + self.self_attn(self.input_layernorm(x), mask, cache))
''')
sys.path.insert(0, d); os.environ["PYTHONPATH"] = d + ":" + os.environ.get("PYTHONPATH", ""); import jacket_test_server as S
def model():
    mx.random.seed(1); m = llama.Model(llama.ModelArgs.from_dict(dict(model_type="llama", hidden_size=128, num_hidden_layers=5, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=500)))
    mx.eval(m.parameters()); return m
q = mx.random.randint(0, 500, (2, 20), key=mx.random.key(1)); held = S.Held(); S.patch()
def go(m, n=3):
    import weakref
    c = [C.BatchKVCache([0, 0]) for _ in m.layers]
    for x in c: x.views = [weakref.ref(held)]
    out = [m(q, c)]
    for i in range(n): out.append(m(q[:, i:i + 1], c)); mx.eval(out)
    return mx.concatenate(out, 1), c
def f(layers):
    def g():
        m = model(); a, _ = go(m); place(m, layers); assert sum(map(on_card, m.layers)) == min(layers, 5); b, c = go(m)
        return near(a, b) and c[0].twice.tolist() == [46, 46] and c[0].views[0]() is held
    return g
check("methods and weak references of a program on a cache", f(3)); check("the same, all layers", f(9))
def f():
    class Made(C.KVCache):
        def __new__(cls, *a, **k): o = super().__new__(cls); o.note = "new"; return o
    m = model(); place(m, 3); c = [Made() for _ in m.layers]; mx.eval(m(q, c)); n = type(c[0])(); e = type(c[0]).__new__(type(c[0]))
    return type(c[0]) is not Made and type(n) is Made and n.note == "new" and n.keys is None and type(e) is Made
check("a new cache made from the class of one on the card", f)
def f():
    m = model(); S.layers(); x = mx.random.normal((1, 4, 128)); a = m.layers[0](x, plus=2.0); mx.eval(a); place(m, 3); run_there(S.layers); return near(m.layers[0](x, plus=2.0), a)
check("layers that a program changed, there too", f)
def f():
    m = model(); a, _ = go(m); n = model()
    for i, l in enumerate(n.model.layers): n.model.layers[i] = S.Compiles(m.args); n.model.layers[i].update(l.parameters())
    place(n, 3); b, _ = go(n); ok = [on_card(l) for l in n.layers] == [True] * 3 + [False] * 2 and near(a, b); recall(n); return ok and near(a, go(n)[0])
check("layers that keep a compiled method of their own", f)
def f():
    import importlib, mlx_lm.models
    o = tempfile.mkdtemp(); os.mkdir(o + "/models"); e = __import__("pathlib").Path(llama.__file__).read_text() + "\nclass TransformerBlock(TransformerBlock):\n    def __call__(self, *a, **k): return super().__call__(*a, **k) * 2\n"
    for n in ("olmo2", "only_here"):
        with open(f"{o}/models/{n}.py", "w") as h: h.write(e)
    mlx_lm.__path__.insert(0, o); mlx_lm.models.__path__.insert(0, o + "/models")
    for n in ("olmo2", "only_here"):
        L = importlib.import_module("mlx_lm.models." + n); assert L.__file__.startswith(o)
        m = L.Model(L.ModelArgs.from_dict(dict(model_type="llama", hidden_size=128, num_hidden_layers=5, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=500)))
        mx.eval(m.parameters()); a = m(q); mx.eval(a); place(m, 3); assert on_card(m.layers[0]) and near(a, m(q)), n
    return True
check("a program's own version of a library's model, in a folder it adds", f)
open(d + "/jacket_test_kernels.py", "w").write('''
import mlx.core as mx
from mlx_lm.models import llama
def twice(x):
    k = mx.fast.metal_kernel(name="twice", input_names=["x"], output_names=["y"], source="y[thread_position_in_grid.x] = 2 * x[thread_position_in_grid.x];")
    return k(inputs=[x], grid=(x.size, 1, 1), threadgroup=(32, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype], stream=mx.gpu)[0]
def either(x):
    try: return twice(x)
    except RuntimeError: return x * 2
class Only(llama.TransformerBlock):
    how = staticmethod(twice)
    def __call__(self, x, mask=None, cache=None): r = self.self_attn(self.input_layernorm(x), mask, cache); return x + self.how(r)
class Either(Only): how = staticmethod(either)
''')
def f():
    import jacket_test_kernels as K; ok = True
    for cls in (K.Either, K.Only, K.Either):
        m = model()
        for l in m.layers: l.__class__ = cls
        a, _ = go(m); place(m, 3); b, _ = go(m); ok &= near(a, b) and sum(map(on_card, m.layers)) == 3
    return ok
check("a layer with a Metal kernel, with and without another way", f)
class Parts(llama.TransformerBlock):
    def __call__(self, x, late=None, cache=None):
        if late is not None: x = x + late[0] * late[1]
        r = self.self_attn(self.input_layernorm(x), None, cache); return x + r, self.mlp(self.post_attention_layernorm(x)), mx.sigmoid(r)
def f():
    def run(m, keep, named=True):
        kept, out = [], []
        for step in range(4):
            x, late = m.model.embed_tokens(q[:, step:step + 3]), None
            for l in m.layers:
                o = l(x, late=late) if named else l(x, late); x, late = o[0], o[1:]; mx.async_eval(x, *late)
                if keep: kept.append(late[0] if keep == 1 else late)
            o = None; out.append(x + late[0] * late[1]); mx.eval(out)
        return [*out, *(mx.array(v + 0) for k in kept for v in (k if isinstance(k, tuple) else [k]))]
    trips = []; real = mlx_jacket._run; ok = True
    def counted(): trips.append(len(mlx_jacket._queue)); return real()
    for keep in (0, 1, 2):
        for named in (True, False):
            m = model()
            for l in m.layers: l.__class__ = Parts
            a = run(m, keep, named); place(m, 4); mlx_jacket._run = counted; trips.clear()
            try: b = run(m, keep, named)
            finally: mlx_jacket._run = real
            right = len(a) == len(b) and all(near(x, y) for x, y in zip(a, b)); print("     keeps", keep, "trips:", trips, "" if right else "NOT RIGHT"); ok &= right and (keep > 0 or trips[-1] == 4)
    return ok
check("layers that give the rest of their result on in a tuple go in one trip", f)
def f():
    import mlx.nn as nn
    m = model(); one = nn.Linear(128, 128); mx.eval(one.parameters())
    for l in m.layers: l.self_attn.also = l.self_attn.q_proj; l.input_layernorm.shared = one
    a, _ = go(m); place(m, 3); ok = [on_card(l) for l in m.layers] == [True] * 3 + [False] * 2 and "weight" in one; b, _ = go(m); x = one(mx.ones((1, 128))); mx.eval(x); recall(m); return ok and near(a, b) and near(a, go(m)[0])
check("a module under two names, and one that all layers share", f)
def f():
    import threading, mlx.nn as nn
    class Fuses(llama.Model):
        def load_weights(self, w, strict=True):
            out = super().load_weights(w, strict); self.seen = [l.mlp.up_proj.weight.shape for l in self.model.layers]; return out
    from mlx.utils import tree_flatten
    m = model(); w = list(tree_flatten(m.parameters())); a, _ = go(m); n = Fuses(m.args); n.model.layers[1].lock = threading.Lock()
    with warnings.catch_warnings(record=True) as said: warnings.simplefilter("always"); n.load_weights(w)
    b, _ = go(n); return n.seen == [(256, 128)] * 5 and [on_card(l) for l in n.layers] == [True, False, True, True, True] and len(said) == 1 and near(a, b)
check("a model that looks at its layers after loading, one of them with something that can't be sent", f)
def f():
    a = room(); os.environ["MLX_CARD_LAYERS"] = "0"; b = room(); del os.environ["MLX_CARD_LAYERS"]; return a > 2**28 and b == 0
check("how much fits", f)
def f():
    import threading
    m = model(); a, _ = go(m); where = lambda: [int(on_card(l)) for l in m.layers]; ok = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for at, n, want in ((1, 2, [1, 0, 1, 0, 0]), (1, 3, [0, 0, 1, 1, 1]), (1, 4, [1, 0, 1, 1, 1]), (2, 3, [1, 1, 0, 1, 0]), (3, 4, [1, 1, 1, 0, 1])):
            m.layers[at].lock = threading.Lock(); done = place(m, n)[0]; b, _ = go(m); ok.append((where(), done, near(a, b)) == (want, sum(want), True)); recall(m); del m.layers[at].lock
    return all(ok) and near(a, go(m)[0])
check("a layer that stays in the middle: the longer row of layers goes on, the shorter one makes room", f)
print("all right" if not wrong else f"{wrong} wrong"); sys.exit(bool(wrong))
