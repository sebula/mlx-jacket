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
    a = room(); os.environ["MLX_CARD_LAYERS"] = "0"; b = room(); del os.environ["MLX_CARD_LAYERS"]; return a > 2**28 and b == 0
check("how much fits", f)
print("all right" if not wrong else f"{wrong} wrong"); sys.exit(bool(wrong))
