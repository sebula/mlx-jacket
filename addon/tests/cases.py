"""cases.py: small models of several kinds, and awkward uses, in the official MLX: the same answers with and without the card"""
import copy, os, tempfile, sys, time, traceback
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
os.environ["MLX_CARD_LAYERS"] = "0"
import mlx_jacket
from mlx_jacket import on_card, place, recall
from mlx_lm.generate import generate_step
from mlx_lm.models import cache as C
import importlib
bad = 0
def check(name, f):
    global bad; t = time.time()
    try: r = f(); ok = bool(r)
    except Exception as e: ok = False; r = traceback.format_exc()[-900:]
    bad += not ok; print(f"{'ok   ' if ok else 'WRONG'} {name} ({time.time()-t:.1f} s){'' if ok else '  ' + str(r)}", flush=True)
def near(a, b, tol=1e-4): a, b = (np.array(x.astype(mx.float32)) for x in (a, b)); return a.shape == b.shape and np.isfinite(a).all() and abs(a - b).max() <= tol * max(1, abs(b).max())
base = dict(hidden_size=256, num_hidden_layers=6, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=1000, max_position_embeddings=4096, rope_theta=1e4, tie_word_embeddings=False)
def model(kind, **more):
    mx.random.seed(1); a = importlib.import_module(f"mlx_lm.models.{kind}")
    m = a.Model(a.ModelArgs.from_dict(dict(base, model_type=kind, **more))); mx.eval(m.parameters()); m.eval(); return m
p = mx.random.randint(0, 1000, (40,), key=mx.random.key(2)); mx.eval(p)
def gen(m, c=None, n=12, q=p, **k):
    t, l = zip(*generate_step(q, m, max_tokens=n, prompt_cache=c, **k)); return [int(x) for x in t], mx.stack(l)
def same(kind, layers=4, **more):
    def f():
        m = model(kind, **more); a = gen(m), m(p[None]); mx.eval(a[1]); total = len(m.layers); n = place(m, layers); assert n == (min(layers, total), total), (n, total)
        for n in (layers, 99):
            place(m, n); whole = "whole" in m.__dict__.get("_jacket", ()); assert whole == (n >= total), (n, whole)
            b = gen(m), m(p[None])
            if not (a[0][0] == b[0][0] and near(b[0][1], a[0][1]) and near(b[1], a[1])): return False
        return True
    return f
check("Qwen3", same("qwen3", head_dim=64)); check("Llama", same("llama")); check("Llama, all layers", same("llama", 99))
check("Gemma 2", same("gemma2", head_dim=64)); check("Gemma 3 (sliding caches)", same("gemma3_text", head_dim=64, sliding_window=16, sliding_window_pattern=3, query_pre_attn_scalar=64, rope_local_base_freq=1e4))
check("Mamba (state in a list)", same("mamba", hidden_act="silu", state_size=8, intermediate_size=512, conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=16, residual_in_fp32=False, layer_norm_epsilon=1e-5))
check("Mamba, a big state", same("mamba", hidden_act="silu", state_size=64, hidden_size=512, intermediate_size=1024, conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=16, residual_in_fp32=False, layer_norm_epsilon=1e-5))
def f():
    q = model("mamba", hidden_act="silu", state_size=64, hidden_size=512, intermediate_size=1024, conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=16, residual_in_fp32=False, layer_norm_epsilon=1e-5)
    def go():
        c = C.make_prompt_cache(q); a = q(p[None], c); o = c[0].caches[1] if hasattr(c[0], "caches") else c[0]; o[0] = o[0] * 0.5; r = q(p[None, :1], c); mx.eval(a, r); return r
    a = go(); place(q, 4); return near(go(), a)
check("a state in a list changed from outside", f)
def f():
    q = model("llama"); w = tree_flatten(q.parameters()); d = os.path.join(tempfile.mkdtemp(), "w.safetensors"); mx.save_safetensors(d, dict(w)); a = q(p[None]); mx.eval(a)
    held = mx.load(d); os.environ["MLX_CARD_LAYERS"] = "4"
    try: q.load_weights(list(held.items()))
    finally: os.environ["MLX_CARD_LAYERS"] = "0"
    assert sum(map(on_card, q.layers)) == 4; return near(q(p[None]), a) and all(near(held[k], v, 0) for k, v in w)
check("weights from a file: right for whoever still has them", f)
check("Phi 3", same("phi3")); check("Qwen2 MoE (experts)", same("qwen2_moe", num_experts_per_tok=2, num_experts=4, moe_intermediate_size=256, shared_expert_intermediate_size=256))
m = model("llama"); want = gen(m); logits = m(p[None]); mx.eval(logits); place(m, 4)
def f():
    c = C.make_prompt_cache(m); gen(m, c); C.trim_prompt_cache(c, c[0].offset - 40 + 1); return near(gen(m, c, 5, p[-1:])[1], want[1][:5])
check("a cache cut back", f)
def f():
    c = C.make_prompt_cache(m); gen(m, c, 1, p[:20]); C.trim_prompt_cache(c, c[0].offset - 20); d = copy.deepcopy(c); a = gen(m, c, 5, p[20:]); b = gen(m, d, 5, p[20:]); return a[0] == b[0] == want[0][:5]
check("a cache copied", f)
def f():
    c = C.make_prompt_cache(m); gen(m, c, 1, p[:20]); C.trim_prompt_cache(c, c[0].offset - 20); q = os.path.join(tempfile.mkdtemp(), "c.safetensors"); C.save_prompt_cache(q, c); return gen(m, C.load_prompt_cache(q), 5, p[20:])[0] == want[0][:5]
check("a cache saved and loaded", f)
check("prompt in pieces", lambda: near(gen(m, prefill_step_size=7)[1], want[1]))
check("cache in 8 bits", lambda: gen(m, kv_bits=8)[1].shape == want[1].shape)
def f():
    recall(m); assert not any(on_card(l) for l in m.layers) and len(tree_flatten(m.parameters())) == 6 * 9 + 3; return near(m(p[None]), logits, 1e-6)
check("back to the Mac", f)
def f():
    w = tree_flatten(m.parameters()); w = [(k, v * 1.01) for k, v in w]; m.load_weights(w); a = m(p[None]); mx.eval(a); place(m, 4); m.load_weights(w); place(m, 4); return near(m(p[None]), a)
check("weights loaded again", f)
class Hidden(nn.Module):  # gives out what every layer made
    def __init__(s): super().__init__(); s.blocks = [nn.TransformerEncoderLayer(64, 4) for _ in range(5)]
    def __call__(s, x):
        h = []
        for b in s.blocks: x = b(x, None); h.append(x)
        return h
def f():
    h = Hidden(); mx.eval(h.parameters()); x = mx.random.normal((2, 9, 64)); a = h(x); mx.eval(a); place(h, 4); b = [h(x), h(x)]; return all(near(v, u) for r in b for v, u in zip(r, a))
check("every layer's result kept", f)
def f():  # the net under the count of references: results in between that somebody still has
    h = Hidden(); mx.eval(h.parameters()); x = mx.random.normal((2, 9, 64)); a = h(x); mx.eval(a); held = mlx_jacket._held; mlx_jacket._held = (99, 99)
    try: place(h, 5); b = [h(x), h(x), h(x)]; c = [[v + 0 for v in r] for r in b]
    finally: mlx_jacket._held = held
    return all(near(v, u) for r in c for v, u in zip(r, a))
check("every layer's result kept, count off", f)
def f(): return mlx_jacket._held[0] > 0 and mlx_jacket._held[1] > 0
check("the count of references works here", f)
def f():
    q = model("llama"); place(q, 6); q(p[None]); q(p[None]); n = []; o = mlx_jacket._card.wire.send; mlx_jacket._card.wire.send = lambda x: (n.append(1), o(x))
    try: r = q(p[None]); mx.eval(r)
    finally: del mlx_jacket._card.wire.send
    assert sum(n) <= 2, n; return True
check("six layers, one trip", f)
import threading, warnings
class Local(nn.Module):  # a lock can't be sent
    def __init__(s): super().__init__(); s.l = nn.Linear(8, 8); s.f = lambda x: x + 1; s.lock = threading.Lock()
    def __call__(s, x): return s.f(s.l(x))
def f():
    h = nn.Module(); h.layers = [Local() for _ in range(4)]
    with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); n = place(h, 4)
    x = mx.ones((1, 8)); mx.eval([l(x) for l in h.layers]); return n == (0, 4) and len(w) == 1
check("a layer that can't be sent stays", f)
one = model("llama"); x1 = mx.random.normal((1, 3, 256), key=mx.random.key(5)); l0 = one.layers[0](x1, None); l01 = one.layers[1](l0, None); mx.eval(l0, l01)
def f():
    place(one, 4); one(p[None]); one(p[None]); r = one.layers[0](x1, None); return near(r + 0, l0) and near(one.layers[0](x1, None), l0) and near(one.layers[1](one.layers[0](x1, None), None), l01)
check("one layer by itself", f)
def f():
    place(one, 4); one(p[None]); one(p[None]); a = one.layers[0](x1, None); b = one(p[None]); return near(mx.add(a, 0.0), l0) and near(one(p[None]), b)
check("one layer, then the model", f)
def raises(g, text):
    try: g()
    except Exception as e: return text in str(e) or str(e)[-300:]
    return "no error"
def f():
    r = raises(lambda: mx.eval(m.layers[0](mx.ones((1, 3, 7)), None) + 0), "On the card"); a = m(p[None]); recall(m); b = m(p[None]); mx.eval(b); place(m, 4); assert r is True, r; return near(a, b)
check("an error on the card, then on", f)
def f():
    g = mx.compile(lambda x: m(x) * 2); a = g(p[None]); mx.eval(a); h = mx.compile(lambda x: m(x), outputs=[]); r = raises(lambda: mx.eval(h(p[None])), "mx.compile"); assert r is True, r
    recall(m); b = m(p[None]) * 2; mx.eval(b); place(m, 4); return near(a, b) and near(g(p[None]), b)
check("mx.compile: runs as written; with outputs a clear error, then on", f)
def f():
    r = raises(lambda: mx.eval(mx.grad(lambda x: m.layers[0](x, None).sum())(x1)), "No training"); assert r is True, r; return True
check("a gradient through the card: a clear error", f)
def f():
    n = len(tree_flatten(model("llama").parameters())); assert on_card(m.layers[0]); v, g = nn.value_and_grad(m, lambda x: m(x).square().sum())(p[None]); mx.eval(v, g); g = tree_flatten(g)
    return len(g) == n and all(abs(a).max().item() > 0 for _, a in g)
check("training: everything on the Mac, every weight has a gradient", f)
def whole(kind="llama", **more):
    q = model(kind, **more); a = q(p[None]); mx.eval(a); place(q, 99); assert on_card(q); return q, a
def f():
    q, a = whole(); q.layers[2] = Half(q.layers[2]); b = q(p[None]); assert not on_card(q); recall(q); c = q(p[None]); mx.eval(c); return near(b, c) and not near(b, a, 1e-2)
class Half(nn.Module):
    def __init__(self, l): super().__init__(); self.l = l; self.use_sliding = l.use_sliding
    def __call__(self, *a, **k): return self.l(*a, **k) * 0.5
check("a model whole on the card, then a layer replaced", f)
def f():
    q, a = whole("gemma2", head_dim=64); q.final_logit_softcapping = 2.0; b = q(p[None]); assert not on_card(q); recall(q); return near(q(p[None]), b) and not near(b, a, 1e-2)
check("a model whole on the card, then a setting changed", f)
def f():
    q = model("llama"); long = mx.random.randint(0, 1000, (1, 900), key=mx.random.key(5)); a = q(long); mx.eval(a); place(q, 99)
    n = []; o = mlx_jacket._card.wire.send; mlx_jacket._card.wire.send = lambda *x: (n.append(1), o(*x))
    try: b = q(long); k = len(n); t = q(long[:, :1]); mx.eval(t)
    finally: mlx_jacket._card.wire.send = o
    c = C.make_prompt_cache(q); q(long, c); d = q(mx.argmax(b[:, -40:], -1), c); mx.eval(d); recall(q); c = C.make_prompt_cache(q); mx.eval(q(long, c)); e = q(mx.argmax(a[:, -40:], -1), c)
    return type(b) is mx.array and near(mx.softmax(b, -1), mx.softmax(a, -1)) and near(b, a) and near(t, a[:, :1]) and near(d, e)
check("a long prompt in a whole model, then short ones", f)
def f():
    q, a = whole(); w = q.model.embed_tokens.weight; h = q.model(p[None]); l = q.lm_head(h); recall(q); return near(w, model("llama").model.embed_tokens.weight, 0) and near(l, a) and near(q(p[None]), a) and len(tree_flatten(q.parameters())) == 6 * 9 + 3
check("parts of a whole model used alone, and back", f)
def f():
    q, a = whole(); c = copy.deepcopy(C.make_prompt_cache(q)); x = q(p[None, :30], c); d = copy.deepcopy(c); y = q(p[None, 30:], c); z = q(p[None, 30:], d); return near(x, a[:, :30]) and near(y, a[:, 30:]) and near(z, a[:, 30:])
check("a whole model with copied caches", f)
def f():
    q, a = whole(); r = raises(lambda: q(mx.zeros((1, 2, 3, 4), mx.int32)) + 0, "On the card"); assert r is True, r; return near(q(p[None]), a)
check("an error in a whole model, then on", f)
del os.environ["MLX_CARD_LAYERS"]
from named import Named, Pair
nx, nt = mx.random.normal((1, 7, 64), key=mx.random.key(1)), mx.random.normal((1, 1, 64), key=mx.random.key(2))
def trips(g):
    n = []; o = mlx_jacket._card.wire.send; mlx_jacket._card.wire.send = lambda *x: (n.append(1), o(*x))
    try: r = g(); mx.eval(r)
    finally: mlx_jacket._card.wire.send = o
    return r, len(n)
def f():
    q = Named(); a = q(nx, nt); mx.eval(a); place(q, 4); q(nx, nt); r, n = trips(lambda: q(nx, nt)); assert n == 1, n; return near(r, a)
check("layers called by name go together", f)
def f():  # the result in between that somebody still has
    q = Named(); place(q, 4); g = lambda: (lambda h: (q.blocks[1](x=h, mask=None, t=nt), h))(q.blocks[0](x=nx, mask=None, t=nt)); g(); b = g(); mx.eval(b[0], b[1] * 1); recall(q); a = g(); return near(b[0], a[0]) and near(b[1] * 1, a[1])
check("a result by name that somebody still has", f)
def file(q, **more):
    n = tempfile.mktemp(suffix=".safetensors"); mx.save_safetensors(n, dict(tree_flatten(q.parameters())), **more); return n
def f():
    q = Named(); a = q(nx, nt); mx.eval(a); n = file(q, metadata={"a": "b"}); z = Named(); w, _ = mx.load(n, return_metadata=True); z.update(tree_unflatten(list(w.items()))); assert not on_card(z.blocks[0])
    g = mx.compile(lambda x, t: z(x, t) * 2); b = g(nx, nt); mx.eval(b); assert on_card(z.blocks[0]) and type(z) is not Named; c = g(nx, nt); recall(z); d = g(nx, nt); os.unlink(n)
    return type(z) is Named and near(b, a * 2) and near(c, a * 2) and near(d, a * 2)
check("weights from update, the model inside mx.compile", f)
def f():
    q = Named(); a = q(nx, nt); mx.eval(a); n = file(q); z = Named(); z.update(tree_unflatten(list(mx.load(n).items()))); b = mx.vmap(z, in_axes=(0, None))(nx[None], nt); mx.eval(b); on = on_card(z.blocks[0]); nn.quantize(z, bits=8); c = z(nx, nt); mx.eval(c); os.unlink(n)
    return not on and on_card(z.blocks[0]) and type(z.blocks[0].a) is not nn.Linear and near(b[0], a) and near(c, a, 3e-2)
check("weights from update, mx.vmap, then quantized, then a call", f)
def f():
    import mlx.optimizers as O; q = Named(); n = file(q); z = Named(); z.update(tree_unflatten(list(mx.load(n).items()))); o = O.SGD(1e-2); os.unlink(n)
    v = nn.value_and_grad(z, lambda z: z(nx, nt).square().mean())
    for _ in range(2): l, g = v(z); o.update(z, g); mx.eval(z.parameters(), l)
    return type(z) is Named and not on_card(z.blocks[0]) and l.item() > 0
check("weights from update, then training: stays on the Mac", f)
ny = mx.random.normal((1, 3, 64), key=mx.random.key(8))
def f():
    q = Pair(); a = q(nx, ny); mx.eval(a); place(q, 4); q(nx, ny); r, n = trips(lambda: q(nx, ny)); assert n == 1, n; return near(r[0], a[0]) and near(r[1], a[1])
check("layers that give two arrays go together", f)
def f():
    q = Pair(); k, j = [], []; a = q(nx, ny, k); mx.eval(a, k); place(q, 4); q(nx, ny); q(nx, ny); q(nx, ny, j); j.clear(); b = q(nx, ny, j); return near(b[0], a[0]) and all(near(u + 0, v) for u, v in zip(j, k)) and len(j) == 5
check("two arrays, one of them kept by somebody", f)
def f():
    q = Pair(); a, b = nx, ny; g = lambda: [q.blocks[1](x=(h := q.blocks[0](x=nx, y=ny, i=0))[1], y=ny, i=1), h[0]]; w = g(); mx.eval(w); place(q, 4); g(); g(); v = g(); return near(v[0][0], w[0][0]) and near(v[0][1], w[0][1]) and near(v[1] + 0, w[1])
check("two arrays, only one of them taken", f)
class Drop(nn.Module):
    def __init__(self): super().__init__(); self.a = nn.Linear(64, 64); self.drop = nn.Dropout(0.5)
    def __call__(self, x): return x + self.drop(self.a(x))
class Drops(nn.Module):
    def __init__(self): super().__init__(); mx.random.seed(3); self.layers = [Drop() for _ in range(4)]; self.norm = nn.LayerNorm(64)
    def __call__(self, x):
        for l in self.layers: x = l(x)
        return self.norm(x)
def f(n):
    def g():
        q = Drops(); q.eval(); a = q(nx); mx.eval(a); q.train(); place(q, n); b = q(nx); mx.eval(b); q.eval(); c = q(nx); mx.eval(c); q.train(); d = q(nx); mx.eval(d)
        q.layers[0].drop.eval(); [l.eval() for l in q.layers]; e = q(nx); mx.eval(e); return near(c, a) and near(e, a) and not near(b, a) and not near(d, a)
    return g
check("eval and train after the layers are on the card", f(2)); check("eval and train, the whole model on the card", f(99))
class Tables(nn.Module):
    def __init__(self, n): super().__init__(); self.a = nn.Linear(64, 64); self.n = n
    def __call__(self, x, old=None): return x + self.a(x), (mx.broadcast_to(x[:, :1, :1], (1, self.n, 64)) + 0 if old is None else old[0] + 1, None)
class Carries(nn.Module):
    def __init__(self, n): super().__init__(); mx.random.seed(3); self.layers = [Tables(n) for _ in range(4)]
    def __call__(self, x, old):
        for i, l in enumerate(self.layers): x, old[i] = l(x, old[i])
        return x, old
def f(n, layers, stays):
    def g():
        q = Carries(n); w = [None] * 4; a = [q(nx, w)[0] for _ in range(9)]; mx.eval(a, [o[0] for o in w]); v = [None] * 4; e = os.environ.pop("MLX_CARD_LAYERS", "0")
        try: place(q, layers)
        finally: os.environ["MLX_CARD_LAYERS"] = e
        b = [q(nx, v)[0] for _ in range(9)]; there = sum(map(on_card, q.layers)); assert there == (4 if stays else 0), there
        return all(map(near, b, a)) and near(v[3][0], w[3][0])
    return g
check("layers that give big tables each time: back to the Mac", f(100000, None, False)); check("small tables: they stay", f(4, None, True)); check("big tables, but told to stay", f(100000, 99, True))
class Fills(nn.Module):
    def __init__(self): super().__init__(); mx.random.seed(3); self.layers = [Fill() for _ in range(4)]
    def __call__(self, x, old, seen):
        for i, l in enumerate(self.layers): x = l(x, old, i); seen.setdefault("x", []).append(x)
        return x
class Fill(nn.Module):
    def __init__(self): super().__init__(); self.a = nn.Linear(64, 64)
    def __call__(self, x, old, i): old[i] = x if old[i] is None else old[i] + x; return x + self.a(old[i])
def f(layers):
    def g():
        q = Fills(); run = lambda: (lambda w, s: ([q(nx, w, s) for _ in range(3)], w, s))([None] * 4, {}); a = run(); mx.eval(a); place(q, layers); b = run(); mx.eval(b)
        return all(map(near, a[0] + a[1] + a[2]["x"], b[0] + b[1] + b[2]["x"])) and len(b[2]["x"]) == 12
    return g
check("lists and dicts that the model fills, half on the card", f(2)); check("lists and dicts that the model fills, all on the card", f(99))
print(f"add-on: {bad} wrong"); sys.exit(bad)
