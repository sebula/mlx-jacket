"""stream.py: experts read from the disk as needed, on the Mac and on the card: the same answers as with all in memory"""
import os, sys, tempfile, traceback, warnings
import mlx.core as mx, mlx.nn as nn
os.environ["MLX_CARD_LAYERS"] = "0"
import mlx_jacket
from mlx_jacket import on_card, place, recall, stream
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_moe as Q, cache as C
warnings.simplefilter("error"); wrong = 0
def check(name, f):
    global wrong
    try: ok = f(); t = ""
    except Exception: ok, t = False, traceback.format_exc()
    wrong += not ok; print("ok   " if ok else "WRONG", name, t, flush=True)
near = lambda a, b: mx.abs(a - b).max().item() < 2e-3
args = Q.ModelArgs.from_dict(dict(model_type="qwen3_moe", hidden_size=128, num_hidden_layers=5, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-5, vocab_size=500,
    max_position_embeddings=4096, rope_theta=1e4, tie_word_embeddings=False, num_experts=16, num_experts_per_tok=2, moe_intermediate_size=128, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[]))
def build(): return Q.Model(args)
d = tempfile.mkdtemp(); kinds = {}
for bits in (0, 4):
    mx.random.seed(2); m = build(); m.set_dtype(mx.float32)
    if bits: nn.quantize(m, 64, bits)
    mx.eval(m.parameters()); mx.save_safetensors(f"{d}/{bits}.safetensors", dict(tree_flatten(m.parameters()))); kinds[bits] = m
def load(bits):
    m = build()
    if bits: nn.quantize(m, 64, bits)
    m.load_weights(list(mx.load(f"{d}/{bits}.safetensors").items())); return m
q = mx.random.randint(0, 500, (2, 60), key=mx.random.key(3))
def go(m):
    c = C.make_prompt_cache(m); out = [m(q, c)]; mx.eval(out)
    for i in range(6): out.append(m(q[:, i:i + 1], c)); mx.eval(out)
    return mx.concatenate(out, 1)
def f(bits, share, layers):
    def g():
        a = go(kinds[bits]); m = load(bits); n = stream(m, share, 0)
        if layers: place(m, layers)
        b = go(m)
        if layers: assert sum(map(on_card, m.layers)) == min(layers, 5), [on_card(l) for l in m.layers]
        assert n == 5 and near(a, b), (n, mx.abs(a - b).max().item())
        recall(m); e = [l.mlp.switch_mlp for l in m.layers]; return near(a, go(m)) and all(x.inner.gate_proj.weight.shape[0] == round(16 * share) for x in e) and all(x.read for x in e)
    return g
for bits in (0, 4):
    for layers, where in ((0, "the Mac"), (3, "both"), (9, "the card")): check(f"half of the experts, {bits or 32} bits, on {where}", f(bits, 0.5, layers))
check("a few of the experts only", f(4, 0.13, 3))
def g():
    m = kinds[4]; return stream(m, 0.5) == 0
def g():
    a = go(kinds[4]); m = load(4); n = stream(m, 0.5); assert n == 0 and all(map(on_card, m.layers)), [on_card(l) for l in m.layers]
    k = load(4); n = stream(k, 0.5, 2); return n == 3 and near(a, go(m)) and sum(map(on_card, k.layers)) == 2 and near(a, go(k))
check("stream gives the card its layers", g)
check("a model that isn't from a file stays as it is", g)
print("all right" if not wrong else f"{wrong} wrong"); sys.exit(bool(wrong))
