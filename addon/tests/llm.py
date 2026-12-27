"""llm.py LAYERS [dim layers]: a Qwen3-shaped model with made-up 4-bit weights in the official mlx-lm: speed and answers with LAYERS on the card"""
import sys, os, time, importlib
os.environ["MLX_CARD_LAYERS"] = sys.argv[1]
if sys.argv[1] == "all": del os.environ["MLX_CARD_LAYERS"]
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3
from mlx_lm.generate import generate_step
from mlx_jacket import on_card
dim, n = (int(a) for a in sys.argv[2:4]) if len(sys.argv) > 3 else (2560, 36)
args = qwen3.ModelArgs.from_dict(dict(model_type="qwen3", hidden_size=dim, num_hidden_layers=n, intermediate_size=dim*4//256*256, num_attention_heads=dim//128,
    num_key_value_heads=8 if dim // 128 % 8 == 0 else 4, head_dim=128, rms_norm_eps=1e-6, vocab_size=151936, max_position_embeddings=40960, rope_theta=1e6, tie_word_embeddings=True))
def make():
    m = qwen3.Model(args); m.set_dtype(mx.float16); nn.quantize(m, 64, 4); return m
m = make(); mx.random.seed(0)
w = []
for k, a in tree_flatten(m.parameters()):  # small, all different, the same in every run
    if a.dtype == mx.uint32: a = mx.random.randint(0, 2**32 - 1, a.shape, mx.uint32)
    elif k.endswith("scales"): a = mx.full(a.shape, 0.0002, a.dtype)
    elif k.endswith("biases"): a = mx.full(a.shape, -0.0015, a.dtype)
    else: a = mx.ones(a.shape, a.dtype)
    w.append((k, a)); mx.eval(a)
del a
t = time.time(); m.load_weights(w); del w; mx.eval(m.parameters()); mx.synchronize()
L = m.layers; on = sum(on_card(l) for l in L) if not on_card(m) else len(L)
size = sum(a.nbytes for _, a in tree_flatten(m.parameters()))
p = mx.random.randint(0, 150000, (1024,)); out = []; mx.eval(p)
for _ in generate_step(p, m, max_tokens=9): pass  # kernels compile the first time
load = time.time() - t
t0 = time.time()
for i, (tok, lp) in enumerate(generate_step(p, m, max_tokens=65)):
    if i == 0: t1 = time.time()
    out.append(int(tok))
t2 = time.time()
print(f"{on}/{len(L)} on the card, {size/2**30:.1f} GB, load and first run {load:.1f} s, prompt {1024/(t1-t0):.0f} tok/s, answer {64/(t2-t1):.1f} tok/s, peak {mx.get_peak_memory()/2**30:.1f} GB", flush=True)
lp = m(p[None])[0, -1].astype(mx.float32); f = f'/tmp/addon-llm-{dim}-{n}.npy'
import numpy as np
if os.path.exists(f): r = np.load(f); print('   furthest from the Mac alone', float(abs(np.array(lp) - r).max()), 'of', float(r.max() - r.min()))
else: np.save(f, np.array(lp))
import zlib; print('   tokens', f'{zlib.crc32(str(out).encode()):08x}', out[:5])
