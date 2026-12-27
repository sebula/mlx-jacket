"""clust.py CARD_LAYERS|0 dim layers: a Ministral-3-shaped model with made-up 4-bit weights, official mlx-lm code. Alone, or as one of two
cluster members (MLX_RANK, MLX_HOSTFILE): rank 0 the Mac's GPU with the official MLX, rank 1 the card with ours"""
import sys, os, time, zlib
import mlx.core as mx, mlx.nn as nn
rank = int(os.environ.get("MLX_RANK", 0))
if os.environ.get("CARD"): mx.set_default_device(mx.Device(mx.DeviceType.gpu, 1))
from mlx.utils import tree_flatten
from mlx_lm.models import ministral3
from mlx_lm.generate import generate_step
on, dim, n = (int(a) for a in sys.argv[1:4])
args = ministral3.ModelArgs(model_type="ministral3", hidden_size=dim, num_hidden_layers=n, intermediate_size=dim*4//256*256, num_attention_heads=dim//128,
    num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, vocab_size=151936, max_position_embeddings=40960, tie_word_embeddings=True,
    rope_parameters=dict(rope_theta=1e6, rope_type="default", llama_4_scaling_beta=0.1, original_max_position_embeddings=16384))
flags = []; D = mx.distributed; _s, _r, _g = D.send, D.recv_like, D.all_gather   # where the first nan is
def look(n, x): flags.append((n, mx.any(mx.isnan(x)))); return x
D.send = lambda x, *a, **k: _s(look("sent", x), *a, **k); D.recv_like = lambda x, *a, **k: look("received", _r(x, *a, **k))
D.all_gather = lambda x, *a, **k: look("gathered", _g(look("mine", x), *a, **k))
t = time.time(); m = ministral3.Model(args); m.set_dtype(mx.float16)
if on: g = mx.distributed.init(strict=True, backend="ring"); m.model.pipeline(g, split=[n - on, on])
nn.quantize(m, 64, 4); w = []
for k, a in tree_flatten(m.parameters()):  # small, all different, the same in every program
    if a.dtype == mx.uint32: a = mx.random.randint(0, 2**32 - 1, a.shape, mx.uint32, key=mx.random.key(zlib.crc32(k.encode())))
    elif k.endswith("scales"): a = mx.full(a.shape, 0.0002, a.dtype)
    elif k.endswith("biases"): a = mx.full(a.shape, -0.0015, a.dtype)
    else: a = mx.ones(a.shape, a.dtype)
    w.append((k, a)); mx.eval(a)
m.load_weights(w); del w; mx.eval(m.parameters())
size = sum(a.nbytes for _, a in tree_flatten(m.parameters())); m.make_cache = getattr(m, "make_cache", None) or None
if m.make_cache is None: del m.make_cache
import numpy as np
p = mx.random.randint(0, 150000, (1024,), key=mx.random.key(1)); mx.eval(p)
for _ in generate_step(p, m, max_tokens=9): pass
load = time.time() - t; t0 = time.time(); out = []; bad = []
for i, (tok, lp) in enumerate(generate_step(p, m, max_tokens=65)):
    if i == 0: t1 = time.time()
    out.append(int(tok)); bad.append(bool(mx.any(mx.isnan(lp)).item()))
t2 = time.time()
print(f"rank {rank} {mx.__file__.split('/')[-3]} {mx.default_device()}: {size/2**30:.1f} GB here, start {load:.1f} s, prompt {1024/(t1-t0):.0f} tok/s, answer {64/(t2-t1):.1f} tok/s, tokens {zlib.crc32(str(out).encode()):08x} {out[:4]}", flush=True)
L = np.array(lp.astype(mx.float32)); f = f"/tmp/clust-{dim}-{n}.npy"
if not on: np.save(f, L)
elif os.path.exists(f): R = np.load(f); print(f"   rank {rank}: furthest from the Mac alone {abs(L-R).max():.4f} of {R.max()-R.min():.4f}", flush=True)
print(f"   rank {rank}: steps with nan {[i for i, b in enumerate(bad) if b][:12]} of {len(bad)}, peak {mx.get_peak_memory()/2**30:.1f} GB", flush=True)
mx.eval([f for _, f in flags]); hit = [(i, n) for i, (n, f) in enumerate(flags) if f.item()]
print(f"   rank {rank}: first nan {hit[:3]} of {len(flags)}", flush=True)
