"""mini.py MODEL_FOLDER LAYERS: the folder's model type and quantization in miniature (8 layers, narrow), random weights: Mac against card.
In 32 bits: with random weights an expert more or less is a matter of rounding in 16 bits (the Mac against itself, input 0.4% different: worse)"""
import os, sys, json, time
os.environ["MLX_CARD_LAYERS"] = "0"
import mlx.core as mx, mlx.nn as nn, mlx_jacket as J, numpy as np
from mlx_lm.utils import _get_classes
from mlx_lm.generate import generate_step
c = json.load(open(sys.argv[1] + "/config.json")); q = c["quantization"]; t = c["text_config"]
t.update(num_hidden_layers=8, hidden_size=512, vocab_size=2048); t.pop("layer_types", None)
M, A = _get_classes(c); mx.random.seed(3); m = M(A.from_dict(c)); m.set_dtype(mx.float32)
nn.quantize(m, q["group_size"], q["bits"], class_predicate=lambda p, l: hasattr(l, "to_quantized") and (q[p] if p in q else l.weight.shape[-1] % q["group_size"] == 0)); m.eval(); mx.eval(m.parameters())
p = mx.random.randint(0, 2048, (1500,)); mx.eval(p)
def gen():
    t0 = time.time(); a, l = zip(*generate_step(p, m, max_tokens=30)); l = mx.stack(l).astype(mx.float32); mx.eval(l); return [int(x) for x in a], np.array(l), time.time() - t0
gen(); a = gen(); n = J.place(m, int(sys.argv[2])); f = gen(); b = gen()
print("on the card", n, "first run", round(f[2], 1), "s; same tokens", a[0] == b[0], "| furthest", abs(a[1] - b[1]).max(), "of", a[1].max() - a[1].min(), "| Mac", round(a[2], 2), "card", round(b[2], 2), "s")
