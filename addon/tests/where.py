"""where.py FILE.gguf: where the time of one word goes with every layer on the card"""
import sys, time, collections
import mlx.core as mx, mlx_jacket as J, gguf
from mlx_lm.generate import generate_step
m, tok, chat, stop = gguf.load(sys.argv[1]); T = collections.Counter(); N = collections.Counter()
def timed(o, n, label):
    f = getattr(o, n)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[label] += time.perf_counter() - t; N[label] += 1; return r
    setattr(o, n, g)
p = mx.array(tok.encode(chat("Tell me a story.")))
for _ in generate_step(p, m, max_tokens=20): pass
w = J._card.wire; timed(J.wire, "pack", "pack"); timed(w, "send", "send"); timed(w, "recv", "wait + receive"); timed(J, "_run", "whole trip"); timed(J, "_out", "arguments")
n = 100; g = generate_step(p, m, max_tokens=n + 1); next(g); T.clear(); N.clear(); t = time.perf_counter()
for _ in g: pass
t = time.perf_counter() - t; print(f"one word {t / n * 1000:.2f} ms")
for k, v in T.most_common(): print(f"  {k}: {v / n * 1000:.2f} ms, {N[k] / n:.1f} times")
r = J._card("times"); print(f"  on the card's side: build the graph {sum(a for a, _ in r) / len(r) * 1000:.2f} ms, run it {sum(b for _, b in r) / len(r) * 1000:.2f} ms")
