"""real.py FILE.gguf LAYERS|all: a real model's answers, always the likeliest token; the first run (0 layers) is kept to compare with"""
import os, sys, time, json
f, n = sys.argv[1:3]
if n != "all": os.environ["MLX_CARD_LAYERS"] = n
import mlx.core as mx, mlx_jacket, gguf, numpy as np
from mlx_lm.generate import generate_step
t = time.time(); m, tok, chat, stop = gguf.load(f); on = sum(map(mlx_jacket.on_card, m.layers)); t = time.time() - t
long = "The harbour ledger lists every ship. " + " ".join(f"Ship number {i} carried {i * 7 % 90 + 10} crates of {['tea', 'salt', 'rope', 'glass'][i % 4]}." for i in range(1, 120)) + " How many crates did ship number 57 carry, and of what?"
asks = ["What is the capital of Turkey? Answer in one sentence.", "Write a Python function that says whether a number is prime.", "Explain in three sentences why the sky is blue.", "Translate to German: The weather is nice today and we are going to the sea.", long]
out, speed = [], []
for q in asks:
    p = mx.array(tok.encode(chat(q))); ids, lps = [], []; t0 = time.time()
    for i, (x, lp) in enumerate(generate_step(p, m, max_tokens=160)):
        if i == 0: t1 = time.time()
        if int(x) in stop: break
        ids.append(int(x)); lps.append(np.array(lp[mx.argsort(lp)[-2:]]).tolist())
    speed.append((len(p) / (t1 - t0), len(ids) / (time.time() - t1))); out.append((ids, lps))
k = f"/tmp/real-{os.path.basename(f)}.json"
print(f"{on}/{len(m.layers)} on the card, load {t:.1f} s, long prompt {speed[-1][0]:.0f} tok/s, answers {np.mean([s[1] for s in speed[1:4]]):.0f} tok/s")
if n == "0":
    json.dump(out, open(k, "w"))
    for q, (ids, _) in zip(asks, out): print("  Q", q[-90:].replace("\n", " "), "\n  A", tok.decode(ids)[:330].replace("\n", "\n    "))
else:
    for q, (ids, _), (want, lps) in zip(asks, out, json.load(open(k))):
        i = next((i for i, (a, b) in enumerate(zip(ids, want)) if a != b), None)
        print("  ", "same" if ids == want else f"differs at token {i} of {len(want)}; there the Mac's best two were {abs(lps[i][1] - lps[i][0]):.4f} apart", "|", q[:40], "" if ids == want else "| " + tok.decode(ids)[:200].replace("\n", " "))
