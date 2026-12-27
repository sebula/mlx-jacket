"""big.py MODEL_FOLDER LAYERS|all OUT.json: a real model folder through mlx-lm's own load(); answers are kept in OUT.json, LAYERS by LAYERS"""
import json, os, re, subprocess, sys, time
d, n, o = sys.argv[1:4]
if n != "all": os.environ["MLX_CARD_LAYERS"] = n
import mlx.core as mx
if n != "0": import mlx_jacket
from mlx_lm import load, stream_generate
def swap(): return float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)[1]) / 1024
s0 = swap(); t = time.time(); m, tok = load(d); t = time.time() - t; on = 0 if n == "0" else sum(map(mlx_jacket.on_card, m.layers))
print(f"{on}/{len(m.layers)} on the card, load {t:.0f} s, on the Mac's GPU {mx.get_active_memory()/2**30:.1f} GB (peak while loading {mx.get_peak_memory()/2**30:.1f}), swap +{swap()-s0:.1f} GB", flush=True)
ships = " ".join(f"Ship number {i} left on day {i * 13 % 365 + 1} with {i * 7 % 90 + 10} crates of {['tea', 'salt', 'rope', 'glass'][i % 4]} for {['Izmir', 'Genoa', 'Oslo', 'Cadiz', 'Malta'][i % 5]}." for i in range(1, 171))
asks = {"warm-up": ("Say hi.", 8), "logic": ("Anna is taller than Ben. Ben is taller than Carl. Dora is shorter than Carl. Who is the second shortest? Answer briefly.", 60),
    "code": ("Write a Python function that merges two sorted lists without using sort. Only the code.", 200), "text": ("Explain to a ten-year-old why the moon has phases, in five sentences.", 200),
    "long": ("Here is a harbour ledger. " + ships + " For ship number 57: what did it carry, how many crates, and where was it going? One sentence.", 60)}
r = {}
for k, (q, c) in asks.items():
    p = tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, enable_thinking=False); a = ""
    for g in stream_generate(m, tok, p, max_tokens=c): a += g.text
    r[k] = a
    if k != "warm-up": print(f"  {k}: prompt {g.prompt_tokens} tokens at {g.prompt_tps:.0f}/s, answer {g.generation_tokens} at {g.generation_tps:.1f}/s | {a[:150]!r}", flush=True)
print(f"  peak on the Mac's GPU {mx.get_peak_memory()/2**30:.1f} GB, swap +{swap()-s0:.1f} GB")
if on: print(f"  peak on the card {mlx_jacket._card('peak')/2**30:.1f} GB")
h = json.load(open(o)) if os.path.exists(o) else {}; h[n] = r; json.dump(h, open(o, "w"), indent=1)
