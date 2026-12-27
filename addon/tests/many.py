"""many.py FILE.gguf LAYERS|all: several chats at once, as mlx-lm's server runs them; two join later. 0 layers first, kept to compare with"""
import os, sys, time, json
f, n = sys.argv[1:3]
if n != "all": os.environ["MLX_CARD_LAYERS"] = n
import mlx.core as mx, mlx_jacket, gguf
from mlx_lm.generate import BatchGenerator
m, tok, chat, stop = gguf.load(f); on = sum(map(mlx_jacket.on_card, m.layers))
asks = ["What is the capital of Turkey?", "Write a haiku about the sea.", "Count from 1 to 20.", "Name three planets and say one thing about each.", "What is 12 times 12?", "Why is the sky blue? One sentence.", "List five fruits.", "Say hello in French. " * 30]
ids = [tok.encode(chat(q)) for q in asks]
def chats():
    g = BatchGenerator(m, stop_tokens=[[s] for s in stop]); t = time.time()
    limits = [80, 60, 80, 90, 10, 60, 40, 30]; u = g.insert(ids[:6], limits[:6]); out = {x: [] for x in u}; caches = {}; i = 0
    while (r := g.next_generated()) or i < 12:
        for x in r:
            if x.finish_reason != "stop": out[x.uid].append(int(x.token))
            if x.finish_reason: caches[x.uid] = x.prompt_cache
        i += 1
        if i == 12: v = g.insert(ids[6:], limits[6:]); u += v; out.update({x: [] for x in v})
    t = time.time() - t; got = [out[x] for x in u]
    return g, u, caches, got, sum(map(len, got)) / t
*_, first = chats(); g, u, caches, got, speed = chats()  # the first time each number of chats comes, its work is prepared
# a chat goes on from the cache of its first answer
q = tok.encode(chat("And of France?")); w = g.insert([q], [30], caches=[caches[u[0]]]); more = []
while r := g.next_generated(): more += [int(x.token) for x in r if x.finish_reason != "stop"]
got.append(more); g.close(); k = f"/tmp/many-{os.path.basename(f)}.json"
print(f"{on}/{len(m.layers)} on the card, 8 chats, {speed:.0f} tok/s together ({first:.0f} the first time)")
if n == "0": json.dump(got, open(k, "w")); [print("  ", tok.decode(x)[:110].replace("\n", " ")) for x in got]
else:
    want = json.load(open(k))
    for a, b in zip(got, want): i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))); print("   same" if a == b else f"   differs at {i} of {len(b)}: {tok.decode(a)[:160]!r}")
