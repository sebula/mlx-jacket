# mlx_jacket: an NVIDIA card for the official MLX

Models that are too big for your Mac's memory, or fill most of it, can use the card's memory too. `mlx_jacket` puts as many layers of a model on the
card as fit; the rest runs on the Mac's GPU as before. It works beside the official MLX and changes nothing in it.

You need an Apple silicon Mac with [Jacket](https://getjacket.app) and a card it runs (RTX 30, 40 or 50), Python 3.11 to 3.15 and MLX 0.33.

## Install

```bash
pip install mlx-jacket --extra-index-url https://sebula.github.io/jacket-pip/simple/
```

## Use

Any program that loads an MLX model, without changing it:

```bash
python -m mlx_jacket -m mlx_lm generate --model mlx-community/Qwen3-4B-4bit --prompt "Hello"
```

```bash
python -m mlx_jacket my_script.py
```

Or in your own code, before the model is loaded:

```python
import mlx_jacket
from mlx_lm import load, generate
model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
```

It isn't tied to certain models: any `mlx.nn` model with a list of layers works, also picture and music models. Without Jacket, or without a card, the
model stays on the Mac's GPU and a warning says so.

At the first use of a model some of the card's kernels are compiled; they are kept in `~/Library/Caches/mlx-jacket`.

## Models larger than your memory

Mixture-of-experts models use only a few of their experts for each word. `stream()` keeps a share of them in memory and reads the others from the disk when they're needed. The card
gets as many whole layers as fit. The model has to be in safetensors files; a fast disk matters.

```python
import os
os.environ["MLX_CARD_LAYERS"] = "0"  # nothing goes to the card before stream()
import mlx_jacket
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit", lazy=True)
mlx_jacket.stream(model, 0.5)  # half of the experts stay in memory
print(generate(model, tokenizer, "Hello"))
```

## Settings

| Variable | |
|---|---|
| `MLX_CARD_LAYERS` | how many layers go to the card at most; 0 for none |
| `MLX_CARD_RESERVE` | GB of the card's memory kept free for the work itself (a fifth of it, at least 1 and at most 2) |
| `MLX_JACKET_AHEAD` | the card starts on every so many layers while the next ones are still being prepared (4); 0: only at the end |

## Good to know

- **A card that gets full** (large pictures, long chats): the work goes on, and the Mac takes back as many layers as needed.
- **No training on the card**: `nn.value_and_grad` takes the model back to the Mac.
- **Change a model before it's on the card.** For `nn.quantize` or LoRA after loading, call `mlx_jacket.recall(model)` first. A layer replaced or a setting changed later
  is noticed. Not noticed: numbers written into a weight's own array (`w[...] = x`) outside `load_weights`.
- **Layers written in the script or notebook itself** are sent with the names they use. A variable of the script that changes later isn't noticed; a layer that changes one stays on
  the Mac, with a warning. With `mx.compile` on a function of the script, import `mlx_jacket` before that line.
- **`mx.compile` around layers on the card**: the function runs as written, not compiled. With `inputs` or `outputs` it is a clear error.
- **After an error on the card** the call gets the error and the card's program ends. Load the model again; it gets a new program.
- The caller's own list of weights keeps the card's share in the Mac's memory while loading.

## How it works

- The card's layers run in a second program (`worker.py`, MLX for CUDA), started and ended by the add-on. Layers and arrays go through shared memory.
- On `load_weights` the card gets as many layers as fit; any list of more than 3 modules counts as layers. A model whose weights come through `update` (picture programs
  do that) gets its place at its first call, so it can still be quantized before.
- Layers that follow each other are one trip, also when they pass on several arrays. Caches stay on the card; the Mac's side has their small parts and fetches the rest when it's read.
- With every layer on the card, the rest of the model (word table, norms, scores) goes there too if it fits, and a word is one call. The Mac keeps its own copy of that rest and uses it
  for long prompts, whose scores are big and mostly not looked at.
- Several chats at once (mlx-lm's server): their caches stay on the card when chats join, end or are copied.

## Tests

`tests/run.sh cases.py`; `tests/run.sh llm.py LAYERS|all [dim layers]` (0 first: the Mac alone, to compare with); `own.py` (layers of the script itself); `failure.py`; `full.py` (a full card).

MIT licence.
