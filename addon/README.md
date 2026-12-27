# mlx_jacket: the card for the official MLX

`import mlx_jacket` (or `python -m mlx_jacket script.py`, `-m module`), then load a model as always. The official MLX stays as it is.

Install: `pip install mlx_jacket-....whl` into the Python that has MLX 0.33. It needs Jacket on the Mac; without it, or without a card, models stay on the
Mac's GPU, with a warning. The first use of a model is slow: the card's programs are compiled then, and kept in `~/Library/Caches/mlx-jacket`.

- On `load_weights` the card gets as many layers as fit (`MLX_CARD_LAYERS`, `MLX_CARD_RESERVE`); any list of more than 3 modules counts as layers.
- A card that gets full (large pictures, long chats): the work goes on, and the Mac takes as many layers back as were missing. So the reserve is 2 GB at most, whatever the card's size.
- A model whose weights come through `update` (picture programs do that) gets its place at its first call, so it can still be quantized before.
- `mx.compile` around layers on the card: the function runs as written, not compiled. With `inputs` or `outputs` it is a clear error.
- They run in a second program (`worker.py`, our MLX for CUDA, started and ended by the add-on). Layers and arrays go through shared memory.
  Layers that follow each other are one trip. Caches stay on the card; the Mac's side has their small parts and fetches the rest when it's read.
- With every layer on the card, the rest of the model (word table, norms, scores) goes there too if it fits, and a word is one call. The Mac keeps its own
  copy of that rest and uses it for long prompts, whose scores are big and mostly not looked at. A layer replaced or a setting changed later is noticed, and the
  model's own code runs on the Mac again. Not noticed: numbers written into a weight's own array (`w[...] = x`) outside `load_weights`.
- Several chats at once (mlx-lm's server): their caches stay on the card when chats join, end or are copied.
- `MLX_JACKET_AHEAD` (4): the card starts on every so many layers while the graph of the next ones is still being built. 0: only at the end.
- Not possible: training on the card (`nn.value_and_grad` takes the model back to the Mac),
  a layer that pickle can't send, also one whose class is in the started script itself (stays on the Mac, with a warning), `nn.quantize` or LoRA after placing (`mlx_jacket.recall(model)` first).
- After an error on the card its program ends: the call gets the error, that model's layers are gone, and the next model loaded gets a new program.
- The caller's own list of weights keeps the card's share in the Mac's memory while loading.

Tests: `tests/run.sh cases.py`; `tests/run.sh llm.py LAYERS|all [dim layers]` (0 first: the Mac alone, to compare with); `failure.py`; `full.py` (a full card).
