# mlx-jacket

Use an NVIDIA eGPU with [MLX](https://github.com/ml-explore/mlx) on your Mac.

mlx-jacket is an add-on for the official MLX. It splits a model between the NVIDIA card and your Mac's GPU, so you get the memory of both. Your MLX stays
as it is, and your code does too.

## Install

You need an Apple silicon Mac with macOS 27, an RTX 30, 40 or 50 card in an eGPU case, and [Jacket](https://getjacket.app) (the free version is enough).

```bash
pip install mlx-jacket --extra-index-url https://sebula.github.io/jacket-pip/simple/
```

It works with MLX 0.33 and Python 3.11 to 3.15.

## Use it

Put `python -m mlx_jacket` in front of what you already run:

```bash
python -m mlx_jacket -m mlx_lm generate --model mlx-community/Qwen3-4B-4bit --prompt "Hello"
```

```bash
python -m mlx_jacket my_script.py
```

Or import it before you load a model:

```python
import mlx_jacket
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
print(generate(model, tokenizer, prompt="Hello"))
```

That's all. The card is filled first, and the layers that don't fit run on your Mac's GPU.

## What you can run

- Language models, with mlx-lm
- Image models, with mflux
- Music models, and your own: any `mlx.nn` model with a list of layers

Training stays on the Mac's GPU.

## Choose the split

By default the card takes as many layers as fit. To change that:

| Variable | What it does |
|---|---|
| `MLX_CARD_LAYERS` | The most layers to put on the card. `0` turns the card off. |
| `MLX_CARD_RESERVE` | GB of the card's memory to keep free for the work itself. |

More settings and details: [addon/README.md](addon/README.md).

## Without Python

[Jacket Pro](https://getjacket.app) brings the same to Unsloth Studio and Bionic with one switch.

## Contributing

How it is built: [BUILDING.md](BUILDING.md). None of NVIDIA's proprietary files are in this repository; CUDA itself comes from NVIDIA, through Jacket.

## Licence

MIT ([LICENSE](LICENSE)). The package also has compiled code of the open-source projects it is built from; their licences are in it.

MLX is a project of Apple. mlx-jacket is not made or endorsed by Apple or NVIDIA.
