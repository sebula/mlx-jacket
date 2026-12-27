# An NVIDIA card for MLX on the Mac

`mlx_jacket` adds an NVIDIA card to the official [MLX](https://github.com/ml-explore/mlx): layers of a model go to the card until it's full, the rest stay
on the Mac's GPU, so a model can use the memory of both. Your MLX isn't replaced. It needs [Jacket](https://getjacket.app) and MLX 0.33; how to use it
is in [addon/README.md](addon/README.md).

This repository has the add-on and what builds its card side: MLX 0.33.0 compiled for CUDA with the [Jacket SDK](https://github.com/sebula/jacket-sdk).
None of NVIDIA's proprietary files are in it.

## Status: in development

There is no release yet. What works and what doesn't, as of 2026-12-27:

- **Works on the card** (Python 3.13, an M1 Max with 32 GB and an RTX 5060 with 8 GB): language models with mlx-lm, picture models with mflux and a music model,
  with part of the layers on the card and the rest on the Mac's GPU.
- **More memory, not always more speed.** With this small card, Qwen3.6-35B (5-bit) used 17.6 GB of the Mac's memory instead of 24.0, and wrote 43-44 tokens/s
  against 45 on the Mac alone (200 tokens; 31-37 against 34-56 in earlier runs with a busier Mac). Small models that fit the Mac anyway can be slower with a card.
- **Python 3.11 to 3.15**, each tested on the card. On the Mac's GPU all five pass MLX's own Python tests, except `test_hfft`, which the official MLX misses by the same rounding on that Mac.
- **The first use takes a few seconds longer**: small kernels are compiled then and kept. The large ones come with the package (a small 4-bit model writes its first word after 5 s, 49 before that).
- **Kernels for RTX 30, 40 and 50 cards** are built in. Only an RTX 50 card has run them so far: reports from RTX 30 and 40 cards are welcome.
- **No training on the card**; more limits are in [addon/README.md](addon/README.md).

## What is here

- `apply.py SRC DEPS`: every change to MLX and the open-source parts it downloads, each with its reason
- `FindCUDNN.cmake`: in place of MLX's own, which reads a version out of NVIDIA's header
- `conf.sh BUILD METAL CUDA`: configures; a copy runs in `work/`, beside `src` (MLX at the tag), `deps` and `toolkit`
- `card/`: the Mac's GPU and the card in one MLX. `card.h` says how; `link.sh CUDA_BUILD METAL_BUILD METALLIB OUT` puts `libmlx_cuda.dylib`
  beside `libmlx.dylib` in OUT/lib, headers for run-time kernels in OUT/include; `both.cpp` tests them together
- `suite.sh BUILD OUT [JOBS]`: MLX's own C++ tests, a process per file; `DEVICE=card` in front runs them on the card in the joint build
- `python.sh`: builds the Python package; `pysuite.sh PACKAGE OUT [JOBS] [TEST...]` runs MLX's Python tests, `DEVICE=card` in front on the card
  (large files one at a time: 8 GB hold one of them, and the Mac's memory is shared with everything else)
- Faster or corrected steps on the card, for any model (`apply.py` puts them in): `card/qmv_rows.cuh` (4/8-bit matrices), `card/mv_rows.cu` (16-bit matrices), `card/qmm_runs.*` (rows sorted by their matrix: experts), attention with a mask, `card/attention32.cu` (attention in 32 bits), quantizing
  turned matrices. Tests: `card/qmv_rows.py`, `gather_runs.py`, `mv_rows.py`, `masked_attention.py`, `attention32.py`, `turned.py`.
- Convolutions in exact 32 bits (`MLX_ENABLE_TF32=0`): `card/conv32.cpp` does them as matrix multiplications, any size, stride, dilation, group or transposed.
  Test: `card/conv32.py [SEED]`. More than 512 multiplications (many groups): cuDNN's, and `apply.py`'s split for dilated ones it has none for
- An error on the card (a bad address in a kernel): CUDA takes no more work from the process, and never says "done". MLX's worker thread asks the card
  while it waits longer than 0.1 s and lets go of all that waits, with the error. Test: `card/failure.py` (each case a process of its own).
- `card/place.py` (`mlx.nn.place`): the layer split. Loading a model's weights fills the card first; what doesn't fit stays on the Mac's GPU.
  `MLX_CARD_LAYERS` limits the layers on the card (0: none), `MLX_CARD_RESERVE` is the GB kept free there for the work itself
- `card/jit_kernels.h`: how run-time kernels start fast; `ready.py PACKAGE OUT` makes the ready-made ones for RTX 30, 40 and 50 (no card needed), `pack.sh` puts them in
- The add-on as an installable package: `pack.sh PACKAGE OUT` (no links, no build folders, licences in, every library it asks for checked), then
  `wheel.py OUT DIST`. One Python version per wheel (the `core` file's); `core.py METAL_BUILD PYTHON OUT` builds that file for another Python in seconds, and
  `pack.sh PACKAGE OUT CORE` packs it. It needs no toolkit: kernels made at run time use the headers that NVIDIA's
  own compiler library in Jacket's runtime unpacks (`--use-bundled-headers`, CUDA 13.3+), and `card/standin` has two empty ones that CUTLASS only names

The Metal build takes the compiled kernels (`mlx.metallib`) from MLX's own `mlx-metal` 0.33.0 package, next to `libmlx.dylib`.

`work/` is not committed: it holds a CUDA toolkit you install yourself, sources and builds.

## Licence

MIT ([LICENSE](LICENSE)). The package also has compiled code of the open-source projects it is built from; their licences are in it.
