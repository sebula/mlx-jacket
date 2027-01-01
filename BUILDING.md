# Building mlx-jacket

Only for work on the add-on itself; to use it, `pip install` is enough ([README.md](README.md)). The card's side is MLX 0.33.0 compiled for CUDA with the
[Jacket SDK](https://github.com/sebula/jacket-sdk).

## What is in this repository

- `apply.py SRC DEPS`: every change to MLX and the open-source parts it downloads, each with its reason
- `FindCUDNN.cmake`: in place of MLX's own, which reads a version out of NVIDIA's header
- `conf.sh BUILD METAL CUDA`: configures; a copy runs in `work/`, beside `src` (MLX at the tag), `deps` and `toolkit`
- `card/`: the Mac's GPU and the card in one MLX. `card.h` says how; `link.sh CUDA_BUILD METAL_BUILD METALLIB OUT` puts `libmlx_cuda.dylib`
  beside `libmlx.dylib` in OUT/lib, headers for run-time kernels in OUT/include; `both.cpp` tests them together
- `suite.sh BUILD OUT [JOBS]`: MLX's own C++ tests, a process per file; `DEVICE=card` in front runs them on the card in the joint build
- `python.sh`: builds the Python package; `pysuite.sh PACKAGE OUT [JOBS] [TEST...]` runs MLX's Python tests, `DEVICE=card` in front on the card
  (large files run one at a time, to fit in the card's memory)
- Faster or corrected steps on the card, for any model (`apply.py` puts them in): `card/qmv_rows.cuh` (4/8-bit matrices), `card/mv_rows.cu` (16-bit matrices), `card/qmm_runs.*` (rows sorted by their matrix: experts), attention with a mask, `card/attention32.cu` (attention in 32 bits), quantizing
  turned matrices. Tests: `card/qmv_rows.py`, `gather_runs.py`, `mv_rows.py`, `masked_attention.py`, `attention32.py`, `turned.py`.
- Convolutions in exact 32 bits (`MLX_ENABLE_TF32=0`): `card/conv32.cpp` does them as matrix multiplications, any size, stride, dilation, group or transposed.
  Test: `card/conv32.py [SEED]`. More than 512 multiplications (many groups): cuDNN's, and `apply.py`'s split for dilated ones it has none for
- An error on the card (a bad address in a kernel): CUDA takes no more work from the process, and never says "done". MLX's worker thread asks the card
  while it waits longer than 0.1 s and lets go of all that waits, with the error. Test: `card/failure.py` (each case a process of its own).
- Waiting for the card: each batch of work has a CUDA event, and MLX's worker thread asks for it instead of being called back (`apply.py`, `worker.cpp`); a program that waits looks for 3 ms before it
  sleeps. On a full card the retry first waits for the worker thread, which gives back what finished work held.
- `card/place.py` (`mlx.nn.place`): the layer split. Loading a model's weights fills the card first; what doesn't fit stays on the Mac's GPU.
  `MLX_CARD_LAYERS` limits the layers on the card (0: none), `MLX_CARD_RESERVE` is the GB kept free there for the work itself
- `card/jit_kernels.h`: how run-time kernels start fast; `ready.py PACKAGE OUT` makes the ready-made ones for RTX 30, 40 and 50 (no card needed), `pack.sh` puts them in
- The add-on as an installable package: `pack.sh PACKAGE OUT` (no links, no build folders, licences in, every library it asks for checked), then
  `wheel.py OUT DIST`. One Python version per wheel (the `core` file's); `core.py METAL_BUILD PYTHON OUT` builds that file for another Python in seconds, and
  `pack.sh PACKAGE OUT CORE` packs it. It needs no toolkit: kernels made at run time use the headers that NVIDIA's
  own compiler library in Jacket's runtime unpacks (`--use-bundled-headers`, CUDA 13.3+), and `card/standin` has two empty ones that CUTLASS only names

The Metal build takes the compiled kernels (`mlx.metallib`) from MLX's own `mlx-metal` 0.33.0 package, next to `libmlx.dylib`.

Sources, builds and the CUDA toolkit (from NVIDIA, installed by you) go in a folder named `work`.
