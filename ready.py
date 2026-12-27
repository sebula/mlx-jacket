#!/usr/bin/env python3
"""ready.py PACKAGE OUT [JOBS] [GENERATION...]: the ready-made kernels (card/jit_kernels.h), OUT/<generation>/<key>.

Matrices with 2 to 8 bits compile for 10 to 30 s each at run time, and which ones there are doesn't depend on a model: only on the
bits, the group size, the type and how many rows come at once. PACKAGE is what python.sh made; its own compile step is used, no card
is needed. What is there already and made from the same sources stays. The common formats are here; any other compiles at its first use."""
import concurrent.futures, itertools, os, subprocess, sys
TYPES = {"float16": "cutlass::half_t", "bfloat16": "cutlass::bfloat16_t"}
BITS = {2: "cutlass::uint2b_t", 3: "cutlass::uint3b_t", 4: "cutlass::uint4b_t", 5: "cutlass::uint5b_t", 6: "cutlass::uint6b_t", 8: "uint8_t"}
GENERATIONS = "86", "89", "120"  # RTX 30, 40, 50


def kernels():
    """(key, source, name), as qmm_sm80.cu, qmm_naive.cu and qmm_runs.cpp build them"""
    tile = lambda m, n, g: f"cute::Shape<cute::Int<{m}>, cute::Int<{n}>, cute::Int<{max(64, g)}>>"
    for (d, x), b, g in itertools.product(TYPES.items(), (4, 8), (32, 64)):
        q = BITS[b]
        for m in (16, 32): yield f"qmm_sm80_tn_{d}_m{m}_b{b}_g{g}_affine", "qmm_sm80", f"mlx::core::cu::qmm_sm80_kernel<{g}, {x}, {q}, {x}, {tile(m, 128, g)}>"
        for i, m in enumerate((64, 128)): yield f"qmm_sm80_tn_{d}_m64_128_b{b}_g{g}_affine~{i}", "qmm_sm80", f"mlx::core::cu::qmm_sm80_kernel<{g}, {x}, {q}, {x}, {tile(m, 128, g)}>"
        for m in (16, 32, 64): yield f"gather_qmm_rhs_sm80_tn_{d}_m{m}_b{b}_g{g}_affine", "qmm_sm80", f"mlx::core::cu::qmm_sm80_rhs_kernel<{g}, {x}, {q}, {x}, {tile(m, 128, g)}>"
    for (d, x), (b, q), m in itertools.product(TYPES.items(), BITS.items(), (16, 32, 64)):
        g = 64
        yield f"qmm_naive_tn_aligned_{d}_m{m}_b{b}_g{g}_affine", "qmm_naive", f"mlx::core::cu::qmm_naive_kernel<{g}, true, false, true, {x}, {q}, {x}, {tile(m, 128, g)}>"
        yield f"qmm_naive_runs_aligned_{d}_m{m}_b{b}_g{g}", "qmm_naive", f"mlx::core::cu::qmm_naive_runs_kernel<{g}, false, true, {x}, {q}, {x}, {tile(m, 128, g)}>"

    for (b, q), m in itertools.product(BITS.items(), (16, 32, 64)):  # rows in 32 bits, as sound models have them
        yield f"qmm_naive_tn_aligned_float32_m{m}_b{b}_g64_affine", "qmm_naive", f"mlx::core::cu::qmm_naive_kernel<64, true, false, true, float, {q}, float, {tile(m, 64, 64)}>"


def one(lib, gen, key, kind, name, out):
    import ctypes
    f = ctypes.CDLL(lib).mlx_make_ready_kernel; f.argtypes = [ctypes.c_char_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_char_p]
    sys.exit(f(kind.encode(), name.encode(), int(gen[:-1]), int(gen[-1]), out.encode()))


def check(package, kernels_dir, out):
    """Copies them for the package: every one of the list, and all from the sources that are in PACKAGE"""
    import ctypes, shutil
    f = ctypes.CDLL(os.path.join(package, "mlx/lib/libmlx_cuda.dylib")).mlx_kernel_checksum; f.restype = ctypes.c_char_p; f.argtypes = [ctypes.c_char_p]
    want = {k: f(k.encode()).decode() for k in ("qmm_sm80", "qmm_naive")}
    for gen, (key, kind, name) in itertools.product(GENERATIONS, kernels()):
        p = os.path.join(kernels_dir, gen, key); head = open(p, "rb").readline().decode().split("\t")
        assert head[0] == want[kind] and head[2] == name, f"{p} is from other sources: remove the folder and run ready.py"
        os.makedirs(os.path.join(out, gen), exist_ok=True); shutil.copyfile(p, os.path.join(out, gen, key))


if __name__ == "__main__":
    if sys.argv[1] == "--one": one(*sys.argv[2:])
    if sys.argv[1] == "--check": sys.exit(check(*sys.argv[2:]))
    package, out = map(os.path.abspath, sys.argv[1:3]); jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 4; gens = sys.argv[4:] or GENERATIONS
    lib = os.path.join(package, "mlx/lib/libmlx_cuda.dylib"); todo = []
    env = dict(os.environ); [env.pop(k, None) for k in ("CUDA_HOME", "CUDA_PATH")]
    env["MLX_CUDA_HEADERS_DIR"] = os.path.abspath(os.environ.get("MLX_CUDA_HEADERS_DIR") or os.path.join(out, "../headers"))
    for gen in gens:
        os.makedirs(os.path.join(out, gen), exist_ok=True)
        todo += [(gen, key, kind, name, os.path.join(out, gen, key)) for key, kind, name in kernels() if not os.path.exists(os.path.join(out, gen, key))]
    print(len(todo), "to make", flush=True)

    def make(t):
        r = subprocess.run(["nice", sys.executable, os.path.abspath(__file__), "--one", lib, *t[:-1], t[-1] + ".tmp"], env=env, capture_output=True, text=True)
        if r.returncode == 0: os.replace(t[-1] + ".tmp", t[-1])
        else: print("failed:", t[0], t[1], "\n".join(l for l in r.stderr.splitlines() if not l.startswith("lxrun"))[:600], flush=True)
        return r.returncode != 0
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool: bad = sum(pool.map(make, todo))
    print(len(todo) - bad, "made,", bad, "failed"); sys.exit(bad > 0)
