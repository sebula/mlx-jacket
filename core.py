#!/usr/bin/env python3
"""core.py METAL_BUILD PYTHON OUT: MLX's Python binding for another Python, OUT/core.cpython-3xx-darwin.so.

The binding is the only part that belongs to one Python version. This takes the commands of METAL_BUILD (configured with
-DMLX_BUILD_PYTHON_BINDINGS=ON, built) and runs them with PYTHON's headers; libmlx stays the same one."""
import concurrent.futures, os, re, shlex, subprocess, sys
build, python, out = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3])
ask = lambda code: subprocess.check_output([python, "-c", code], text=True).strip()
include, tag = ask("import sysconfig; print(sysconfig.get_path('include'))"), ask("import sys; print('%d%d' % sys.version_info[:2])")
assert os.path.exists(include + "/Python.h"), f"no headers in {include}"
old = next(f for f in os.listdir(build) if re.fullmatch(r"core\.cpython-\d+-darwin\.so", f))
objs = os.path.join(out, f"obj-{tag}"); os.makedirs(objs, exist_ok=True)
lines = [l for l in subprocess.check_output(["ninja", "-C", build, "-t", "commands", old], text=True).splitlines() if re.search(r"libnanobind|CMakeFiles/(core|nanobind-static)\.dir", l)]
compiles, objects = [], []
for l in lines:
    if " -c " not in l: continue
    a = shlex.split(l)
    seen = [i for i, x in enumerate(a) if re.search(r"/include/python3\.\d+$", x)]
    assert seen, l
    for i in seen: a[i] = ("-I" if a[i].startswith("-I") else "") + include
    o = os.path.join(objs, a[a.index("-o") + 1].replace("/", "_")); a[a.index("-o") + 1] = o
    a[a.index("-MF") + 1] = o + ".d"
    compiles.append(a); objects.append(o)
link = shlex.split(next(l for l in lines if f"-o {old}" in l).split("&&")[1])
target = os.path.join(out, f"core.cpython-{tag}-darwin.so")
link = [x for x in link if not x.endswith((".o", "libnanobind-static.a"))]
link[link.index("-o") + 1] = target
link[link.index("-o") + 2:link.index("-o") + 2] = objects
def run(a):
    r = subprocess.run(["nice"] + a, cwd=build, capture_output=True, text=True)
    if r.returncode: sys.exit("\n".join(x for x in r.stderr.splitlines() if "error" in x)[:3000] or r.stderr[-2000:])
with concurrent.futures.ThreadPoolExecutor(4) as pool: list(pool.map(run, compiles))
run(link)
print(target)
