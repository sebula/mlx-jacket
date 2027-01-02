#!/usr/bin/env python3
"""wheel.py FOLDER OUT: OUT/mlx_jacket-<version>-....whl from FOLDER/mlx_jacket (what pack.sh made)."""
import base64, hashlib, os, re, stat, subprocess, sys, zipfile
src, out = map(os.path.abspath, sys.argv[1:3])
pkg = os.path.join(src, "mlx_jacket")
version = re.search(r'^VERSION = "(.+)"', open(os.path.join(pkg, "__init__.py")).read(), re.M)[1]
cores = [f for f in os.listdir(os.path.join(pkg, "card/mlx")) if f.startswith("core.")]
assert len(cores) == 1, cores
py = re.fullmatch(r"core\.cpython-(\d+)-darwin\.so", cores[0])[1]
libs = [os.path.join(pkg, "card/mlx", cores[0])] + [os.path.join(pkg, "card/mlx/lib", f) for f in os.listdir(os.path.join(pkg, "card/mlx/lib"))]
macos = max(int(re.search(r"minos (\d+)", subprocess.check_output(["otool", "-l", f], text=True))[1]) for f in libs)
tag = f"cp{py}-cp{py}-macosx_{macos}_0_arm64"
info = f"mlx_jacket-{version}.dist-info"
readme = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "addon/README.md")).read()
# ours is MIT; the rest is what the binaries are built from
licenses = sorted(os.listdir(os.path.join(pkg, "licenses")))
assert "mlx_jacket.txt" in licenses
meta = {
    f"{info}/METADATA": f"""Metadata-Version: 2.4
Name: mlx-jacket
Version: {version}
Summary: Runs layers of MLX models on an NVIDIA card beside the Mac's GPU. Needs Jacket.
License-Expression: MIT AND BSD-3-Clause AND Apache-2.0 WITH LLVM-exception
{"".join(f"License-File: {f}{chr(10)}" for f in licenses)}Project-URL: Jacket, https://getjacket.app
Requires-Python: =={py[0]}.{py[1:]}.*
Requires-Dist: mlx>=0.33,<0.34
Requires-Dist: numpy
Description-Content-Type: text/markdown

{readme}""",
    f"{info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: wheel.py\nRoot-Is-Purelib: false\nTag: {tag}\n",
}
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"mlx_jacket-{version}-{tag}.whl")
record = []
with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    def add(name, data, mode=0o644):
        i = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)); i.external_attr = (stat.S_IFREG | mode) << 16; i.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(i, data)
        record.append(f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}")
    for d, ds, fs in os.walk(pkg):
        ds[:] = sorted(x for x in ds if x not in ("__pycache__", "licenses"))
        for f in sorted(fs):
            p = os.path.join(d, f)
            assert not os.path.islink(p), p
            add(os.path.relpath(p, src), open(p, "rb").read(), 0o755 if p.endswith((".so", ".dylib")) else 0o644)
    for n, t in meta.items(): add(n, t.encode())
    for f in licenses: add(f"{info}/licenses/{f}", open(os.path.join(pkg, "licenses", f), "rb").read())
    add(f"{info}/RECORD", ("\n".join(record) + f"\n{info}/RECORD,,\n").encode())
os.replace(path + ".tmp", path)
print(path, os.path.getsize(path) >> 20, "MB")
