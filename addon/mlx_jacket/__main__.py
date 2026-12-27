import os
import runpy
import sys

import mlx_jacket  # noqa: F401

sys.argv.pop(0)
if sys.argv[:1] == ["-m"]:
    sys.argv.pop(0)
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
elif sys.argv:
    sys.path[0] = os.path.dirname(os.path.realpath(sys.argv[0]))  # as when Python starts it itself
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    print("python -m mlx_jacket script.py | -m module, and what follows them")
