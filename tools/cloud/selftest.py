"""Smallest end-to-end check of the cloud runner: import the twin, compute a field, write a result file.

    python tools/cloud/nvcloud.py run --out tools/cloud/_selftest_out -- python tools/cloud/selftest.py
"""
import json
import os
import platform
from pathlib import Path

import magpylib as magpy
import numpy as np

import nv_maser

out = Path(__file__).resolve().parent / "_selftest_out"
out.mkdir(exist_ok=True)
cube = magpy.magnet.Cuboid(polarization=(0, 0, 1.3), dimension=(0.01, 0.01, 0.01))
b = cube.getB((0, 0, 0.02))
result = dict(
    b_z_tesla=float(b[2]),
    numpy=np.__version__,
    magpylib=magpy.__version__,
    twin=str(Path(nv_maser.__file__).parent),
    machine=platform.platform(),
    threads=os.cpu_count(),
    on_cloud=os.environ.get("NVCLOUD") == "1",
)
(out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(result))
