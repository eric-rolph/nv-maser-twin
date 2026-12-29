"""Environment probe for the shared Colab machine (writes cloudcheck/env.json)."""
import json
import os
import platform
import sys
from pathlib import Path

info = {"python": sys.version, "platform": platform.platform(), "cpus": os.cpu_count()}
for name in ("numpy", "scipy", "magpylib", "skfem", "matplotlib"):
    try:
        mod = __import__(name)
        info[name] = getattr(mod, "__version__", "?")
    except Exception as exc:  # pragma: no cover
        info[name] = f"MISSING: {exc}"
out = Path(__file__).resolve().parent / "env.json"
out.write_text(json.dumps(info, indent=1), encoding="utf-8")
print(json.dumps(info, indent=1))
