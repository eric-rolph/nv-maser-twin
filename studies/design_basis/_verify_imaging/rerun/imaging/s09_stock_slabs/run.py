"""s09 - slabs of stock half-inch N52 cubes, all polarised along x (parallel to the skin): which
nx x ny x nz arrangement under 1.0 kg gives the best depth profiler?

nx cubes along B0 (x), ny across (y), nz layers deep; 12.7 mm cubes, 15.4 g each (7.5 g/cm3).  A slab of
nx x ny x nz half-inch cubes equals one of (nx/2) x (ny/2) x (nz/2) one-inch cubes when all are even.
For every slab: SNR per root second (15 mm x 2 mm muscle window, universal 18 mm spiral, standard
stack, eta_diff 1.3) at 5, 10, 15, 20 mm, single-frequency and frequency-agile, and the depth purity
of one slice at 10 mm.

Run:  python run.py      (about 2 minutes on two threads)
Writes results.json next to this file.
"""
import os
import sys
import time

import numpy as np
import magpylib as magpy

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "s02b_purity"))
import sslib as ss       # noqa: E402
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402
from run import slice_origin   # noqa: E402  (s02b_purity/run.py)

mm = 1e-3
A = 12.7 * mm
coil = st.spiral(st.UNIVERSAL_R_OUT)
t0 = time.time()
rows = []
for nz in (1, 2, 3):
    for nx in range(2, 9):
        for ny in range(3, 9):
            n = nx * ny * nz
            mass = n * A**3 * mg.RHO
            if not (0.70 <= mass <= 1.0):
                continue
            col = magpy.Collection(magpy.magnet.Cuboid(polarization=(mg.BR_N52, 0, 0), dimension=(nx * A, ny * A, nz * A),
                                                       position=(0, 0, -st.STANDOFF - nz * A / 2)))
            probe = ss.Probe(mg.b0_of(col), coil, f"{nx}x{ny}x{nz}")
            row = dict(nx=nx, ny=ny, nz=nz, n_cubes=n, mass_kg=mass, size_mm=[nx * 12.7, ny * 12.7, nz * 12.7])
            for scen, nmax in (("single", 1), ("agile", 8)):
                rs = [ss.sequence_optimum(probe, d * mm, "muscle", ss.Limits(n_slices_max=nmax, eta_diff=1.3)) for d in (5, 10, 15, 20)]
                row[scen] = [r["snr_rt_s"] for r in rs]
                row[f"{scen}_geo_mean"] = float(np.exp(np.mean(np.log(row[scen]))))
                if scen == "agile":
                    row["b0_mT"] = [r["b0"] * 1e3 for r in rs]
                    row["grad"] = [r["grad"] for r in rs]
                    row["t180_10mm"] = rs[1]["t180"]
            o = slice_origin(probe, 10 * mm, row["t180_10mm"])
            row.update(purity_10mm=o["purity_2mm"], z10=o["z10_mm"], z90=o["z90_mm"])
            rows.append(row)
            print(f"{nx}x{ny}x{nz} {n:3d} cubes {mass:.2f} kg  agile {np.round(row['agile'], 1)} gm {row['agile_geo_mean']:.1f}  "
                  f"single gm {row['single_geo_mean']:.1f}  B0 {np.round(row['b0_mT'])}  G {np.round(row['grad'], 1)}  purity {row['purity_10mm']:.2f}  "
                  f"t={time.time() - t0:.0f}s", flush=True)
rows.sort(key=lambda r: -r["agile_geo_mean"])
ss.dump_json(os.path.join(OUT, "results.json"), dict(cube_mm=12.7, standoff_mm=st.STANDOFF / mm, rows=rows, runtime_s=time.time() - t0))
print("best by agile geo-mean with purity >= 0.8:")
for r in [q for q in rows if q["purity_10mm"] >= 0.8][:5]:
    print("  ", r["nx"], r["ny"], r["nz"], r["n_cubes"], round(r["mass_kg"], 2), np.round(r["agile"], 1), round(r["agile_geo_mean"], 1), round(r["purity_10mm"], 2))
