"""s09b - how the profiler magnet scales with mass: best stock-cube plate or slab (half-inch N52 cubes,
all polarised along x) for cube budgets from 24 to 96 cubes (0.37 to 1.47 kg).

For each budget the arrangement nx x ny x nz with the best geometric-mean SNR per root second over
5, 10, 15, 20 mm is reported for the frequency-agile and the single-frequency scenario.

Run:  python run.py      (about 30 s on two threads)
Writes results.json next to this file.
"""
import os
import sys
import time

import numpy as np
import magpylib as magpy

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss       # noqa: E402
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402

mm = 1e-3
A = 12.7 * mm
coil = st.spiral(st.UNIVERSAL_R_OUT)
t0 = time.time()
out = []
for budget in (24, 36, 48, 64, 80, 96):
    best = {}
    for nz in (1, 2):
        for nx in range(3, 9):
            for ny in range(4, 9):
                n = nx * ny * nz
                if not (0.85 * budget <= n <= budget):
                    continue
                col = magpy.Collection(magpy.magnet.Cuboid(polarization=(mg.BR_N52, 0, 0), dimension=(nx * A, ny * A, nz * A),
                                                           position=(0, 0, -st.STANDOFF - nz * A / 2)))
                probe = ss.Probe(mg.b0_of(col), coil, "p")
                for scen, nmax in (("single", 1), ("agile", 8)):
                    v = [ss.sequence_optimum(probe, d * mm, "muscle", ss.Limits(n_slices_max=nmax, eta_diff=1.3),
                                             t180_list=np.geomspace(8e-6, 400e-6, 8))["snr_rt_s"] for d in (5, 10, 15, 20)]
                    gm = float(np.exp(np.mean(np.log(v))))
                    if scen not in best or gm > best[scen]["geo_mean"]:
                        best[scen] = dict(nx=nx, ny=ny, nz=nz, n_cubes=n, mass_kg=n * A**3 * mg.RHO, snr=v, geo_mean=gm)
    out.append(dict(budget_cubes=budget, **best))
    print(budget, {k: (v["nx"], v["ny"], v["nz"], round(v["mass_kg"], 2), np.round(v["snr"], 1).tolist(), round(v["geo_mean"], 1)) for k, v in best.items()},
          f"t={time.time() - t0:.0f}s", flush=True)
m = np.array([o["agile"]["mass_kg"] for o in out])
g = np.array([o["agile"]["geo_mean"] for o in out])
gs = np.array([o["single"]["geo_mean"] for o in out])
ms = np.array([o["single"]["mass_kg"] for o in out])
ss.dump_json(os.path.join(OUT, "results.json"), dict(rows=out, exponent_agile=float(np.polyfit(np.log(m), np.log(g), 1)[0]),
                                                           exponent_single=float(np.polyfit(np.log(ms), np.log(gs), 1)[0])))
print("SNR ~ mass^p: agile p =", round(float(np.polyfit(np.log(m), np.log(g), 1)[0]), 2), " single p =", round(float(np.polyfit(np.log(ms), np.log(gs), 1)[0]), 2))
