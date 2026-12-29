"""s07b - a "spot" magnet from stock half-inch N52 cubes: two rings of axially polarised cubes plus a
recessed central plug (2 x 2 cubes per layer), continuous ring radii and plug recess.

The rigid 12.7 mm lattice of s07_lattice/run.py cannot reproduce the fine balance of the continuous barrel
optimum of s02 (its coordinate descent stalls at SNR 24-28 per root second against 75).  Here the
cubes keep their stock size but sit on rings of free radius, which is how a printed holder would
carry them.  Objective: single-frequency SNR per root second, 15 mm x 2 mm muscle window at 10 mm.

Run:  python run.py      (about 2.5 minutes on two threads)
Writes results.json next to this file.
"""
import os
import sys
import time

import numpy as np
import magpylib as magpy
from scipy import optimize
from scipy.spatial.transform import Rotation as R

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402
import magnets as mg    # noqa: E402
import stack as st      # noqa: E402

mm = 1e-3
A = 12.7 * mm
DEPTH = 10
coil = st.fig8(st.FIG8_FOOTPRINT[DEPTH])
T_LIST = np.geomspace(8e-6, 400e-6, 8)


def build(cfg, x):
    """cfg = (n1, n2, ring_layers, plug_layers); x = (R1, R2, plug recess, ring recess) in mm."""
    n1, n2, lr, lp = cfg
    r1, r2, dp, dr = [v * mm for v in x]
    parts = []
    for n, rad in ((n1, r1), (n2, r2)):
        for k in range(lr):
            for i in range(n):
                ph = 2 * np.pi * (i + 0.5 * (k % 2)) / n
                parts.append(magpy.magnet.Cuboid(polarization=(0, 0, mg.BR_N52), dimension=(A, A, A),
                                                 position=(rad * np.cos(ph), rad * np.sin(ph), -st.STANDOFF - dr - (k + 0.5) * A),
                                                 orientation=R.from_euler("z", ph)))
    for k in range(lp):
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                parts.append(magpy.magnet.Cuboid(polarization=(0, 0, mg.BR_N52), dimension=(A, A, A),
                                                 position=(sx * A, sy * A, -st.STANDOFF - dp - (k + 0.5) * A)))
    return magpy.Collection(*parts), len(parts)


def valid(cfg, x):
    n1, n2, lr, lp = cfg
    r1, r2, dp, dr = x
    if r1 < 9.0 + 9.0 + 1.0 or r2 < r1 + 13.5 or r2 > 50 or dp < 0 or dr < 0 or dp > 25 or dr > 15:
        return False
    for n, rad in ((n1, r1), (n2, r2)):
        if n and 2 * rad * np.sin(np.pi / n) < 13.2:          # chord between neighbours must clear a cube
            return False
    return True


def fom(cfg, x, lim, t_list=T_LIST):
    if not valid(cfg, x):
        return 0.0
    col, n = build(cfg, x)
    r = ss.sequence_optimum(ss.Probe(mg.b0_of(col), coil, "cube_barrel"), DEPTH * mm, "muscle", lim, t180_list=t_list)
    return r["snr_rt_s"]


if __name__ == "__main__":
    lim1 = ss.Limits(n_slices_max=1, eta_diff=1.3)
    t0 = time.time()
    out = []
    for cfg in ((10, 18, 2, 2), (12, 18, 2, 1), (12, 18, 2, 2), (10, 20, 2, 1), (8, 16, 2, 2), (10, 16, 2, 3)):
        n_c = 2 * cfg[2] * 0 + (cfg[0] + cfg[1]) * cfg[2] + 4 * cfg[3]
        if n_c > 65:
            continue
        best = None
        for x0 in ((26.0, 42.0, 3.0, 0.0), (22.0, 40.0, 6.0, 2.0), (30.0, 45.0, 1.0, 0.0)):
            if not valid(cfg, x0):
                continue
            res = optimize.minimize(lambda x: -fom(cfg, x, lim1), x0, method="Nelder-Mead",
                                    options=dict(maxfev=90, xatol=0.1, fatol=0.05, initial_simplex=None))
            if best is None or res.fun < best.fun:
                best = res
        if best is None:
            continue
        col, n = build(cfg, best.x)
        probe = ss.Probe(mg.b0_of(col), coil, "cube_barrel")
        r1 = ss.sequence_optimum(probe, DEPTH * mm, "muscle", lim1)
        r8 = ss.sequence_optimum(probe, DEPTH * mm, "muscle", ss.Limits(n_slices_max=8, eta_diff=1.3))
        row = dict(n_inner=cfg[0], n_outer=cfg[1], ring_layers=cfg[2], plug_layers=cfg[3], n_cubes=n, mass_kg=n * A**3 * mg.RHO,
                   r_inner_mm=float(best.x[0]), r_outer_mm=float(best.x[1]), plug_recess_mm=float(best.x[2]), ring_recess_mm=float(best.x[3]),
                   single=r1["snr_rt_s"], agile=r8["snr_rt_s"], b0_mT=r1["b0"] * 1e3, grad=r1["grad"], slice_mm=r1["slice_fwhm"] * 1e3,
                   t180_us=r1["t180"] * 1e6, p_peak=r1["p_peak"])
        out.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, f"t={time.time() - t0:.0f}s", flush=True)
        ss.dump_json(os.path.join(OUT, "results.json"), dict(depth_mm=DEPTH, cube_mm=12.7, rows=sorted(out, key=lambda q: -q["single"])))
