"""s08 - one magnet for all depths: families optimised for the geometric mean of the SNR per root
second at 5, 10, 15 and 20 mm (15 mm x 2 mm muscle window at each depth), 1.0 kg, standard stack,
one universal coil per field direction (spiral r_out 18 mm for B0 parallel to the skin, figure-8 with
24 mm footprint for B0 perpendicular).  Scenarios: frequency-agile (8 slices) and single-frequency.

Run:  python run.py [--quick] [--procs N] [--mass 1.0]
      full size about 30 minutes on 4 processes (rented machine); --quick about 1.5 minutes.
Writes results.json (results_quick.json for --quick) next to this file, after every finished task.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy import optimize

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402
import magnets as mg    # noqa: E402
import stack as st      # noqa: E402
from families import FAMILIES, decode      # noqa: E402

mm = 1e-3
DEPTHS = (5, 10, 15, 20)
T_LIST = np.geomspace(6e-6, 600e-6, 9)
_COIL = {}


def coil(kind):
    if kind not in _COIL:
        _COIL[kind] = st.spiral(st.UNIVERSAL_R_OUT) if kind == "spiral" else st.fig8(24 * mm)
    return _COIL[kind]


def per_depth(family, x, lim, mass, t_list=T_LIST):
    built = decode(family, x, mass)
    if built is None:
        return None
    col, m, info = built
    probe = ss.Probe(mg.b0_of(col), coil(FAMILIES[family][1]), family)
    return [ss.sequence_optimum(probe, d * mm, "muscle", lim, t180_list=t_list) for d in DEPTHS], col, info


def optimise(task):
    family, scen, mass, quick, seed = task
    lim = ss.Limits(n_slices_max=8 if scen == "agile" else 1)
    bounds = FAMILIES[family][0]
    t0 = time.time()
    n_eval = [0]

    def obj(x):
        n_eval[0] += 1
        try:
            out = per_depth(family, x, lim, mass)
        except Exception:
            return 0.0
        if out is None:
            return 0.0
        v = np.array([max(r["snr_rt_s"], 1e-6) for r in out[0]])
        return -float(np.exp(np.mean(np.log(v))))

    de = optimize.differential_evolution(obj, bounds, popsize=3 if quick else 6, maxiter=1 if quick else 25, tol=0.01,
                                         mutation=(0.5, 1.0), recombination=0.7, seed=seed, polish=False, init="sobol")
    nm = optimize.minimize(obj, de.x, method="Nelder-Mead", options=dict(maxfev=15 if quick else 120, xatol=0.05, fatol=1e-3))
    x = nm.x if nm.fun < de.fun else de.x
    x = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
    rs, col, info = per_depth(family, x, lim, mass, t_list=None)
    f = mg.b0_of(col)
    keep = ("b0", "f0", "grad", "b1p_per_a", "R_total", "Q", "snr_rt_s", "t180", "t_acq", "te", "n_echo", "tr", "n_slices",
            "snr_echo", "snr_train", "p_peak", "p_avg", "slice_fwhm")
    depth_rows = {}
    for d, r in zip(DEPTHS, rs):
        row = {k: r.get(k) for k in keep}
        for rho in (5, 10):
            for ax, p in (("x", [rho * mm, 0, d * mm]), ("y", [0, rho * mm, d * mm])):
                row[f"dB_{ax}{rho}mm_kHz"] = float(ss.GAMMA_BAR * (np.linalg.norm(f(np.array([p]))) - r["b0"]) / 1e3)
        depth_rows[d] = row
    gm = float(np.exp(np.mean(np.log([max(r["snr_rt_s"], 1e-6) for r in rs]))))
    return dict(family=family, scenario=scen, x=[float(v) for v in x], geometry=info, geo_mean=gm, n_eval=n_eval[0],
                runtime_s=time.time() - t0, depths=depth_rows, dipole_moment_Am2=float(np.linalg.norm(mg.dipole_moment(col))))


if __name__ == "__main__":
    import multiprocessing as mp
    quick = "--quick" in sys.argv
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    mass = float(sys.argv[sys.argv.index("--mass") + 1]) if "--mass" in sys.argv else 1.0
    fams = ["barrel", "block_x"] if quick else ["barrel", "u_halbach", "three_block", "block_x", "bar_z"]
    scens = ["agile"] if quick else ["agile", "single"]
    tasks = [(f, s, mass, quick, 11) for s in scens for f in fams]
    ss.cpmg_table()
    t0 = time.time()
    res = []
    name = "results_quick.json" if quick else "results.json"
    with mp.Pool(procs) as pool:
        for r in pool.imap_unordered(optimise, tasks):
            res.append(r)
            print(f"[{len(res)}/{len(tasks)}] {r['family']:12s} {r['scenario']:6s} geo-mean {r['geo_mean']:6.2f} | "
                  + "  ".join(f"{d}mm: {v['snr_rt_s']:6.2f} ({v['b0'] * 1e3:.0f} mT, {v['grad']:.2f} T/m)" for d, v in r["depths"].items())
                  + f" | evals {r['n_eval']} t={time.time() - t0:.0f}s", flush=True)
            ss.dump_json(os.path.join(OUT, name), dict(mass_kg=mass, depths_mm=DEPTHS, coils="spiral r_out 18 mm / figure-8 footprint 24 mm",
                                                       results=sorted(res, key=lambda q: (q["scenario"], -q["geo_mean"])),
                                                       runtime_s=time.time() - t0))
    print("total runtime", round(time.time() - t0, 1), "s")
