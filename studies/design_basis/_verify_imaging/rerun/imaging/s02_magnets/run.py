"""s02 - single-sided magnet families optimised for SNR per unit time under a mass limit.

For each family (bar_z, block_x, u_halbach, three_block, barrel), each depth (5, 10, 15, 20 mm from
the skin) and two operating scenarios (frequency-agile: up to 8 interleaved slices in the 2 mm
window; single-frequency: 1 slice), maximise sslib.sequence_optimum (SNR per root second from a
15 mm diameter x 2 mm muscle window) over the block geometry at fixed NdFeB mass, with the standard
stack (6.0 mm from skin to magnet face) and the depth-matched coil of s03.

Run:  python run.py [--quick] [--procs N] [--mass 1.0] [--families a,b] [--scens agile,single]
      full size: about 25 minutes on 4 processes (sent to the rented machine); --quick: about 1 minute.
Writes results.json (and results_quick.json for --quick) next to this file.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                     # one thread per worker process; --procs sets the parallelism

import numpy as np
from scipy import optimize

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402
import magnets as mg    # noqa: E402
import stack as st      # noqa: E402

from families import FAMILIES, decode, coil_for      # noqa: E402

mm = 1e-3


def evaluate(family, x, depth_mm, lim, mass, tissue="muscle"):
    built = decode(family, x, mass)
    if built is None:
        return None
    col, m, info = built
    probe = ss.Probe(mg.b0_of(col), coil_for(FAMILIES[family][1], depth_mm), family)
    r = ss.sequence_optimum(probe, depth_mm * mm, tissue, lim)
    r["mass_kg"] = m
    r["geometry"] = info
    return r, col


def describe(col, r, depth_mm):
    """Lateral flatness and stray field of an optimised magnet."""
    d = depth_mm * mm
    f = mg.b0_of(col)
    b0c = r["b0"]
    lat = {}
    for rho in (5, 10):
        px = np.linalg.norm(f(np.array([[rho * mm, 0, d]])), axis=1)[0]
        py = np.linalg.norm(f(np.array([[0, rho * mm, d]])), axis=1)[0]
        lat[f"dB_x{rho}mm_kHz"] = float(ss.GAMMA_BAR * (px - b0c) / 1e3)
        lat[f"dB_y{rho}mm_kHz"] = float(ss.GAMMA_BAR * (py - b0c) / 1e3)
    mom = float(np.linalg.norm(mg.dipole_moment(col)))
    lat["dipole_moment_Am2"] = mom
    lat["r_0p5mT_dipole_axis_m"] = float((ss.MU0 * mom / (2 * np.pi * 0.5e-3)) ** (1 / 3)) if mom > 0 else 0.0
    return lat


def optimise(task):
    family, depth_mm, scen, mass, quick, seed = task
    lim = ss.Limits(n_slices_max=8 if scen == "agile" else 1)
    bounds = FAMILIES[family][0]
    t0 = time.time()
    n_eval = [0]

    def obj(x):
        n_eval[0] += 1
        try:
            out = evaluate(family, x, depth_mm, lim, mass)
        except Exception:
            return 0.0
        return 0.0 if out is None else -out[0]["snr_rt_s"]

    de = optimize.differential_evolution(obj, bounds, popsize=4 if quick else 8, maxiter=2 if quick else 30, tol=0.01,
                                         mutation=(0.5, 1.0), recombination=0.7, seed=seed, polish=False, init="sobol")
    nm = optimize.minimize(obj, de.x, method="Nelder-Mead", options=dict(maxfev=30 if quick else 200, xatol=0.05, fatol=1e-3))
    x = nm.x if nm.fun < de.fun else de.x
    x = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
    out = evaluate(family, x, depth_mm, lim, mass)
    if out is None:
        return dict(family=family, depth_mm=depth_mm, scenario=scen, feasible=False, n_eval=n_eval[0])
    r, col = out
    other = ss.Limits(n_slices_max=1 if scen == "agile" else 8)
    r_other = evaluate(family, x, depth_mm, other, mass)[0]
    keep = ("b0", "f0", "grad", "b1p_per_a", "R_total", "R_body", "Q", "t1", "t_dead", "snr_rt_s", "t180", "t_acq", "te",
            "n_echo", "tr", "n_slices", "snr_echo", "snr_train", "p_peak", "i_peak", "p_avg", "r2eff", "slice_fwhm", "mass_kg")
    res = dict(family=family, depth_mm=depth_mm, scenario=scen, feasible=True, x=[float(v) for v in x],
               geometry=r["geometry"], n_eval=n_eval[0], runtime_s=time.time() - t0,
               snr_rt_s_other_scenario=r_other["snr_rt_s"], **{k: r[k] for k in keep if k in r})
    res.update(describe(col, r, depth_mm))
    return res


if __name__ == "__main__":
    import multiprocessing as mp
    quick = "--quick" in sys.argv
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    mass = float(sys.argv[sys.argv.index("--mass") + 1]) if "--mass" in sys.argv else 1.0
    fams = sys.argv[sys.argv.index("--families") + 1].split(",") if "--families" in sys.argv else list(FAMILIES)
    depths = [10, 20] if quick else [5, 10, 15, 20]
    scens = ["agile"] if quick else ["agile", "single"]
    if "--scens" in sys.argv:
        scens = sys.argv[sys.argv.index("--scens") + 1].split(",")
    tasks = [(f, d, s, mass, quick, 7) for s in scens for d in depths for f in fams]
    # warm the CPMG table and coil caches in the parent (forked workers inherit them on Linux)
    ss.cpmg_table()
    t0 = time.time()
    results = []
    with mp.Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(optimise, tasks)):
            results.append(r)
            msg = f"[{i + 1}/{len(tasks)}] {r['family']:12s} d={r['depth_mm']:2d} {r['scenario']:6s}"
            if r.get("feasible"):
                msg += (f" SNR/rt(s)={r['snr_rt_s']:7.2f} B0={r['b0'] * 1e3:6.1f} mT G={r['grad']:6.2f} T/m"
                        f" slice={r['slice_fwhm'] * 1e3:.3f} mm evals={r['n_eval']} t={time.time() - t0:.0f}s")
            print(msg, flush=True)
    results.sort(key=lambda r: (r["scenario"], r["depth_mm"], r["family"]))
    name = "results_quick.json" if quick else ("results.json" if abs(mass - 1.0) < 1e-9 else f"results_mass{mass:.2f}.json")
    ss.dump_json(os.path.join(OUT, name), dict(mass_kg=mass, standoff_mm=st.STANDOFF / mm, window="15 mm dia x 2 mm, muscle",
                                               limits=ss.Limits().__dict__, results=results, runtime_s=time.time() - t0))
    print("total runtime", round(time.time() - t0, 1), "s")
