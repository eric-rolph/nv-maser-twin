"""s07 - magnets built from stock half-inch N52 cubes: discrete topology optimisation.

An 8 x 8 x 3 lattice of 12.7 mm cubes (101.6 x 101.6 x 38.1 mm) under the standard stack.  Each
symmetry-unique cell is empty or holds one cube with one of four polarisations.  Two symmetry classes:
  axial       B0 along z on the axis (barrel-like).  Cells: +z, -z, radial-out, radial-in.  D4 symmetry,
              figure-8 coil.
  transverse  B0 along x on the axis (Halbach-like).  Cells: +x, -x (even in x), up-right/down-left
              z pattern (odd in x: +z at x>0 mirrored to -z at x<0, or the reverse).  D2 symmetry, spiral coil.
Mass limit: at most 64 cubes (0.98 kg at 7.5 g/cm3).
Objective: sslib.sequence_optimum, SNR per root second from the 15 mm x 2 mm muscle window at the
design depth, single-frequency scenario (one slice).  Search: coordinate descent over the unique
cells from several starts (one barrel-like or Halbach-like seed, the rest random).

Run:  python run.py [--quick] [--procs N] [--depth 10] [--cubes 64] [--seeds 6]
      six seeds: about 15 minutes on 4 processes (rented machine); --seeds 1: about 4 minutes on 2; --quick about 1 minute.
Writes results.json (results_quick.json for --quick) next to this file.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import magpylib as magpy

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402
import magnets as mg    # noqa: E402
import stack as st      # noqa: E402

mm = 1e-3
A = 12.7 * mm
NQ, NZ = 4, 3                  # quadrant cells per axis, layers
BR = mg.BR_N52


def cells(cls):
    """Unique cells and, for each of the two base orientations, the list of (position, direction) copies."""
    out = []
    for k in range(NZ):
        z = -st.STANDOFF - (k + 0.5) * A
        for i in range(NQ):
            for j in range(NQ):
                if cls == "axial" and j > i:
                    continue
                x, y = (i + 0.5) * A, (j + 0.5) * A
                pos = set()
                for sx in (1, -1):
                    for sy in (1, -1):
                        pos.add((sx * x, sy * y))
                        if cls == "axial":
                            pos.add((sx * y, sy * x))
                pos = sorted(pos)
                if cls == "axial":
                    o1 = [((px, py, z), (0, 0, 1.0)) for px, py in pos]                      # +z
                    o2 = None if i == j else [((px, py, z), (np.sign(px), 0, 0) if abs(px) > abs(py) else (0, np.sign(py), 0))
                                              for px, py in pos]                               # radial out
                else:
                    o1 = [((px, py, z), (1.0, 0, 0)) for px, py in pos]                      # +x everywhere
                    o2 = [((px, py, z), (0, 0, float(np.sign(px)))) for px, py in pos]       # +z at x>0, -z at x<0
                out.append(dict(i=i, j=j, k=k, mult=len(pos), o=[o1, o2]))
    return out


class LatticeField:
    """B0 of a lattice state by superposition of precomputed unit fields (cached per point set)."""

    def __init__(self, cls):
        self.cells = cells(cls)
        self.cache = {}

    def basis(self, pts):
        key = (len(pts), round(float(pts[0, 0]), 9), round(float(pts[-1, 2]), 9))
        if key not in self.cache:
            arr = np.zeros((len(self.cells), 2, len(pts), 3))
            for u, c in enumerate(self.cells):
                for o in range(2):
                    if c["o"][o] is None:
                        continue
                    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=tuple(BR * np.array(d)), dimension=(A, A, A), position=p)
                                             for p, d in c["o"][o]])
                    arr[u, o] = col.getB(pts)
            self.cache[key] = arr
        return self.cache[key]

    def b0_func(self, state):
        """state[u] in {0: empty, 1: +o1, 2: -o1, 3: +o2, 4: -o2}."""
        coef = np.zeros((len(self.cells), 2))
        for u, s in enumerate(state):
            if s in (1, 2):
                coef[u, 0] = 1.0 if s == 1 else -1.0
            elif s in (3, 4):
                coef[u, 1] = 1.0 if s == 3 else -1.0
        return lambda pts: np.tensordot(coef, self.basis(np.asarray(pts, float)), axes=([0, 1], [0, 1]))

    def n_cubes(self, state):
        return int(sum(c["mult"] for c, s in zip(self.cells, state) if s))

    def cube_list(self, state):
        out = []
        for c, s in zip(self.cells, state):
            if not s:
                continue
            sign = 1.0 if s in (1, 3) else -1.0
            for p, d in c["o"][0 if s in (1, 2) else 1]:
                out.append(dict(pos_mm=[round(v / mm, 3) for v in p], pol=[float(sign * v) for v in d]))
        return out


def seed_state(lf, cls, max_cubes):
    """A simple physically motivated start: a ring of +z with a central plug (axial) or up / left / down (transverse)."""
    st_ = []
    for c in lf.cells:
        i, j, k = c["i"], c["j"], c["k"]
        r = np.hypot(i + 0.5, j + 0.5)
        if cls == "axial":
            s = 1 if (k < 2 and (r < 1.0 or 2.4 < r < 4.1)) else 0
        else:
            s = (2 if i <= 1 else 3) if k < 2 and j <= 2 else 0       # -x in the centre, +z / -z at the sides
        st_.append(s)
    while lf.n_cubes(st_) > max_cubes:
        idx = [u for u, s in enumerate(st_) if s]
        st_[idx[-1]] = 0
    return st_


def search(task):
    cls, depth_mm, max_cubes, seed, quick = task
    rng = np.random.default_rng(seed)
    lf = LatticeField(cls)
    coil = st.fig8(st.FIG8_FOOTPRINT[depth_mm]) if cls == "axial" else st.spiral(st.SPIRAL_R_OUT[depth_mm])
    lim = ss.Limits(n_slices_max=1)
    t_list = np.geomspace(8e-6, 400e-6, 8)
    n_eval = [0]

    def fom(state):
        n_eval[0] += 1
        if lf.n_cubes(state) == 0:
            return 0.0
        try:
            r = ss.sequence_optimum(ss.Probe(lf.b0_func(state), coil, cls), depth_mm * mm, "muscle", lim, t180_list=t_list)
        except Exception:
            return 0.0
        return r["snr_rt_s"]

    if seed == 0:
        state = seed_state(lf, cls, max_cubes)
    else:
        state = [0] * len(lf.cells)
        order = rng.permutation(len(lf.cells))
        for u in order:
            opts = [1, 2] + ([3, 4] if lf.cells[u]["o"][1] is not None else [])
            if lf.n_cubes(state) + lf.cells[u]["mult"] <= max_cubes and rng.random() < 0.45:
                state[u] = int(rng.choice(opts))
    best = fom(state)
    t0 = time.time()
    for sweep in range(2 if quick else 14):
        improved = False
        for u in rng.permutation(len(lf.cells)):
            opts = [0, 1, 2] + ([3, 4] if lf.cells[u]["o"][1] is not None else [])
            cur = state[u]
            cand_best, cand_state = best, cur
            for s in opts:
                if s == cur:
                    continue
                trial = list(state)
                trial[u] = s
                if lf.n_cubes(trial) > max_cubes:
                    continue
                v = fom(trial)
                if v > cand_best * 1.0005:
                    cand_best, cand_state = v, s
            if cand_state != cur:
                state[u] = cand_state
                best = cand_best
                improved = True
        # swap moves: move a cube from an occupied cell to an empty one (keeps the count)
        occ = [u for u, s in enumerate(state) if s]
        emp = [u for u, s in enumerate(state) if not s]
        for _ in range(0 if quick else 25):
            if not occ or not emp:
                break
            a, b = int(rng.choice(occ)), int(rng.choice(emp))
            trial = list(state)
            opts = [1, 2] + ([3, 4] if lf.cells[b]["o"][1] is not None else [])
            trial[a], trial[b] = 0, int(rng.choice(opts))
            if lf.n_cubes(trial) > max_cubes:
                continue
            v = fom(trial)
            if v > best * 1.0005:
                state, best, improved = trial, v, True
                occ = [u for u, s in enumerate(state) if s]
                emp = [u for u, s in enumerate(state) if not s]
        print(f"   {cls} seed {seed} sweep {sweep} fom {best:.2f} cubes {lf.n_cubes(state)} evals {n_eval[0]} t {time.time() - t0:.0f}s", flush=True)
        if not improved:
            break
    probe = ss.Probe(lf.b0_func(state), coil, cls)
    r1 = ss.sequence_optimum(probe, depth_mm * mm, "muscle", ss.Limits(n_slices_max=1))
    r8 = ss.sequence_optimum(probe, depth_mm * mm, "muscle", ss.Limits(n_slices_max=8))
    keep = ("b0", "f0", "grad", "b1p_per_a", "R_total", "Q", "snr_rt_s", "t180", "t_acq", "te", "n_echo", "tr", "n_slices",
            "snr_echo", "snr_train", "p_peak", "p_avg", "slice_fwhm")
    layers = []
    for k in range(NZ):
        grid = [["." for _ in range(NQ)] for _ in range(NQ)]
        for c, s in zip(lf.cells, state):
            if c["k"] == k:
                grid[c["j"]][c["i"]] = ".+-or"[s] if cls == "axial" else ".><ud"[s]
        layers.append(["".join(row) for row in grid])
    return dict(cls=cls, depth_mm=depth_mm, seed=seed, state=[int(s) for s in state], n_cubes=lf.n_cubes(state),
                mass_kg=lf.n_cubes(state) * A**3 * mg.RHO, n_eval=n_eval[0], layers_quadrant=layers,
                single={k: r1[k] for k in keep}, agile={k: r8[k] for k in keep}, cubes=lf.cube_list(state))


if __name__ == "__main__":
    import multiprocessing as mp
    quick = "--quick" in sys.argv
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    depth = int(sys.argv[sys.argv.index("--depth") + 1]) if "--depth" in sys.argv else 10
    cubes = int(sys.argv[sys.argv.index("--cubes") + 1]) if "--cubes" in sys.argv else 64
    seeds = [0, 1] if quick else list(range(int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 6))
    tasks = [(cls, depth, cubes, s, quick) for s in seeds for cls in ("axial", "transverse")]
    ss.cpmg_table()
    t0 = time.time()
    res = []
    with mp.Pool(procs) as pool:
        for r in pool.imap_unordered(search, tasks):
            res.append(r)
            print(f"[{len(res)}/{len(tasks)}] {r['cls']:10s} seed {r['seed']} cubes {r['n_cubes']} single {r['single']['snr_rt_s']:.2f} "
                  f"agile {r['agile']['snr_rt_s']:.2f} B0 {r['single']['b0'] * 1e3:.1f} mT G {r['single']['grad']:.2f} T/m t={time.time() - t0:.0f}s", flush=True)
            name = "results_quick.json" if quick else "results.json"
            ss.dump_json(os.path.join(OUT, name), dict(depth_mm=depth, max_cubes=cubes, cube_mm=A / mm, standoff_mm=st.STANDOFF / mm,
                                                       legend="axial: + / - = +z / -z, o / r = radial out / in; transverse: > / < = +x / -x, "
                                                              "u / d = (+z at x>0, -z at x<0) / reverse; rows are y, columns x, one quadrant, layer 0 on top",
                                                       results=sorted(res, key=lambda q: -q["single"]["snr_rt_s"]), runtime_s=time.time() - t0))
    best = {c: max([r for r in res if r["cls"] == c], key=lambda q: q["single"]["snr_rt_s"]) for c in ("axial", "transverse")}
    for c, b in best.items():
        print(c, "best single", round(b["single"]["snr_rt_s"], 2), "agile", round(b["agile"]["snr_rt_s"], 2), "cubes", b["n_cubes"])
        for k, lay in enumerate(b["layers_quadrant"]):
            print("  layer", k, lay)
    print("total runtime", round(time.time() - t0, 1), "s")
