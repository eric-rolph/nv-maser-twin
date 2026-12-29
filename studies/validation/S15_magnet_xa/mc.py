"""Monte Carlo of magnet XA as built and commissioned (S15): one build, one chunk of builds, the chunk files.

Every build is a full rebuild of the 60 bars with their drawn errors: the field of the rigid bars is exact
(closed form), the polarisation that the recoil permeability induces is recomputed for the real bars by
iteration on coarse cell grids, and the difference between that coarse model and the fine model of the
nominal magnet is added as a fixed map (`defect`).  run.py checks this against a direct fine solve of single
builds.

The Monte Carlo is cut into chunks.  Every chunk has its own random stream (seed, tier, chunk, build), writes
its own file `mc/<tier>_<chunk>.json`, and is skipped when a valid file is already there, so a run that is
cut off costs one chunk.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import commission as cm
import numpy as np
import xalib as xa

HERE = Path(__file__).resolve().parent
MC_DIR = HERE / "mc"

# 1-sigma tolerances of the bars (the +- limits of the requirement are read as 2 sigma, as the magnet memo does):
# moment (relative), direction (degree), position and size (m).  Sources: maser_magnet.md section 4.2.
TIERS = {
    "selected": dict(moment=0.0025, direction_deg=0.2, position_m=0.02e-3),
    "specified": dict(moment=0.005, direction_deg=0.5, position_m=0.05e-3),
    "catalogue": dict(moment=0.02, direction_deg=1.0, position_m=0.10e-3),
}
TIER_ID = {"selected": 1, "specified": 2, "catalogue": 3}

# what is varied one at a time to find what breaks the procedure (name -> overrides of commission.DEFAULTS)
VARIANTS = {
    "map_noise_1uT": dict(map_noise=1e-6),
    "map_noise_2uT": dict(map_noise=2e-6),
    "map_noise_5uT": dict(map_noise=5e-6),
    "map_position_100um": dict(map_position=100e-6),
    "map_position_200um": dict(map_position=200e-6),
    "frame_offset_100um": dict(frame_offset=100e-6),
    "frame_offset_300um": dict(frame_offset=300e-6),
    "cube_moment_0": dict(cube_moment=0.0),
    "cube_moment_20pct": dict(cube_moment=0.20),
    "cube_moment_30pct": dict(cube_moment=0.30),
    "passes_1": dict(passes=1),
    "passes_2": dict(passes=2),
    "cube_moment_20pct_passes_2": dict(cube_moment=0.20, passes=2),
    "cube_price_0p5uT": dict(cube_price=0.5e-6),
    "width_noise_1pct": dict(width_noise=0.01),
    "width_noise_5pct": dict(width_noise=0.05),
    "width_noise_10pct": dict(width_noise=0.10),
    "coils_only": dict(use_tray=False),
    "drift_1x": dict(drift_scale=1.0, reshim_after_drift=True),
    "drift_3x": dict(drift_scale=3.0, reshim_after_drift=True),
    "drift_10x": dict(drift_scale=10.0, reshim_after_drift=True),
}


def tolerances(b, tier: str, assembly: dict) -> dict:
    t = TIERS[tier]
    return dict(moment=t["moment"], direction_rad=math.radians(t["direction_deg"]), position_m=t["position_m"],
                size_m=assembly["size_m"], pocket_angle_rad=assembly["pocket_angle_rad"], axis_tilt_rad=t["position_m"] / b["mag_bar_m"][2],
                gap_m=assembly["gap_m"], reg_tilt_rad=b["mag_registration_tilt_max_rad"] / 2, reg_offset_m=b["mag_registration_offset_max_m"] / 2,
                reg_twist_rad=assembly["reg_twist_rad"])


class Solution:
    """The best model of one magnet: first order of the induced polarisation on the cell grid `fine`, all
    higher orders on the grid `high` (they are 5 to 10 % of the first order and smooth)."""

    def __init__(self, bars, chi, fine, high, tol=1e-6, max_orders=14, high_solution=None):
        self.bars, self.chi = bars, tuple(chi)
        self.fine_cells, t = xa.induced(bars, fine, chi, orders=1)
        self.fine_first = t[0]
        self.high_cells, self.high_terms = high_solution or xa.induced(bars, high, chi, orders=max_orders, tol=tol)

    def field(self, pts):
        out = self.bars.field(pts) + xa.cells_field(pts, self.bars, self.fine_cells, self.fine_first)
        if len(self.high_terms) > 1:
            out += xa.cells_field(pts, self.bars, self.high_cells, sum(self.high_terms[1:]))
        return out

    def h_parallel(self):
        """Field along the easy axis in the cells of the grid `high` (A/m), all orders."""
        return sum(self.high_terms)[:, 0] / (xa.MU0 * self.chi[0])


class Magnet:
    """The model of the magnet used for every build."""

    def __init__(self, b, su: cm.Setup, chi, coarse=(4, 6), high=(2, 3), outer_rotation=0.0, radii=None, gap=None, modulation=0.0, pol=None):
        self.b, self.su, self.chi, self.coarse, self.high = b, su, tuple(chi), tuple(coarse), tuple(high)
        self.nominal = xa.xa_bars(b["mag_bar_m"], b["mag_layer_bars_per_half_stack_count"], radii or b["mag_layer_radii_m"],
                                  b["mag_axial_gap_m"] if gap is None else gap, pol or b["mag_remanence_design_T"],
                                  outer_rotation=outer_rotation, modulation=modulation)
        self.defect = np.zeros((len(su.points), 3))

    def model_field(self, bars, pts, tol=1e-5):
        """What is solved for every build: rigid bars, the first order of the induced polarisation on the grid
        `coarse`, and its higher orders (iterated until a term is below tol) on the grid `high`."""
        cells, terms = xa.induced(bars, self.coarse, self.chi, orders=1)
        out = bars.field(pts) + xa.cells_field(pts, bars, cells, terms[0])
        cells, terms = xa.induced(bars, self.high, self.chi, orders=14, tol=tol)
        if len(terms) > 1:
            out += xa.cells_field(pts, bars, cells, sum(terms[1:]))
        return out

    def set_defect(self, fine, high, cache: Path | None = None, solution: Solution | None = None):
        """defect = best model - per-build model of the nominal magnet at the points of the set-up."""
        key = hashlib.sha256(json.dumps([self.nominal.cen.round(12).tolist(), self.nominal.rot.round(12).tolist(), self.nominal.jloc.tolist(),
                                         self.chi, self.coarse, self.high, list(fine), list(high), self.su.points.round(12).tolist()]).encode()).hexdigest()[:16]
        f = cache / f"defect_{key}.npy" if cache else None
        if f is not None and f.exists():
            self.defect = np.load(f)
            return
        pts = self.su.points
        sol = solution or Solution(self.nominal, self.chi, fine, high)
        self.defect = sol.field(pts) - self.model_field(self.nominal, pts)
        if f is not None:
            cache.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, self.defect)
            os.replace(tmp, f)

    def build_field(self, bars):
        """True field of one build at the points of the set-up: (slab (P, 3), map (M, 3), gradient (M, 3, 3))."""
        su = self.su
        full = self.model_field(bars, su.points) + self.defect
        b_slab = full[:su.n_slab]
        m = full[su.n_slab:].reshape(7, su.n_map, 3)
        grad = np.stack([(m[1 + 2 * i] - m[2 + 2 * i]) / (2 * su.fd) for i in range(3)], axis=2)        # [m, component, axis]
        return b_slab, m[0], grad

    def drift_maps(self, bars):
        """Change of the field on the slab when the upper half-stack moves by the stability limits of
        REQ-MAG-007: tilt about x, tilt about y, offset along x, offset along y (rigid bars; the induced part
        changes by a few per cent of this)."""
        b, su = self.b, self.su
        base = bars.field(su.slab)
        t, d = b["mag_registration_stability_rad"], b["mag_registration_stability_m"]
        out = []
        for rot, shift in ((xa.rot_small(t, 0, 0), (0, 0, 0)), (xa.rot_small(0, t, 0), (0, 0, 0)), (np.eye(3), (d, 0, 0)), (np.eye(3), (0, d, 0))):
            out.append(bars.moved(bars.top, rot, np.zeros(3), np.array(shift, float)).field(su.slab) - base)
        return out


def one_build(mag: Magnet, tol: dict, seed_key, variants: bool, keep_fields: bool):
    rng = np.random.default_rng(list(seed_key) + [0])
    bars, reg = xa.as_built(mag.nominal, rng, tol)
    b_slab, b_map, g_map = mag.build_field(bars)
    su = mag.su
    mean = b_slab.mean(axis=0)
    rec = dict(registration=reg, b0_T=float(np.linalg.norm(mean)),
               direction_error_deg=float(np.degrees(np.arccos(np.clip(mean @ su.e_b0 / np.linalg.norm(mean), -1, 1)))))
    dm = mag.drift_maps(bars)
    ang = rng.uniform(0.0, 2 * math.pi, 2)
    drift = math.cos(ang[0]) * dm[0] + math.sin(ang[0]) * dm[1] + math.cos(ang[1]) * dm[2] + math.sin(ang[1]) * dm[3]
    rec["drift_alone_T"] = cm.spread(b_slab + drift) - cm.spread(b_slab)
    base = cm.commission(su, b_slab, b_map, g_map, np.random.default_rng(list(seed_key) + [1]), drift=drift, drift_scale=1.0)
    fields = base.pop("fields")
    rec["base"] = base
    if variants:
        rec["variants"] = {}
        for vi, (name, ov) in enumerate(VARIANTS.items()):
            r = cm.commission(su, b_slab, b_map, g_map, np.random.default_rng(list(seed_key) + [2 + vi]), drift=drift, **ov)
            r.pop("fields")
            rec["variants"][name] = {k: r[k] for k in ("after_pass", "after_tray", "final", "cubes", "coil_power", "after_drift", "after_drift_reshim") if k in r}
    return rec, (fields if keep_fields else None)


def chunk_path(tag: str, tier: str, chunk: int) -> Path:
    return MC_DIR / f"{tag}_{tier}_{chunk:03d}.json"


def run_chunk(mag: Magnet, tag: str, tier: str, chunk: int, n: int, seed: int, signature: str, assembly: dict, variants=False, keep_fields=0):
    """Runs one chunk unless its file exists with the same signature.  Returns the path."""
    path = chunk_path(tag, tier, chunk)
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("signature") == signature and len(d["builds"]) == n:
                if os.environ.get("NVCLOUD") == "1":          # the cloud runner returns files whose time stamp changed
                    os.utime(path)
                    npz = path.with_suffix(".npz")
                    if npz.exists():
                        os.utime(npz)
                return path
        except (ValueError, KeyError):
            pass
    t0 = time.time()
    tol = tolerances(mag.b, tier, assembly)
    builds, kept = [], []
    for i in range(n):
        rec, fields = one_build(mag, tol, [seed, TIER_ID[tier], chunk, i], variants, i < keep_fields)
        builds.append(rec)
        if fields is not None:
            kept.append(np.stack([fields[k] for k in ("as_built", "after_tray", "final")]))
    MC_DIR.mkdir(exist_ok=True)
    if kept:                                   # field maps of the first builds for S16: mean of the as-built map plus deviations in single precision
        kept = np.array(kept)
        mean = kept[:, 0].mean(axis=1)
        np.savez_compressed(path.with_suffix(".npz"), mean=mean, deviation=(kept - mean[:, None, None, :]).astype(np.float32),
                            stages=np.array(["as_built", "after_tray", "final"]), points=mag.su.slab, plate=mag.su.plate, e_b0=mag.su.e_b0)
    doc = dict(signature=signature, tag=tag, tier=tier, chunk=chunk, seed=seed, builds=builds,
               machine="colab" if os.environ.get("NVCLOUD") == "1" else "local", seconds=round(time.time() - t0, 1),
               versions=dict(python=platform.python_version(), numpy=np.__version__))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=0) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def load_chunks(tag: str, tier: str, chunks, signature: str):
    """Builds of the chunks that exist with the right signature, and the list of the chunks found."""
    builds, found, seconds, machines = [], [], 0.0, set()
    for c in chunks:
        p = chunk_path(tag, tier, c)
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("signature") != signature:
            continue
        builds += d["builds"]
        found.append(c)
        seconds += d["seconds"]
        machines.add(d["machine"])
    return builds, found, seconds, sorted(machines)
