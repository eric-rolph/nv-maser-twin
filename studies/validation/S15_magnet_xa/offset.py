"""The diamond off the frame of the probe map (S15): what a placement error of the installed diamond costs.

The empty-bore map, the harmonic fit and the tray are made for the place where the diamond is meant to sit.
Here the true field is taken at the voxels of a diamond that sits somewhere else, while everything the
operator works with (the prediction of the fit over the diamond, the catalogue model of the tray, the
curvature assumed for the coil modes) stays that of the nominal place.  The coil modes act on the diamond
where it really is.

The builds are the first builds of the Monte Carlo chunk A_specified_000, with the same random streams for
the bars and for the commissioning, so every offset is paired with the baseline of the same build, and the
offset "none" must reproduce that chunk.
"""
from __future__ import annotations

import copy
import os
import platform
import time

import commission as cm
import mc
import numpy as np
import xalib as xa

# name -> displacement of the diamond from the origin of the map (m): x along B0, z along the bore
OFFSETS = {
    "none": (0.0, 0.0, 0.0),
    "0.2 mm along B0": (0.2e-3, 0.0, 0.0),
    "0.5 mm along B0": (0.5e-3, 0.0, 0.0),
    "0.5 mm along the bore": (0.0, 0.0, 0.5e-3),
}
KEEP = ("as_built", "after_tray", "final", "ideal_coils", "cubes", "coil_power")


def shifted_setup(su0: cm.Setup, offset) -> cm.Setup:
    """The set-up with the diamond displaced: truth and coil response at the real voxels, the operator's
    quantities (h_slab, tray_model, sk) unchanged."""
    su = copy.copy(su0)
    su.slab = su0.slab + np.asarray(offset, float)
    resp = np.stack([cm.loop_field(su.slab, cc, nn, rr, turns=su0.coil["turns"]) for cc, nn, rr in su0.loops])
    su.mode_resp = np.einsum("lk,lpc->kpc", su0.weights, resp)
    return su


class Offsets:
    """One field solve per build at the voxels of all displaced diamonds and at the map points."""

    def __init__(self, mag: mc.Magnet, solution: mc.Solution, offsets: dict):
        self.mag, self.su0, self.names = mag, mag.su, list(offsets)
        self.setups = [shifted_setup(mag.su, o) for o in offsets.values()]
        self.pts = np.vstack([s.slab for s in self.setups] + [mag.su.map_fd])
        self.defect = solution.field(self.pts) - mag.model_field(mag.nominal, self.pts)       # as Magnet.set_defect, at these points

    def build(self, bars):
        su0, n = self.su0, self.su0.n_slab
        full = self.mag.model_field(bars, self.pts) + self.defect
        slabs = [full[i * n:(i + 1) * n] for i in range(len(self.setups))]
        m = full[len(self.setups) * n:].reshape(7, su0.n_map, 3)
        grad = np.stack([(m[1 + 2 * i] - m[2 + 2 * i]) / (2 * su0.fd) for i in range(3)], axis=2)
        return slabs, m[0], grad


def run(mag: mc.Magnet, solution: mc.Solution, offsets: dict, tol: dict, seed: int, n: int, signature: str) -> dict:
    """n paired builds of tier specified (random streams of chunk 0) through the commissioning, once per offset."""
    t0 = time.time()
    study = Offsets(mag, solution, offsets)
    builds = []
    for i in range(n):
        key = [seed, mc.TIER_ID["specified"], 0, i]
        bars, _ = xa.as_built(mag.nominal, np.random.default_rng(key + [0]), tol)
        slabs, b_map, g_map = study.build(bars)
        row = {}
        for name, su, b_slab in zip(study.names, study.setups, slabs):
            r = cm.commission(su, b_slab, b_map, g_map, np.random.default_rng(key + [1]))
            row[name] = {k: r[k] for k in KEEP}
        builds.append(row)
    return dict(signature=signature, offsets_m={k: list(v) for k, v in offsets.items()}, builds=builds,
                machine="colab" if os.environ.get("NVCLOUD") == "1" else "local", seconds=round(time.time() - t0, 1),
                versions=dict(python=platform.python_version(), numpy=np.__version__))
