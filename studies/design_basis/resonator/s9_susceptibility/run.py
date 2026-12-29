"""Study 9 - static field distortion at the diamond caused by the weak magnetism of the resonator parts.

The static field B0 is transverse to the cavity axis, so the magnetostatic problem has azimuthal
order 1: Phi = psi(r, z) cos(phi). To first order in the volume susceptibility chi,
    div grad Phi1 = -div(chi grad Phi0),   Phi0 = -H0 x,
which in (r, z) is   int [grad psi1 . grad v + psi1 v / r^2] r dr dz = H0 int chi (dv/dr + v/r) r dr dz
(the same operator as the TE0n field problem), psi1 = 0 far away. The field magnitude changes by
    d|B| / B0 = chi(local) - [dpsi1/dr cos^2(phi) + (psi1/r) sin^2(phi)] / H0 .
Each part is solved for chi = 1e-5 (SI); results scale linearly and add. Output: rms and peak-to-peak
spread of |B| over the 1.5 x 2.1 x 2.1 mm diamond at B0 = 452.1 mT, to be compared with the gain-medium
requirement GM-04 (10 uT rms, goal 4.3 uT).
Validation: a uniformly magnetised sphere (uniform interior field, shift 2 chi / 3 of B0 relative to
the far field) and a long hollow cylinder across the field (uniform field in the bore).
About 20 s on one thread. Writes results.json and fig_susceptibility.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import Basis, ElementTriP2, LinearForm, MeshTri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.solver import _axis_nodes, _stiff  # noqa: E402

t_start = time.time()
B0_MT = 452.1
res: dict = {"script": "studies/design_basis/resonator/s9_susceptibility/run.py", "B0_mT": B0_MT, "chi_unit": 1e-5}


@LinearForm
def _load(v, w):
    return w["chi"] * (v.grad[0] + v / w.x[0]) * w.x[0]


class Magnetostatics:
    """First-order field of weakly magnetic bodies of revolution in a uniform transverse field."""

    def __init__(self, r_breaks, z_breaks, fine_r, fine_z, h, hmax):
        rb, zb = np.array(r_breaks, float), np.array(z_breaks, float)
        fr = np.array([(a >= fine_r[0] - 1e-9) and (b <= fine_r[1] + 1e-9) for a, b in zip(rb[:-1], rb[1:])])
        fz = np.array([(a >= fine_z[0] - 1e-9) and (b <= fine_z[1] + 1e-9) for a, b in zip(zb[:-1], zb[1:])])
        self.mesh = MeshTri.init_tensor(_axis_nodes(rb, fr, h, hmax, 1.3), _axis_nodes(zb, fz, h, hmax, 1.3))
        self.basis = Basis(self.mesh, ElementTriP2(), intorder=6)
        self.K = _stiff.assemble(self.basis)
        self.cen = self.mesh.p[:, self.mesh.t].mean(axis=1)
        m = self.mesh
        bf = m.boundary_facets()
        self.D = self.basis.get_dofs(facets=bf).flatten()          # psi1 = 0 on the axis and far away
        self.I = self.basis.complement_dofs(self.D)
        self.Kii = self.K[self.I][:, self.I].tocsc()

    def solve(self, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
        """psi1 / H0 per unit chi for bodies given as (r0, r1, z0, z1) boxes."""
        chi = np.zeros(self.mesh.nelements)
        for (r0, r1, z0, z1) in boxes:
            chi[(self.cen[0] > r0) & (self.cen[0] < r1) & (self.cen[1] > z0) & (self.cen[1] < z1)] = 1.0
        f = _load.assemble(self.basis, chi=chi[:, None] * np.ones((1, self.basis.X.shape[1])))
        x = np.zeros(self.basis.N)
        x[self.I] = spsolve(self.Kii, f[self.I])
        self._proj = (self.basis.project(self.basis.interpolate(x).grad[0]),
                      self.basis.project(self.basis.interpolate(x) / self.basis.global_coordinates().value[0]))
        return x

    def db_over_b0(self, x, y, z, chi_local: float = 0.0) -> np.ndarray:
        """d|B|/B0 per unit chi at Cartesian points (B0 along x), after solve()."""
        r = np.maximum(np.hypot(x, y), 1e-6)
        pm = self.basis.probes(np.vstack([r, z]))
        dpsi, psi_r = pm @ self._proj[0], pm @ self._proj[1]
        c2 = (x / r) ** 2
        return chi_local - (dpsi * c2 + psi_r * (1 - c2))


# ------------------------------------------------------------------ validation
R = 3.0
ms = Magnetostatics([0, R, 60.0], [-60.0, -R, R, 60.0], (0, R), (-R, R), 0.1, 6.0)
# sphere approximated by its staircase: use many thin boxes
zs = np.linspace(-R, R, 121)
boxes = [(0.0, math.sqrt(max(R * R - (0.5 * (a + b)) ** 2, 0.0)), a, b) for a, b in zip(zs[:-1], zs[1:])]
ms.solve(boxes)
pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.5, 0.5, -1.0]]).T
v = ms.db_over_b0(pts[0], pts[1], pts[2], chi_local=1.0)
res["validation_sphere"] = {"d|B|/B0 per chi inside, numeric": v.tolist(), "exact": 2.0 / 3.0,
                            "max_err_pct": float(np.max(np.abs(v / (2 / 3) - 1)) * 100)}
ms2 = Magnetostatics([0, 1.5, 3.0, 80.0], [-80.0, -60.0, 60.0, 80.0], (0, 3.0), (-2.0, 2.0), 0.1, 8.0)
ms2.solve([(1.5, 3.0, -60.0, 60.0)])
v2 = ms2.db_over_b0(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.5, -0.5]))
res["validation_long_tube"] = {"d|B|/B0 per chi in the bore, numeric": v2.tolist(), "exact": 0.0,
                               "max_abs": float(np.max(np.abs(v2)))}
print("validation sphere err %:", res["validation_sphere"]["max_err_pct"], " tube bore:", res["validation_long_tube"]["max_abs"], flush=True)

# ------------------------------------------------------------------ XF parts
RO = 3.145            # ring outer radius, mm (study 5)
parts = {
    "ceramic ring": [(1.5, RO, -2.0, 2.0)],
    "sapphire rods (stepped)": [(0, 1.4, 1.05, 2.5), (0, 2.4, 2.5, 8.0), (0, 1.4, -2.5, -1.05), (0, 2.4, -8.0, -2.5)],
    "silica spacer tubes": [(2.5, 3.0, 2.0, 6.0), (2.5, 3.0, -6.0, -2.0)],
    "diamond itself (as a cylinder)": [(0, 1.0013, -1.05, 1.05)],
    "copper can and end plates": [(9.0, 10.0, -10.0, 10.0), (2.5, 9.0, 6.0, 8.0), (1.5, 9.0, 8.0, 10.0), (2.5, 9.0, -8.0, -6.0), (1.5, 9.0, -10.0, -8.0)],
}
rbk = sorted({0.0, 1.0013, 1.4, 1.5, 2.4, 2.5, 3.0, RO, 9.0, 10.0, 80.0})
zbk = sorted({-80.0, -10.0, -8.0, -6.0, -2.5, -2.0, -1.05, 1.05, 2.0, 2.5, 6.0, 8.0, 10.0, 80.0})
msx = Magnetostatics(rbk, zbk, (0, 3.2), (-2.6, 2.6), 0.07, 6.0)
n = 14
xs = (np.arange(n) + 0.5) / n * 1.5 - 0.75
ys = (np.arange(n) + 0.5) / n * 2.1 - 1.05
zz = (np.arange(n) + 0.5) / n * 2.1 - 1.05
X, Y, Z = (a.ravel() for a in np.meshgrid(xs, ys, zz, indexing="ij"))
chi_assumed = {"ceramic ring": 2.0e-5, "sapphire rods (stepped)": -1.2e-5, "silica spacer tubes": -1.4e-5,
               "diamond itself (as a cylinder)": -2.2e-5, "copper can and end plates": -0.96e-5}
out = {}
total = np.zeros_like(X)
maps = {}
for name, boxes in parts.items():
    msx.solve(boxes)
    d = msx.db_over_b0(X, Y, Z, chi_local=1.0 if name.startswith("diamond") else 0.0)
    maps[name] = d
    per_unit = {"mean_shift_uT": float(d.mean() * 1e-5 * B0_MT * 1e3), "rms_spread_uT": float(d.std() * 1e-5 * B0_MT * 1e3),
                "peak_to_peak_uT": float((d.max() - d.min()) * 1e-5 * B0_MT * 1e3)}
    out[name] = {"per_chi_1e-5": per_unit, "chi_assumed_SI": chi_assumed[name],
                 "rms_spread_uT_at_assumed_chi": per_unit["rms_spread_uT"] * abs(chi_assumed[name]) / 1e-5}
    total += d * chi_assumed[name]
    print(f"{name:34s} per 1e-5: mean {per_unit['mean_shift_uT']:+.3f} uT, rms spread {per_unit['rms_spread_uT']:.3f} uT, "
          f"p-p {per_unit['peak_to_peak_uT']:.3f} uT", flush=True)
res["parts"] = out
res["all_parts_at_assumed_chi"] = {"rms_spread_uT": float(total.std() * B0_MT * 1e3), "peak_to_peak_uT": float((total.max() - total.min()) * B0_MT * 1e3),
                                   "mean_shift_uT": float(total.mean() * B0_MT * 1e3)}
ring_unit = out["ceramic ring"]["per_chi_1e-5"]["rms_spread_uT"]
res["requirement"] = {"GM-04_rms_uT": 10.0, "GM-04_goal_uT": 4.3, "allowance_for_resonator_parts_uT": 1.0,
                      "max_abs_chi_ring_for_1uT_rms": 1e-5 * 1.0 / ring_unit,
                      "note": "chi values are handbook-order estimates (E); the ceramic's value is unknown (dopants may make it "
                              "paramagnetic) and must be measured. A uniform shift is removed by the field trim."}
print("all parts:", res["all_parts_at_assumed_chi"], " ring chi limit for 1 uT rms:", res["requirement"]["max_abs_chi_ring_for_1uT_rms"], flush=True)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
zl = np.linspace(-1.05, 1.05, 60)
for name in parts:
    msx.solve(parts[name])
    d = msx.db_over_b0(np.zeros_like(zl), np.zeros_like(zl), zl, chi_local=1.0 if name.startswith("diamond") else 0.0)
    ax[0].plot(zl, d * 1e-5 * B0_MT * 1e3, label=name)
    xl = np.linspace(-0.75, 0.75, 60)
    d = msx.db_over_b0(xl, np.zeros_like(xl), np.zeros_like(xl), chi_local=1.0 if name.startswith("diamond") else 0.0)
    ax[1].plot(xl, d * 1e-5 * B0_MT * 1e3, label=name)
ax[0].set(xlabel="z along the cavity axis (mm)", ylabel="change of |B| (uT) per chi = 1e-5 at 452 mT", title="on the axis")
ax[1].set(xlabel="x along B0 (mm)", title="across the diamond at mid height")
ax[0].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_susceptibility.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
