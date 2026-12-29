"""Shared helpers for the 'system' design-basis studies (key: system).

Contents
  1. Material table (thermal), every value with its source tag.
  2. AxiThermal: axisymmetric heat conduction in (r, z) on a tensor-product triangle mesh
     (scikit-fem, second-order elements), with
       - piecewise-constant, optionally anisotropic conductivity (k_r, k_z),
       - volumetric sources per region,
       - Dirichlet and Robin (convective) boundaries, selected by a predicate on the facet mid-point,
       - steady solve and backward-Euler transient solve,
       - region means and boundary heat flows (energy balance check).
     Validated in s1_thermal_validation/run.py against six closed forms and one independent code.
  3. Small utilities (json writer, grid lines).

Units: SI throughout (m, W, K, J). Geometry helpers take millimetres where the name ends in _mm.

    -div(k grad T) = q,   weak form  int (k_r T_r v_r + k_z T_z v_z) r dr dz + int_Gamma h T v r ds
                                   = int q v r dr dz + int_Gamma h T_inf v r ds      (times 2 pi)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP2, FacetBasis, Functional, LinearForm, MeshTri

TWO_PI = 2.0 * math.pi

# --------------------------------------------------------------------------------------------
# 1. Materials: k [W/m/K], rho*c [J/m^3/K].  (L) read in a primary source for this memo or for a
#    companion memo (named), (E) handbook-class estimate.
# --------------------------------------------------------------------------------------------
MATERIALS = {
    # name: (k, rho*c, source)
    "diamond": (2200.0, 3515 * 509.0, "k: Day 2024 (L) 2,200 W/m/K at 294 K; rho c: handbook (E)"),
    "pcd": (1500.0, 3515 * 509.0, "polycrystalline CVD diamond, thermal grade (E)"),
    "sapphire": (38.0, 3980 * 760.0, "value used by the resonator memo; handbook 35-46 (E)"),
    "silica": (1.4, 2200 * 740.0, "fused silica handbook (E)"),
    "ceramic_f": (4.2, 7600 * 330.0, "k: Murata class F catalogue via resonator memo (L); rho c (E)"),
    "ceramic_day": (2.56, 5000 * 500.0, "k: Day 2024 (L) 2.56 W/m/K; rho c (E)"),
    "copper": (395.0, 8940 * 385.0, "OFHC handbook (E)"),
    "aluminium": (167.0, 2700 * 896.0, "6061-T6 handbook (E)"),
    "air": (0.026, 1.18 * 1005.0, "Day 2024 (L) 0.026 W/m/K"),
    "helium": (0.15, 0.164 * 5193.0, "Day 2024 (L) 0.15 W/m/K"),
    "epoxy_filled": (1.0, 2.0e6, "filled epoxy, value used by the resonator memo (E)"),
    "adhesive": (0.3, 1.6e6, "optical adhesive; 10 um = 3e4 W/m2/K as in the resonator memo (E)"),
    "peek": (0.25, 1300 * 1340.0, "PEEK handbook (E)"),
    "polycarbonate": (0.20, 1200 * 1200.0, "handbook (E)"),
    "resin": (0.20, 1150 * 1500.0, "photopolymer print resin (E)"),
    "smco": (10.0, 8300 * 350.0, "Arnold RECOMA 30HE sheet (L): 10 W/m/K, 350 J/kg/K, 8.3 g/cm3"),
    "ndfeb": (7.6, 7600 * 460.0, "Arnold N42H/N52 sheets (L via magnet memo: 0.11 cal/g/K, 7.6 g/cm3); k (E)"),
    "steel": (50.0, 7850 * 480.0, "low-carbon steel handbook (E)"),
    "fr4": (0.3, 1850 * 1100.0, "through-plane FR-4 (E)"),
    "alumina": (25.0, 3900 * 880.0, "96 % alumina substrate (E)"),
    "aln": (170.0, 3260 * 740.0, "aluminium nitride substrate (E)"),
    "tissue": (0.50, 1050 * 3600.0, "soft tissue, Pennes-type models (E)"),
    "grease": (3.0, 2.0e6, "thermal grease (E)"),
    "foam": (0.035, 3.0e4, "closed-cell insulation foam (E)"),
}


def k_of(name: str) -> float:
    return MATERIALS[name][0]


def rc_of(name: str) -> float:
    return MATERIALS[name][1]


# --------------------------------------------------------------------------------------------
# 2. Axisymmetric conduction
# --------------------------------------------------------------------------------------------
@dataclass
class Region:
    name: str
    r0: float
    r1: float
    z0: float
    z1: float
    kr: float
    kz: float | None = None          # None: isotropic
    rc: float = 1.0e6                # rho*c
    power: float = 0.0               # W, spread uniformly over the region volume
    void: bool = False               # True: removed from the mesh (its faces become boundaries)
    perf: float = 0.0                # volumetric heat-sink coefficient W/m^3/K towards perf_t (Pennes)
    perf_t: float = 0.0

    def __post_init__(self):
        if self.kz is None:
            self.kz = self.kr


def region_mm(name, r0, r1, z0, z1, mat=None, *, kr=None, kz=None, rc=None, power=0.0, void=False,
              perf=0.0, perf_t=0.0) -> Region:
    """Region with limits in millimetres; material from the table unless k is given."""
    if mat is not None:
        kr = k_of(mat) if kr is None else kr
        rc = rc_of(mat) if rc is None else rc
    if void:
        kr, rc = 1.0, 1.0
    return Region(name, r0 * 1e-3, r1 * 1e-3, z0 * 1e-3, z1 * 1e-3, kr, kz, rc if rc is not None else 1e6,
                  power, void, perf, perf_t)


def grid_lines(breaks, hmax, fine=()):
    """Sorted grid lines that contain every break point and have spacing <= hmax.
    fine: tuples (lo, hi, h) with a smaller spacing limit inside [lo, hi]."""
    b = np.unique(np.round(np.asarray(sorted(breaks), dtype=float), 12))
    out = [b[0]]
    for lo, hi in zip(b[:-1], b[1:]):
        h = hmax
        mid = 0.5 * (lo + hi)
        for f_lo, f_hi, f_h in fine:
            if f_lo - 1e-15 <= mid <= f_hi + 1e-15:
                h = min(h, f_h)
        n = max(1, int(math.ceil((hi - lo) / h - 1e-9)))
        out.extend(list(lo + (hi - lo) * np.arange(1, n + 1) / n))
    return np.array(out)


def grid_lines_mm(breaks, hmax, fine=()):
    """Same, with all arguments in millimetres and the result in metres."""
    return 1e-3 * grid_lines(breaks, hmax, fine)


@BilinearForm
def _cond(u, v, w):
    return (w["kr"] * u.grad[0] * v.grad[0] + w["kz"] * u.grad[1] * v.grad[1]) * w.x[0]


@BilinearForm
def _mass(u, v, w):
    return w["c"] * u * v * w.x[0]


@LinearForm
def _load(v, w):
    return w["q"] * v * w.x[0]


@BilinearForm
def _rob(u, v, w):
    return u * v * w.x[0]


@LinearForm
def _robl(v, w):
    return v * w.x[0]


@Functional
def _int_r(w):
    return w.x[0] + 0.0 * w["t"]


@Functional
def _int_tr(w):
    return w["t"] * w.x[0]


@dataclass
class Robin:
    where: Callable            # (r, z) arrays of facet mid-points -> bool array
    h: float                   # W/m^2/K
    tinf: float                # K (or K above reference)
    name: str = "robin"


@dataclass
class Dirichlet:
    where: Callable
    t: float
    name: str = "fixed"


@dataclass
class AxiThermal:
    regions: list
    r_lines: np.ndarray
    z_lines: np.ndarray
    robin: list = field(default_factory=list)
    dirichlet: list = field(default_factory=list)

    def __post_init__(self):
        mesh = MeshTri.init_tensor(np.asarray(self.r_lines, float), np.asarray(self.z_lines, float))
        cen = mesh.p[:, mesh.t].mean(axis=1)
        ne = mesh.t.shape[1]
        idx = np.full(ne, -1)
        for i, g in enumerate(self.regions):          # later regions override earlier ones
            sel = (cen[0] > g.r0) & (cen[0] < g.r1) & (cen[1] > g.z0) & (cen[1] < g.z1)
            idx[sel] = i
        if (idx < 0).any():
            raise ValueError("elements without a region: add a background region")
        void = np.array([self.regions[i].void for i in idx])
        if void.any():
            mesh = mesh.remove_elements(np.nonzero(void)[0])
            idx = idx[~void]
        self.mesh, self.idx = mesh, idx
        self.basis = Basis(mesh, ElementTriP2(), intorder=4)
        nq = self.basis.X.shape[1]
        ones = np.ones((1, nq))
        zero = self.basis.interpolate(np.zeros(self.basis.N))
        self.vol_el = TWO_PI * _int_r.elemental(self.basis, t=zero)                 # m^3 per element
        kr = np.array([self.regions[i].kr for i in idx])
        kz = np.array([self.regions[i].kz for i in idx])
        rc = np.array([self.regions[i].rc for i in idx])
        pf = np.array([self.regions[i].perf for i in idx])
        pft = np.array([self.regions[i].perf_t for i in idx])
        q = np.zeros(len(idx))
        self.region_volume = {}
        for i, g in enumerate(self.regions):
            sel = idx == i
            if not sel.any():
                continue
            v = float(self.vol_el[sel].sum())
            self.region_volume[g.name] = self.region_volume.get(g.name, 0.0) + v
            if g.power:
                q[sel] = g.power / v
        self._q_el = q
        self.K = TWO_PI * _cond.assemble(self.basis, kr=kr[:, None] * ones, kz=kz[:, None] * ones)
        self.C = TWO_PI * _mass.assemble(self.basis, c=rc[:, None] * ones)
        self.F = TWO_PI * _load.assemble(self.basis, q=q[:, None] * ones)
        if pf.any():                                                            # Pennes perfusion sink
            self.K = self.K + TWO_PI * _mass.assemble(self.basis, c=pf[:, None] * ones)
            self.F = self.F + TWO_PI * _load.assemble(self.basis, q=(pf * pft)[:, None] * ones)
        # boundaries
        bf = mesh.boundary_facets()
        mid = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)
        self._bf, self._bmid = bf, mid
        self._rob = []
        taken = np.zeros(len(bf), bool)
        self.fixed_dofs = np.array([], dtype=int)
        self.fixed_vals = np.array([])
        for d in self.dirichlet:
            sel = d.where(mid[0], mid[1]) & ~taken
            taken |= sel
            dofs = self.basis.get_dofs(facets=bf[sel]).flatten()
            self.fixed_dofs = np.concatenate([self.fixed_dofs, dofs])
            self.fixed_vals = np.concatenate([self.fixed_vals, np.full(len(dofs), d.t)])
        self.fixed_dofs, u = np.unique(self.fixed_dofs, return_index=True)
        self.fixed_vals = self.fixed_vals[u]
        for b in self.robin:
            sel = b.where(mid[0], mid[1]) & ~taken
            taken |= sel
            if not sel.any():
                self._rob.append((b, None, None, None, 0.0))
                continue
            fb = FacetBasis(mesh, ElementTriP2(), facets=bf[sel], intorder=4)
            m = TWO_PI * _rob.assemble(fb)
            l = TWO_PI * _robl.assemble(fb)
            area = float(l.sum())
            self._rob.append((b, fb, m, l, area))
            self.K = self.K + b.h * m
            self.F = self.F + b.h * b.tinf * l
        self.free = np.setdiff1d(np.arange(self.basis.N), self.fixed_dofs)

    # ---- solves ----------------------------------------------------------------------------
    def steady(self) -> np.ndarray:
        t = np.zeros(self.basis.N)
        t[self.fixed_dofs] = self.fixed_vals
        a = self.K.tocsc()
        rhs = self.F - a @ t
        t[self.free] = splu(a[self.free][:, self.free]).solve(rhs[self.free])
        return t

    def transient(self, t0, times, power_scale=None) -> np.ndarray:
        """Backward Euler from the state t0 (array or scalar) at times[0]; returns (len(times), N).
        power_scale(t) multiplies the volumetric sources (not the boundary terms)."""
        times = np.asarray(times, float)
        t = np.full(self.basis.N, float(t0)) if np.isscalar(t0) else np.array(t0, float)
        t[self.fixed_dofs] = self.fixed_vals
        out = [t.copy()]
        kc, cc = self.K.tocsc(), self.C.tocsc()
        f_src = self.F.copy()
        f_bnd = np.zeros_like(f_src)
        for b, fb, m, l, area in self._rob:
            if fb is not None:
                f_bnd = f_bnd + b.h * b.tinf * l
        f_vol = f_src - f_bnd
        fixed_vec = np.zeros(self.basis.N)
        fixed_vec[self.fixed_dofs] = self.fixed_vals
        lu, last_dt, lift = None, None, None
        for t_a, t_b in zip(times[:-1], times[1:]):
            dt = t_b - t_a
            if lu is None or abs(dt - last_dt) > 1e-9 * dt:
                a = (cc / dt + kc).tocsc()
                lu = splu(a[self.free][:, self.free])
                lift, last_dt = a @ fixed_vec, dt
            s = 1.0 if power_scale is None else float(power_scale(t_b))
            rhs = (cc @ t) / dt + f_bnd + s * f_vol - lift
            tn = fixed_vec.copy()
            tn[self.free] = lu.solve(rhs[self.free])
            t = tn
            out.append(t.copy())
        return np.array(out)

    # ---- post-processing -------------------------------------------------------------------
    def region_mean(self, t, name) -> float:
        ids = [i for i, g in enumerate(self.regions) if g.name == name]
        sel = np.isin(self.idx, ids)
        te = TWO_PI * _int_tr.elemental(self.basis, t=self.basis.interpolate(t))
        return float(te[sel].sum() / self.vol_el[sel].sum())

    def region_minmax(self, t, name):
        ids = [i for i, g in enumerate(self.regions) if g.name == name]
        sel = np.isin(self.idx, ids)
        dofs = np.unique(self.basis.element_dofs[:, sel])
        return float(t[dofs].min()), float(t[dofs].max())

    def boundary_flows(self, t) -> dict:
        """Heat leaving through each Robin boundary [W] and through the Dirichlet set (residual)."""
        out = {}
        for b, fb, m, l, area in self._rob:
            if fb is None:
                out[b.name] = out.get(b.name, 0.0)
                continue
            out[b.name] = out.get(b.name, 0.0) + float(b.h * (l @ t - b.tinf * area))
        if len(self.fixed_dofs):
            res = self.K @ t - self.F
            out["fixed"] = float(-res[self.fixed_dofs].sum())
        return out

    def total_power(self) -> float:
        return float(sum(g.power for g in self.regions if not g.void))

    def probe(self, t, r, z) -> float:
        return float(self.basis.interpolator(t)(np.array([[r], [z]]))[0])


# --------------------------------------------------------------------------------------------
# 3. Utilities
# --------------------------------------------------------------------------------------------
def write_json(path, data):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(data, indent=1, default=conv), encoding="utf-8", newline="\n")


def here(file) -> Path:
    return Path(file).resolve().parent
