"""The body-of-revolution model of XF (the panel's solver `resfem`), as this study uses it.

The panel's axisymmetric TE0 solver is the reference for the three-dimensional solver and the tool
for everything that keeps the symmetry: dimensions, permittivity, surface resistance, temperature.
It is checked here against the closed form of an empty can before it is used (run.py).
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "design_basis" / "resonator"))

import xfgeo  # noqa: E402
import xflib  # noqa: E402
from resfem import analytic  # noqa: E402
from resfem.designs import RingDesign, xf_baseline  # noqa: E402
from resfem.solver import SIGMA, Block, Cavity, Problem  # noqa: E402

__all__ = ["analytic", "Block", "Cavity", "Problem", "SIGMA", "design", "solve", "empty_can"]


def design(b: dict, **over) -> RingDesign:
    """XF as the panel modelled it (cylinder of diamond, flat rod ends), with the dimensions of the basis."""
    mm = 1e3
    src = xflib.MATERIAL_SOURCES
    kw = dict(ri=b["res_ring_bore_m"] * mm / 2, ro=b["res_ring_outer_diameter_m"] * mm / 2, L=b["res_ring_height_nominal_m"] * mm,
              b=b["res_can_inner_diameter_m"] * mm / 2, H=b["res_can_inner_height_m"] * mm,
              rod_r=b["res_rod_diameters_m"][0] * mm / 2, rod_wide_r=b["res_rod_diameters_m"][1] * mm / 2,
              spacer_r=(b["res_spacer_tube_m"][1] * mm / 2, b["res_spacer_tube_m"][0] * mm / 2),
              ra=b["res_can_hole_diameter_m"] * mm / 2, ta=b["res_can_end_plate_m"] * mm,
              rod_step=src["rod_step_mm"][0], rod_depth=src["counterbore_mm"][0][1],
              eps_scale=b["res_ring_permittivity"] / 24.0)
    kw.update(over)
    return xf_baseline(**kw)


def _cavity(d: RingDesign, eps: dict | None = None, tand: dict | None = None, scale: dict | None = None) -> Cavity:
    """The cavity of a design with the permittivity or loss tangent of named blocks multiplied / set, and
    the radii of named blocks scaled (thermal expansion of rods and spacer tubes)."""
    cav = d.cavity()
    blocks = []
    for blk in cav.blocks:
        if eps and blk.name in eps:
            blk = replace(blk, eps=blk.eps * eps[blk.name])
        if tand and blk.name in tand:
            blk = replace(blk, tand=tand[blk.name])
        if scale and blk.name in scale:
            blk = replace(blk, r0=blk.r0 * scale[blk.name], r1=blk.r1 * scale[blk.name])
        blocks.append(blk)
    return replace(cav, blocks=blocks)


def solve(d: RingDesign, h: float = 0.08, *, rough: float = 1.0, lossy: bool = True, eps: dict | None = None,
          tand: dict | None = None, scale: dict | None = None, fill: bool = False, plates: xfgeo.XF | None = None) -> dict:
    """The TE01-delta mode of a design.  h: element size in the dielectric (mm)."""
    prob = Problem(_cavity(d, eps, tand, scale), h, hmax=5 * h)
    mode = prob.solve(1)[0]
    out = dict(f_GHz=float(mode.f), ndof=int(prob.ndof))
    if lossy:
        ls = prob.solve_lossy(mode, roughness=rough)
        out.update(f_lossy_GHz=ls["f_ghz"], q0=ls["q0"], q_dielectric=ls["q_dielectric"], q_wall=ls["q_conductor"],
                   inv_q=ls["inv_q"], budget_closure=ls["budget_closure"])
    if fill:
        mv = mode.mode_volume(0.0)
        vm = mv["vm_ref_mm3"]
        box = mode.fill_box(1.5, 2.1, -1.05, 1.05)
        out.update(vm_centre_mm3=float(vm), vm_max_mm3=float(mv["vm_mm3"]), b_vacuum_pT=mode.b_zpf_tesla(vm) * 1e12,
                   g0_Hz=mode.g0_hz(vm), eta_mount_a=box["eta_perp_x"], electric_share=mode.pe())
        if plates is not None:
            pts, dv, _ = xfgeo.plate_points(plates, 36)
            r = np.hypot(pts[:, 0], pts[:, 1])
            hz, hr = mode.h_at(r, pts[:, 2])
            sin2 = (pts[:, 1] / np.maximum(r, 1e-9)) ** 2
            out["eta_mount_c"] = float(((hz**2 + hr**2 * sin2).sum()) * dv / (2 * math.pi * mode.h2))
            out["volume_mount_c_mm3"] = float(dv * len(pts))
    return out


def empty_can(b: float, H: float, h: float) -> dict:
    """TE011 of an empty copper can against the closed form: frequency and wall Q."""
    ref = analytic.empty_te0np(b, H)
    prob = Problem(Cavity(b, 0, H, [Block("air", 0, b, 0, H, 1.0, fine=True)]), h)
    mode = prob.solve(1)[0]
    ls = prob.solve_lossy(mode)
    rs = math.sqrt(math.pi * ref["f_ghz"] * 1e9 * 4e-7 * math.pi / SIGMA["Cu"])
    return dict(f_GHz=float(mode.f), f_exact_GHz=ref["f_ghz"], q_wall=ls["q0"], q_wall_exact=ref["geometry_factor_ohm"] / rs)
