"""Axisymmetric model of the yoked ("pot") dipole: two axially magnetised discs, soft-iron pole
pieces with a Rose rim, end plates and a cylindrical return shell with access windows.

Half model z >= 0 with the mid-plane as a symmetry plane, or the full model when the two
halves differ (magnet mismatch, external gradients).  All lengths in metres.

The four access windows in the shell cannot be represented in an axisymmetric model.  They are
homogenised: over the window height the shell keeps only the fraction `window_fill` of its
cross-section (the iron then carries B/window_fill), which is right for the flux the shell has
to carry and for its saturation, and optimistic for the shielding of external fields.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from skfem import MeshTri

import femlib as fl
import mmlib as mm


@dataclass
class PotDesign:
    gap: float = 24.0e-3            # between the flat pole faces
    r_pole: float = 22.0e-3
    t_pole: float = 6.0e-3
    rim_w: float = 3.0e-3           # Rose rim: radial width
    rim_h: float = 0.5e-3           # Rose rim: height above the pole face (into the gap)
    r_mag: float = 22.0e-3
    t_mag: float = 18.0e-3
    br: float = 1.10                # remanence of the magnet grade
    mur_mag: float = 1.05
    t_end: float = 8.0e-3           # end plate thickness
    r_shell: float = 36.0e-3        # inner radius of the return shell
    t_shell: float = 6.0e-3
    window_h: float = 26.0e-3       # full height of the access windows (centred on the mid-plane)
    window_fill: float = 0.59       # iron fraction of the shell circumference over the window height
    side_w: float = 0.0             # radial width of a radially magnetised blocking ring around pole and magnet
    side_br: float = 1.10
    coil_r0: float = 0.0            # trim coil window (0 = none): inner radius
    coil_r1: float = 0.0
    coil_z0: float = 0.0
    coil_z1: float = 0.0
    coil_at: float = 0.0            # ampere-turns per coil (one coil per half)
    far: float = 0.40

    @property
    def z_pole(self):
        return self.gap / 2

    @property
    def z_mag0(self):
        return self.gap / 2 + self.t_pole

    @property
    def z_mag1(self):
        return self.z_mag0 + self.t_mag

    @property
    def z_top(self):
        return self.z_mag1 + self.t_end

    def masses(self, rho_mag=8300.0) -> dict:
        v_mag = 2 * math.pi * self.r_mag**2 * self.t_mag
        if self.side_w > 0:
            rs0 = max(self.r_pole, self.r_mag) + 0.3e-3
            v_mag += 2 * math.pi * ((rs0 + self.side_w) ** 2 - rs0**2) * (self.z_mag1 - self.z_pole)
        v_pole = 2 * (math.pi * self.r_pole**2 * self.t_pole
                      + math.pi * (self.r_pole**2 - (self.r_pole - self.rim_w) ** 2) * self.rim_h)
        r_o = self.r_shell + self.t_shell
        v_end = 2 * math.pi * r_o**2 * self.t_end
        h_shell = 2 * self.z_mag1
        v_shell = math.pi * (r_o**2 - self.r_shell**2) * (h_shell - self.window_h * (1 - self.window_fill))
        return dict(magnets_kg=v_mag * rho_mag, poles_kg=v_pole * mm.RHO_STEEL,
                    end_plates_kg=v_end * mm.RHO_STEEL, shell_kg=v_shell * mm.RHO_STEEL,
                    total_kg=v_mag * rho_mag + (v_pole + v_end + v_shell) * mm.RHO_STEEL,
                    outer_diameter_mm=2 * r_o * 1e3, height_mm=2 * self.z_top * 1e3)


def _h_fun(scale):
    def h(x):
        x = abs(x)
        if x < 5e-3:
            return 0.25e-3 * scale
        if x < 50e-3:
            return (0.25e-3 + (x - 5e-3) * 0.02) * scale
        return (1.15e-3 + (x - 50e-3) * 0.25) * scale
    return h


def build(d: PotDesign, full=False, mesh_scale=1.0, iron=None, top_br_scale=1.0, bot_br_scale=1.0,
          shell=True, b_ext=0.0):
    """Returns (model, ids, dirichlet).  full=True models z < 0 as well (top/bottom may differ)."""
    iron = mm.XC06 if iron is None else iron
    h = _h_fun(mesh_scale)
    r_o = d.r_shell + d.t_shell
    rk = [0.0, d.r_pole - d.rim_w, d.r_pole, d.r_mag, d.r_shell, r_o, d.far]
    rs0 = max(d.r_pole, d.r_mag) + 0.3e-3
    if d.side_w > 0:
        rk += [rs0, rs0 + d.side_w]
    zk = [0.0, d.z_pole - d.rim_h, d.z_pole, d.z_mag0, d.z_mag1, d.z_top, d.far, d.window_h / 2]
    if d.coil_at:
        rk += [d.coil_r0, d.coil_r1]
        zk += [d.coil_z0, d.coil_z1]
    rl = fl.graded_lines(rk, h)
    zl = fl.graded_lines(zk, h)
    if full:
        zl = np.concatenate([-zl[:0:-1], zl])
    model = fl.Magnetostatic(MeshTri.init_tensor(rl, zl), axisym=True)
    ids = {}
    fe = lambda scale=1.0: fl.Material("bh", curve=iron, scale=scale)
    sides = ((1.0, top_br_scale),) + (((-1.0, bot_br_scale),) if full else ())
    for sgn, brs in sides:
        tag = "top" if sgn > 0 else "bot"
        box = lambda name, mat, r0, r1, z0, z1: ids.__setitem__(
            f"{name}_{tag}", model.set_box(name, mat, r0, r1, min(sgn * z0, sgn * z1), max(sgn * z0, sgn * z1)))
        box("pole", fe(), 0.0, d.r_pole, d.z_pole, d.z_mag0)
        if d.rim_h > 0 and d.rim_w > 0:
            box("rim", fe(), d.r_pole - d.rim_w, d.r_pole, d.z_pole - d.rim_h, d.z_pole)
        elif d.rim_h < 0 and d.rim_w > 0:
            # negative rim: the outer annulus of the pole face is recessed by |rim_h|
            box("recess", fl.Material("air"), d.r_pole - d.rim_w, d.r_pole, d.z_pole, d.z_pole - d.rim_h)
        # both magnets point along +z so that the gap field is along +z
        box("magnet", fl.Material("pm", mur=d.mur_mag, brem=(0.0, d.br * brs)), 0.0, d.r_mag, d.z_mag0, d.z_mag1)
        if d.side_w > 0:
            # magnetised radially outward on the side whose pole receives the gap flux (top), inward below
            box("side", fl.Material("pm", mur=d.mur_mag, brem=(sgn * d.side_br * brs, 0.0)),
                rs0, rs0 + d.side_w, d.z_pole, d.z_mag1)
        if shell:
            box("end", fe(), 0.0, r_o, d.z_mag1, d.z_top)
            box("shell", fe(), d.r_shell, r_o, d.window_h / 2, d.z_mag1)
            box("shellwin", fe(d.window_fill), d.r_shell, r_o, 0.0, d.window_h / 2)
        if d.coil_at:
            area = (d.coil_r1 - d.coil_r0) * (d.coil_z1 - d.coil_z0)
            box("coil", fl.Material("air", j=d.coil_at / area), d.coil_r0, d.coil_r1, d.coil_z0, d.coil_z1)
    far = model.boundary_dofs(lambda r, z: (r > d.far - 1e-9) | (np.abs(z) > d.far - 1e-9))
    return model, ids, [(far, b_ext / 2)]


def analyse(model, d: PotDesign, ids, fit_radius=4e-3, orders=(0, 2, 4, 6, 8), diamond=None) -> dict:
    co, fit_res = fl.fit_zonal(model, radius=fit_radius, orders=orders)
    pts = mm.diamond_points() if diamond is None else diamond
    bvec = fl.zonal_field(co, pts, axis="z")
    st = mm.field_stats(bvec, axis=(0, 0, 1))
    bmax = {k: model.region_bmax(v) for k, v in ids.items()
            if not k.startswith(("magnet", "coil", "side", "recess"))}
    # flux bookkeeping (top half): through the gap inside the pole radius and through the magnet
    out = dict(b0_t=float(co[0]), coeffs={int(k): float(v) for k, v in co.items()}, fit_rel_residual=fit_res,
               sigma_b_ut=st["sigma_b_t"] * 1e6, ppm_rms=st["ppm_rms"], bmax_iron_t=bmax,
               gap_flux_mwb=model.flux_through(0.0, d.r_pole, 0.0) * 1e3,
               magnet_flux_mwb=model.flux_through(0.0, d.r_mag, 0.5 * (d.z_mag0 + d.z_mag1)) * 1e3)
    out["leakage_factor"] = out["magnet_flux_mwb"] / out["gap_flux_mwb"]
    # working point of the magnet (mean axial B and H in the magnet)
    b0, b1 = model.b_elements()
    sel = model.mat_id == ids["magnet_top"]
    wgt = model.cent[0][sel] * model.area[sel]
    bm = float(np.sum(b1[sel] * wgt) / np.sum(wgt))
    out["magnet_b_mean_t"] = bm
    out["magnet_h_mean_ka_per_m"] = (bm - d.br) / (mm.MU0 * d.mur_mag) / 1e3
    return out
