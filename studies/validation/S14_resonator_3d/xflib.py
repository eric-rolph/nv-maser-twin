"""What the study computes for one build of the resonator: the working mode and its figures of merit.

`design(b)` turns the design basis into the geometry of xfgeo and the material table; `Case` holds
one mesh and its solves; `evaluate` returns frequency, Q0 (two routes), the loss by part, the
filling factor with B1 perpendicular to B0, the mode volume and the angles between B1 and B0.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "design_basis" / "resonator"))

import fem3d  # noqa: E402
import xfgeo  # noqa: E402
from fem3d import Dielectric  # noqa: E402

SIGMA_CU = 5.80e7               # S/m, bulk copper at 293 K (the value of the panel's solver)
GAMMA_E_HZ_PER_T = 28.02495e9
B0_AXIS = np.array([1.0, 0.0, 0.0])
WALL_GROUPS = {"side wall": "wall_side", "end plates, counterbores, holes": "wall_end|hole_end", "loop and cable": "wall_loop"}

# Material values that the design basis does not carry as keys.  Each is recorded as an input of the
# study with this source text.
MATERIAL_SOURCES = {
    "ring_qf_GHz": (350_000.0, "class F ceramic, Q x f at 10 GHz (L, catalogue via resonator memo 4.3); tan delta = f / (Q x f)"),
    "ring_qf_second_source_GHz": (250_000.0, "second-source ceramic, typical Q 25,000 at 10 GHz (L, product page via resonator memo 4.3)"),
    "sapphire_eps_perp": (9.394, "L, Breeze 2018 via resonator memo 4.3"),
    "sapphire_eps_par": (11.58, "REQ-RES-012 and VM-01 of the verification report (uniaxial rods as drawn)"),
    "sapphire_qf_GHz": (1_150_000.0, "E, resonator memo 4.3 (tan delta 8.5e-6 at 9.8 GHz)"),
    "silica_eps": (3.8, "E, resonator memo 4.3"),
    "silica_tand": (1.0e-4, "E, resonator memo 4.3; REQ-RES-008 asks 1e-4 or less"),
    "diamond_eps": (5.7, "E, resonator memo 4.3"),
    "diamond_tand": (2.0e-5, "E, resonator memo 4.3 (illuminated NV diamond is UNVERIFIED)"),
    "cable_eps": (2.05, "E, PTFE; with the diameters below the line is 49 ohm"),
    "cable_diameters_mm": ((0.287, 0.94, 1.19), "E, usual 0.047-inch semi-rigid cable: centre conductor, dielectric, jacket (UNVERIFIED on a data sheet)"),
    "counterbore_mm": ((5.0, 2.0), "resonator memo 4.5: counterbore 5.00 diameter x 2.0 deep"),
    "hole_length_mm": (2.0, "resonator memo 4.5: through hole 2.0 long beyond the counterbore"),
    "rod_step_mm": (0.5, "resonator memo 4.5: the wide part of a rod starts 0.5 beyond the ring face"),
    "loop_radius_mm": (3.6, "REQ-RES-009: end-plate loop 2 x 2 mm at 3.6 mm radius"),
    "loop_size_mm": ((2.0, 2.0), "REQ-RES-009"),
    "strip_stack_mm": ((1.5, 2.1, 2.1), "mount A of REQ-GMD-007: three strips 0.5 x 2.1 x 2.1 (resonator memo 4.5)"),
}


def design(b: dict, **overrides) -> xfgeo.XF:
    """XF as drawn (mount C, wedge rods, holes, no loop) from the design basis."""
    mm = 1e3
    kw = dict(b=b["res_can_inner_diameter_m"] * mm / 2, H=b["res_can_inner_height_m"] * mm, ri=b["res_ring_bore_m"] * mm / 2,
              ro=b["res_ring_outer_diameter_m"] * mm / 2, L=b["res_ring_height_nominal_m"] * mm,
              spacer_r=(b["res_spacer_tube_m"][1] * mm / 2, b["res_spacer_tube_m"][0] * mm / 2),
              rod_r1=b["res_rod_diameters_m"][0] * mm / 2, rod_r2=b["res_rod_diameters_m"][1] * mm / 2,
              rod_step=MATERIAL_SOURCES["rod_step_mm"][0], rods="wedge", diamond="plates",
              plate_axes=(b["diamond_ellipse_axes_m"][0] * mm, b["diamond_ellipse_axes_m"][1] * mm),
              plate_t=b["diamond_plate_thickness_m"] * mm, tilt=b["diamond_tilt_rad"],
              r_cb=MATERIAL_SOURCES["counterbore_mm"][0][0] / 2, d_cb=MATERIAL_SOURCES["counterbore_mm"][0][1],
              r_hole=b["res_can_hole_diameter_m"] * mm / 2,
              l_hole=b["res_can_end_plate_m"] * mm - MATERIAL_SOURCES["counterbore_mm"][0][1], box=MATERIAL_SOURCES["strip_stack_mm"][0])
    kw.update(overrides)
    return xfgeo.XF(**kw)


def axisymmetric(xf: xfgeo.XF) -> xfgeo.XF:
    """The body-of-revolution stand-in of the panel's model: flat rods and a cylinder of diamond."""
    return xf.but(rods="flat", diamond="cyl", cyl_r=math.sqrt(1.5 * 2.1 / math.pi), rod_gap=2.1, loop=None)


def loop_of(b: dict, **kw) -> xfgeo.Loop:
    d = MATERIAL_SOURCES["cable_diameters_mm"][0]
    base = dict(rc=MATERIAL_SOURCES["loop_radius_mm"][0], width=MATERIAL_SOURCES["loop_size_mm"][0][0],
                height=MATERIAL_SOURCES["loop_size_mm"][0][1], wire_r=d[0] / 2, diel_r=d[1] / 2, outer_r=d[2] / 2,
                eps_line=MATERIAL_SOURCES["cable_eps"][0])
    base.update(kw)
    return xfgeo.Loop(**base)


def materials(b: dict, f_ghz: float = 9.8, *, uniaxial: bool = True, ring_qf: float | None = None,
              ring_eps: float | None = None, lossless: bool = False, gap_eps: float = 1.0, **tand) -> dict[str, Dielectric]:
    """Permittivity and loss of every part at f_ghz.  tand: overrides by material name (spacer=4e-4)."""
    src = {k: v[0] for k, v in MATERIAL_SOURCES.items()}
    eps_ring = b["res_ring_permittivity"] if ring_eps is None else ring_eps
    sap = (src["sapphire_eps_perp"], src["sapphire_eps_perp"], src["sapphire_eps_par"] if uniaxial else src["sapphire_eps_perp"])
    mats = {
        "ring": Dielectric.iso(eps_ring, f_ghz / (ring_qf or src["ring_qf_GHz"])),
        "spacer": Dielectric.iso(src["silica_eps"], src["silica_tand"]),
        "rod": Dielectric(sap, f_ghz / src["sapphire_qf_GHz"]),
        "diamond": Dielectric.iso(src["diamond_eps"], src["diamond_tand"]),
        "coax": Dielectric.iso(src["cable_eps"], 0.0),
        "gapdiel": Dielectric.iso(gap_eps, 0.0),
    }
    for name, value in tand.items():
        mats[name] = Dielectric(mats[name].eps, value)
    if lossless:
        mats = {n: Dielectric(d.eps, 0.0) for n, d in mats.items()}
    return mats


def te_score(prob: fem3d.Problem, mode: fem3d.Mode) -> float:
    """1 for a field that is purely azimuthal and of one sign in the ring (TE01-delta), 0 for the others."""
    ng = prob.ng
    e, _ = prob.field(mode)
    r = ng.sqrt(ng.x * ng.x + ng.y * ng.y)
    phi = ng.CoefficientFunction((-ng.y / r, ng.x / r, 0))
    a = prob.integrate(e * phi, materials="ring")
    bb = prob.integrate(ng.InnerProduct(e, e), materials="ring").real
    vol = prob.integrate(ng.CoefficientFunction(1.0), materials="ring")
    return float(abs(a) ** 2 / (vol * bb))


def build(xf: xfgeo.XF, ms: xfgeo.MeshSize, order: int):
    """Mesh a build; if the surface meshes of two close faces cross, try again a little finer."""
    last = None
    for shrink in (1.0, 0.93, 0.86, 0.8, 0.72):
        try:
            mesh, info = xfgeo.build(xf, replace(ms, scale=ms.scale * shrink), curve=max(order, 2))
            info["scale_used"] = ms.scale * shrink
            return mesh, info
        except Exception as err:  # noqa: BLE001  (the mesher raises its own exception types)
            last = err
    raise RuntimeError(f"no mesh for {xf}: {last}")


class Case:
    """One build of the resonator on one mesh."""

    def __init__(self, xf: xfgeo.XF, mats: dict[str, Dielectric], ms: xfgeo.MeshSize = xfgeo.MeshSize(), order: int = 2,
                 threads: int = 2, hole_end: str = "pec"):
        t0 = time.time()
        self.xf, self.mats = xf, mats
        self.mesh, self.info = build(xf, ms, order)
        self.info["mesh_s"] = round(time.time() - t0, 1)
        self.pec = "wall.*|hole_end" if hole_end == "pec" else "wall.*"
        port = ("port", xf.loop.eps_line) if xf.loop is not None else None
        self.prob = fem3d.Problem(self.mesh, mats, order=order, pec=self.pec, port=port, threads=threads)

    def working_mode(self, f_guess: float = 9.8, n: int = 3, **kw):
        modes = self.prob.solve(f_guess, n=n, track=te_score, **kw)
        scores = [te_score(self.prob, m) for m in modes]
        i = int(np.argmax(scores))
        return modes[i], scores[i], modes

    def filling(self, mode, n: int = 36) -> dict:
        """Filling factor with B1 perpendicular to B0 (x) and the angles between B1 and B0 over the diamond."""
        prob = self.prob
        h2 = prob.h2_total(mode)
        pts, dv, plate = xfgeo.diamond_points(self.xf, n)
        h = prob.h_at(mode, pts)
        phase = np.exp(-1j * np.angle((h * np.abs(h)).sum()))          # a loss-free mode is real up to one phase
        hr = (h * phase).real
        mag2 = (np.abs(h) ** 2).sum(axis=1)
        along = np.abs(h @ B0_AXIS) ** 2
        perp = mag2 - along
        angle = np.degrees(np.arccos(np.clip(np.sqrt(along / np.maximum(mag2, 1e-300)), 0, 1)))
        mean_dir = (hr * np.sqrt(mag2)[:, None]).sum(axis=0)
        mean_dir /= np.linalg.norm(mean_dir)
        order = np.argsort(angle)
        cum = np.cumsum(np.ones_like(angle)[order]) / angle.size
        return dict(
            volume_mm3=float(dv * len(pts)), eta=float(perp.sum() * dv / h2), eta_all_components=float(mag2.sum() * dv / h2),
            gain_factor_sin2=float(perp.sum() / mag2.sum()),
            b1sq_min_over_max=float(perp.min() / perp.max()), b1sq_rms_spread=float(perp.std() / perp.mean()),
            angle_min_deg=float(angle.min()), angle_p01_deg=float(np.interp(0.01, cum, angle[order])),
            angle_p05_deg=float(np.interp(0.05, cum, angle[order])), angle_median_deg=float(np.median(angle)),
            volume_fraction_within_10deg=float((angle >= 80.0).mean()),
            mean_b1_axis=[float(v) for v in mean_dir],
            mean_b1_to_b0_deg=float(np.degrees(np.arccos(abs(mean_dir @ B0_AXIS)))),
            mean_b1_to_axis_deg=float(np.degrees(np.arccos(abs(mean_dir[2])))),
            imaginary_part_rms=float(np.sqrt(((h * phase).imag ** 2).sum() / mag2.sum())),
            points=pts, h=hr, dv=dv, plate=plate, h2_total=h2)

    def mode_volume(self, mode, point=(0.0, 0.0, 0.0)) -> dict:
        prob = self.prob
        h2 = prob.h2_total(mode)
        hc = prob.h_at(mode, np.array([point], float))[0]
        vm = h2 / float((np.abs(hc) ** 2).sum())
        w = 2 * math.pi * mode.f * 1e9
        bz = math.sqrt(fem3d.MU0 * fem3d.HBAR * w / (2 * vm * 1e-9))
        return dict(vm_centre_mm3=vm, b_vacuum_pT=bz * 1e12, g0_Hz=GAMMA_E_HZ_PER_T * bz / math.sqrt(2.0))

    def non_te(self, mode) -> dict:
        """How far the mode is from a pure TE0 field: electric energy not in E_phi, and in E_z."""
        prob, ng = self.prob, self.prob.ng
        e, _ = prob.field(mode)
        r = ng.sqrt(ng.x * ng.x + ng.y * ng.y + 1e-30)
        phi = ng.CoefficientFunction((-ng.y / r, ng.x / r, 0))
        eps = prob.eps_cf(False)
        tot = prob.integrate(ng.InnerProduct(eps * e, e)).real
        ephi = e * phi
        azi = prob.integrate(eps[0, 0] * ephi * ng.Conj(ephi)).real
        ez = prob.integrate(eps[2, 2] * e[2] * ng.Conj(e[2])).real
        return dict(electric_energy_not_azimuthal=float(1 - azi / tot), electric_energy_axial=float(ez / tot))


def evaluate(case: Case, *, f_guess: float = 9.8, q0: str = "impedance", rough: float = 1.0, fill: bool = True) -> dict:
    """The working mode of a case.  q0: 'impedance' (complex eigenvalue, lossy parts and walls),
    'energy' (loss-free solve and field integrals only) or 'none'."""
    t0 = time.time()
    prob = case.prob
    mode, score, modes = case.working_mode(f_guess)
    rs = fem3d.surface_resistance(mode.f, SIGMA_CU) * rough
    out = dict(f_GHz=mode.f, te_score=score, other_modes_GHz=sorted(m.f for m in modes if m is not mode),
               ndof=prob.ndof, elements=case.info["elements"], scale_used=case.info["scale_used"], order=prob.order)
    if q0 != "none":
        budget = prob.loss_budget(mode, rs, {k: v for k, v in WALL_GROUPS.items() if case.xf.loop is not None or "loop" not in k})
        out.update(q0_energy=budget["q0"], q_dielectric=budget["q_dielectric"], q_wall_energy=budget["q_wall"],
                   inv_q_dielectric=budget["dielectric"], inv_q_wall_energy=budget["wall"], electric_share=budget["electric_share"],
                   energy_balance=budget["energy_balance"])
    if q0 == "impedance":
        rs1 = fem3d.surface_resistance(1.0, SIGMA_CU) * rough
        lossy, lscore, _ = case.working_mode(mode.f, lossy=True, rs_wall=rs1, max_passes=1)
        out.update(f_lossy_GHz=lossy.f, q0=lossy.q, te_score_lossy=lscore)
        inv_d = sum(out["inv_q_dielectric"].values())
        inv_w = 1 / lossy.q - inv_d
        out["q_wall"] = 1 / inv_w if inv_w > 0 else math.inf
        tot = sum(out["inv_q_wall_energy"].values())
        out["inv_q_wall"] = {k: v / tot * inv_w for k, v in out["inv_q_wall_energy"].items()}
    elif q0 == "energy":
        out["q0"] = out["q0_energy"]
    if fill and case.xf.diamond:
        fl = case.filling(mode)
        out["filling"] = {k: v for k, v in fl.items() if k not in ("points", "h", "dv", "plate", "h2_total")}
        out.update(eta=fl["eta"], **case.mode_volume(mode))
        if "q0" in out:
            out["q0_eta"] = out["q0"] * fl["eta"]
        out.update(case.non_te(mode))
    out["seconds"] = round(time.time() - t0, 1)
    return out
