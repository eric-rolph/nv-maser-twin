"""S26 - field exposure and forces of the head.

What is modelled
  V  solver checks: force between cuboid magnets by three methods, the image in ideal steel against
     its boundary condition and against a mirror magnet, straight-wire and loop fields against closed
     forms, the steel-plate solver against the image method, the far field against a dipole; checks
     of the result code against the numbers of the panel's studies (pulls, swing, threshold, SAR)
  A  static field of the plate with real magnet material: 0.5 mT distances, field on every accessible
     surface behind the minimum walls and on the housing of the design basis, with the remanence
     band, the coldest magnet and other permeabilities; torque in a 1.5 T scanner
  B  pull towards steel: ideal half space (image method) for every face of the housing of the design
     basis, for surfaces at the minimum walls and at the holster distance; a finite steel plate of 1
     to 12 mm with its B-H curve; small steel objects
  C  field swing at the maser module when the head is reversed
  D  switched-gradient dB/dt in tissue for the gradient board
  E  local 10 g SAR of the RF coil over tissue (quasi-static, layers parallel to the skin)

Run:   python studies/validation/S26_exposure_forces/run.py            (10 to 20 min, 2 threads; through the queue)
       python studies/validation/S26_exposure_forces/run.py --quick    (under a minute, coarser grids)
Writes results.json and two figures next to this file.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
from scipy.integrate import trapezoid  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import ellipe, ellipk  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "S01_plate_as_built"))
import platelib as pl  # noqa: E402
from vp import ROOT, Record, basis  # noqa: E402

mm = 1e-3
MU0 = pl.MU0
G0 = 9.80665
B = basis()
EDGE, JOINT, FACE = B["plate_cube_edge_m"], B["plate_joint_nominal_m"], B["plate_face_to_skin_m"]
NX, NY, BR = B["plate_cubes_along_b0_count"], B["plate_cubes_across_count"], B["plate_remanence_T"]
BR_MAX = B["plate_remanence_range_T"][1]
DEPTHS = np.array(B["plate_depth_m"])
CENTRE = np.array([0.0, 0.0, -FACE - EDGE / 2])
HX, HY, HZ = (NX * (EDGE + JOINT) - JOINT) / 2, (NY * (EDGE + JOINT) - JOINT) / 2, EDGE / 2
T_REMANENCE = 20.0                          # temperature at which the data sheet states the remanence
# requirement lines that are not met and that waivers.json is about (see platelib.waiver_guard)
WAIVED_LINES = {"REQ-SAF-003": ["the same at the upper end of the remanence band", "least favourable case"],
                "REQ-SAF-004": ["the same at the upper end of the remanence band", "steel table at the upper end of the remanence band",
                                "built at the minimum wall of REQ-SAF-003"]}


# ---------------------------------------------------------------------------------------------- magnets and steel
def image_pull_rigid(c, h, axis, plane, br=BR):
    """Pull (N) of rigid cubes polarised along x towards an ideal steel half space: closed-form pair forces with the images."""
    ci = c.copy()
    ci[:, axis] = 2 * plane - c[:, axis]
    j_img = br if axis == 0 else -br            # normal component kept, tangential reversed
    _, f = pl.ay_pair(ci[:, None, :], h[:, None, :], j_img, c[None], h[None], br)
    return f.sum(axis=(0, 1))


def image_energy_rigid(c, h, axis, plane, br=BR):
    ci = c.copy()
    ci[:, axis] = 2 * plane - c[:, axis]
    e, _ = pl.ay_pair(ci[:, None, :], h[:, None, :], br if axis == 0 else -br, c[None], h[None], br)
    return 0.5 * float(e.sum())                 # the image is induced: half of the mutual energy


def steel_image_check(axis, chi_par, chi_perp):
    """Two cubes with a tilted easy axis next to an ideal steel plane normal to 'axis'.

    Returns (a) the largest difference between the magnetisation solved with image operations and that of the same
    magnet with its mirror magnet as explicit cells (normal component of the easy axis kept, tangential reversed),
    over the remanent magnetisation; (b) the largest tangential flux density on the steel plane over the largest
    normal one (zero on ideal steel); (c) the residual of the material law at the cell centres.
    """
    e0 = np.array([1.0, 0.3, 0.2]) / np.linalg.norm([1.0, 0.3, 0.2])
    cc = np.array([[0.0, 0.0, 0.0], [EDGE + JOINT, 0.0, 0.0]])
    plane = (1.5 * EDGE + JOINT + 5 * mm) if axis == 0 else EDGE / 2 + 2.6 * mm
    cs = pl.subdivide(cc, np.full(3, EDGE / 2), e0, BR / MU0, 2)
    ops = pl.steel_image((pl.IDENTITY,), axis, plane)
    pl.solve(cs, chi_par, chi_perp, ops)
    twin = pl.subdivide(cc, np.full(3, EDGE / 2), e0, BR / MU0, 2)
    cm, em = twin.c.copy(), -twin.e
    cm[:, axis] = 2 * plane - twin.c[:, axis]
    em[:, axis] = twin.e[:, axis]
    both = pl.solve(pl.Cells(np.vstack([twin.c, cm]), np.vstack([twin.h, twin.h]), np.vstack([twin.e, em]), np.concatenate([twin.mr, twin.mr])), chi_par, chi_perp)
    g = np.linspace(-0.03, 0.03, 13)
    aa, bb = np.meshgrid(g, g, indexing="ij")
    pts = np.zeros((aa.size, 3))
    pts[:, axis] = plane
    pts[:, [k for k in range(3) if k != axis]] = np.column_stack([aa.ravel(), bb.ravel()])
    b = pl.bfield(pts, cs, ops)
    bt = np.sqrt(np.clip((b**2).sum(axis=1) - b[:, axis] ** 2, 0.0, None))
    law = cs.m - cs.mr[:, None] * cs.e - np.einsum("iab,ib->ia", pl._chi_tensor(cs.e, chi_par, chi_perp), pl.hfield_inside(cs.c, cs, ops))
    return float(np.abs(both.m[:len(cs)] - cs.m).max() * MU0 / BR), float(bt.max() / np.abs(b[:, axis]).max()), float(np.abs(law).max() * MU0 / BR)


def perception_threshold(t_edge):
    """Median perception threshold (T/s) for a field ramp of duration t_edge (s): ICNIRP 2004, 20 (1 + 0.36 ms / t)."""
    return 20.0 * (1 + 0.36e-3 / t_edge)


def swing_on_reversal(bfun, distance, scale=1.0):
    """Change of the flux density (T) at 'distance' along B0 from the magnet centre when the head is turned end for end."""
    return 2 * float(np.linalg.norm(bfun((CENTRE + np.array([distance, 0.0, 0.0]))[None]))) * scale


def sar_per_watt(k_a2, frequency, r_total, density):
    """SAR (W/kg) per watt of average coil power.

    k_a2: conductivity times (vector potential per ampere)^2, averaged over the mass in question.  E = omega A,
    SAR = sigma E_rms^2 / rho, and the coil current follows from the power, I_rms^2 = P / R.
    """
    return k_a2 * (2 * math.pi * frequency) ** 2 / density / r_total


def steel_curve():
    """M(H) of low-carbon steel from the B-H table that the magnet memo took from the Industeel XC06 sheet."""
    sys.path.insert(0, str(ROOT / "studies" / "design_basis" / "maser_magnet"))
    import mmlib
    hh, bb = np.asarray(mmlib.XC06_H, float), np.asarray(mmlib.XC06_B, float)

    def m_of_h(h):
        b = np.interp(h, hh, bb) + MU0 * np.clip(h - hh[-1], 0.0, None)
        return b / MU0 - h
    return m_of_h, hh, bb


def steel_plate_pull(cubes, thickness, gap, layers, m_of_h=None, chi_linear=None, half=0.16, fine=0.07, cell=5 * mm, tol=1e-3, nq=6):
    """Pull (N) on the rigid plate from a finite steel plate whose near surface is 'gap' from the magnet face.

    Moment method for the steel (one quadrant, cells with uniform magnetisation), fixed-point iteration on the
    susceptibility of every cell; force on the magnet from the surface charges of its pole faces in the field of the steel.
    """
    nf = int(round(fine / cell))
    edges = np.concatenate([np.linspace(0, fine, nf + 1), np.geomspace(fine, half, 5)[1:]])
    zt = -FACE + gap
    ze = zt + np.asarray(layers, float) / layers[-1] * thickness
    mids = [0.5 * (e[1:] + e[:-1]) for e in (edges, edges, ze)]
    hal = [0.5 * (e[1:] - e[:-1]) for e in (edges, edges, ze)]
    cc = np.stack(np.meshgrid(*mids, indexing="ij"), -1).reshape(-1, 3)
    hh = np.stack(np.meshgrid(*hal, indexing="ij"), -1).reshape(-1, 3)
    ops = pl.mirror_ops(np.zeros(3), planes=(True, True, False))
    n = len(cc)
    nmat = np.zeros((n, 3, n, 3))
    for s, t, g in ops:
        nmat += np.transpose(pl._full(pl.ntensor(cc[:, None, :] - (cc * s + t)[None], hh[None])) * g[None, None, None, :], (0, 2, 1, 3))
    nmat = nmat.reshape(3 * n, 3 * n)
    h_ext = pl.bfield(cc, cubes) / MU0
    chi = np.full(n, chi_linear if chi_linear else m_of_h(100.0) / 100.0)
    its, change = 0, 0.0
    for its in range(1, 400):
        a = np.repeat(chi, 3)[:, None] * nmat
        a[np.diag_indices_from(a)] += 1.0
        m = scipy.linalg.solve(a, (chi[:, None] * h_ext).ravel(), check_finite=False).reshape(n, 3)
        if chi_linear:
            break
        hmag = np.linalg.norm(m, axis=1) / chi
        new = np.maximum(m_of_h(hmag) / np.maximum(hmag, 1e-9), 1e-3)
        change = float(np.max(np.abs(new / chi - 1)))
        chi = np.sqrt(chi * new)
        if change < tol:
            break
    steel = pl.Cells(cc, hh, [[1.0, 0, 0]], [0.0])
    steel.m = m
    u, v, w = pl.gauss_face(nq)
    f = np.zeros(3)
    for sgn in (1.0, -1.0):
        rel = np.stack([np.full_like(u, sgn), u, v], axis=1)
        p = (cubes.c[:, None, :] + rel[None] * cubes.h[:, None, :]).reshape(-1, 3)
        b = pl.bfield(p, steel, ops).reshape(len(cubes), len(u), 3)
        f += (sgn * BR / MU0) * np.einsum("cqk,q,c->k", b, w, cubes.h[:, 1] * cubes.h[:, 2])
    b_steel = MU0 * np.linalg.norm(m, axis=1)
    return dict(pull_N=float(f[2]), iterations=its, last_change_of_susceptibility=change, cells=n, steel_polarisation_max_T=float(b_steel.max()),
                fraction_of_cells_above_1p5_T=float(np.mean(b_steel > 1.5))), (steel, ops)


# ---------------------------------------------------------------------------------------------- currents
def segments_b(points, a, b):
    """Flux density per ampere of straight segments a -> b (closed form), summed over the segments."""
    out = np.zeros(points.shape)
    for a0, b0 in zip(a, b):
        r1, r2 = points - a0, points - b0
        n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        out += (np.cross(r1, r2) * ((n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=1))))[:, None])
    return MU0 / (4 * math.pi) * out


def rect_turns(x0, x1, y0, y1, n, pitch, sense, z):
    a, b = [], []
    for i in range(n):
        xa, xb, ya, yb = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        v = np.array([[xa, ya, z], [xb, ya, z], [xb, yb, z], [xa, yb, z], [xa, ya, z]])
        if sense < 0:
            v = v[::-1]
        a.extend(v[:-1])
        b.extend(v[1:])
    return a, b


def a_phi_loop(r, z, a, h):
    """Vector potential per ampere of a circular loop of radius a at height h."""
    r = np.maximum(r, 1e-9)
    k2 = np.minimum(4 * a * r / ((a + r) ** 2 + (z - h) ** 2), 1 - 1e-12)
    k = np.sqrt(k2)
    return MU0 / (math.pi * k) * np.sqrt(a / r) * ((1 - k2 / 2) * ellipk(k2) - ellipe(k2))


def main() -> None:
    quick = "--quick" in sys.argv
    rec = Record("S26", "Field exposure and forces of the head", __file__, quick=quick)
    t0 = time.time()
    s01 = HERE.parent / "S01_plate_as_built" / "results.json"
    chi_par, chi_perp, src = 0.05, 0.15, "data-sheet values as in S01 (no S01 results.json found)"
    if s01.exists():
        ins = json.loads(s01.read_text(encoding="utf-8"))["inputs"]
        chi_par, chi_perp = ins["recoil_permeability_parallel"]["value"] - 1, ins["recoil_permeability_perpendicular"]["value"] - 1
        src = "studies/validation/S01_plate_as_built/results.json (inputs)"
    rec.input("recoil_permeability", [1 + chi_par, 1 + chi_perp], src)
    limit_t = B["safe_static_field_public_limit_T"]

    c, h, e, mr = pl.plate_cubes(NX, NY, EDGE, JOINT, FACE, BR)
    rigid = pl.Cells(c, h, e, mr)
    n_sub = 2 if quick else 4
    cells, ops = pl.nominal_plate(NX, NY, EDGE, JOINT, FACE, BR, n_sub, chi_par, chi_perp)
    b_real = lambda p: pl.bfield(p, cells, ops)         # noqa: E731
    b_rigid = lambda p: pl.bfield(p, rigid)             # noqa: E731
    moment = float(cells.moment(ops)[0])

    # ------------------------------------------------------------------ V solver checks (forces)
    c1, c2, hc = np.zeros(3), np.array([EDGE + JOINT, 4 * mm, 3 * mm]), np.full(3, EDGE / 2)
    _, f_ay = pl.ay_pair(c1, hc, BR, c2, hc, BR)
    d = 1e-7
    f_en = np.array([-(pl.ay_pair(c1, hc, BR, c2 + d * np.eye(3)[k], hc, BR)[0] - pl.ay_pair(c1, hc, BR, c2 - d * np.eye(3)[k], hc, BR)[0]) / (2 * d) for k in range(3)])
    one = pl.Cells([c1], [hc], [[1.0, 0, 0]], [BR / MU0])
    f_ch, _ = pl.charge_force_torque(c2, hc, BR, lambda p: pl.bfield(p, one), nq=10, panels=20)
    rec.validate("force between two cubes 0.05 mm apart, offset sideways: closed form against the gradient of the closed-form energy",
                 value=float(np.linalg.norm(f_ay - f_en) / np.linalg.norm(f_ay)), expected=0.0, tolerance=1e-5, relative=False, reference="Akoun and Yonnet 1984; central difference of the energy")
    rec.validate("the same force by surface charges on the pole faces (Gauss quadrature)", value=float(np.linalg.norm(f_ch)), expected=float(np.linalg.norm(f_ay)),
                 tolerance=1e-2, reference="closed form")
    gap0 = FACE                                         # closed head face down: steel at the skin plane
    f_img = image_pull_rigid(c, h, 2, -FACE + gap0)
    dz = 1e-6
    f_img_en = -(image_energy_rigid(c, h, 2, -FACE + gap0 - dz) - image_energy_rigid(c, h, 2, -FACE + gap0 + dz)) / (2 * dz)
    rec.validate("pull of the rigid plate towards an ideal steel half space 7.0 mm from its face: pair forces against the energy gradient",
                 value=float(f_img[2]), expected=float(f_img_en), tolerance=1e-2, reference="virtual work, energy of the magnet with its image")
    n_in = 14 if quick else 40
    f_mx = pl.maxwell_force_plane(lambda p: 2 * b_rigid(p) * np.array([0.0, 0.0, 1.0]), 2, -FACE + gap0, n_inner=n_in)
    rec.validate("the same pull by the Maxwell stress on the steel surface", value=f_mx, expected=float(f_img[2]), tolerance=1e-2, reference="pair forces (closed form)")
    rec.validate("the same pull against the design-basis value", value=float(f_img[2]), expected=B["safe_pull_to_steel_table_N"], tolerance=2e-3, reference="safe_pull_to_steel_table_N (c1)")
    upper = np.array([0.0, 0.0, EDGE + 2 * mm])
    two = pl.Cells([np.zeros(3), upper], [hc, hc], [[1.0, 0, 0]], [BR / MU0])
    rec.validate("force between two cubes stacked 2 mm apart: Maxwell stress on the plane between them, normal and tangential field, against the closed form",
                 value=pl.maxwell_force_plane(lambda p: pl.bfield(p, two), 2, EDGE / 2 + 1 * mm, inner=0.03, n_inner=n_in), expected=-float(pl.ay_pair(np.zeros(3), hc, BR, upper, hc, BR)[1][2]),
                 tolerance=1e-2, reference="Akoun and Yonnet 1984; the stress integral gives the force on the lower cube")
    c1 = json.loads((ROOT / "studies/design_basis/_chief/c1_baseline_head/results.json").read_text(encoding="utf-8"))["cassettes"][f"{NX}x{NY}x1"]["C_static_field"]
    for key, axis, plane0, what in (("pull_to_steel_face_down_N", 2, -FACE, "in front of the skin face"), ("pull_to_steel_pole_end_N", 0, HX, "beyond a pole end")):
        dev = max(abs(float(np.abs(image_pull_rigid(c, h, axis, plane0 + float(k.split()[0]) * mm)[axis])) / v - 1) for k, v in c1[key].items())
        rec.validate(f"pull of the rigid plate towards an ideal half space {what} at {', '.join(k.split()[0] for k in c1[key])} mm: largest deviation from the chief engineer's values",
                     value=dev, expected=0.0, tolerance=2e-3, relative=False, reference="studies/design_basis/_chief/c1_baseline_head/results.json (magpylib, own image code)")
    for axis in (0, 2):
        twin_err, bt_ratio, law_err = steel_image_check(axis, chi_par, chi_perp)
        name = "along B0" if axis == 0 else "normal to the skin"
        rec.validate(f"image in ideal steel, plane {name}: magnetisation of two permeable cubes against the same cubes with their mirror magnet as explicit cells",
                     value=twin_err, expected=0.0, tolerance=1e-9, relative=False, reference="independent formulation: normal component of the image kept, tangential reversed")
        rec.validate(f"image in ideal steel, plane {name}: tangential flux density on the steel surface over the normal one", value=bt_ratio, expected=0.0, tolerance=1e-9,
                     relative=False, reference="boundary condition of infinitely permeable steel")
        rec.validate(f"image in ideal steel, plane {name}: residual of the material law at the cell centres, field from all cells and images", value=law_err, expected=0.0,
                     tolerance=1e-9, relative=False, reference="M = M_r e + chi H")
    far = np.array([[3.2, 0.0, CENTRE[2]]])
    rec.validate("field of the plate at 3.2 m along B0 against the point dipole", value=float(np.linalg.norm(b_real(far))), expected=2e-7 * moment / 3.2**3, tolerance=2e-3,
                 reference="mu0 m / (2 pi d^3)")

    # ------------------------------------------------------------------ A static field
    def contour(bfun, direction, level):
        dvec = np.asarray(direction, float)
        return brentq(lambda r: float(np.linalg.norm(bfun((CENTRE + r * dvec)[None])) - level), 0.15, 2.0)

    dirs = {"along B0": (1, 0, 0), "across": (0, 1, 0), "normal": (0, 0, 1)}
    cont = {k: dict(rigid_m=contour(b_rigid, v, 0.5e-3), real_material_m=contour(b_real, v, 0.5e-3),
                    real_material_upper_remanence_m=contour(b_real, v, 0.5e-3 * BR / BR_MAX)) for k, v in dirs.items()}
    rec.output("distance_of_0p5mT_from_magnet_centre", cont)
    rec.validate("0.5 mT distances of the rigid plate against the design-basis values", value=float(max(abs(cont[k]["rigid_m"] / ref - 1) for k, ref in
                 zip(dirs, B["plate_stray_0p5mT_distance_m"]))), expected=0.0, tolerance=2e-3, relative=False, reference="plate_stray_0p5mT_distance_m (c1)")
    wall_pole, wall_other = B["safe_wall_pole_end_min_m"], B["safe_wall_other_faces_min_m"]
    def face_max(bfun, axis, coord, half_a, half_b, seed=None):
        """Largest |B| on one quadrant of the plane axis = coord (|B| is even in the in-plane coordinates about the centre).

        The place is found with the rigid cubes on a coarse grid (or taken from 'seed'), the value on a fine patch of +-2 mm around it.
        """
        o = [k for k in range(3) if k != axis]

        def pts(aa, bb):
            p = np.zeros((aa.size, 3))
            p[:, axis] = coord
            p[:, o[0]] = CENTRE[o[0]] + aa.ravel()
            p[:, o[1]] = CENTRE[o[1]] + bb.ravel()
            return p

        if seed is None:
            aa, bb = np.meshgrid(np.linspace(0, half_a, 81), np.linspace(0, half_b, 81), indexing="ij")
            k = int(np.linalg.norm(b_rigid(pts(aa, bb)), axis=1).argmax())
            seed = (aa.ravel()[k], bb.ravel()[k])
        la = np.clip(seed[0] + np.linspace(-2 * mm, 2 * mm, 9 if quick else 17), 0, half_a)
        lb = np.clip(seed[1] + np.linspace(-2 * mm, 2 * mm, 9 if quick else 17), 0, half_b)
        aa, bb = np.meshgrid(la, lb, indexing="ij")
        p = pts(aa, bb)
        bm = np.linalg.norm(bfun(p), axis=1)
        k = int(bm.argmax())
        return float(bm[k]), p[k], (aa.ravel()[k], bb.ravel()[k])

    def surfaces(bfun, wp, ws, wb, seeds=None):
        """Largest field on the outer surfaces at the distances wp (pole ends), ws (sides), wb (back) from the magnet and on the skin plane."""
        ex, ey, ez = HX + wp, HY + ws, HZ + max(wb, FACE)
        sd = seeds or {}
        return {"pole end": face_max(bfun, 0, HX + wp, ey, ez, sd.get("pole end")), "side": face_max(bfun, 1, HY + ws, ex, ez, sd.get("side")),
                "back": face_max(bfun, 2, CENTRE[2] - HZ - wb, ex, ey, sd.get("back")), "skin face": face_max(bfun, 2, 0.0, ex, ey, sd.get("skin face"))}

    surf = surfaces(b_real, wall_pole, wall_other, wall_other)
    surf_r = surfaces(b_rigid, wall_pole, wall_other, wall_other)
    seeds = {k: v[2] for k, v in surf.items()}
    # the same surfaces with other permeabilities and a finer subdivision (the place of the largest field is kept)
    materials = {"1.05 along, 1.15 across (main model)": b_real}
    if not quick:
        cells6, ops6 = pl.nominal_plate(NX, NY, EDGE, JOINT, FACE, BR, 6, chi_par, chi_perp)
        materials["the same, 6 cells per cube edge"] = lambda p: pl.bfield(p, cells6, ops6)
    for label, cp, cq in (("isotropic 1.05", 0.05, 0.05), ("1.03 along, 1.12 across", 0.03, 0.12), ("1.05 along, 1.17 across", 0.05, 0.17))[slice(1, 2) if quick else slice(None)]:
        cv, ov = pl.nominal_plate(NX, NY, EDGE, JOINT, FACE, BR, n_sub, cp, cq)
        materials[label] = lambda p, cc=cv, oo=ov: pl.bfield(p, cc, oo)
    surf_m = {label: {k: v[0] for k, v in surfaces(bf, wall_pole, wall_other, wall_other, seeds).items()} for label, bf in materials.items()}
    up = BR_MAX / BR
    t_cold = pl.TEMPERATURE_RANGE_C[0]
    cold = 1 + B["plate_temperature_coefficient_per_K"] * (t_cold - T_REMANENCE)
    rec.validate("remanence of the coldest magnet over the remanence at 20 C", value=cold, expected=1.018, tolerance=1e-9, reference="by hand: -0.12 %/K, 15 K below 20 C: the magnet is stronger when cold")
    rec.input("coldest_magnet_temperature_C", t_cold, "brief of package vp-plate (5 to 40 C, as in S10); the design basis holds no temperature range for the head. "
              "Remanence at 20 C (Arnold N52 sheet), coefficient plate_temperature_coefficient_per_K")
    worst_label = {k: max(surf_m, key=lambda m: surf_m[m][k]) for k in ("pole end", "side", "back")}
    worst_field = {k: surf_m[worst_label[k]][k] * up * cold for k in worst_label}
    rec.output("largest_field_on_accessible_surfaces_T", {k: dict(real_material=v[0], rigid=surf_r[k][0], real_material_upper_remanence=v[0] * up,
                                                                  at_mm=((v[1] - CENTRE) / mm).round(2).tolist()) for k, v in surf.items()})
    rec.output("largest_field_behind_the_minimum_walls_by_material_model_T", dict(surf_m, **{"rigid (upper bound)": {k: v[0] for k, v in surf_r.items()}}))
    rec.output("largest_field_behind_the_minimum_walls_least_favourable_case_T",
               dict(field=worst_field, material_model=worst_label, remanence_T=BR_MAX, magnet_temperature_C=t_cold, factor_for_the_remanence_band=up, factor_for_the_cold_magnet=cold,
                    magnet_temperature_at_which_nominal_cubes_reach_the_limit_behind_the_back_wall_C=T_REMANENCE + (limit_t / surf["back"][0] - 1) / B["plate_temperature_coefficient_per_K"],
                    remanence_at_which_the_back_wall_is_at_the_limit_at_20C_T=dict(main_model=BR * limit_t / surf["back"][0],
                                                                                   least_favourable_material_model=BR * limit_t / max(v["back"] for v in surf_m.values()))))
    dist = pl.housing_distances(ROOT, (2 * HX, 2 * HY, 2 * HZ), FACE)
    rec.input("housing_of_the_design_basis", dict(outline_m=list(pl.housing_outline(ROOT)), magnet_to_outer_surface_m=dist),
              "DESIGN_BASIS.md 3.2, row 'Housing': about 126 x 118 x 38 mm (an estimate there; no key in design_basis.yaml). The housing is centred on the plate, its front is "
              "the skin plane. Second back distance: layout of system study s5 (outer back 34.2 mm behind the skin). S10 uses the same outline")
    surf_h = surfaces(b_real, dist["pole end"], dist["side"], dist["back, layout of the thermal study"])
    rec.output("largest_field_on_the_housing_of_the_design_basis_T", {k: dict(real_material=v[0], upper_remanence_and_coldest_magnet=v[0] * up * cold) for k, v in surf_h.items()})
    rec.validate("largest field of the rigid plate on the skin plane against the design-basis value", value=surf_r["skin face"][0], expected=B["plate_field_on_skin_plane_max_T"],
                 tolerance=5e-3, reference="plate_field_on_skin_plane_max_T (c1)")

    def wall_needed(face, scale, bfun=b_real):
        big = 0.03                                      # the largest field sits at the pole edges whatever the extent of the surface
        if face == "pole end":
            fn = lambda w: face_max(bfun, 0, HX + w, HY + big, HZ + big, surf[face][2])[0] * scale - limit_t          # noqa: E731
        elif face == "side":
            fn = lambda w: face_max(bfun, 1, HY + w, HX + big, HZ + big, surf[face][2])[0] * scale - limit_t          # noqa: E731
        else:
            fn = lambda w: face_max(bfun, 2, CENTRE[2] - HZ - w, HX + big, HY + big, surf[face][2])[0] * scale - limit_t   # noqa: E731
        return brentq(fn, 1.0 * mm, 12 * mm, xtol=2e-6)

    walls = {f: dict(nominal_remanence_mm=wall_needed(f, 1.0) / mm, upper_remanence_mm=wall_needed(f, up) / mm,
                     least_favourable_case_mm=wall_needed(f, up * cold, materials[worst_label[f]]) / mm) for f in ("pole end", "side", "back")}
    rec.output("wall_needed_for_400mT", walls)
    torque = moment * 1.5
    rec.output("dipole_moment_A_m2", dict(real_material=moment, rigid=float(rigid.moment()[0]), basis=B["plate_dipole_moment_A_m2"]))
    rec.output("torque_in_1p5T_scanner_N_m", dict(real_material=torque, upper_remanence=torque * BR_MAX / BR, basis=B["safe_torque_in_1p5T_scanner_N_m"]))

    # ------------------------------------------------------------------ B pull towards steel
    def pull_real(axis, plane, cp=chi_par, cq=chi_perp):
        planes = tuple(k != axis for k in range(3))
        origin = CENTRE
        cs = pl.subdivide(c, h, e, mr, 2)
        keep = np.all((cs.c - origin)[:, [k for k in range(3) if k != axis]] > 0, axis=1)
        cs = cs.select(keep)
        os_ = pl.steel_image(pl.mirror_ops(origin, planes), axis, plane)
        pl.solve(cs, cp, cq, os_)
        nvec = np.zeros(3)
        nvec[axis] = 1.0
        shift = np.where(nvec > 0, 0.0, CENTRE)        # the quadrature is centred on the magnet
        return abs(pl.maxwell_force_plane(lambda p: pl.bfield(p + shift, cs, os_[:len(os_) // 2]) * 2 * nvec, axis, plane, n_inner=n_in))

    def steel_plane(face, distance):
        """Axis and position of a steel surface 'distance' away from a face of the magnet."""
        return {"skin face": (2, -FACE + distance), "back": (2, CENTRE[2] - HZ - distance), "pole end": (0, HX + distance), "side": (1, HY + distance)}[face]

    def pull(face, distance):
        axis, plane = steel_plane(face, distance)
        fr = float(np.abs(image_pull_rigid(c, h, axis, plane)[axis]))
        return dict(magnet_to_steel_mm=distance / mm, rigid_N=fr, rigid_upper_remanence_N=fr * up**2, real_material_N=None if quick else pull_real(axis, plane))

    for face, distance in (("pole end", wall_pole), ("back", wall_other))[:1 if quick else 2]:
        axis, plane = steel_plane(face, distance)
        rec.validate(f"pull by the Maxwell stress on the steel surface with the solved magnet and its image, permeability set to 1: {face}, {distance / mm:g} mm, against the pair forces",
                     value=pull_real(axis, plane, 0.0, 0.0), expected=float(np.abs(image_pull_rigid(c, h, axis, plane)[axis])), tolerance=1e-2,
                     reference="closed-form forces between the cubes and their images; the two paths share no code beyond the field of a cuboid")
    holster = B["safe_holster_steel_distance_min_m"]
    pulls = {"skin face down": pull("skin face", FACE),
             "housing of the design basis": {"back down, housing 38 mm deep": pull("back", dist["back"]),
                                             "back down, layout of the thermal study": pull("back", dist["back, layout of the thermal study"]),
                                             "pole end down": pull("pole end", dist["pole end"]), "side down": pull("side", dist["side"])},
             "outer surface at the minimum wall of REQ-SAF-003": {"back down": pull("back", wall_other), "pole end down": pull("pole end", wall_pole),
                                                                  "side down": pull("side", wall_other)}}
    rec.validate("pull with the back 2.6 mm from steel against the pull with steel 2.6 mm in front of the skin face (the plate is the same from both sides)",
                 value=pulls["outer surface at the minimum wall of REQ-SAF-003"]["back down"]["rigid_N"], expected=float(image_pull_rigid(c, h, 2, -FACE + wall_other)[2]),
                 tolerance=1e-9, reference="mirror symmetry of the plate about its mid-plane")
    hol = {"skin face or back": steel_plane("skin face", holster), "pole end": steel_plane("pole end", holster), "side": steel_plane("side", holster)}
    pull_h = {k: float(np.abs(image_pull_rigid(c, h, a, p)[a])) for k, (a, p) in hol.items()}
    pull_h_real = None if quick else pull_real(*hol["skin face or back"])
    pull_txt = float(re.findall(r"pull ([0-9.]+) N", B["requirements"]["REQ-SAF-004"]["value"])[0])
    rec.output("pull_to_thick_steel_closed_head_N", pulls)
    rec.output("pull_at_holster_distance_N", dict(rigid=pull_h, rigid_upper_remanence={k: v * up**2 for k, v in pull_h.items()}, real_material_skin_face_or_back=pull_h_real,
                                                  head_weight_N=B["sys_head_mass_budget_kg"] * G0,
                                                  distance_for_the_stated_pull_at_the_upper_remanence_mm=brentq(
                                                      lambda g: image_pull_rigid(c, h, 2, -FACE + g)[2] * up**2 - pull_txt, 20 * mm, 60 * mm) / mm))
    gaps = np.array([2.6, 5, 7, 10, 15, 20, 25, 30, 35, 40, 50, 60]) * mm
    pull_curve = [float(image_pull_rigid(c, h, 2, -FACE + g)[2]) for g in gaps]
    weight = B["sys_head_mass_budget_kg"] * G0
    gap_weight = brentq(lambda g: image_pull_rigid(c, h, 2, -FACE + g)[2] - weight, 20 * mm, 150 * mm)
    rec.output("pull_face_to_thick_steel_against_gap", dict(gap_mm=(gaps / mm).tolist(), rigid_N=pull_curve, gap_at_which_the_pull_equals_the_head_weight_mm=gap_weight / mm))

    m_of_h, hh_t, bb_t = steel_curve()
    rec.input("steel_B_H_table", dict(H_A_per_m=hh_t.tolist(), B_T=bb_t.tolist()),
              "L via the magnet memo: Industeel XC06 sheet as held in studies/design_basis/maser_magnet/mmlib.py (not opened here); above the table dB/dH = mu0")
    cell = 10 * mm if quick else 5 * mm
    nq_s = 4 if quick else 6
    thick, _ = steel_plate_pull(rigid, 40 * mm, gap0, [0, 2, 6, 14, 40], chi_linear=2000.0, cell=cell, nq=nq_s)
    rec.validate("steel-plate solver: 40 mm plate of constant permeability 2000, 0.32 m square, against the ideal half space", value=thick["pull_N"], expected=float(f_img[2]),
                 tolerance=0.05, reference="image method; the plate is finite and its permeability is finite")
    plates = {}
    for t_mm in ((1.0,) if quick else (1.0, 1.5, 2.0, 3.0, 6.0, 12.0)):
        layers = [0, 1] if t_mm <= 1.5 else ([0, 1, 2] if t_mm <= 6.0 else [0, 1, 3, 6])
        r, sol = steel_plate_pull(rigid, t_mm * mm, gap0, layers, m_of_h=m_of_h, cell=cell, nq=nq_s)
        r["fraction_of_ideal"] = r["pull_N"] / float(f_img[2])
        plates[f"{t_mm} mm"] = r
        if t_mm == 3.0:
            steel3, ops3 = sol
            f3 = pl.maxwell_force_plane(lambda p: b_rigid(p) + pl.bfield(p, steel3, ops3), 2, -FACE + gap0 / 2, n_inner=24)
            rec.validate("pull towards the 3 mm steel plate: surface charges of the magnet against the Maxwell stress on the mid-gap plane", value=r["pull_N"], expected=f3,
                         tolerance=1e-2, reference="two force methods on the same solution")
    rec.output("pull_face_down_on_steel_plate_with_B_H_curve_N", plates)
    print(f"  steel plates done, {time.time() - t0:.0f} s", flush=True)

    # small steel objects: pull over weight
    ms_steel, rho_steel = float(m_of_h(1e5)), 7850.0
    rec.input("steel_object", dict(saturation_magnetisation_A_per_m=ms_steel, density_kg_per_m3=rho_steel),
              "saturation from the B-H table above; density E (handbook value for carbon steel)")

    def pull_over_weight(p, n_demag):
        bm = float(np.linalg.norm(b_real(p[None])))
        g = np.array([(np.linalg.norm(b_real((p + 5e-4 * np.eye(3)[k])[None])) - np.linalg.norm(b_real((p - 5e-4 * np.eye(3)[k])[None]))) / 1e-3 for k in range(3)])
        return min(bm / (MU0 * n_demag), ms_steel) * float(np.linalg.norm(g)) / (rho_steel * G0)

    proj = {}
    start = {"along B0": HX + B["safe_wall_pole_end_min_m"], "across": HY + B["safe_wall_other_faces_min_m"], "normal": HZ + FACE}      # the housing surface
    for shape, nd in (("steel ball (demagnetising factor 1/3)", 1 / 3), ("needle or paper clip, 20:1 (0.0068)", 0.0068)):
        proj[shape] = {}
        for k, v in dirs.items():
            fn = lambda r: pull_over_weight(CENTRE + r * np.asarray(v, float), nd) - 1.0      # noqa: E731
            proj[shape][k] = brentq(fn, start[k], 1.5) if fn(start[k]) > 0 else start[k]
            proj[shape][k + ", pull over weight on the housing surface"] = fn(start[k]) + 1.0
    rec.output("distance_from_magnet_centre_at_which_the_pull_on_a_steel_object_equals_its_weight_m", proj)

    # ------------------------------------------------------------------ C maser module
    lim_swing = B["maser_drift_locked_max_T"]
    d_no, d_can, can = B["sys_maser_module_distance_no_can_min_m"], B["sys_maser_module_distance_with_can_min_m"], B["sys_maser_module_can_small_signal_factor_min"]
    rec.validate("distance at which the field of the rigid plate swings by 2.3 uT on reversal against the chief engineer's value",
                 value=brentq(lambda x: swing_on_reversal(b_rigid, x) - lim_swing, 1.0, 6.0), expected=c1["maser_module_distance_m_for_2p3uT_swing"]["shield_factor_1.0"],
                 tolerance=1e-3, reference="studies/design_basis/_chief/c1_baseline_head/results.json (point dipole of 151.3 A m2)")
    swing = lambda dist: swing_on_reversal(b_real, dist, up)      # noqa: E731
    sw = dict(at_3p2_m_no_can_T=swing(d_no), at_2p0_m_in_can_T=swing(d_can) / can, at_2p0_m_no_can_T=swing(d_can),
              distance_for_the_limit_no_can_m=brentq(lambda x: swing(x) - lim_swing, 1.0, 6.0),
              distance_for_the_limit_in_can_m=brentq(lambda x: swing(x) / can - lim_swing, 0.8, 6.0), remanence_T=BR_MAX,
              note="head reversed end for end with its moment pointing at the module (worst direction); upper remanence")
    rec.output("field_swing_at_maser_module", sw)

    # ------------------------------------------------------------------ D switched gradients
    zg, n_t, pitch = -B["grad_board_behind_skin_m"], 8, 0.8 * mm
    rec.input("gradient_board_geometry", dict(turns_per_section=n_t, pitch_m=pitch, x_section_m=[0.010, 0.036, -0.030, 0.030], y_section_m=[0.001, 0.036, 0.001, 0.030]),
              "imaging memo s04 as rebuilt in studies/design_basis/system/s8_emf_safety/run.py; the basis holds the plane (grad_board_behind_skin_m) and the efficiencies")
    gx = [np.concatenate(x) for x in zip(rect_turns(10 * mm, 36 * mm, -30 * mm, 30 * mm, n_t, pitch, +1, zg), rect_turns(-36 * mm, -10 * mm, -30 * mm, 30 * mm, n_t, pitch, +1, zg))]
    gy = [np.concatenate(x) for x in zip(rect_turns(1 * mm, 36 * mm, 1 * mm, 30 * mm, n_t, pitch, +1, zg), rect_turns(-36 * mm, -1 * mm, 1 * mm, 30 * mm, n_t, pitch, -1, zg),
                                         rect_turns(-36 * mm, -1 * mm, -30 * mm, -1 * mm, n_t, pitch, +1, zg), rect_turns(1 * mm, 36 * mm, -30 * mm, -1 * mm, n_t, pitch, -1, zg))]
    sq = rect_turns(-0.05, 0.05, -0.05, 0.05, 1, 0.0, +1, 0.0)
    rec.validate("straight-segment field: centre of a square loop of 0.1 m", value=float(segments_b(np.zeros((1, 3)), *sq)[0, 2]), expected=2 * math.sqrt(2) * MU0 / (math.pi * 0.1),
                 tolerance=1e-9, reference="closed form 2 sqrt(2) mu0 I / (pi a)")

    def eff(coil, depth, axis):
        s = np.zeros(3)
        s[axis] = 0.25 * mm
        p = np.array([0.0, 0.0, depth])
        return float((segments_b((p + s)[None], *coil)[0, 0] - segments_b((p - s)[None], *coil)[0, 0]) / (2 * s[axis]))

    eff_x, eff_y = [abs(eff(gx, z, 0)) for z in DEPTHS], [abs(eff(gy, z, 1)) for z in DEPTHS]
    rec.validate("gradient board, x section: efficiency at the four depths against the design basis", value=float(np.max(np.abs(np.array(eff_x) / np.array(B["grad_x_efficiency_min_T_per_m_per_A"]) - 1))),
                 expected=0.0, tolerance=0.05, relative=False, reference="grad_x_efficiency_min_T_per_m_per_A (two digits)")
    rec.validate("gradient board, y section: efficiency at the four depths against the design basis", value=float(np.max(np.abs(np.array(eff_y) / np.array(B["grad_y_efficiency_min_T_per_m_per_A"]) - 1))),
                 expected=0.0, tolerance=0.05, relative=False, reference="grad_y_efficiency_min_T_per_m_per_A (two digits)")
    step = 1.0 * mm if quick else 0.5 * mm
    xs, ys, zs = np.arange(0, 45.01 * mm, step), np.arange(0, 40.01 * mm, step), np.array([0.0, 0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30]) * mm
    gp = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    i_op, i_lim, t_edge = B["grad_current_operating_max_A"], B["grad_current_hardware_limit_A"], B["grad_rise_time_max_s"]
    thr = perception_threshold(t_edge)
    s8 = ROOT / "studies" / "design_basis" / "system" / "s8_emf_safety"
    s8_res = json.loads((s8 / "results.json").read_text(encoding="utf-8"))
    rec.validate("perception threshold at the edge time of system study s8 against its value", value=perception_threshold(s8_res["G_gradients"]["limits"]["tau_ms"] * 1e-3),
                 expected=s8_res["G_gradients"]["limits"]["median_perception_threshold_T_per_s"], tolerance=1e-9, reference="studies/design_basis/system/s8_emf_safety/results.json")
    step_limit = 0.8 * 20.0 * 0.36e-3
    rec.input("stimulation_limit", dict(perception_threshold_T_per_s=thr, normal_mode_fraction=0.8, field_step_limit_any_edge_T=step_limit),
              "L via the system memo (s8): ICNIRP 2004, dB/dt = 20 (1 + 0.36 ms / tau) T/s, 80 % in normal operation; not opened here. "
              "For a ramp of any length the ratio to the limit is at most (field step) / (0.8 x 20 T/s x 0.36 ms)")
    grad = {}
    for name, coil in (("x section", gx), ("y section", gy)):
        bm = np.linalg.norm(segments_b(gp, *coil), axis=1)
        k = int(bm.argmax())
        grad[name] = dict(largest_B_in_tissue_T_per_A=float(bm[k]), at_mm=(gp[k] / mm).tolist(), dBdt_at_operating_current_T_per_s=float(bm[k] * i_op / t_edge),
                          fraction_of_perception_threshold=float(bm[k] * i_op / t_edge / thr), field_step_at_hardware_limit_T=float(bm[k] * i_lim),
                          fraction_of_any_edge_limit_at_hardware_limit=float(bm[k] * i_lim / step_limit),
                          largest_B_by_depth_T_per_A={f"{z / mm:g} mm": float(bm.reshape(len(xs), len(ys), len(zs))[:, :, j].max()) for j, z in enumerate(zs)})
    rec.output("switched_gradients", grad)
    worst_g = max(grad.values(), key=lambda v: v["largest_B_in_tissue_T_per_A"])

    # ------------------------------------------------------------------ E SAR
    radii = np.linspace(B["coil_radius_inner_m"], B["coil_radius_outer_m"], B["coil_turns_count"])
    z_coil = -B["coil_wire_centre_to_skin_m"]
    z_img = 2 * (z_coil - B["rf_shield_behind_coil_m"]) - z_coil
    a_coil = lambda r, z: sum(a_phi_loop(r, z, a, z_coil) - a_phi_loop(r, z, a, z_img) for a in radii)       # noqa: E731
    dr = 1e-6
    rec.validate("loop potential: B on the axis of a loop from (2 / r) A at small r", value=float(2 * a_phi_loop(np.array([dr]), 10 * mm, 13.5 * mm, 0.0)[0] / dr),
                 expected=MU0 * (13.5 * mm) ** 2 / (2 * ((13.5 * mm) ** 2 + (10 * mm) ** 2) ** 1.5), tolerance=1e-6, reference="closed form")
    b1 = np.array([2 * a_coil(np.array([dr]), z)[0] / dr for z in DEPTHS])
    rec.validate("RF coil over its shield: B1 per ampere on the axis at the four depths against the design basis", value=float(np.max(np.abs(b1 / np.array(B["coil_b1_perp_per_ampere_min_T_per_A"]) - 1))),
                 expected=0.0, tolerance=0.03, relative=False, reference="coil_b1_perp_per_ampere_min_T_per_A (two to three digits)")
    sigma_m, rho_m = 0.55, 1050.0
    layered = [("skin", 1.5 * mm, 0.30), ("fat", 3.0 * mm, 0.04), ("muscle", None, sigma_m)]
    rec.input("tissue", dict(muscle_conductivity_S_per_m=sigma_m, density_kg_per_m3=rho_m, layered_case=[dict(tissue=n, thickness_m=t, conductivity_S_per_m=s) for n, t, s in layered]),
              "E: muscle value of the imaging memo (0.55 S/m, 1050 kg/m3) as used in system study s8; skin and fat conductivities are estimates for 2 to 3 MHz, "
              "not taken from a source opened here. The requirement value uses muscle from the skin down (upper bound, since muscle conducts best)")
    side = (0.010 / rho_m) ** (1 / 3)
    dg = 1.0 * mm if quick else 0.5 * mm
    g1 = np.arange(-45 * mm, 45.01 * mm, dg)
    zc = np.arange(dg / 2, side, dg)
    rr = np.hypot(*np.meshgrid(g1, g1, indexing="ij"))
    a2 = np.array([a_coil(rr, z) ** 2 for z in zc])                      # (z, x, y)
    nwin = int(round(side / dg))

    def sar10(sig_of_z):
        w = np.array([sig_of_z(z) for z in zc])
        return float(uniform_filter((a2 * w[:, None, None]).mean(axis=0), size=nwin, mode="constant").max())

    def sig_layers(z):
        d = 0.0
        for _, t, s in layered:
            if t is None or z < d + t:
                return s
            d += t
        return layered[-1][2]

    k_h, k_l = sar10(lambda z: sigma_m), sar10(sig_layers)
    freqs, r_tot = np.array(B["plate_larmor_Hz"]), np.array(B["coil_resistance_total_ohm"])
    p_avg = B["rf_average_power_limit_W"]
    sar_h = sar_per_watt(k_h, freqs, r_tot, rho_m) * p_avg
    sar_l = sar_per_watt(k_l, freqs, r_tot, rho_m) * p_avg
    s8_point = re.findall(r'"5 mm": dict\(f=([0-9.e]+), r_tot=([0-9.]+),', (s8 / "run.py").read_text(encoding="utf-8"))
    assert len(s8_point) == 1, s8_point
    rec.validate("10 g SAR per watt at the operating point of system study s8 (4.176 MHz, 0.130 ohm, the same coil) against its value",
                 value=float(sar_per_watt(k_h, float(s8_point[0][0]), float(s8_point[0][1]), rho_m)), expected=s8_res["R_rf"]["SAR"]["5 mm"]["SAR10g_per_W_of_coil_power"],
                 tolerance=0.03, reference="studies/design_basis/system/s8_emf_safety (the model behind the 0.38 W/kg of the design basis)")
    peak = float((a_coil(np.linspace(0.1, 40, 400) * mm, 0.0) ** 2).max()) * sigma_m * (2 * math.pi * freqs) ** 2 / rho_m * p_avg / r_tot
    rg = np.linspace(0.05, 200, 1200 if quick else 3000) * mm
    zg2 = np.concatenate([np.linspace(0.0, 30, 181 if quick else 451), np.linspace(30.2, 300, 300 if quick else 900)]) * mm
    rg2, zz2 = np.meshgrid(rg, zg2, indexing="ij")
    int_a2 = float(trapezoid(trapezoid(a_coil(rg2, zz2) ** 2 * 2 * math.pi * rg2, zg2, axis=1), rg))
    r_tissue = sigma_m * (2 * math.pi * freqs) ** 2 * int_a2
    rec.validate("tissue loss resistance of the coil at 3.68 MHz against the imaging memo (1.6 mohm)", value=float(sigma_m * (2 * math.pi * 3.68e6) ** 2 * int_a2), expected=1.6e-3,
                 tolerance=0.10, reference="imaging memo 4.5.2 as quoted in system study s8 (independent model of the panel)")
    rec.output("sar", dict(ten_gram_cube_side_m=side, sar10g_muscle_from_the_skin_W_per_kg=sar_h.tolist(), sar10g_layered_W_per_kg=sar_l.tolist(), point_sar_on_the_skin_W_per_kg=peak.tolist(),
                           average_coil_power_W=p_avg, tissue_loss_resistance_ohm=r_tissue.tolist(), share_of_coil_power_absorbed_in_tissue=(r_tissue / r_tot).tolist(),
                           b1_on_axis_T_per_A=b1.tolist()))

    # ------------------------------------------------------------------ requirements
    marked = [float(x) for x in re.findall(r"([0-9.]+) (?:along|in)", B["requirements"]["REQ-PLT-010"]["value"])]
    assert len(marked) == 2, marked
    rec.require("REQ-PLT-010", "0.5 mT distance along B0 from the magnet centre, real material, upper remanence", value=cont["along B0"]["real_material_upper_remanence_m"], unit="m",
                limit=marked[0], comparison="<=", note=f"nominal remanence {cont['along B0']['real_material_m']:.3f} m; rigid model {cont['along B0']['rigid_m']:.3f} m")
    rec.require("REQ-PLT-010", "0.5 mT distance in the other directions, real material, upper remanence", unit="m", limit=marked[1], comparison="<=",
                value=max(cont["across"]["real_material_upper_remanence_m"], cont["normal"]["real_material_upper_remanence_m"]))
    worst_pole = surf["pole end"][0]
    worst_other = max(surf["side"][0], surf["back"][0])
    spread = {k: [min(v[k] for v in surf_m.values()) * 1e3, max(v[k] for v in surf_m.values()) * 1e3] for k in ("pole end", "back")}
    rec.require("REQ-SAF-003", "largest field on the accessible surface behind the 5.0 mm wall at the pole ends, nominal remanence at 20 C", value=worst_pole, unit="T", limit=limit_t, comparison="<=",
                note=f"wall needed for 400 mT: {walls['pole end']['nominal_remanence_mm']:.2f} mm; other permeabilities and subdivisions: {spread['pole end'][0]:.1f} to {spread['pole end'][1]:.1f} mT")
    rec.require("REQ-SAF-003", "largest field on the accessible surface behind the 2.6 mm walls (sides and back), nominal remanence at 20 C", value=worst_other, unit="T", limit=limit_t, comparison="<=",
                note=f"side {surf['side'][0] * 1e3:.0f} mT, back {surf['back'][0] * 1e3:.1f} mT: at the limit, not inside it. Other permeabilities and subdivisions: back {spread['back'][0]:.1f} to "
                     f"{spread['back'][1]:.1f} mT, rigid {surf_r['back'][0] * 1e3:.1f} mT; wall needed: side {walls['side']['nominal_remanence_mm']:.2f} mm, back {walls['back']['nominal_remanence_mm']:.2f} mm")
    rec.require("REQ-SAF-003", "the same at the upper end of the remanence band (1.48 T), 20 C: pole ends; sides and back", value=max(worst_pole, worst_other) * up, unit="T", limit=limit_t,
                comparison="<=", note=f"walls needed at 1.48 T: pole end {walls['pole end']['upper_remanence_mm']:.2f} mm, side {walls['side']['upper_remanence_mm']:.2f} mm, "
                                      f"back {walls['back']['upper_remanence_mm']:.2f} mm")
    rec.require("REQ-SAF-003", f"least favourable case behind the minimum walls: 1.48 T, magnet at {t_cold:g} C, the permeability with the largest field: pole ends; sides and back",
                value=max(worst_field.values()), unit="T", limit=limit_t, comparison="<=",
                note=f"pole end {worst_field['pole end'] * 1e3:.0f} mT, side {worst_field['side'] * 1e3:.0f} mT, back {worst_field['back'] * 1e3:.0f} mT; walls needed: pole end "
                     f"{walls['pole end']['least_favourable_case_mm']:.2f} mm, side {walls['side']['least_favourable_case_mm']:.2f} mm, back {walls['back']['least_favourable_case_mm']:.2f} mm")
    rec.require("REQ-SAF-003", "largest field on the outer surfaces of the housing of the design basis (about 126 x 118 x 38 mm) at 1.48 T and the coldest magnet: pole end, side, back",
                value=[surf_h[k][0] * up * cold for k in ("pole end", "side", "back")], unit="T",
                note=f"magnet to surface {dist['pole end'] / mm:.1f}, {dist['side'] / mm:.1f} and {dist['back, layout of the thermal study'] / mm:.1f} mm: the housing of the basis is far thicker than the minimum walls")
    up2 = up**2
    rec.require("REQ-SAF-004", "pull towards thick steel 35 mm from the skin face or the back (worst face), rigid magnet, nominal remanence", value=max(pull_h.values()), unit="N",
                limit=pull_txt + 0.5, comparison="<=",
                note=f"basis text: {pull_txt:g} N (rounded); real material {pull_h_real if pull_h_real is None else round(pull_h_real, 1)} N; pole end {pull_h['pole end']:.1f} N, side {pull_h['side']:.1f} N; head weight {weight:.1f} N")
    rec.require("REQ-SAF-004", "the same at the upper end of the remanence band (1.48 T)", value=max(pull_h.values()) * up2, unit="N", limit=pull_txt + 0.5, comparison="<=",
                note="forces go with the square of the remanence")
    basis_faces = dict(pulls["housing of the design basis"], **{"skin face down": pulls["skin face down"]})
    worst_basis = max(basis_faces, key=lambda k: basis_faces[k]["rigid_N"])
    rec.require("REQ-SAF-004", "pull of the closed head towards a thick steel table, housing of the design basis, worst face down, nominal remanence", value=basis_faces[worst_basis]["rigid_N"],
                unit="N", limit=B["safe_pull_to_steel_table_N"] * 1.005, comparison="<=",
                note=f"worst face: {worst_basis}; " + "; ".join(f"{k} ({v['magnet_to_steel_mm']:.1f} mm): {v['rigid_N']:.0f} N" for k, v in basis_faces.items()))
    rec.require("REQ-SAF-004", "pull on a thick steel table at the upper end of the remanence band (1.48 T), housing of the design basis, worst face down",
                value=basis_faces[worst_basis]["rigid_N"] * up2, unit="N", limit=B["safe_pull_to_steel_table_N"] * 1.005, comparison="<=")
    at_min = pulls["outer surface at the minimum wall of REQ-SAF-003"]
    rec.require("REQ-SAF-004", "pull on a thick steel table if an outer surface that can rest on steel is built at the minimum wall of REQ-SAF-003, worst face down, nominal remanence",
                value=max(v["rigid_N"] for v in at_min.values()), unit="N", limit=B["safe_pull_to_steel_table_N"] * 1.005, comparison="<=",
                note="; ".join(f"{k} ({v['magnet_to_steel_mm']:.1f} mm): {v['rigid_N']:.0f} N" for k, v in at_min.items()) +
                     f"; the {B['safe_pull_to_steel_table_N']:.0f} N of the basis hold as long as no such surface is nearer to the magnet than the skin face ({FACE / mm:.1f} mm)")
    rec.require("REQ-SAF-009", "0.5 mT distance along B0 against the marked implant keep-out, real material, upper remanence", value=cont["along B0"]["real_material_upper_remanence_m"],
                unit="m", limit=B["safe_implant_keepout_m"], comparison="<=")
    rec.require("REQ-SAF-009", "torque in a 1.5 T scanner, real material: nominal and upper remanence", value=[torque, torque * BR_MAX / BR], unit="N m",
                note=f"basis {B['safe_torque_in_1p5T_scanner_N_m']} N m (rigid model)")
    rec.require("REQ-SYS-007", "field swing at the maser module 3.2 m away when the head is reversed, no can, upper remanence", value=sw["at_3p2_m_no_can_T"], unit="T", limit=lim_swing,
                comparison="<=", note=f"limit: maser_drift_locked_max_T; distance for the limit {sw['distance_for_the_limit_no_can_m']:.2f} m")
    rec.require("REQ-SYS-007", "the same at 2.0 m inside a can of small-signal factor 4.1", value=sw["at_2p0_m_in_can_T"], unit="T", limit=lim_swing, comparison="<=",
                note=f"distance for the limit {sw['distance_for_the_limit_in_can_m']:.2f} m")
    rec.require("REQ-SAF-010", "switched-gradient dB/dt in tissue at 8 A and 30 us edges over the perception threshold, worse section", value=worst_g["fraction_of_perception_threshold"],
                unit="fraction", limit=0.8, comparison="<=", note="; ".join(f"{k}: {v['dBdt_at_operating_current_T_per_s']:.0f} T/s" for k, v in grad.items()) + f" against {thr:.0f} T/s; "
                "eddy currents in the RF shield and the magnet are left out (they slow the edge)")
    rec.require("REQ-GRD-004", "field step in tissue at the 10 A hardware limit over the limit for any edge time, worse section", value=worst_g["fraction_of_any_edge_limit_at_hardware_limit"],
                unit="fraction", limit=1.0, comparison="<=", note=f"limit {step_limit * 1e3:.2f} mT")
    rec.require("REQ-SEQ-009", "local 10 g SAR at 1 W average coil power, muscle from the skin down, worst station", value=float(sar_h.max()), unit="W/kg", limit=B["perf_sar_10g_max_W_per_kg"],
                comparison="<=", note=f"stations {np.round(sar_h, 3).tolist()} W/kg; with a skin and fat layer {np.round(sar_l, 3).tolist()} W/kg")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    xx, zz = np.linspace(-0.5, 0.5, 101), np.linspace(-0.5, 0.5, 101)
    gxx, gzz = np.meshgrid(xx, zz, indexing="ij")
    pp = np.column_stack([gxx.ravel() + CENTRE[0], np.full(gxx.size, 1e-4), gzz.ravel() + CENTRE[2]])
    bm = np.linalg.norm(b_rigid(pp), axis=1).reshape(gxx.shape)
    cs = ax[0].contour(xx, zz, np.log10(bm * 1e3).T, levels=np.log10([0.05, 0.1, 0.5, 3, 40, 400]), colors=["C0", "C0", "C3", "C1", "C1", "k"])
    ax[0].clabel(cs, fmt=lambda v: f"{10**v:g} mT", fontsize=7)
    ax[0].set(xlabel="along B0 from the magnet centre (m)", ylabel="normal to the skin (m)", title="static field (plane y = 0)", aspect="equal")
    ax[1].semilogy(gaps / mm, pull_curve, "o-", label="thick steel, any size (image)")
    ax[1].axhline(weight, color="k", ls="--", lw=0.8, label="weight of the head")
    for k, v in plates.items():
        ax[1].plot([gap0 / mm], [v["pull_N"]], "s", ms=4, label=f"steel plate {k}")
    ax[1].set(xlabel="steel to magnet face (mm)", ylabel="pull (N)")
    ax[1].legend(fontsize=6)
    rl = np.linspace(0.08, 0.5, 40)
    for (shape, nd), colr in zip((("steel ball", 1 / 3), ("needle 20:1", 0.0068)), ("C0", "C3")):
        ax[2].semilogy(rl, [pull_over_weight(CENTRE + np.array([r, 0, 0]), nd) for r in rl], colr, label=shape + ", along B0")
    ax[2].axhline(1.0, color="k", lw=0.8)
    ax[2].set(xlabel="distance from the magnet centre (m)", ylabel="pull over weight")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_static.png", dpi=100)
    rec.figure("fig_static.png")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    bgy = np.linalg.norm(segments_b(gp, *gy), axis=1).reshape(len(xs), len(ys), len(zs))
    cf = ax[0].contourf(xs / mm, ys / mm, bgy[:, :, 0].T * i_op / t_edge, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=ax[0], label="|dB/dt| on the skin (T/s), y section, 8 A, 30 us")
    ax[0].set(xlabel="x (mm)", ylabel="y (mm)", title=f"80 % of the threshold: {0.8 * thr:.0f} T/s")
    rl = np.linspace(0.1, 40, 300) * mm
    for dpt, colr in ((0.0, "C3"), (5 * mm, "C1"), (10 * mm, "C0")):
        ax[1].plot(rl / mm, sigma_m * (2 * math.pi * freqs[0]) ** 2 * a_coil(rl, dpt) ** 2 / rho_m * p_avg / r_tot[0], colr, label=f"depth {dpt / mm:.0f} mm")
    ax[1].axhline(sar_h[0], color="k", ls="--", lw=0.8, label="10 g average")
    ax[1].set(xlabel="radius (mm)", ylabel="SAR at 1 W average, 5 mm station (W/kg)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_switched.png", dpi=100)
    rec.figure("fig_switched.png")
    rec.note("Nothing here has been built or measured; every number is from this model or from the sources named under inputs.")
    in_order = pl.waiver_guard(rec, WAIVED_LINES, quick)
    rec.write()
    if not in_order:
        sys.exit("S26: a requirement line is not met that waivers.json does not name (see the notes in results.json)")


if __name__ == "__main__":
    main()
