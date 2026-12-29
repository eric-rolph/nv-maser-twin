"""S10 - structure of the head: assembly forces, bond lines, walls.

What is modelled
  V  solver checks: force between cubes by three methods, torque in a uniform field; the elastic
     solver in plane stress (cantilever, heated two-material strip) and in plane strain, the path
     that carries the results (constrained heated strip, heated two-material strip with its sign,
     a sheared layer, von Mises of known stress states, clamp moment of a wall strip); the drop
     formulas against a time integration; the magnetic load of the sections against the cube forces
  A  force and torque on every cube at every step of the assembly order of REQ-PLT-013 (chains of
     eight bonded head to tail, chains pressed in from the centre outwards) and in the finished plate
  B  bond lines and tray: linear-elastic finite elements (biquadratic, plane strain) of a section
     along a chain and across the chains: magnetic load, 5 to 40 C, shock along the chain
  C  housing walls in a 1 m drop: the cassette as a mass on the elastic wall (finite-element
     stiffness), wall bending against the free span (bending stress from the moment at the clamp),
     wall in compression when fully backed

Run:   python studies/validation/S10_head_structure/run.py            (about 1 min, 2 threads)
       python studies/validation/S10_head_structure/run.py --quick    (coarser quadrature and meshes)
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
import scipy.sparse as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402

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
PITCH = EDGE + JOINT
# requirement lines that are not met and that waivers.json is about (see platelib.waiver_guard)
WAIVED_LINES = {"REQ-PLT-011": ["largest force on a cube of the finished plate against the basis value", "1 m drop on a pole end"],
                "REQ-PLT-013": ["largest sideways force on a chain", "pull that holds the eighth cube"],
                "REQ-SAF-003": ["cassette bearing on the wall over a free span", "5.0 mm wall at the pole end fully backed"]}

# materials: E (Pa), Poisson ratio, expansion (1/K), strength (Pa), density (kg/m3); sources are recorded in main()
MAGNET = dict(E=155e9, nu=0.24, a_par=7e-6, a_perp=-1e-6, strength=285e6 / 3, rho=7600.0)
ADHESIVE = dict(E=2.2e9, nu=0.38, a=59e-6, shear_data_sheet=31.0e6, shear_allow=15.5e6, rho=1150.0)
TRAYS = {"glass-filled plastic": dict(E=9.0e9, nu=0.35, a=25e-6, strength=150e6, rho=1400.0),
         "glass-epoxy laminate": dict(E=22e9, nu=0.15, a=14e-6, strength=300e6, rho=1850.0)}
HOUSING = dict(E=2.4e9, nu=0.37, a=65e-6, strength=66e6, rho=1200.0)
PAD = dict(E=50e6, strain_limit=0.3)
T_TRAY, T_BOND = 2.0 * mm, 0.10 * mm
T_ASSEMBLY = 20.0
T_LOW, T_HIGH = pl.TEMPERATURE_RANGE_C
DROP_HEIGHT = 1.0


# ---------------------------------------------------------------------------------------------- finite elements
class Plane:
    """Biquadratic (nine-node) elements on a rectangular grid; plane strain or plane stress; one material per element."""

    GP = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)])
    GW = np.array([5 / 9, 8 / 9, 5 / 9])

    def __init__(self, xe, ye, plane_strain=True):
        self.xe, self.ye, self.ps = np.asarray(xe, float), np.asarray(ye, float), plane_strain
        self.nx, self.ny = len(xe) - 1, len(ye) - 1
        mid = lambda e: np.sort(np.concatenate([e, 0.5 * (e[1:] + e[:-1])]))        # noqa: E731
        self.xn, self.yn = mid(self.xe), mid(self.ye)
        ii, jj = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        self.hx, self.hy = np.diff(self.xe)[ii], np.diff(self.ye)[jj]
        self.cx, self.cy = 0.5 * (self.xe[1:] + self.xe[:-1])[ii], 0.5 * (self.ye[1:] + self.ye[:-1])[jj]
        nyn = 2 * self.ny + 1
        loc = np.array([(a, b) for a in range(3) for b in range(3)])
        nodes = (2 * ii[:, None] + loc[None, :, 0]) * nyn + 2 * jj[:, None] + loc[None, :, 1]
        self.edof = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(len(ii), 18)
        self.ndof = 2 * len(self.xn) * nyn
        self.nel = len(ii)
        gx, gy = np.meshgrid(np.arange(len(self.xn)), np.arange(nyn), indexing="ij")
        self.node_x, self.node_y = self.xn[gx.ravel()], self.yn[gy.ravel()]

    @staticmethod
    def _shape(t):
        return np.array([t * (t - 1) / 2, 1 - t * t, t * (t + 1) / 2]), np.array([t - 0.5, -2 * t, t + 0.5])

    def _d(self, e, nu):
        d = np.zeros((self.nel, 3, 3))
        if self.ps:
            k = e / ((1 + nu) * (1 - 2 * nu))
            d[:, 0, 0] = d[:, 1, 1] = k * (1 - nu)
            d[:, 0, 1] = d[:, 1, 0] = k * nu
            d[:, 2, 2] = k * (1 - 2 * nu) / 2
        else:
            k = e / (1 - nu * nu)
            d[:, 0, 0] = d[:, 1, 1] = k
            d[:, 0, 1] = d[:, 1, 0] = k * nu
            d[:, 2, 2] = k * (1 - nu) / 2
        return d

    def _b(self, xi, eta):
        lx, dlx = self._shape(xi)
        ly, dly = self._shape(eta)
        n = np.outer(lx, ly).ravel()
        dnx = np.outer(dlx, ly).ravel()[None] * (2 / self.hx)[:, None]
        dny = np.outer(lx, dly).ravel()[None] * (2 / self.hy)[:, None]
        b = np.zeros((self.nel, 3, 18))
        b[:, 0, 0::2] = dnx
        b[:, 1, 1::2] = dny
        b[:, 2, 0::2] = dny
        b[:, 2, 1::2] = dnx
        return n, b

    def solve(self, e, nu, eps_th=None, body=None, fixed=()):
        """e, nu per element; eps_th (nel, 2) free thermal strain in x and y; body (nel, 2) force per volume;
        fixed: list of (node mask, component).  Returns displacement and the stress (nel, 9 Gauss points, 3)."""
        d = self._d(np.asarray(e, float), np.asarray(nu, float))
        e0 = np.zeros((self.nel, 3))
        if eps_th is not None:
            e0[:, :2] = eps_th
        ke = np.zeros((self.nel, 18, 18))
        fe = np.zeros((self.nel, 18))
        bs = []
        for a, wa in zip(self.GP, self.GW):
            for c, wc in zip(self.GP, self.GW):
                n, b = self._b(a, c)
                wd = wa * wc * self.hx * self.hy / 4
                db = np.einsum("eij,ejl->eil", d, b)
                ke += np.einsum("eik,eil->ekl", b, db) * wd[:, None, None]
                fe += np.einsum("eil,ei->el", db, e0) * wd[:, None]
                if body is not None:
                    fe[:, 0::2] += n[None] * (body[:, 0] * wd)[:, None]
                    fe[:, 1::2] += n[None] * (body[:, 1] * wd)[:, None]
                bs.append(b)
        rows = np.repeat(self.edof, 18, axis=1).ravel()
        cols = np.tile(self.edof, (1, 18)).ravel()
        k = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(self.ndof, self.ndof))
        f = np.bincount(self.edof.ravel(), weights=fe.ravel(), minlength=self.ndof)
        fix = np.zeros(self.ndof, bool)
        for mask, comp in fixed:
            fix[2 * np.nonzero(mask)[0] + comp] = True
        free = ~fix
        u = np.zeros(self.ndof)
        u[free] = spsolve(k[free][:, free].tocsc(), f[free])
        self.reaction = k @ u - f                                # force of the supports on the body (zero at the free nodes)
        ue = u[self.edof]
        sig = np.stack([np.einsum("eij,ej->ei", d, np.einsum("eil,el->ei", b, ue) - e0) for b in bs], axis=1)
        return u, sig


def stress_out_of_plane(sig, nu, e_alpha_dt=None):
    """Plane strain: sigma_z = nu (sigma_x + sigma_y) - E alpha_z dT at the Gauss points (e_alpha_dt per element)."""
    sz = nu[:, None] * (sig[..., 0] + sig[..., 1])
    return sz if e_alpha_dt is None else sz - np.asarray(e_alpha_dt, float)[:, None]


def von_mises_plane_strain(sig, nu, e_alpha_dt=None):
    sx, sy, t = sig[..., 0], sig[..., 1], sig[..., 2]
    sz = stress_out_of_plane(sig, nu, e_alpha_dt)
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * t * t)


def thermal_strain(r, dtemp):
    """Free thermal strain (elements, 2) for the plane-strain solver.

    No strain out of the plane: the suppressed expansion alpha_out dT pushes into the plane by Poisson's ratio.
    r holds the expansion along x, y and out of the plane and Poisson's ratio, per element.
    """
    return np.column_stack([(r["ax"] + r["nu"] * r["aout"]) * dtemp, (r["ay"] + r["nu"] * r["aout"]) * dtemp])


def impact_speed(height):
    """Speed (m/s) after a free fall from 'height' (m)."""
    return math.sqrt(2 * G0 * height)


def peak_force(speed, stiffness, mass):
    """Largest force (N) when a mass arrives at 'speed' on a linear spring (the weight during the contact is left out)."""
    return speed * math.sqrt(stiffness * mass)


def principal_max(sig):
    sx, sy, t = sig[..., 0], sig[..., 1], sig[..., 2]
    return 0.5 * (sx + sy) + np.sqrt(0.25 * (sx - sy) ** 2 + t * t)


def graded(length, n):
    """n intervals over 'length', fine at both ends."""
    return length * 0.5 * (1 - np.cos(np.linspace(0, math.pi, n + 1)))


def section(n_cubes, tray, a_mag_x, a_mag_out, quick, nc=None):
    """Section through a row of cubes on the tray floor: mesh and material maps (x along the row, y through the thickness)."""
    nc = nc or (12 if quick else 24)
    xe = [0.0]
    for i in range(n_cubes):
        xe.extend((xe[-1] + graded(EDGE, nc)[1:]).tolist())
        if i < n_cubes - 1:
            xe.append(xe[-1] + JOINT)
    xe = np.array(xe) - (n_cubes * PITCH - JOINT) / 2
    ty = np.cumsum([0.65, 0.6, 0.4, 0.2, 0.1, 0.05][::1]) * mm * T_TRAY / (2.0 * mm)
    ye = np.concatenate([[0.0], ty, T_TRAY + np.array([0.5, 1.0]) * T_BOND,
                         T_TRAY + T_BOND + np.cumsum([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.0, 3.0, 3.55]) * mm])
    m = Plane(xe, ye)
    in_tray, in_bond = m.cy < T_TRAY, (m.cy > T_TRAY) & (m.cy < T_TRAY + T_BOND)
    xr = m.cx + (n_cubes * PITCH - JOINT) / 2
    in_joint = (~in_tray) & (~in_bond) & ((xr % PITCH) > EDGE)
    in_mag = ~(in_tray | in_bond | in_joint)
    cube = np.minimum((xr // PITCH).astype(int), n_cubes - 1)
    adh = in_bond | in_joint
    e = np.where(in_tray, tray["E"], np.where(adh, ADHESIVE["E"], MAGNET["E"]))
    nu = np.where(in_tray, tray["nu"], np.where(adh, ADHESIVE["nu"], MAGNET["nu"]))
    ax = np.where(in_tray, tray["a"], np.where(adh, ADHESIVE["a"], a_mag_x))
    ay = np.where(in_tray, tray["a"], np.where(adh, ADHESIVE["a"], MAGNET["a_perp"]))
    aout = np.where(in_tray, tray["a"], np.where(adh, ADHESIVE["a"], a_mag_out))
    rho = np.where(in_tray, tray["rho"], np.where(adh, ADHESIVE["rho"], MAGNET["rho"]))
    return m, dict(tray=in_tray, bond=in_bond, joint=in_joint, magnet=in_mag, cube=cube, E=e, nu=nu, ax=ax, ay=ay, aout=aout, rho=rho)


def section_figures(m, r, sig, dtemp=0.0):
    """Largest stresses of one load case by part (Pa); dtemp is the temperature change of the case (K).

    Adhesive: mean over each element (the stress is singular where a bond line meets a free edge, so the figure
    belongs to the element size, 0.05 mm at the cube ends); the largest Gauss-point value is given beside it.
    """
    vm = von_mises_plane_strain(sig, r["nu"], r["E"] * r["aout"] * dtemp)
    em = lambda a: a.mean(axis=1)        # noqa: E731
    adh = r["bond"] | r["joint"]
    return dict(bond_shear=float(np.abs(em(sig[r["bond"], :, 2])).max()), bond_peel=float(em(sig[r["bond"], :, 1]).max()),
                bond_von_mises=float(em(vm[r["bond"]]).max()), joint_tension=float(em(sig[r["joint"], :, 0]).max()), joint_von_mises=float(em(vm[r["joint"]]).max()),
                adhesive_von_mises_largest_gauss_point=float(vm[adh].max()), magnet_tension=float(principal_max(sig[r["magnet"]]).max()),
                tray_von_mises=float(em(vm[r["tray"]]).max()))


def free_supports(m):
    """Statically determinate supports: the body is free to expand and bend."""
    mid = (np.abs(m.node_x - m.xn[len(m.xn) // 2]) < 1e-12) & (m.node_y == 0.0)
    end = (m.node_x == m.xn[-1]) & (m.node_y == 0.0)
    return [(mid, 0), (mid, 1), (end, 1)]


# ---------------------------------------------------------------------------------------------- main
def main() -> None:
    quick = "--quick" in sys.argv
    rec = Record("S10", "Structure of the head: assembly forces, bond lines, walls", __file__, quick=quick)
    t0 = time.time()
    rec.input("magnet_material", MAGNET, "L: Arnold N52 sheet rev. 210802 (expansion 7 and -1 ppm/K along and across the easy axis, flexural strength 285 MPa, density 7.6 g/cm3); "
              "Young's modulus 140 to 170 GPa from the Vacuumschmelze brochure PD002 (2015), table 3. E: Poisson ratio 0.24; allowable tension a third of the flexural strength (brittle)")
    rec.input("adhesive", ADHESIVE, "L: 3M Scotch-Weld DP460 data sheet (March 2004): overlap shear 4,500 psi (31 MPa) on etched aluminium at 23 C, expansion 59 ppm/K below Tg. "
              "E: modulus 2.2 GPa and Poisson ratio 0.38 (not on the sheet); allowable shear half the sheet value for nickel-plated magnets (to be confirmed by T-V15)")
    rec.input("tray_materials", TRAYS, "E, UNVERIFIED: typical values of a 30 % glass-filled polyamide (in the flow direction) and of a G10/FR4 laminate in its plane; no data sheet opened")
    rec.input("housing_material", HOUSING, "L: Covestro Makrolon 2407, ISO data sheet, edition 30.11.2017 (opened as the copy a distributor hosts): tensile modulus 2400 MPa, "
              "yield stress 66 MPa at 50 mm/min, expansion 0.65e-4 1/K (23 to 55 C), density 1200 kg/m3. E: Poisson ratio 0.37 (not on the sheet)")
    rec.input("elastomer_pad", PAD, "E, UNVERIFIED: a stiff polyurethane elastomer (about 95 Shore A) taken as linear up to 30 % compression; no data sheet opened")
    housing_depth = pl.housing_outline(ROOT)[2]
    mass_sheet = NX * NY * EDGE**3 * MAGNET["rho"]
    rec.input("layout", dict(tray_floor_m=T_TRAY, floor_bond_m=T_BOND, housing_depth_m=housing_depth, housing_inner_height_m=housing_depth - 2 * B["safe_wall_other_faces_min_m"],
                             cassette_mass_kg=B["plate_mass_kg"] + 0.085, assembly_temperature_C=T_ASSEMBLY, temperature_range_C=[T_LOW, T_HIGH]),
              "E: tray floor from the 85 g of 'tray and lid' in the head budget; housing depth from DESIGN_BASIS.md 3.2 (about 126 x 118 x 38 mm, an estimate there; S26 reads the "
              "same row); temperature range from the brief of package vp-plate (platelib.TEMPERATURE_RANGE_C, shared with S26)")
    rec.output("plate_mass_kg", dict(design_basis=B["plate_mass_kg"], at_the_data_sheet_density_of_7600_kg_per_m3=mass_sheet, limit_of_REQ_PLT_001=B["plate_mass_max_kg"]))
    rec.input("drop", dict(height_m=DROP_HEIGHT), "L, public summaries of IEC 60601-1 clause 15.3.4.1 (601help.com, starfishmedical.com): hand-held equipment falls freely from 1 m "
              "onto a hardwood board; the standard itself was not opened. The board is taken as rigid here")

    c, h, e, mr = pl.plate_cubes(NX, NY, EDGE, JOINT, FACE, BR)
    hc = h[0]
    n = len(c)

    # ------------------------------------------------------------------ V force checks
    c1, c2 = np.zeros(3), np.array([PITCH, 4 * mm, 3 * mm])
    _, f_ay = pl.ay_pair(c1, hc, BR, c2, hc, BR)
    d = 1e-7
    f_en = np.array([-(pl.ay_pair(c1, hc, BR, c2 + d * np.eye(3)[k], hc, BR)[0] - pl.ay_pair(c1, hc, BR, c2 - d * np.eye(3)[k], hc, BR)[0]) / (2 * d) for k in range(3)])
    one = pl.Cells([c1], [hc], [[1.0, 0, 0]], [BR / MU0])
    f_ch, _ = pl.charge_force_torque(c2, hc, BR, lambda p: pl.bfield(p, one), nq=10, panels=8 if quick else 20)
    rec.validate("force between two cubes 0.05 mm apart, offset sideways: closed form against the gradient of the closed-form energy",
                 value=float(np.linalg.norm(f_ay - f_en) / np.linalg.norm(f_ay)), expected=0.0, tolerance=1e-5, relative=False, reference="Akoun and Yonnet 1984; central difference of the energy")
    rec.validate("the same force by surface charges on the pole faces (Gauss quadrature)", value=float(np.linalg.norm(f_ch)), expected=float(np.linalg.norm(f_ay)),
                 tolerance=1e-2, reference="closed form")

    b_uni = np.array([0.0, 0.3, -0.2])
    _, t_uni = pl.charge_force_torque(np.zeros(3), hc, BR, lambda p: np.tile(b_uni, (len(p), 1)), nq=4)
    t_ref = np.cross([BR / MU0 * EDGE**3, 0.0, 0.0], b_uni)
    rec.validate("torque on a cube in a uniform field by surface charges against moment x B", value=float(np.linalg.norm(t_uni - t_ref) / np.linalg.norm(t_ref)), expected=0.0,
                 tolerance=1e-12, relative=False, reference="closed form m x B with m = J V / mu0")

    # ------------------------------------------------------------------ A assembly forces
    def pair_forces(src, dst):
        """Force (N) on every cube of dst from every cube of src: (n_src, n_dst, 3)."""
        return pl.ay_pair(src[:, None, :], hc, BR, dst[None], hc, BR)[1]

    with np.errstate(invalid="ignore", divide="ignore"):
        fp = pair_forces(c, c)
    fp[np.arange(n), np.arange(n)] = 0.0
    f_cube = fp.sum(axis=0)
    chain_of = np.repeat(np.arange(NY), NX)
    chain_force = np.array([fp[chain_of != j][:, chain_of == j].sum(axis=(0, 1)) for j in range(NY)])
    fmag = np.linalg.norm(f_cube, axis=1)
    quad = [k for k in range(n) if c[k, 0] > 0 and c[k, 1] > 0]
    torque = np.zeros(n)
    nq, pan = (6, 3) if quick else (8, 8)
    for k in quad:
        others = pl.Cells(np.delete(c, k, axis=0), hc, [[1.0, 0, 0]], [BR / MU0])
        _, t = pl.charge_force_torque(c[k], hc, BR, lambda p: pl.bfield(p, others), nq=nq, panels=pan)
        torque[k] = np.linalg.norm(t)
    outward = f_cube[:, 1] * np.sign(c[:, 1])
    final = dict(largest_outward_sideways_force_on_a_cube_N=float(outward.max()), largest_normal_force_on_a_cube_N=float(np.abs(f_cube[:, 2]).max()),
                 force_on_the_corner_cube_N=f_cube[int(np.argmax(fmag))].tolist(), largest_force_on_a_cube_N=float(fmag.max()), cube_with_the_largest_force=[int(np.argmax(fmag)) % NX, int(np.argmax(fmag)) // NX],
                 force_on_each_cube_N=fmag.reshape(NY, NX).round(2).tolist(), sideways_force_on_each_chain_N=chain_force[:, 1].tolist(),
                 largest_torque_on_a_cube_N_m=float(torque.max()), sum_of_all_forces_N=float(np.linalg.norm(f_cube.sum(axis=0))))
    rec.validate("finished plate: the forces on the 64 cubes add up to zero", value=final["sum_of_all_forces_N"], expected=0.0, tolerance=1e-6, relative=False, reference="Newton's third law")
    c1 = json.loads((ROOT / "studies/design_basis/_chief/c1_baseline_head/results.json").read_text(encoding="utf-8"))["cassettes"][f"{NX}x{NY}x1"]["E_assembly"]
    rec.validate("finished plate: largest torque on a cube against the chief engineer's value", value=final["largest_torque_on_a_cube_N_m"], expected=c1["largest_torque_on_a_cube_Nm"],
                 tolerance=0.05, reference="studies/design_basis/_chief/c1_baseline_head/results.json (4 x 4 x 4 point dipoles per cube, hence a few per cent)")
    # chain building: cube k joins a chain of k - 1 cubes head to tail
    build = {}
    gaps = np.array([20, 10, 5, 2, 1, 0.5, 0.2, 0.05]) * mm
    for k in range(2, NX + 1):
        chain = np.array([[i * PITCH, 0.0, 0.0] for i in range(k - 1)])
        pulls = [float(-pair_forces(chain, np.array([[(k - 2) * PITCH + EDGE + g, 0.0, 0.0]])).sum(axis=0)[0, 0]) for g in gaps]
        build[f"cube {k}"] = dict(gap_mm=(gaps / mm).tolist(), pull_N=pulls)
    end_pull = build[f"cube {NX}"]["pull_N"][-1]
    # chains pressed in from the centre outwards; the incoming chain approaches along z from the back
    order = [3, 4, 2, 5, 1, 6, 0, 7] if NY == 8 else sorted(range(NY), key=lambda j: abs(j - (NY - 1) / 2))
    heights = np.array([40, 30, 20, 15, 12, 9, 6, 4, 2, 1, 0.0]) * mm
    steps, worst = [], dict(push=0.0, lateral=0.0, torque=0.0, cube=0.0, joint_shear=0.0, cube_torque=0.0)
    placed = []
    for j in order:
        if placed:
            seated = np.isin(chain_of, placed)                  # one mask for positions and forces: the same cube order in both
            src = c[seated]
            inc0 = c[chain_of == j]
            row = dict(chain=j, placed=list(placed), push_N=[], lateral_N=[], torque_N_m=[], largest_cube_force_N=[], joint_shear_N=[])
            f_placed_final = fp[seated][:, seated].sum(axis=0)
            f_own = fp[chain_of == j][:, chain_of == j].sum(axis=0)
            for hgt in heights:
                inc = inc0 + np.array([0.0, 0.0, -hgt])
                pf = pair_forces(src, inc)
                f_in = pf.sum(axis=0)
                tot = f_in.sum(axis=0)
                tq = np.cross(inc - inc.mean(axis=0), f_in).sum(axis=0)
                cube_tot = np.concatenate([np.linalg.norm(f_in + f_own, axis=1), np.linalg.norm(f_placed_final - pf.sum(axis=1), axis=1)])
                shear = np.abs(np.cumsum(f_in[:, 1:] - f_in[:, 1:].mean(axis=0), axis=0)).max()
                if j in (order[1], order[-1]) and (not quick or hgt in (heights[5], heights[-1])):      # torque on each cube of the incoming chain
                    others = pl.Cells(np.vstack([src, inc]), hc, [[1.0, 0, 0]], [BR / MU0])
                    for kk in range(NX):
                        rest = others.select(np.arange(len(others)) != len(src) + kk)
                        tc = np.linalg.norm(pl.charge_force_torque(inc[kk], hc, BR, lambda p: pl.bfield(p, rest), nq=6, panels=4)[1])
                        if tc > worst["cube_torque"]:
                            worst["cube_torque"] = float(tc)
                            worst["cube_torque_at"] = f"chain {j} after {len(placed)} placed, {hgt / mm:g} mm from its seat, cube {kk}"
                for key, val in (("push_N", -tot[2]), ("lateral_N", math.hypot(tot[0], tot[1])), ("torque_N_m", np.linalg.norm(tq)),
                                 ("largest_cube_force_N", cube_tot.max()), ("joint_shear_N", shear)):
                    row[key].append(float(val))
            steps.append(row)
            for key, src_key in (("push", "push_N"), ("lateral", "lateral_N"), ("torque", "torque_N_m"), ("cube", "largest_cube_force_N"), ("joint_shear", "joint_shear_N")):
                if max(row[src_key]) > worst[key]:
                    worst[key] = max(row[src_key])
                    worst[key + "_at"] = f"chain {j} after {len(placed)} placed, {heights[int(np.argmax(row[src_key]))] / mm:g} mm from its seat"
        placed.append(j)
    rec.output("finished_plate", final)
    rec.output("chain_building", dict(pull_on_the_last_cube_at_0p05mm_N={k: v["pull_N"][-1] for k, v in build.items()}, gap_mm=(gaps / mm).tolist(),
                                      pull_on_cube_8_N=build[f"cube {NX}"]["pull_N"]))
    rec.output("chain_insertion", dict(order=order, heights_mm=(heights / mm).tolist(), worst=worst, steps=steps))
    print(f"  assembly forces done, {time.time() - t0:.0f} s", flush=True)

    # ------------------------------------------------------------------ V elastic solver
    nb = 20 if quick else 40
    beam = Plane(np.linspace(0, 0.1, nb + 1), np.linspace(0, 0.01, 5), plane_strain=False)
    eb, nub, q = 70e9, 0.3, 1.0e6                               # body force per volume (N/m3), thickness 1 m
    u, _ = beam.solve(np.full(beam.nel, eb), np.full(beam.nel, nub), body=np.column_stack([np.zeros(beam.nel), np.full(beam.nel, -q)]),
                      fixed=[(beam.node_x == 0.0, 0), (beam.node_x == 0.0, 1)])
    tip = -u[2 * np.nonzero((beam.node_x == 0.1) & (np.abs(beam.node_y - 0.005) < 1e-12))[0][0] + 1]
    w, inertia, area = q * 0.01, 0.01**3 / 12, 0.01
    kappa = 10 * (1 + nub) / (12 + 11 * nub)
    tip_ref = w * 0.1**4 / (8 * eb * inertia) + w * 0.1**2 / (2 * kappa * eb / (2 * (1 + nub)) * area)
    rec.validate("elastic solver: tip deflection of a cantilever under its own weight (plane stress, length 10 x depth)", value=float(tip), expected=tip_ref, tolerance=0.02,
                 reference="Timoshenko beam, q L^4 / (8 E I) + q L^2 / (2 k G A)")
    strip = Plane(np.linspace(0, 0.1, nb + 1), np.concatenate([np.linspace(0, 0.002, 4), np.linspace(0.002, 0.005, 5)[1:]]), plane_strain=False)
    lower = strip.cy < 0.002
    e_s, a_s = np.where(lower, 9e9, 155e9), np.where(lower, 25e-6, 7e-6)
    dt = 20.0
    mid = (np.abs(strip.node_x - 0.05) < 1e-12) & (strip.node_y == 0.0)
    u, _ = strip.solve(e_s, np.full(strip.nel, 0.3), eps_th=np.column_stack([a_s * dt, a_s * dt]), fixed=[(mid, 0), (mid, 1), ((strip.node_x == 0.1) & (strip.node_y == 0.0), 1)])
    base = strip.node_y == 0.0
    sel = base & (np.abs(strip.node_x - 0.05) < 0.03)
    curv = 2 * np.polyfit(strip.node_x[sel], u[2 * np.nonzero(sel)[0] + 1], 2)[0]
    t1, t2, e1, e2 = 0.002, 0.003, 9e9, 155e9
    mr_, nr_ = t1 / t2, e1 / e2
    curv_ref = 6 * (25e-6 - 7e-6) * dt * (1 + mr_) ** 2 / ((t1 + t2) * (3 * (1 + mr_) ** 2 + (1 + mr_ * nr_) * (mr_**2 + 1 / (mr_ * nr_))))
    rec.validate("elastic solver: curvature of a two-material strip heated by 20 K (plane stress)", value=float(abs(curv)), expected=curv_ref, tolerance=0.02,
                 reference="Timoshenko 1925, bimetal strip")
    # the same strip in plane strain, the path of the results: effective modulus E / (1 - nu^2) and expansion (1 + nu) alpha; signed
    strip_ps = Plane(strip.xe, strip.ye)
    nu_s = np.where(lower, 0.35, 0.24)
    u, _ = strip_ps.solve(e_s, nu_s, eps_th=thermal_strain(dict(ax=a_s, ay=a_s, aout=a_s, nu=nu_s), dt), fixed=[(mid, 0), (mid, 1), ((strip.node_x == 0.1) & (strip.node_y == 0.0), 1)])
    curv_ps = 2 * np.polyfit(strip.node_x[sel], u[2 * np.nonzero(sel)[0] + 1], 2)[0]
    e1p, e2p, a1p, a2p = e1 / (1 - 0.35**2), e2 / (1 - 0.24**2), 25e-6 * 1.35, 7e-6 * 1.24
    nrp = e1p / e2p
    curv_ps_ref = 6 * (a1p - a2p) * dt * (1 + mr_) ** 2 / ((t1 + t2) * (3 * (1 + mr_) ** 2 + (1 + mr_ * nrp) * (mr_**2 + 1 / (mr_ * nrp))))
    rec.validate("elastic solver, plane strain: signed curvature of the heated two-material strip (the lower layer expands more, the ends rise)", value=float(curv_ps), expected=curv_ps_ref,
                 tolerance=1e-3, reference="Timoshenko 1925 with E / (1 - nu^2) and (1 + nu) alpha in each layer")
    held = Plane(np.linspace(0, 0.02, 9), np.linspace(0, 0.004, 5))
    e_h, nu_h, a_h = 155e9, 0.24, (7e-6, -1e-6, 3e-6)            # expansion along x, y and out of the plane
    one_h = np.ones(held.nel)
    x_ends = (held.node_x == 0.0) | (held.node_x == 0.02)
    _, sig = held.solve(e_h * one_h, nu_h * one_h, eps_th=thermal_strain(dict(ax=a_h[0] * one_h, ay=a_h[1] * one_h, aout=a_h[2] * one_h, nu=nu_h * one_h), dt),
                        fixed=[(x_ends, 0), (held.node_y == 0.0, 1)])
    sz = stress_out_of_plane(sig, nu_h * one_h, e_h * a_h[2] * dt * one_h)
    rec.validate("elastic solver, plane strain: stress along a heated strip held at both ends, expansion different in the three directions",
                 value=float(sig[..., 0].min()), expected=-e_h * dt * (a_h[0] + nu_h * a_h[2]) / (1 - nu_h**2), tolerance=1e-9, reference="closed form -E dT (a_x + nu a_z) / (1 - nu^2)")
    rec.validate("elastic solver, plane strain: stress out of the plane in the same strip", value=float(sz.max()), expected=-e_h * dt * (a_h[2] + nu_h * a_h[0]) / (1 - nu_h**2),
                 tolerance=1e-9, reference="closed form -E dT (a_z + nu a_x) / (1 - nu^2)")
    rec.validate("elastic solver, plane strain: the same strip has a uniform stress (spread of the stress along the strip over its value)",
                 value=float((sig[..., 0].max() - sig[..., 0].min()) / abs(sig[..., 0].mean()) + np.abs(sig[..., 1:]).max() / abs(sig[..., 0].mean())), expected=0.0, tolerance=1e-9,
                 relative=False, reference="the exact solution is uniform, with no stress across the strip and no shear")
    g_mod, height = eb / (2 * (1 + nub)), 0.002
    for ps in (True, False):
        layer = Plane(np.linspace(0, 0.01, 5), np.linspace(0, height, 5), plane_strain=ps)
        u, sig = layer.solve(np.full(layer.nel, eb), np.full(layer.nel, nub), body=np.column_stack([np.full(layer.nel, q), np.zeros(layer.nel)]),
                             fixed=[(layer.node_y == 0.0, 0), (np.ones(len(layer.node_x), bool), 1)])
        y_gauss = layer.cy[:, None] + layer.hy[:, None] / 2 * np.tile(Plane.GP, 3)[None]
        top = u[2 * np.nonzero(layer.node_y == layer.yn[-1])[0]]
        name = "plane strain" if ps else "plane stress"
        rec.validate(f"elastic solver, {name}: a layer sheared by a body force along it, displacement of the free surface", value=float(top.mean()), expected=q * height**2 / (2 * g_mod),
                     tolerance=1e-9, reference="closed form q h^2 / (2 G)")
        rec.validate(f"elastic solver, {name}: shear stress in the same layer at every Gauss point (largest error over q h)",
                     value=float(np.abs(sig[..., 2] - q * (height - y_gauss)).max() / (q * height)), expected=0.0, tolerance=1e-9, relative=False, reference="closed form q (h - y)")
        rec.validate(f"elastic solver, {name}: the reactions along the base of the same layer carry the whole body force", value=float(layer.reaction[0::2].sum()), expected=-q * 0.01 * height,
                     tolerance=1e-9, reference="equilibrium; the reactions are what gives the moment at the clamp of a wall")
    hand = np.array([[[0.0, 0.0, 10e6]], [[100e6, 0.0, 0.0]], [[-50e6, -50e6, 0.0]]])
    vm_hand = von_mises_plane_strain(hand, np.array([0.3, 0.3, 0.25]), np.array([0.0, 0.0, 25e6]))[:, 0]
    rec.validate("von Mises stress in plane strain for three stress states worked by hand (largest error over 100 MPa)",
                 value=float(np.abs(vm_hand - np.array([math.sqrt(3) * 10e6, math.sqrt(7900.0) * 1e6, 0.0])).max() / 100e6), expected=0.0, tolerance=1e-12, relative=False,
                 reference="pure shear: sqrt(3) tau; 100 MPa along x with nu = 0.3: sqrt(7900) MPa; -50 MPa in x and y with nu = 0.25 and E alpha dT = 25 MPa: all three stresses equal, zero")
    # drop formulas against a time integration of the fall and of the mass on its spring
    fall = solve_ivp(lambda t, y: [y[1], G0], (0.0, 2.0), [0.0, 0.0], events=lambda t, y: y[0] - DROP_HEIGHT, rtol=1e-11, atol=1e-13)
    v_fall = float(fall.y_events[0][0][1])
    k_try, m_try = 2.0e7, 1.07
    stop = lambda t, y: y[1]                                    # noqa: E731
    stop.terminal, stop.direction = True, -1
    hit = solve_ivp(lambda t, y: [y[1], -k_try / m_try * y[0]], (0.0, 5e-3), [0.0, v_fall], events=stop, rtol=1e-11, atol=1e-13)
    rec.validate("drop: impact speed after 1 m against a time integration of the fall", value=impact_speed(DROP_HEIGHT), expected=v_fall, tolerance=1e-8, reference="Runge-Kutta integration, event at 1 m")
    rec.validate("drop: peak force of a mass on a spring against a time integration of the contact", value=peak_force(v_fall, k_try, m_try), expected=float(k_try * hit.y_events[0][0][0]),
                 tolerance=1e-8, reference="Runge-Kutta integration to the turning point (2e7 N/m, 1.07 kg)")

    # ------------------------------------------------------------------ B bond lines and tray
    cassette_mass = B["plate_mass_kg"] + 0.085
    v_imp = impact_speed(DROP_HEIGHT)
    outer = int(np.argmax(np.abs(chain_force[:, 1])))
    f_outer = f_cube[chain_of == outer]                          # forces on the cubes of an outer chain
    bonds = {}
    for tray_name, tray in TRAYS.items():
        res = {}
        for sec_name, a_x, a_out in (("along a chain", MAGNET["a_par"], MAGNET["a_perp"]), ("across the chains", MAGNET["a_perp"], MAGNET["a_par"])):
            m, r = section(NX if sec_name == "along a chain" else NY, tray, a_x, a_out, quick)
            sup = free_supports(m)
            cases = {}
            for label, dtemp in (("cold, 5 C", T_LOW - T_ASSEMBLY), ("warm, 40 C", T_HIGH - T_ASSEMBLY)):
                _, sig = m.solve(r["E"], r["nu"], eps_th=thermal_strain(r, dtemp), fixed=sup)
                cases[label] = section_figures(m, r, sig, dtemp)
            body = np.zeros((m.nel, 2))
            if sec_name == "along a chain":                    # magnetic forces on the cubes of an outer chain, per metre of depth
                body[r["magnet"], 0] = f_outer[r["cube"][r["magnet"]], 0] / EDGE**3
                body[r["magnet"], 1] = f_outer[r["cube"][r["magnet"]], 2] / EDGE**3
            else:                                              # sideways forces of the chains, spread along their length
                body[r["magnet"], 0] = chain_force[r["cube"][r["magnet"]], 1] / (NX * EDGE**3)
            if tray_name == next(iter(TRAYS)):                 # the load of the section, integrated over the mesh, is the force it stands for
                depth, applied = (EDGE, np.abs(f_outer[:, [0, 2]]).sum()) if sec_name == "along a chain" else (NX * EDGE, np.abs(chain_force[:, 1]).sum())
                rec.validate(f"section {sec_name}: magnetic body force integrated over the mesh and the depth of the section against the forces on the cubes",
                             value=float((np.abs(body) * (m.hx * m.hy)[:, None]).sum() * depth), expected=float(applied), tolerance=1e-9, reference="sum of the closed-form forces (absolute values)")
            _, sig = m.solve(r["E"], r["nu"], body=body, fixed=sup)
            cases["magnetic forces of the finished plate"] = section_figures(m, r, sig)
            if sec_name == "along a chain":                    # shock along the chain, tray held at its end, 1 g
                body = np.column_stack([r["rho"] * G0, np.zeros(m.nel)])
                held = (m.node_x == m.xn[-1]) & (m.node_y <= T_TRAY + 1e-12)
                _, sig = m.solve(r["E"], r["nu"], body=body, fixed=[(held, 0), (m.node_y == 0.0, 1)])
                cases["shock along the chain, per g, tray held at its end"] = section_figures(m, r, sig)
            res[sec_name] = cases
        bonds[tray_name] = res
        if not quick and tray_name == "glass-filled plastic":   # how the adhesive figure moves with the mesh
            conv = {}
            for ncc in (12, 24, 48):
                m, r = section(NX, tray, MAGNET["a_par"], MAGNET["a_perp"], quick, nc=ncc)
                dtemp = T_HIGH - T_ASSEMBLY
                _, sig = m.solve(r["E"], r["nu"], eps_th=thermal_strain(r, dtemp), fixed=free_supports(m))
                fg = section_figures(m, r, sig, dtemp)
                conv[f"{ncc} elements per cube"] = dict(smallest_element_mm=float(m.hx.min() / mm), bond_von_mises_Pa=fg["bond_von_mises"], bond_shear_Pa=fg["bond_shear"],
                                                       largest_gauss_point_Pa=fg["adhesive_von_mises_largest_gauss_point"])
            rec.output("mesh_sensitivity_of_the_bond_stress_at_40C", conv)
        print(f"  bond-line sections for a tray of {tray_name} done, {time.time() - t0:.0f} s", flush=True)
    rec.output("bond_and_tray_stress_Pa", bonds)

    # ------------------------------------------------------------------ C housing walls in a 1 m drop
    yield_h = HOUSING["strength"]
    band = EDGE + 2 * T_TRAY                                     # height of the cassette end that bears on the wall
    width = NY * PITCH

    def wall_case(thickness, span, ne=None):
        """A wall strip clamped at both ends that carries the cassette on a band in the middle, per metre of depth.

        The stress at the clamped corner of the mesh is singular and falls with every refinement; the figure used is
        the bending stress from the moment at the clamp (nodal reactions), which converges like the stiffness.
        """
        ne = ne or (24 if quick else 48)
        wm = Plane(np.linspace(0, span, ne + 1), np.concatenate([np.linspace(0, thickness - 0.1 * mm, 7), [thickness]]))
        load = (wm.cy > thickness - 0.1 * mm) & (np.abs(wm.cx - span / 2) < band / 2)
        body = np.zeros((wm.nel, 2))
        body[load, 1] = -1.0 / (0.1 * mm * (wm.hx[load].sum()))                    # 1 N per metre of depth in all
        ends = (wm.node_x == 0.0) | (wm.node_x == span)
        en, nun = np.full(wm.nel, HOUSING["E"]), np.full(wm.nel, HOUSING["nu"])
        u, sig = wm.solve(en, nun, body=body, fixed=[(ends, 0), (ends, 1)])
        mid = (np.abs(wm.node_x - span / 2) < 1e-12) & (wm.node_y == 0.0)
        defl = -u[2 * np.nonzero(mid)[0][0] + 1]
        k = width / defl                                          # N/m for the whole width
        f_peak = peak_force(v_imp, k, cassette_mass)
        at_clamp = np.nonzero(wm.node_x == 0.0)[0]
        rx = wm.reaction[2 * at_clamp]                            # per newton of load on a metre of depth
        moment = abs(float((rx * (wm.node_y[at_clamp] - thickness / 2)).sum()))
        bending = (6 * moment / thickness**2 + abs(float(rx.sum())) / thickness) * f_peak / width
        vm = bending * math.sqrt(1 - HOUSING["nu"] + HOUSING["nu"] ** 2)        # surface at the clamp in plane strain: sigma_x, nu sigma_x, 0
        vm_corner = von_mises_plane_strain(sig[~load], nun[~load]).max() * f_peak / width
        band_mesh = float(wm.hx[load].sum())
        return dict(span_mm=span / mm, elements_along_the_span=ne, stiffness_N_per_m=k, peak_force_N=f_peak, peak_deceleration_g=f_peak / cassette_mass / G0,
                    half_sine_duration_ms=math.pi * math.sqrt(cassette_mass / k) * 1e3, clamp_moment_m=moment,
                    clamp_moment_of_a_clamped_beam_m=(3 * span**2 - band_mesh**2) / (24 * span), bending_stress_at_the_clamp_Pa=float(bending),
                    von_mises_Pa=float(vm), safety_factor_on_yield=float(yield_h / vm), von_mises_largest_gauss_point_Pa=float(vm_corner),
                    yield_over_largest_gauss_point=float(yield_h / vm_corner), deflection_mm=f_peak / k / mm)

    inner = housing_depth - 2 * B["safe_wall_other_faces_min_m"]
    walls = {}
    for name, thick in (("pole end, 5.0 mm", B["safe_wall_pole_end_min_m"]), ("side, 2.6 mm", B["safe_wall_other_faces_min_m"])):
        rows = [wall_case(thick, s) for s in (np.array([18.0, 20.0, 24.0, 28.0]) * mm).tolist() + [inner]]
        walls[name] = dict(cases=rows)
    slender = walls["side, 2.6 mm"]["cases"][-1]
    rec.validate("wall strip, 2.6 mm over the longest span: moment at the clamp from the nodal reactions against the clamped beam", value=slender["clamp_moment_m"],
                 expected=slender["clamp_moment_of_a_clamped_beam_m"], tolerance=0.02, reference="W (3 L^2 - b^2) / (24 L) for a load W spread over b in the middle of the span L")
    conv_w = {}
    for ne in ((24, 48) if quick else (24, 48, 96, 192)):
        wc = wall_case(B["safe_wall_pole_end_min_m"], inner, ne)
        conv_w[f"{ne} elements along the span"] = dict(yield_over_stress_from_the_clamp_moment=wc["safety_factor_on_yield"], yield_over_largest_gauss_point=wc["yield_over_largest_gauss_point"],
                                                       stiffness_N_per_m=wc["stiffness_N_per_m"], peak_force_N=wc["peak_force_N"])
    rec.output("mesh_sensitivity_of_the_wall_in_bending", conv_w)
    fine = list(conv_w.values())
    rec.validate("wall strip, 5.0 mm: yield over the bending stress from the clamp moment, base mesh against the finest mesh", value=walls["pole end, 5.0 mm"]["cases"][-1]["safety_factor_on_yield"],
                 expected=fine[-1]["yield_over_stress_from_the_clamp_moment"], tolerance=0.02, reference="mesh refinement (the largest Gauss-point stress does not converge: singular corner)")
    # wall fully backed by the cassette: compression through its thickness
    backed = {}
    conf = HOUSING["E"] * (1 - HOUSING["nu"]) / ((1 + HOUSING["nu"]) * (1 - 2 * HOUSING["nu"]))     # confined modulus of the wall
    for name, thick, area in (("pole end, 5.0 mm", B["safe_wall_pole_end_min_m"], width * EDGE), ("back, 2.6 mm", B["safe_wall_other_faces_min_m"], width * NX * PITCH)):
        k = conf * area / thick
        f_peak = peak_force(v_imp, k, cassette_mass)
        backed[name] = dict(peak_force_N=f_peak, peak_deceleration_g=f_peak / cassette_mass / G0, half_sine_duration_ms=math.pi * math.sqrt(cassette_mass / k) * 1e3,
                            compressive_stress_Pa=f_peak / area, stress_over_yield=f_peak / area / yield_h,
                            crush_that_absorbs_the_drop_energy_at_yield_mm=cassette_mass * G0 * DROP_HEIGHT / (yield_h * area) / mm)
    # simulated fix: an elastomer pad between the cassette and the pole-end wall takes the stroke
    area_p = width * EDGE
    t_pad = v_imp**2 * cassette_mass / (PAD["strain_limit"] ** 2 * PAD["E"] * area_p)
    k_pad = PAD["E"] * area_p / t_pad
    k_ser = 1 / (1 / k_pad + B["safe_wall_pole_end_min_m"] / (conf * area_p))
    f_pad = peak_force(v_imp, k_ser, cassette_mass)
    pad = dict(pad_thickness_mm=t_pad / mm, peak_force_N=f_pad, peak_deceleration_g=f_pad / cassette_mass / G0, half_sine_duration_ms=math.pi * math.sqrt(cassette_mass / k_ser) * 1e3,
               pad_strain=f_pad / k_pad / t_pad, wall_compressive_stress_Pa=f_pad / area_p, wall_stress_over_yield=f_pad / area_p / yield_h)
    rec.output("walls_in_a_1m_drop", dict(pole_end_wall_backed_with_elastomer_pad=pad, impact_speed_m_per_s=v_imp, cassette_mass_kg=cassette_mass, bearing_band_mm=band / mm, wall_spanning_a_gap=walls, wall_fully_backed=backed))

    # ------------------------------------------------------------------ safety factors and requirements
    factor = float(re.findall(r"([0-9.]+) x", B["requirements"]["REQ-PLT-011"]["value"])[0])
    area = EDGE**2
    allow = ADHESIVE["shear_allow"]
    retention = dict(required_on_a_cube_N=factor * B["plate_cube_force_max_N"], floor_bond_capacity_N=allow * area,
                     required_sideways_on_a_chain_N=factor * B["plate_chain_side_force_max_N"], chain_floor_bond_capacity_N=allow * area * NX)
    sf = {}
    g_pole = pad["peak_deceleration_g"]
    for tray_name, res in bonds.items():
        al, ac = res["along a chain"], res["across the chains"]
        th = [al["cold, 5 C"], al["warm, 40 C"], ac["cold, 5 C"], ac["warm, 40 C"]]
        mg = [al["magnetic forces of the finished plate"], ac["magnetic forces of the finished plate"]]
        sh = al["shock along the chain, per g, tray held at its end"]
        bond_th = max(max(x["bond_von_mises"], x["joint_von_mises"]) for x in th) / math.sqrt(3)
        bond_mg = max(max(x["bond_von_mises"], x["joint_von_mises"]) for x in mg) / math.sqrt(3)
        bond_sh = max(sh["bond_von_mises"], sh["joint_von_mises"]) / math.sqrt(3) * g_pole
        sf[tray_name] = dict(adhesive_equivalent_shear_Pa=dict(temperature_5_to_40_C=bond_th, magnetic=bond_mg, drop_on_a_pole_end_with_pad_cubes_held_by_their_bonds_alone=bond_sh),
                             adhesive_factor_temperature=allow / bond_th, adhesive_factor_magnetic=allow / bond_mg,
                             adhesive_factor_temperature_plus_twice_magnetic=allow / (bond_th + factor * bond_mg),
                             adhesive_factor_drop_plus_magnetic=allow / (bond_sh + bond_mg),
                             floor_bond_tension_across_the_bond_line_Pa={"cold, 5 C": max(al["cold, 5 C"]["bond_peel"], ac["cold, 5 C"]["bond_peel"]),
                                                                         "warm, 40 C": max(al["warm, 40 C"]["bond_peel"], ac["warm, 40 C"]["bond_peel"])},
                             magnet_tension_Pa=max(x["magnet_tension"] for x in th + mg), magnet_factor=MAGNET["strength"] / max(x["magnet_tension"] for x in th + mg),
                             tray_von_mises_Pa=max(x["tray_von_mises"] for x in th + mg),
                             tray_factor=TRAYS[tray_name]["strength"] / max(x["tray_von_mises"] for x in th + mg))
    rec.output("retention", retention)
    rec.output("safety_factors", sf)
    best = max(sf, key=lambda k: sf[k]["adhesive_factor_temperature_plus_twice_magnetic"])
    worst_tray = min(sf, key=lambda k: sf[k]["adhesive_factor_temperature_plus_twice_magnetic"])

    up2 = (BR_MAX / BR) ** 2
    rec.output("forces_at_the_upper_remanence_N", dict(remanence_T=BR_MAX, factor=up2, largest_force_on_a_cube_of_the_finished_plate=final["largest_force_on_a_cube_N"] * up2,
                                                       largest_force_on_a_cube_at_any_assembly_step=worst["cube"] * up2, pull_on_the_eighth_cube=end_pull * up2,
                                                       sideways_force_on_a_chain=worst["lateral"] * up2, push_on_a_chain=worst["push"] * up2))
    rec.require("REQ-PLT-011", "largest force on a cube: finished plate; any step of the assembly; the same two at the upper remanence of 1.48 T",
                value=[final["largest_force_on_a_cube_N"], worst["cube"], final["largest_force_on_a_cube_N"] * up2, worst["cube"] * up2], unit="N",
                note=f"basis {B['plate_cube_force_max_N']} N for the finished plate; worst step: {worst.get('cube_at', '-')}, which is the end cube of a chain that stands alone "
                     f"(the head-to-tail attraction that plate_chain_end_cube_pull_N holds, see REQ-PLT-013)")
    rec.require("REQ-PLT-011", "largest force on a cube of the finished plate against the basis value", value=final["largest_force_on_a_cube_N"], unit="N",
                limit=B["plate_cube_force_max_N"] * 1.005, comparison="<=", note="like for like: plate_cube_force_max_N is the corner cube of the finished plate; the retention of 2 x 107 N is sized on it")
    rec.require("REQ-PLT-011", "floor bond of one cube: capacity over the required 2 x 107 N", value=retention["floor_bond_capacity_N"] / retention["required_on_a_cube_N"], unit="ratio",
                limit=1.0, comparison=">=", note=f"allowable shear {allow / 1e6:.1f} MPa (half the data-sheet value) on 12.7 x 12.7 mm; chain sideways: "
                                               f"{retention['chain_floor_bond_capacity_N'] / retention['required_sideways_on_a_chain_N']:.0f}")
    rec.require("REQ-PLT-011", f"bond lines, 5 to 40 C plus twice the magnetic load, tray of {best}: allowable over equivalent shear stress (finite elements)",
                value=sf[best]["adhesive_factor_temperature_plus_twice_magnetic"], unit="ratio", limit=1.0, comparison=">=",
                note=f"temperature alone {sf[best]['adhesive_factor_temperature']:.2f}, magnetic alone {sf[best]['adhesive_factor_magnetic']:.0f}; element means; the stress is singular at the free edge of a bond line (see mesh_sensitivity)")
    rec.require("REQ-PLT-011", f"the same with a tray of {worst_tray}", value=sf[worst_tray]["adhesive_factor_temperature_plus_twice_magnetic"], unit="ratio", limit=1.0, comparison=">=",
                note=f"temperature alone {sf[worst_tray]['adhesive_factor_temperature']:.2f}")
    peel = {k: v["floor_bond_tension_across_the_bond_line_Pa"]["cold, 5 C"] for k, v in sf.items()}
    rec.require("REQ-PLT-011", "floor bond at 5 C: largest tension across the bond line (element mean), by tray material", value=[peel[best], peel[worst_tray]], unit="Pa",
                note=f"{best}: {peel[best] / 1e6:.1f} MPa, {worst_tray}: {peel[worst_tray] / 1e6:.1f} MPa; {allow / peel[worst_tray]:.1f} to {allow / peel[best]:.1f} times below the allowable, "
                     f"which is a shear value: the data sheet gives no strength in tension across a bond on nickel plating, so the lines above judge this tension only through the equivalent stress")
    rec.require("REQ-PLT-011", f"1 m drop on a pole end (with the pad below), cubes held by their bonds alone and the tray held at its end, tray of {best}: allowable over stress",
                value=sf[best]["adhesive_factor_drop_plus_magnetic"], unit="ratio", limit=1.0, comparison=">=",
                note=f"{g_pole:.0f} g; the stiff chain hands its whole inertia to the tray within about 2 mm of the held end; {worst_tray}: {sf[worst_tray]['adhesive_factor_drop_plus_magnetic']:.2f}. "
                     f"Simulated fix: the chain ends bear on end stops, compression {pad['peak_force_N'] / (NY * EDGE**2) / 1e6:.0f} MPa in magnets and joints")
    rec.require("REQ-PLT-013", "chain pressed in from the centre outwards: largest push, largest sideways force, largest torque on a cube of the incoming chain", unit="N, N, N m",
                value=[worst["push"], worst["lateral"], worst["cube_torque"]],
                note=f"push: {worst.get('push_at', '-')}; sideways: {worst.get('lateral_at', '-')}; torque: {worst.get('cube_torque_at', '-')} (first and last chain examined); "
                     f"the torque on the chain as a whole is zero by symmetry; largest shear across a joint of the incoming chain {worst['joint_shear']:.1f} N")
    rec.require("REQ-PLT-013", "largest push on a chain against the basis value", value=worst["push"], unit="N", limit=B["plate_chain_insertion_push_max_N"] * 1.005, comparison="<=")
    rec.require("REQ-PLT-013", "largest sideways force on a chain while it is pressed in against the basis value", value=worst["lateral"], unit="N",
                limit=B["plate_chain_side_force_max_N"] * 1.005, comparison="<=")
    rec.require("REQ-PLT-013", "pull that holds the eighth cube on its chain against the basis value", value=end_pull, unit="N", limit=B["plate_chain_end_cube_pull_N"] * 1.005, comparison="<=",
                note=f"at the upper remanence of 1.48 T: {end_pull * up2:.1f} N, sideways on a chain {worst['lateral'] * up2:.1f} N, push {worst['push'] * up2:.1f} N")
    w5 = walls["pole end, 5.0 mm"]["cases"][-1]
    w26 = walls["side, 2.6 mm"]["cases"][-1]
    rec.require("REQ-SAF-003", f"5.0 mm wall at the pole end in a 1 m drop, cassette bearing on the wall over a free span of {inner / mm:.1f} mm: yield over stress",
                value=w5["safety_factor_on_yield"], unit="ratio", limit=1.0, comparison=">=",
                note=f"{w5['peak_deceleration_g']:.0f} g, {w5['half_sine_duration_ms']:.2f} ms; von Mises stress of the bending stress from the moment at the clamp ({yield_h / w5['bending_stress_at_the_clamp_Pa']:.2f} on the bending "
                     f"stress itself); spans of 18 to 28 mm: {min(x['safety_factor_on_yield'] for x in walls['pole end, 5.0 mm']['cases'][:-1]):.2f} to "
                     f"{max(x['safety_factor_on_yield'] for x in walls['pole end, 5.0 mm']['cases'][:-1]):.2f}; 2.6 mm side wall, same span: {w26['safety_factor_on_yield']:.2f}")
    rec.require("REQ-SAF-003", "5.0 mm wall at the pole end fully backed by the cassette, flat drop on a rigid board: compressive stress over yield",
                value=backed["pole end, 5.0 mm"]["stress_over_yield"], unit="ratio", limit=1.0, comparison="<=",
                note=f"linear-elastic upper bound, {backed['pole end, 5.0 mm']['peak_deceleration_g']:.0f} g; a crush of "
                     f"{backed['pole end, 5.0 mm']['crush_that_absorbs_the_drop_energy_at_yield_mm']:.2f} mm at yield absorbs the drop energy")
    rec.require("REQ-SAF-003", "2.6 mm back wall fully backed by the cassette, flat drop on a rigid board: compressive stress over yield",
                value=backed["back, 2.6 mm"]["stress_over_yield"], unit="ratio", limit=1.0, comparison="<=")
    rec.require("REQ-SAF-003", f"simulated fix: elastomer pad of {pad['pad_thickness_mm']:.1f} mm between the cassette and the backed pole-end wall: wall stress over yield",
                value=pad["wall_stress_over_yield"], unit="ratio", limit=1.0, comparison="<=",
                note=f"{pad['peak_deceleration_g']:.0f} g, {pad['half_sine_duration_ms']:.2f} ms, pad strain {pad['pad_strain']:.2f}, pad modulus {PAD['E'] / 1e6:.0f} MPa")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    im = ax[0].imshow(fmag.reshape(NY, NX), origin="lower", cmap="viridis")
    fig.colorbar(im, ax=ax[0], label="force on the cube (N)")
    ax[0].set(xlabel="cube along B0", ylabel="chain", title="finished plate")
    for row in steps:
        ax[1].plot(heights / mm, row["push_N"], label=f"chain {row['chain']}")
        ax[2].plot(heights / mm, row["lateral_N"], label=f"chain {row['chain']}")
    ax[1].set(xlabel="distance from the seat (mm)", ylabel="push needed (N)")
    ax[2].set(xlabel="distance from the seat (mm)", ylabel="sideways force on the chain (N)")
    for a in ax[1:]:
        a.grid(alpha=0.3)
        a.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_assembly.png", dpi=100)
    rec.figure("fig_assembly.png")
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    m, r = section(NX, TRAYS[worst_tray], MAGNET["a_par"], MAGNET["a_perp"], quick)
    dtemp = T_HIGH - T_ASSEMBLY
    _, sig = m.solve(r["E"], r["nu"], eps_th=thermal_strain(r, dtemp), fixed=free_supports(m))
    bl = r["bond"] & (m.cy < T_TRAY + T_BOND / 2)
    ax[0].plot(m.cx[bl] / mm, sig[bl, 4, 2] / 1e6, lw=0.8)
    ax[0].set(xlabel="along the chain (mm)", ylabel="shear stress in the floor bond at 40 C (MPa)", title=f"tray of {worst_tray}")
    for name, w in walls.items():
        ax[1].plot([x["span_mm"] for x in w["cases"]], [x["safety_factor_on_yield"] for x in w["cases"]], "o-", label=name)
    ax[1].axhline(1.0, color="k", lw=0.8)
    ax[1].set(xlabel="free span of the wall behind the cassette (mm)", ylabel="yield over stress in a 1 m drop")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_structure.png", dpi=100)
    rec.figure("fig_structure.png")
    rec.note("Nothing here has been built or measured; every number is from this model or from the sources named under inputs.")
    in_order = pl.waiver_guard(rec, WAIVED_LINES, quick)
    rec.write()
    if not in_order:
        sys.exit("S10: a requirement line is not met that waivers.json does not name (see the notes in results.json)")


if __name__ == "__main__":
    main()
