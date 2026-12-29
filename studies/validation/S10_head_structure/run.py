"""S10 - structure of the head: assembly forces, bond lines, walls.

What is modelled
  V  solver checks: force between cubes by three methods, the elastic solver against a cantilever
     and a two-material strip that bends when heated
  A  force and torque on every cube at every step of the assembly order of REQ-PLT-013 (chains of
     eight bonded head to tail, chains pressed in from the centre outwards) and in the finished plate
  B  bond lines and tray: linear-elastic finite elements (biquadratic, plane strain) of a section
     along a chain and across the chains: magnetic load, 5 to 40 C, shock along the chain
  C  housing walls in a 1 m drop: the cassette as a mass on the elastic wall (finite-element
     stiffness), wall bending against the free span, wall in compression when fully backed

Run:   python studies/validation/S10_head_structure/run.py            (about 1 min, 2 threads)
       python studies/validation/S10_head_structure/run.py --quick    (coarser quadrature and meshes)
Writes results.json and two figures next to this file.
"""
from __future__ import annotations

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
from scipy.sparse.linalg import spsolve  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "S01_plate_as_built"))
import platelib as pl  # noqa: E402
from vp import Record, basis  # noqa: E402

mm = 1e-3
MU0 = pl.MU0
G0 = 9.80665
B = basis()
EDGE, JOINT, FACE = B["plate_cube_edge_m"], B["plate_joint_nominal_m"], B["plate_face_to_skin_m"]
NX, NY, BR = B["plate_cubes_along_b0_count"], B["plate_cubes_across_count"], B["plate_remanence_T"]
PITCH = EDGE + JOINT

# materials: E (Pa), Poisson ratio, expansion (1/K), strength (Pa), density (kg/m3); sources are recorded in main()
MAGNET = dict(E=155e9, nu=0.24, a_par=7e-6, a_perp=-1e-6, strength=285e6 / 3, rho=7600.0)
ADHESIVE = dict(E=2.2e9, nu=0.38, a=59e-6, shear_data_sheet=31.0e6, shear_allow=15.5e6, rho=1150.0)
TRAYS = {"glass-filled plastic": dict(E=9.0e9, nu=0.35, a=25e-6, strength=150e6, rho=1400.0),
         "glass-epoxy laminate": dict(E=22e9, nu=0.15, a=14e-6, strength=300e6, rho=1850.0)}
HOUSING = dict(E=2.4e9, nu=0.37, a=65e-6, strength=66e6, rho=1200.0)
PAD = dict(E=50e6, strain_limit=0.3)
T_TRAY, T_BOND = 2.0 * mm, 0.10 * mm
T_ASSEMBLY, T_LOW, T_HIGH = 20.0, 5.0, 40.0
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
        ue = u[self.edof]
        sig = np.stack([np.einsum("eij,ej->ei", d, np.einsum("eil,el->ei", b, ue) - e0) for b in bs], axis=1)
        return u, sig


def von_mises_plane_strain(sig, nu):
    sx, sy, t = sig[..., 0], sig[..., 1], sig[..., 2]
    sz = nu[:, None] * (sx + sy)
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * t * t)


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


def section_figures(m, r, sig):
    """Largest stresses of one load case by part (Pa).

    Adhesive: mean over each element (the stress is singular where a bond line meets a free edge, so the figure
    belongs to the element size, 0.05 mm at the cube ends); the largest Gauss-point value is given beside it.
    """
    vm = von_mises_plane_strain(sig, r["nu"])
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
    rec.input("housing_material", HOUSING, "L as indexed by a web search, sheet not opened in full: Covestro Makrolon 2407 (tensile modulus 2400 MPa, yield stress 66 MPa). E: Poisson ratio, expansion, density")
    rec.input("elastomer_pad", PAD, "E, UNVERIFIED: a stiff polyurethane elastomer (about 95 Shore A) taken as linear up to 30 % compression; no data sheet opened")
    rec.input("layout", dict(tray_floor_m=T_TRAY, floor_bond_m=T_BOND, housing_inner_height_m=0.038 - 2 * B["safe_wall_other_faces_min_m"], cassette_mass_kg=B["plate_mass_kg"] + 0.085,
                             assembly_temperature_C=T_ASSEMBLY, temperature_range_C=[T_LOW, T_HIGH]),
              "E: tray floor from the 85 g of 'tray and lid' in the head budget; housing 38 mm deep (design basis 3.2); temperature range from the brief of this study")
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
            src = np.vstack([c[chain_of == q] for q in placed])
            inc0 = c[chain_of == j]
            row = dict(chain=j, placed=list(placed), push_N=[], lateral_N=[], torque_N_m=[], largest_cube_force_N=[], joint_shear_N=[])
            f_placed_final = fp[np.isin(chain_of, placed)][:, np.isin(chain_of, placed)].sum(axis=0)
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

    # ------------------------------------------------------------------ B bond lines and tray
    cassette_mass = B["plate_mass_kg"] + 0.085
    v_imp = math.sqrt(2 * G0 * DROP_HEIGHT)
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
                eps = np.column_stack([(r["ax"] + r["nu"] * r["aout"]) * dtemp, (r["ay"] + r["nu"] * r["aout"]) * dtemp])
                _, sig = m.solve(r["E"], r["nu"], eps_th=eps, fixed=sup)
                cases[label] = section_figures(m, r, sig)
            body = np.zeros((m.nel, 2))
            if sec_name == "along a chain":                    # magnetic forces on the cubes of an outer chain, per metre of depth
                body[r["magnet"], 0] = f_outer[r["cube"][r["magnet"]], 0] / EDGE**3
                body[r["magnet"], 1] = f_outer[r["cube"][r["magnet"]], 2] / EDGE**3
            else:                                              # sideways forces of the chains, spread along their length
                body[r["magnet"], 0] = chain_force[r["cube"][r["magnet"]], 1] / (NX * EDGE**3)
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
                _, sig = m.solve(r["E"], r["nu"], eps_th=np.column_stack([(r["ax"] + r["nu"] * r["aout"]) * dtemp, (r["ay"] + r["nu"] * r["aout"]) * dtemp]), fixed=free_supports(m))
                fg = section_figures(m, r, sig)
                conv[f"{ncc} elements per cube"] = dict(smallest_element_mm=float(m.hx.min() / mm), bond_von_mises_Pa=fg["bond_von_mises"], bond_shear_Pa=fg["bond_shear"],
                                                       largest_gauss_point_Pa=fg["adhesive_von_mises_largest_gauss_point"])
            rec.output("mesh_sensitivity_of_the_bond_stress_at_40C", conv)
        print(f"  bond-line sections for a tray of {tray_name} done, {time.time() - t0:.0f} s", flush=True)
    rec.output("bond_and_tray_stress_Pa", bonds)

    # ------------------------------------------------------------------ C housing walls in a 1 m drop
    yield_h = HOUSING["strength"]
    band = EDGE + 2 * T_TRAY                                     # height of the cassette end that bears on the wall
    width = NY * PITCH

    def wall_case(thickness, span):
        ne = 24 if quick else 48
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
        f_peak = v_imp * math.sqrt(k * cassette_mass)
        vm = von_mises_plane_strain(sig[~load], nun[~load]).max() * f_peak / width
        return dict(span_mm=span / mm, stiffness_N_per_m=k, peak_force_N=f_peak, peak_deceleration_g=f_peak / cassette_mass / G0,
                    half_sine_duration_ms=math.pi * math.sqrt(cassette_mass / k) * 1e3, von_mises_Pa=float(vm), safety_factor_on_yield=float(yield_h / vm),
                    deflection_mm=f_peak / k / mm)

    inner = 0.038 - 2 * B["safe_wall_other_faces_min_m"]
    walls = {}
    for name, thick in (("pole end, 5.0 mm", B["safe_wall_pole_end_min_m"]), ("side, 2.6 mm", B["safe_wall_other_faces_min_m"])):
        rows = [wall_case(thick, s) for s in (np.array([18.0, 20.0, 24.0, 28.0]) * mm).tolist() + [inner]]
        walls[name] = dict(cases=rows)
    # wall fully backed by the cassette: compression through its thickness
    backed = {}
    conf = HOUSING["E"] * (1 - HOUSING["nu"]) / ((1 + HOUSING["nu"]) * (1 - 2 * HOUSING["nu"]))     # confined modulus of the wall
    for name, thick, area in (("pole end, 5.0 mm", B["safe_wall_pole_end_min_m"], width * EDGE), ("back, 2.6 mm", B["safe_wall_other_faces_min_m"], width * NX * PITCH)):
        k = conf * area / thick
        f_peak = v_imp * math.sqrt(k * cassette_mass)
        backed[name] = dict(peak_force_N=f_peak, peak_deceleration_g=f_peak / cassette_mass / G0, half_sine_duration_ms=math.pi * math.sqrt(cassette_mass / k) * 1e3,
                            compressive_stress_Pa=f_peak / area, stress_over_yield=f_peak / area / yield_h,
                            crush_that_absorbs_the_drop_energy_at_yield_mm=cassette_mass * G0 * DROP_HEIGHT / (yield_h * area) / mm)
    # simulated fix: an elastomer pad between the cassette and the pole-end wall takes the stroke
    area_p = width * EDGE
    t_pad = v_imp**2 * cassette_mass / (PAD["strain_limit"] ** 2 * PAD["E"] * area_p)
    k_pad = PAD["E"] * area_p / t_pad
    k_ser = 1 / (1 / k_pad + B["safe_wall_pole_end_min_m"] / (conf * area_p))
    f_pad = v_imp * math.sqrt(k_ser * cassette_mass)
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
                             magnet_tension_Pa=max(x["magnet_tension"] for x in th + mg), magnet_factor=MAGNET["strength"] / max(x["magnet_tension"] for x in th + mg),
                             tray_von_mises_Pa=max(x["tray_von_mises"] for x in th + mg),
                             tray_factor=TRAYS[tray_name]["strength"] / max(x["tray_von_mises"] for x in th + mg))
    rec.output("retention", retention)
    rec.output("safety_factors", sf)
    best = max(sf, key=lambda k: sf[k]["adhesive_factor_temperature_plus_twice_magnetic"])
    worst_tray = min(sf, key=lambda k: sf[k]["adhesive_factor_temperature_plus_twice_magnetic"])

    rec.require("REQ-PLT-011", "largest force on a cube: finished plate; any step of the assembly", value=[final["largest_force_on_a_cube_N"], worst["cube"]], unit="N",
                note=f"basis {B['plate_cube_force_max_N']} N; worst step: {worst.get('cube_at', '-')}")
    rec.require("REQ-PLT-011", "largest force on a cube at any step of the assembly against the basis value", value=max(final["largest_force_on_a_cube_N"], worst["cube"]), unit="N",
                limit=B["plate_cube_force_max_N"] * 1.005, comparison="<=", note="the retention of 2 x 107 N is sized on this value")
    rec.require("REQ-PLT-011", "floor bond of one cube: capacity over the required 2 x 107 N", value=retention["floor_bond_capacity_N"] / retention["required_on_a_cube_N"], unit="ratio",
                limit=1.0, comparison=">=", note=f"allowable shear {allow / 1e6:.1f} MPa (half the data-sheet value) on 12.7 x 12.7 mm; chain sideways: "
                                               f"{retention['chain_floor_bond_capacity_N'] / retention['required_sideways_on_a_chain_N']:.0f}")
    rec.require("REQ-PLT-011", f"bond lines, 5 to 40 C plus twice the magnetic load, tray of {best}: allowable over equivalent shear stress (finite elements)",
                value=sf[best]["adhesive_factor_temperature_plus_twice_magnetic"], unit="ratio", limit=1.0, comparison=">=",
                note=f"temperature alone {sf[best]['adhesive_factor_temperature']:.2f}, magnetic alone {sf[best]['adhesive_factor_magnetic']:.0f}; element means; the stress is singular at the free edge of a bond line (see mesh_sensitivity)")
    rec.require("REQ-PLT-011", f"the same with a tray of {worst_tray}", value=sf[worst_tray]["adhesive_factor_temperature_plus_twice_magnetic"], unit="ratio", limit=1.0, comparison=">=",
                note=f"temperature alone {sf[worst_tray]['adhesive_factor_temperature']:.2f}")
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
    rec.require("REQ-PLT-013", "pull that holds the eighth cube on its chain against the basis value", value=end_pull, unit="N", limit=B["plate_chain_end_cube_pull_N"] * 1.005, comparison="<=")
    w5 = walls["pole end, 5.0 mm"]["cases"][-1]
    w26 = walls["side, 2.6 mm"]["cases"][-1]
    rec.require("REQ-SAF-003", f"5.0 mm wall at the pole end in a 1 m drop, cassette bearing on the wall over a free span of {inner / mm:.1f} mm: yield over stress",
                value=w5["safety_factor_on_yield"], unit="ratio", limit=1.0, comparison=">=",
                note=f"{w5['peak_deceleration_g']:.0f} g, {w5['half_sine_duration_ms']:.2f} ms; shorter spans are stiffer and worse; 2.6 mm side wall, same span: {w26['safety_factor_on_yield']:.2f}")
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
    _, sig = m.solve(r["E"], r["nu"], eps_th=np.column_stack([(r["ax"] + r["nu"] * r["aout"]) * dtemp, (r["ay"] + r["nu"] * r["aout"]) * dtemp]), fixed=free_supports(m))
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
    rec.write()


if __name__ == "__main__":
    main()
