"""b7 - verifier M: resonator XF solved again, to check the inputs of the cooperativity chain that no
earlier study recomputed for the tilted plates: the filling factor of mount C (0.0828), the mode volume
(67.9 mm3), and the unloaded Q of the three ceramic cases (21,790 / 23,770 / 27,900), hence
Q0 x eta = 1,804 / 1,966 / 2,309 (design basis section 3.4, REQ-RES-003, -004, section 8.3).

Solver written here: bilinear finite elements for the azimuthal electric field E_phi(r, z) of the TE0
modes on a graded tensor grid,
    int (dE/dr dv/dr + dE/dz dv/dz + E v / r^2) r dr dz = k0^2 int eps E v r dr dz,
half model with a symmetry plane through the diamond, material interfaces on grid lines, metal as
E = 0.  Magnetic field from the curl of E at the cell centres.  Wall loss from the surface integral of
the tangential magnetic field with one-sided second-order differences; dielectric loss from the
electric-energy shares.

  A  checks: empty can TE011 against its closed form (frequency, wall Q, mode volume)
  B  XF as the resonator memo solved it (diamond as the cylinder of mount A): frequency, energy shares,
     Q values, mode volume, filling factor of the strip stack (memo: 0.0900)
  C  filling factor of the two tilted plates of mount C: point sets of this verifier, exact plate volume,
     for the memo's field and for a field solved with a diamond cylinder of the mount-C size; staggered
     plates (as drawn) and one slab; mesh refinement
  D  unloaded Q and Q0 x eta for the three ceramic cases of the planning table

Geometry and material values are those printed in the resonator memo (section 4.5 and its table of
materials); they are inputs, not results.

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b7_resonator_eta/run.py   (about 1 min, 2 threads)
Writes results.json next to this file.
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
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros, jv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

T0 = time.time()
C_MM_GHZ = vbm.C_LIGHT * 1e3 / 1e9          # mm GHz
SIGMA_CU = 5.8e7
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b7_resonator_eta/run.py"}


def log(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


# ------------------------------------------------------------------ grid
def graded(breaks, h_fine, fine_until, h_max, growth=1.06):
    """Grid lines through every break point: spacing h_fine up to fine_until, then growing to h_max."""
    out = [breaks[0]]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        if hi <= fine_until + 1e-12:
            n = max(1, int(math.ceil((hi - lo) / h_fine - 1e-9)))
            out += list(np.linspace(lo, hi, n + 1)[1:])
        else:
            x, h, seg = lo, h_fine if lo < fine_until + 1e-9 else None, []
            if h is None:
                h = min(h_max, out[-1] - out[-2])
            while x + h < hi - 0.4 * h:
                x += h
                seg.append(x)
                h = min(h_max, h * growth)
            pts = np.array([lo] + seg + [hi])
            # last two intervals equal (needed by nothing but keeps the grid smooth at walls)
            if len(pts) > 3:
                pts[-2] = 0.5 * (pts[-3] + pts[-1])
            out += list(pts[1:])
    return np.array(out)


# ------------------------------------------------------------------ finite elements
def r_matrices(r):
    """Element matrices in r for every interval: stiffness, mass (weight r) and the 1/r term."""
    r1, r2 = r[:-1], r[1:]
    h = r2 - r1
    kr = ((r1 + r2) / (2 * h))[:, None, None] * np.array([[1.0, -1.0], [-1.0, 1.0]])
    mr = np.empty((len(h), 2, 2))
    mr[:, 0, 0], mr[:, 1, 1] = h * (3 * r1 + r2) / 12, h * (r1 + 3 * r2) / 12
    mr[:, 0, 1] = mr[:, 1, 0] = h * (r1 + r2) / 12
    gx, gw = np.polynomial.legendre.leggauss(6)
    rr = 0.5 * h[:, None] * gx[None, :] + 0.5 * (r1 + r2)[:, None]
    n1, n2 = (r2[:, None] - rr) / h[:, None], (rr - r1[:, None]) / h[:, None]
    w = 0.5 * h[:, None] * gw[None, :] / rr
    lr = np.empty((len(h), 2, 2))
    lr[:, 0, 0], lr[:, 1, 1] = (n1 * n1 * w).sum(1), (n2 * n2 * w).sum(1)
    lr[:, 0, 1] = lr[:, 1, 0] = (n1 * n2 * w).sum(1)
    if r1[0] == 0.0:                  # first interval: the node on the axis is fixed, int (r/h)^2 / r dr = 1/2
        lr[0] = [[0.0, 0.0], [0.0, 0.5]]
    return kr, mr, lr


def z_matrices(z):
    h = np.diff(z)
    kz = (1.0 / h)[:, None, None] * np.array([[1.0, -1.0], [-1.0, 1.0]])
    mz = (h / 6.0)[:, None, None] * np.array([[2.0, 1.0], [1.0, 2.0]])
    return kz, mz


def assemble(r, z, weight_a, weight_b):
    """sum over cells of weight * (A_r (x) B_z) for the given pairs; weights are (nr-1, nz-1) arrays."""
    nr, nz = len(r), len(z)
    rows, cols, vals = [], [], []
    ii, jj = np.meshgrid(np.arange(nr - 1), np.arange(nz - 1), indexing="ij")
    for (ar, bz), wgt in zip(weight_a, weight_b):
        for a in range(2):
            for c in range(2):
                for b in range(2):
                    for d in range(2):
                        v = wgt * ar[:, a, c][:, None] * bz[:, b, d][None, :]
                        rows.append(((ii + a) * nz + (jj + b)).ravel())
                        cols.append(((ii + c) * nz + (jj + d)).ravel())
                        vals.append(v.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr * nz, nr * nz))


class Model:
    """Half model z >= 0.  eps, metal: arrays on the cells (nr-1, nz-1)."""

    def __init__(self, r, z, eps, metal, top_closed=True):
        self.r, self.z, self.eps, self.metal = r, z, eps, metal
        nr, nz = len(r), len(z)
        kr, mr, lr = r_matrices(r)
        kz, mz = z_matrices(z)
        one = np.where(metal, 0.0, 1.0)
        self.K = assemble(r, z, [(kr, mz), (mr, kz), (lr, mz)], [one, one, one])
        self.M = assemble(r, z, [(mr, mz)], [np.where(metal, 0.0, eps)])
        self._mr, self._mz = mr, mz
        fixed = np.zeros((nr, nz), bool)
        fixed[0, :] = True                         # axis
        fixed[-1, :] = True                        # side wall
        if top_closed:
            fixed[:, -1] = True
        mm = np.zeros((nr, nz), bool)              # every node of a metal cell
        mm[:-1, :-1] |= metal
        mm[1:, :-1] |= metal
        mm[:-1, 1:] |= metal
        mm[1:, 1:] |= metal
        self.fixed = fixed | mm
        self.free = np.flatnonzero(~self.fixed.ravel())

    def solve(self, f_guess_ghz, nev=3):
        kf, mf = self.K[self.free][:, self.free].tocsc(), self.M[self.free][:, self.free].tocsc()
        k_guess = (2 * math.pi * f_guess_ghz / C_MM_GHZ) ** 2
        vals, vecs = eigsh(kf, k=nev, M=mf, sigma=k_guess, which="LM")
        order = np.argsort(np.abs(vals - k_guess))
        out = []
        for i in order:
            u = np.zeros(len(self.r) * len(self.z))
            u[self.free] = vecs[:, i]
            u = u.reshape(len(self.r), len(self.z))
            if u[np.unravel_index(np.argmax(np.abs(u)), u.shape)] < 0:
                u = -u
            out.append(Mode(self, math.sqrt(vals[i]), u))
        return out

    def energy_share(self, u, mask):
        m = assemble(self.r, self.z, [(self._mr, self._mz)], [np.where(mask & ~self.metal, self.eps, 0.0)])
        return float(u.ravel() @ (m @ u.ravel()))


class Mode:
    def __init__(self, model, k0, u):
        self.m, self.k0, self.u = model, k0, u
        self.f_ghz = k0 * C_MM_GHZ / (2 * math.pi)
        r, z = model.r, model.z
        hr, hz = np.diff(r)[:, None], np.diff(z)[None, :]
        self.rc, self.zc = 0.5 * (r[:-1] + r[1:]), 0.5 * (z[:-1] + z[1:])
        dudr = (u[1:, :-1] + u[1:, 1:] - u[:-1, :-1] - u[:-1, 1:]) / (2 * hr)
        dudz = (u[:-1, 1:] + u[1:, 1:] - u[:-1, :-1] - u[1:, :-1]) / (2 * hz)
        uc = 0.25 * (u[1:, :-1] + u[1:, 1:] + u[:-1, :-1] + u[:-1, 1:])
        self.hz_c = dudr + uc / self.rc[:, None]            # (1/r) d(r E)/dr at the cell centres
        self.hr_c = -dudz
        self.w_tot = float(u.ravel() @ (model.M @ u.ravel()))      # int eps E^2 r dr dz over the half model
        self.h2_full = 2 * 2 * math.pi * k0 * k0 * self.w_tot     # int (hz^2 + hr^2) dV over the whole resonator, mm^3 x field^2
        # interpolators mirrored about the axis and about the mid-plane
        rr = np.concatenate([-self.rc[::-1], self.rc])
        zz = np.concatenate([-self.zc[::-1], self.zc])
        hz_m = np.block([[self.hz_c[::-1, ::-1], self.hz_c[::-1, :]], [self.hz_c[:, ::-1], self.hz_c]])
        # hr is odd in z and odd in r; hz is even in both
        hr_m = np.block([[self.hr_c[::-1, ::-1], -self.hr_c[::-1, :]], [-self.hr_c[:, ::-1], self.hr_c]])
        self._hz = RegularGridInterpolator((rr, zz), hz_m, bounds_error=True)
        self._hr = RegularGridInterpolator((rr, zz), hr_m, bounds_error=True)
        self.h_centre = float(self._hz([[0.0, 0.0]])[0])

    def h_at(self, rho, zeta):
        q = np.column_stack([rho, zeta])
        return self._hz(q), self._hr(q)

    def mode_volume_centre(self):
        return self.h2_full / self.h_centre**2

    def mode_volume_max(self):
        h2 = self.hz_c**2 + self.hr_c**2
        return self.h2_full / float(h2[~self.m.metal].max())

    def eta_points(self, pts_mm, volume_mm3):
        """Filling factor of a sample given as points (x, y, z) in mm with B0 along x: the part of |B1|^2
        perpendicular to x is hz^2 + hr^2 sin^2(phi)."""
        rho = np.hypot(pts_mm[:, 0], pts_mm[:, 1])
        hz, hr = self.h_at(rho, pts_mm[:, 2])
        b2 = hz**2 + hr**2 * (pts_mm[:, 1] / np.maximum(rho, 1e-12)) ** 2
        return volume_mm3 * float(b2.mean()) / self.h2_full, float(b2.mean() / self.h_centre**2), float(b2.min() / b2.max())

    def wall_q(self, walls, sigma=SIGMA_CU):
        """walls: list of (kind, position, lo, hi): kind 'r' = cylindrical wall at r = position for z in
        [lo, hi] (fields at smaller r); 'z' = flat wall at z = position for r in [lo, hi] (fields at smaller z)."""
        r, z, u = self.m.r, self.m.z, self.u
        loss = 0.0
        for kind, pos, lo, hi in walls:
            if kind == "r":
                i = int(np.argmin(np.abs(r - pos)))
                a, b = r[i] - r[i - 1], r[i - 1] - r[i - 2]
                d = (-u[i - 1] * (a + b) ** 2 + u[i - 2] * a * a) / (a * b * (a + b))     # dE/dr at the wall, E(wall) = 0
                sel = (z >= lo - 1e-9) & (z <= hi + 1e-9)
                loss += 2 * math.pi * r[i] * np.trapezoid(d[sel] ** 2, z[sel])
            else:
                j = int(np.argmin(np.abs(z - pos)))
                a, b = z[j] - z[j - 1], z[j - 1] - z[j - 2]
                d = (-u[:, j - 1] * (a + b) ** 2 + u[:, j - 2] * a * a) / (a * b * (a + b))
                sel = (r >= lo - 1e-9) & (r <= hi + 1e-9)
                loss += 2 * math.pi * np.trapezoid(d[sel] ** 2 * r[sel], r[sel])
        f = self.f_ghz * 1e9
        delta_mm = math.sqrt(1.0 / (math.pi * f * vbm.MU0 * sigma)) * 1e3
        return 2.0 * (self.h2_full / 2) / (delta_mm * loss)       # half model: half the energy, the listed walls


# ------------------------------------------------------------------ A empty can TE011
def empty_can(h, b=16.5, hh=24.0):
    """Empty copper can 33 x 24 mm (the case for which the resonator memo prints the closed-form values
    12.719282 GHz, wall Q 25,823.5 and mode volume 2,193.90 mm3)."""
    r = graded([0.0, b], h, b, h)
    z = graded([0.0, hh / 2], h, hh / 2, h)
    md = Model(r, z, np.ones((len(r) - 1, len(z) - 1)), np.zeros((len(r) - 1, len(z) - 1), bool))
    x01 = jn_zeros(1, 1)[0]
    f_exact = C_MM_GHZ / (2 * math.pi) * math.hypot(x01 / b, math.pi / hh)
    mode = md.solve(f_exact, nev=2)[0]
    # closed forms of the TE011 mode: E = J1(kc r) cos(kz z), hz = kc J0(kc r) cos(kz z), hr = kz J1(kc r) sin(kz z)
    kc, kz = x01 / b, math.pi / hh
    j0 = jv(0, x01)
    energy_h2 = (kc * kc + kz * kz) * math.pi * b * b * j0 * j0 * hh / 2          # int |h|^2 dV = k0^2 int E^2 dV
    vm_exact = energy_h2 / kc**2                                                 # |hz(0, 0)| = kc
    delta = math.sqrt(1.0 / (math.pi * f_exact * 1e9 * vbm.MU0 * SIGMA_CU)) * 1e3
    side = 2 * math.pi * b * (kc * j0) ** 2 * hh / 2                              # int hz^2 dA on the side wall
    ends = 2 * kz * kz * math.pi * b * b * j0 * j0                                # both end plates, hr^2
    q_exact = 2 * energy_h2 / (delta * (side + ends))
    walls = [("r", b, 0.0, hh / 2), ("z", hh / 2, 0.0, b)]
    return dict(h_mm=h, f_ghz=mode.f_ghz, f_exact_ghz=f_exact, f_rel_err=mode.f_ghz / f_exact - 1,
                wall_q=mode.wall_q(walls), wall_q_exact=q_exact, wall_q_rel_err=mode.wall_q(walls) / q_exact - 1,
                mode_volume_mm3=mode.mode_volume_centre(), mode_volume_exact_mm3=vm_exact, mode_volume_rel_err=mode.mode_volume_centre() / vm_exact - 1,
                closed_forms_printed_by_the_resonator_memo={"f_ghz": 12.719282, "wall_q": 25823.5, "mode_volume_mm3": 2193.90})


res["A_empty_can_33x24_TE011"] = [empty_can(h) for h in (0.4, 0.2, 0.1)]
log("A", [(e["h_mm"], f"{e['f_rel_err']:.2e}", f"{e['wall_q_rel_err']:.2e}", f"{e['mode_volume_rel_err']:.2e}") for e in res["A_empty_can_33x24_TE011"]],
    res["A_empty_can_33x24_TE011"][-1]["f_exact_ghz"], res["A_empty_can_33x24_TE011"][-1]["wall_q_exact"], res["A_empty_can_33x24_TE011"][-1]["mode_volume_exact_mm3"])

# ------------------------------------------------------------------ XF geometry (resonator memo, section 4.5)
EPS = {"ring": 24.0, "rod": 9.394, "spacer": 3.8, "diamond": 5.7, "air": 1.0}
QF_GHZ = {"ring F catalogue": 350_000.0, "ring guaranteed fixture Q read as Q 28,000 at 10 GHz": 280_000.0, "ring second source": 250_000.0,
          "rod": 1_150_000.0, "spacer": 100_000.0, "diamond": 500_000.0}
RING_RO = 6.289765 / 2            # tuned outer radius of the memo for permittivity 24.000


GRID_RECESS = (0.02, 0.04)        # extra grid lines so that the walls can be moved without changing the grid


def xf(h, ring_ro=RING_RO, diamond=(1.0013, 1.05), h_max=0.12, recess=0.0):
    """XF half model.  diamond = (radius, half height) of the on-axis diamond cylinder of the field solve.
    recess moves every metal surface outwards by that amount (mm), for the incremental-frequency rule."""
    rs, hs = diamond
    rb = {0.0, rs, 1.4, 1.5, 2.4, 2.5, 3.0, ring_ro, 9.0}
    zb = {0.0, hs, 2.0, 2.5, 6.0, 8.0, 10.0}
    for g in GRID_RECESS:
        rb |= {1.5 + g, 2.5 + g, 9.0 + g}
        zb |= {6.0 + g, 8.0 + g}
    r = graded(sorted(rb), h, ring_ro, h_max)
    z = graded(sorted(zb), h, 2.5, h_max)
    rc, zc = np.meshgrid(0.5 * (r[:-1] + r[1:]), 0.5 * (z[:-1] + z[1:]), indexing="ij")
    eps = np.ones(rc.shape)
    mat = np.full(rc.shape, "air", dtype=object)

    def put(name, mask):
        eps[mask] = EPS[name]
        mat[mask] = name

    put("spacer", (rc > 2.5) & (rc < 3.0) & (zc > 2.0) & (zc < 6.0))
    put("ring", (rc > 1.5) & (rc < ring_ro) & (zc < 2.0))
    put("rod", (rc < 1.4) & (zc > hs) & (zc < 2.5))
    put("rod", (rc < 2.4) & (zc > 2.5) & (zc < 8.0))
    put("diamond", (rc < rs) & (zc < hs))
    x = recess
    metal = ((zc > 6.0 + x) & ~((rc < 2.5 + x) & (zc < 8.0 + x)) & ~(rc < 1.5 + x)) | (rc > 9.0 + x)
    return Model(r, z, eps, metal), mat


XF_WALLS = [("r", 9.0, 0.0, 6.0), ("z", 6.0, 2.5, 9.0), ("r", 2.5, 6.0, 8.0), ("z", 8.0, 1.5, 2.5), ("r", 1.5, 8.0, 10.0)]


def analyse(h, diamond=(1.0013, 1.05), ring_ro=RING_RO):
    md, mat = xf(h, ring_ro, diamond)
    mode = md.solve(9.8, nev=3)[0]
    shares = {name: md.energy_share(mode.u, mat == name) / mode.w_tot for name in ("ring", "rod", "spacer", "diamond", "air")}
    return md, mat, mode, shares


def wall_q_incremental(h, diamond=(1.0013, 1.05), ring_ro=RING_RO, sigma=SIGMA_CU):
    """Wall Q from the incremental-frequency rule: when every wall recedes by x the frequency falls by
    x * surface integral of H_t^2 / (2 * volume integral of H^2), and 1/Q_w = (delta / 2) times the same
    ratio.  The slope is taken at two recessions on one grid and extrapolated to zero."""
    f0 = xf(h, ring_ro, diamond)[0].solve(9.8, nev=2)[0].f_ghz
    slopes = []
    for g in GRID_RECESS:
        fg = xf(h, ring_ro, diamond, recess=g)[0].solve(9.8, nev=2)[0].f_ghz
        slopes.append(-(fg - f0) / f0 / g)
    s0 = 2 * slopes[0] - slopes[1]
    delta_mm = math.sqrt(1.0 / (math.pi * f0 * 1e9 * vbm.MU0 * sigma)) * 1e3
    return 1.0 / (delta_mm * s0), [1.0 / (delta_mm * sl) for sl in slopes]


def q_values(mode, shares, ring_key, q_walls=None):
    f = mode.f_ghz
    inv_d = shares["ring"] * f / QF_GHZ[ring_key] + shares["rod"] * f / QF_GHZ["rod"] + shares["spacer"] * f / QF_GHZ["spacer"] + shares["diamond"] * f / QF_GHZ["diamond"]
    qw = mode.wall_q(XF_WALLS) if q_walls is None else q_walls
    return dict(q_dielectric=1 / inv_d, q_walls=qw, q0=1 / (inv_d + 1 / qw))


# sample point sets (mm; x = B0, y = tilt axis, z = resonator axis)
C_PTS, C_VOL = vbm.mount_c_points(n=120, nt=10, staggered=True)
C_PTS_SLAB, _ = vbm.mount_c_points(n=120, nt=10, staggered=False)
C_PTS, C_PTS_SLAB, C_VOL = C_PTS * 1e3, C_PTS_SLAB * 1e3, C_VOL * 1e9


def box_points(wx, wy, wz, rot_deg=0.0, n=40):
    g = [(np.arange(n) + 0.5) / n * w - w / 2 for w in (wx, wy, wz)]
    x, y, z = (q.ravel() for q in np.meshgrid(*g, indexing="ij"))
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    return np.column_stack([c * x - s * y, s * x + c * y, z]), wx * wy * wz


STRIPS, STRIPS_VOL = box_points(1.5, 2.1, 2.1, rot_deg=math.degrees(math.acos(1 / math.sqrt(3))))
STRIPS0, _ = box_points(1.5, 2.1, 2.1, rot_deg=0.0)

# ------------------------------------------------------------------ B XF with the memo's field model
Bsec = {"reference_resonator_memo": {"f_ghz": 9.8000, "q0": 27903, "q_dielectric": 37555, "q_walls": 108572, "vm_centre_mm3": 67.932, "vm_max_mm3": 65.052,
                                     "share_ring": 0.89728, "share_rod": 0.03936, "share_spacer": 0.01138, "share_diamond": 0.00273, "eta_strip_stack": 0.09001},
        "meshes": []}
keep = {}
for h in (0.05, 0.025, 0.0125):
    md, mat, mode, shares = analyse(h)
    qw_inc, qw_steps = wall_q_incremental(h)
    q = q_values(mode, shares, "ring F catalogue", qw_inc)
    q["q_walls_by_surface_integral"] = mode.wall_q(XF_WALLS)
    q["q_walls_incremental_at_the_two_recessions"] = qw_steps
    eta_a = mode.eta_points(STRIPS, STRIPS_VOL)
    eta_a0 = mode.eta_points(STRIPS0, STRIPS_VOL)
    eta_c = mode.eta_points(C_PTS, C_VOL)
    eta_cs = mode.eta_points(C_PTS_SLAB, C_VOL)
    row = dict(h_mm=h, unknowns=int(len(md.free)), f_ghz=mode.f_ghz, shares=shares, **q,
               vm_centre_mm3=mode.mode_volume_centre(), vm_max_mm3=mode.mode_volume_max(),
               eta_strip_stack=eta_a[0], eta_strip_stack_not_rotated=eta_a0[0], strip_b1sq_mean_over_centre=eta_a[1],
               eta_mount_C_staggered=eta_c[0], eta_mount_C_one_slab=eta_cs[0], mount_C_b1sq_mean_over_centre=eta_c[1], mount_C_b1sq_min_over_max=eta_c[2])
    Bsec["meshes"].append(row)
    keep[h] = (mode, shares, qw_inc)
    log("B", h, len(md.free), f"f {mode.f_ghz:.5f} Q0 {q['q0']:.0f} Qd {q['q_dielectric']:.0f} Qw {q['q_walls']:.0f} (surface integral {q['q_walls_by_surface_integral']:.0f}) Vm {row['vm_centre_mm3']:.2f}/{row['vm_max_mm3']:.2f} "
        f"ring {shares['ring']:.4f} etaA {eta_a[0]:.5f} etaC {eta_c[0]:.5f} slab {eta_cs[0]:.5f}")
res["B_XF_memo_field_model"] = Bsec

# ------------------------------------------------------------------ C mount C with its own diamond cylinder in the field solve
T_TILT = math.atan(1 / math.sqrt(2))
D_C = (1.25, 0.5 / math.cos(T_TILT))            # radius of the projected circle, half of the axial thickness of the two plates
Csec = {"plate_volume_exact_mm3": C_VOL, "volume_of_the_memo_point_cloud_mm3": 6.05, "points": int(len(C_PTS)),
        "mount_C_extent_mm": {"largest_radius": float(np.hypot(C_PTS[:, 0], C_PTS[:, 1]).max()), "axial_half_extent": float(np.abs(C_PTS[:, 2]).max()),
                              "one_slab_largest_radius": float(np.hypot(C_PTS_SLAB[:, 0], C_PTS_SLAB[:, 1]).max())},
        "rows": []}
from scipy.optimize import brentq  # noqa: E402

for h in (0.05, 0.025):
    md, mat, mode, shares = analyse(h, diamond=D_C)
    qw = wall_q_incremental(h, diamond=D_C)[0]
    q = q_values(mode, shares, "ring F catalogue", qw)
    eta_c = mode.eta_points(C_PTS, C_VOL)
    Csec["rows"].append(dict(h_mm=h, field_model="diamond cylinder 2.50 x 1.22 mm, ring not retuned", f_ghz=mode.f_ghz, q0=q["q0"], vm_centre_mm3=mode.mode_volume_centre(),
                             eta_mount_C_staggered=eta_c[0], q0_eta=q["q0"] * eta_c[0], b1sq_min_over_max=eta_c[2], share_rod=shares["rod"], share_diamond=shares["diamond"]))
    log("C", h, f"f {mode.f_ghz:.5f} Q0 {q['q0']:.0f} etaC {eta_c[0]:.5f}")
# the same with the ring outer diameter retuned to 9.800 GHz (what lapping and the lot diameter do in practice)
H_T = 0.025
f_ref = keep[H_T][0].f_ghz                      # the memo's model on this mesh, so that the mesh error cancels
ro_c = brentq(lambda ro: xf(H_T, ro, D_C)[0].solve(9.8, nev=2)[0].f_ghz - f_ref, RING_RO - 0.06, RING_RO, xtol=2e-6)
md, mat, mode, shares = analyse(H_T, diamond=D_C, ring_ro=ro_c)
qw = wall_q_incremental(H_T, diamond=D_C, ring_ro=ro_c)[0]
eta_c = mode.eta_points(C_PTS, C_VOL)
Csec["retuned"] = {"ring_outer_diameter_mm": 2 * ro_c, "change_of_outer_diameter_um": 2 * (ro_c - RING_RO) * 1e3, "f_ghz": mode.f_ghz,
                   "vm_centre_mm3": mode.mode_volume_centre(), "eta_mount_C_staggered": eta_c[0], "shares": shares}
for key in ("ring F catalogue", "ring guaranteed fixture Q read as Q 28,000 at 10 GHz", "ring second source"):
    q = q_values(mode, shares, key, qw)
    q12 = 1 / (1 / q["q_dielectric"] + 1.2 / qw)
    Csec["retuned"][key] = dict(q0=q["q0"], q0_eta=q["q0"] * eta_c[0], q0_surface_factor_1p2=q12, q0_eta_surface_factor_1p2=q12 * eta_c[0])
Csec["retuned"]["q_walls"] = qw
log("C retuned", Csec["retuned"])
# effect of how the memo counted the volume: a grid of n = 40 with points kept by their centres
def memo_cloud_volume(n=40):
    a_y, a_t = 1.25, 1.25 / math.cos(T_TILT)
    s = (np.arange(n) + 0.5) / n * 2 * a_t - a_t
    y = (np.arange(n) + 0.5) / n * 2 * a_y - a_y
    S, Y = np.meshgrid(s, y, indexing="ij")
    return 2 * float(((S / a_t) ** 2 + (Y / a_y) ** 2 <= 1.0).sum()) * (2 * a_t / n) * (2 * a_y / n) * 0.5


Csec["volume_of_a_40_x_40_point_grid_kept_by_cell_centres_mm3"] = memo_cloud_volume()
mode_f, shares_f, qw_f = keep[0.025]
eta_exact = mode_f.eta_points(C_PTS, C_VOL)[0]
Csec["eta_mount_C"] = {"this_study_exact_volume": eta_exact, "this_study_scaled_to_the_memo_cloud_volume": eta_exact * memo_cloud_volume() / C_VOL,
                       "resonator_memo": 0.0828, "ratio_exact_to_memo": eta_exact / 0.0828}
res["C_mount_C"] = Csec

# ------------------------------------------------------------------ D the three ceramic cases
Dsec = {"rows": []}
for name, key, q0_basis, q0eta_basis in (("class F at its catalogue Q", "ring F catalogue", 27900.0, 2309.0),
                                         ("class F at its guaranteed fixture Q (read as Q 28,000 at 10 GHz)", "ring guaranteed fixture Q read as Q 28,000 at 10 GHz", 23770.0, 1966.0),
                                         ("second-source ceramic (Q 25,000 at 10 GHz)", "ring second source", 21790.0, 1804.0)):
    q = q_values(mode_f, shares_f, key, qw_f)
    Dsec["rows"].append(dict(case=name, **q, eta_mount_C=eta_exact, q0_eta=q["q0"] * eta_exact, basis_q0=q0_basis, basis_q0_eta=q0eta_basis,
                             q0_rel_to_basis=q["q0"] / q0_basis - 1, q0_eta_rel_to_basis=q["q0"] * eta_exact / q0eta_basis - 1))
# REQ-RES-007 allows a surface-resistance factor of up to 1.2 on the copper
Dsec["with_surface_resistance_factor_1p2"] = {r["case"]: {"q0": 1 / (1 / r["q_dielectric"] + 1.2 / r["q_walls"]),
                                                          "q0_eta": eta_exact / (1 / r["q_dielectric"] + 1.2 / r["q_walls"])} for r in Dsec["rows"]}
Dsec["requirements"] = {"REQ-RES-003_q0_min": 20000, "REQ-RES-004_q0_eta_min": 1800, "REQ-RES-007_surface_resistance_factor_max": 1.2}
b_zpf = math.sqrt(vbm.MU0 * vbm.HBAR * 2 * math.pi * mode_f.f_ghz * 1e9 / (2 * mode_f.mode_volume_centre() * 1e-9))
Dsec["vacuum_field_pT"] = b_zpf * 1e12
Dsec["g0_centre_Hz"] = vbm.GAMMA_HZ_PER_T * b_zpf / math.sqrt(2)
res["D_ceramic_cases"] = Dsec
for r in Dsec["rows"]:
    log("D", r["case"][:40], f"Q0 {r['q0']:.0f} (basis {r['basis_q0']:.0f}) Q0 eta {r['q0_eta']:.0f} (basis {r['basis_q0_eta']:.0f})")
log("C eta", Csec["eta_mount_C"], "cloud volume", Csec["volume_of_a_40_x_40_point_grid_kept_by_cell_centres_mm3"])

res["run_seconds"] = time.time() - T0
with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
log("written")
