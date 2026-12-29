"""Magnetostatics of the head plate with real magnet material (shared by S01, S26 and S10).

The plate is a set of cuboids (cubes, or the cells of subdivided cubes).  Each cell carries a
uniform magnetisation M.  The material law of a sintered magnet on its recoil line is

    M = M_r e + chi_par (H.e) e + chi_perp (H - (H.e) e)          chi = mu_rec - 1

with e the easy axis, and H the total field in the cell: the demagnetising field of all cells,
H_i = - sum_j N(r_i - r_j) M_j, with the closed-form demagnetising tensor N of a uniformly
magnetised cuboid (surface-charge integrals).  The cell magnetisations follow from one linear
solve, (1 + chi N) M = M_r e (moment method, collocation at the cell centres).  With chi = 0 the
model is the rigid-magnetisation model of magpylib.

Mirror symmetries of the plate and the image of the magnet in an ideal steel half space enter as
lists of 'operations' (a reflection of the source position and the sign change of its M).

Also here: the closed-form force between two cuboid magnets (Akoun and Yonnet 1984), force and
torque on a cuboid by surface charges, the Maxwell stress on a plane, the two inputs that S26 and
S10 share (housing outline, temperature range) and the guard that ties every requirement line that
is not met to the waiver of its study.

Coordinates as in the design basis: x along B0 (the 8-cube direction), y across, z out of the
skin into the tissue; z = 0 is the skin, the magnet face is the plane z = -face_to_skin.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import scipy.linalg

MU0 = 4e-7 * math.pi
_TINY = 1e-150


# ---------------------------------------------------------------------------------------------- field of a cuboid
def ntensor(d, h):
    """Demagnetising tensor of a uniformly magnetised cuboid at the offsets d from its centre.

    d: (..., 3); h: (..., 3) or (3,) half edge lengths.  Returns (..., 6): xx, yy, zz, xy, xz, yz.
    H = -N.M everywhere; B = mu0 (H + M) inside and mu0 H outside.
    """
    d = np.asarray(d, float)
    h = np.asarray(h, float)
    out = np.zeros(np.broadcast_shapes(d.shape[:-1], h.shape[:-1]) + (6,))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for si, sj, sk in itertools.product((1.0, -1.0), repeat=3):
            x = d[..., 0] - si * h[..., 0]
            y = d[..., 1] - sj * h[..., 1]
            z = d[..., 2] - sk * h[..., 2]
            x = np.where(x == 0.0, _TINY, x)
            y = np.where(y == 0.0, _TINY, y)
            z = np.where(z == 0.0, _TINY, z)
            x2, y2, z2 = x * x, y * y, z * z
            r = np.sqrt(x2 + y2 + z2)
            s = si * sj * sk
            out[..., 0] -= s * np.arctan(y * z / (x * r))
            out[..., 1] -= s * np.arctan(x * z / (y * r))
            out[..., 2] -= s * np.arctan(x * y / (z * r))
            out[..., 3] += s * np.arcsinh(z / np.sqrt(x2 + y2))
            out[..., 4] += s * np.arcsinh(y / np.sqrt(x2 + z2))
            out[..., 5] += s * np.arcsinh(x / np.sqrt(y2 + z2))
    return out / (4.0 * math.pi)


def n_dot(n6, m):
    """N.M for N in the six-component form (..., 6) and M (..., 3)."""
    return np.stack([n6[..., 0] * m[..., 0] + n6[..., 3] * m[..., 1] + n6[..., 4] * m[..., 2],
                     n6[..., 3] * m[..., 0] + n6[..., 1] * m[..., 1] + n6[..., 5] * m[..., 2],
                     n6[..., 4] * m[..., 0] + n6[..., 5] * m[..., 1] + n6[..., 2] * m[..., 2]], axis=-1)


IDENTITY = (np.ones(3), np.zeros(3), np.ones(3))


def mirror_ops(origin, planes=(True, True, True)):
    """Operations of the mirror group of a plate magnetised along x and centred at origin.

    An operation is (s, t, g): the source at c appears at s * c + t with magnetisation g * M.
    Magnetisation is an axial vector, and the remanence along x is even under the mirror x -> -x
    and odd under y -> -y and z -> -z; that fixes the signs g.
    """
    origin = np.asarray(origin, float)
    gsign = (np.array([1.0, -1.0, -1.0]), np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, -1.0]))
    ops = []
    for flips in itertools.product(*[(False, True) if p else (False,) for p in planes]):
        s, g = np.ones(3), np.ones(3)
        for k, f in enumerate(flips):
            if f:
                s[k] = -1.0
                g = g * gsign[k]
        ops.append((s, (1.0 - s) * origin, g))
    return ops


def steel_image(ops, axis, position):
    """Adds the image of every operation in an ideal (infinitely permeable) half space.

    The image of a magnetisation in the plane axis = position keeps its normal component and
    reverses the tangential ones.
    """
    out = list(ops)
    for s, t, g in ops:
        s2, t2, g2 = s.copy(), t.copy(), -g.copy()
        s2[axis] = -s[axis]
        t2[axis] = 2.0 * position - t[axis]
        g2[axis] = g[axis]
        out.append((s2, t2, g2))
    return out


class Cells:
    """A set of cuboid cells: centres c, half sizes h, easy axes e, remanent magnetisation mr (A/m)."""

    def __init__(self, c, h, e, mr, owner=None):
        self.c = np.asarray(c, float)
        self.h = np.broadcast_to(np.asarray(h, float), self.c.shape).copy()
        self.e = np.broadcast_to(np.asarray(e, float), self.c.shape).copy()
        self.mr = np.broadcast_to(np.asarray(mr, float), self.c.shape[:1]).copy()
        self.owner = np.zeros(len(self.c), int) if owner is None else np.asarray(owner, int)
        self.m = self.mr[:, None] * self.e          # rigid until solve() is called
        self.h_int = None

    def __len__(self):
        return len(self.c)

    @property
    def volume(self):
        return 8.0 * np.prod(self.h, axis=1)

    def select(self, mask):
        out = Cells(self.c[mask], self.h[mask], self.e[mask], self.mr[mask], self.owner[mask])
        out.m = self.m[mask].copy()
        return out

    def moment(self, ops=(IDENTITY,)):
        """Dipole moment (A m2) of the cells and their images."""
        m = (self.m * self.volume[:, None]).sum(axis=0)
        return sum(g * m for _, _, g in ops)

    def expand(self, ops):
        """The cells of all operations as one explicit set (magnetisation as solved)."""
        parts = []
        for s, t, g in ops:
            p = Cells(self.c * s + t, self.h, self.e * g, self.mr, self.owner)
            p.m = self.m * g
            parts.append(p)
        out = Cells(np.vstack([p.c for p in parts]), np.vstack([p.h for p in parts]), np.vstack([p.e for p in parts]),
                    np.concatenate([p.mr for p in parts]), np.concatenate([p.owner for p in parts]))
        out.m = np.vstack([p.m for p in parts])
        return out


def subdivide(centres, halves, easy, mr, n):
    """Splits every cuboid into n x n x n equal cells (n may be a triple)."""
    centres, halves = np.atleast_2d(centres), np.atleast_2d(halves)
    halves = np.broadcast_to(halves, centres.shape)
    easy = np.broadcast_to(np.atleast_2d(easy), centres.shape)
    mr = np.broadcast_to(np.asarray(mr, float), centres.shape[:1])
    nn = (n, n, n) if np.isscalar(n) else tuple(n)
    u = [((np.arange(k) + 0.5) / k - 0.5) * 2.0 for k in nn]
    loc = np.stack(np.meshgrid(*u, indexing="ij"), -1).reshape(-1, 3)
    c = (centres[:, None, :] + loc[None] * halves[:, None, :]).reshape(-1, 3)
    h = np.repeat(halves / np.array(nn), len(loc), axis=0)
    return Cells(c, h, np.repeat(easy, len(loc), axis=0), np.repeat(mr, len(loc)), np.repeat(np.arange(len(centres)), len(loc)))


def _chi_tensor(e, chi_par, chi_perp):
    return chi_perp * np.eye(3)[None] + (chi_par - chi_perp) * e[:, :, None] * e[:, None, :]


def _full(n6):
    """(..., 6) -> (..., 3, 3)."""
    idx = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
    return n6[..., idx]


def solve(cells: Cells, chi_par: float, chi_perp: float, ops=(IDENTITY,), h_ext=None, chunk=200_000):
    """Cell magnetisations for the recoil-line material law; returns the cells with m and h_int set.

    ops: operations whose images of the cells act back on them (symmetry, steel image).
    h_ext: optional applied field at the cell centres (A/m).
    """
    nc = len(cells)
    chi = _chi_tensor(cells.e, chi_par, chi_perp)
    rhs = cells.mr[:, None] * cells.e
    if h_ext is not None:
        rhs = rhs + np.einsum("iab,ib->ia", chi, h_ext)
    if chi_par == 0.0 and chi_perp == 0.0:
        cells.m = rhs
        cells.h_int = None
        return cells
    a = np.zeros((3 * nc, 3 * nc))
    rows = max(1, chunk // nc)
    for i0 in range(0, nc, rows):
        i1 = min(nc, i0 + rows)
        blk = np.zeros((i1 - i0, nc, 3, 3))
        for s, t, g in ops:
            n6 = ntensor(cells.c[i0:i1, None, :] - (cells.c * s + t)[None], cells.h[None])
            blk += _full(n6) * g[None, None, None, :]
        blk = np.einsum("iab,ijbc->iajc", chi[i0:i1], blk)
        a[3 * i0:3 * i1] = blk.reshape(3 * (i1 - i0), 3 * nc)
    a[np.diag_indices_from(a)] += 1.0
    m = scipy.linalg.solve(a, rhs.ravel(), overwrite_a=True, check_finite=False).reshape(nc, 3)
    cells.m = m
    dm = m - cells.mr[:, None] * cells.e
    inv = np.linalg.inv(chi) if (chi_par != 0.0 and chi_perp != 0.0) else None
    cells.h_int = None if inv is None else np.einsum("iab,ib->ia", inv, dm)
    return cells


def bfield(points, cells: Cells, ops=(IDENTITY,), chunk=400_000):
    """Flux density (T) of the cells and their images at points outside the magnet material."""
    points = np.atleast_2d(np.asarray(points, float))
    out = np.zeros(points.shape)
    rows = max(1, chunk // max(1, len(cells)))
    for i0 in range(0, len(points), rows):
        p = points[i0:i0 + rows]
        for s, t, g in ops:
            n6 = ntensor(p[:, None, :] - (cells.c * s + t)[None], cells.h[None])
            out[i0:i0 + rows] -= n_dot(n6, (cells.m * g)[None]).sum(axis=1)
    return MU0 * out


def hfield_inside(points, cells: Cells, ops=(IDENTITY,)):
    """Demagnetising field H (A/m) of the cells at any points (inside or outside)."""
    return bfield(points, cells, ops) / MU0


# ---------------------------------------------------------------------------------------------- the plate
def plate_cubes(nx, ny, edge, joint, face_to_skin, br):
    """Cubes of the nominal plate: centres, half sizes, easy axes and remanent magnetisation.

    nx cubes along B0 (x), ny across, one deep; pitch = edge + joint; face at z = -face_to_skin.
    """
    p = edge + joint
    c = np.array([[(i - (nx - 1) / 2) * p, (j - (ny - 1) / 2) * p, -face_to_skin - edge / 2] for j in range(ny) for i in range(nx)])
    return c, np.full((len(c), 3), edge / 2), np.tile([1.0, 0.0, 0.0], (len(c), 1)), np.full(len(c), br / MU0)


def nominal_plate(nx, ny, edge, joint, face_to_skin, br, n, chi_par, chi_perp):
    """The nominal plate solved in one octant (n even); returns (cells, ops)."""
    if n % 2:
        raise ValueError("n must be even so that no cell centre lies on a mirror plane")
    c, h, e, mr = plate_cubes(nx, ny, edge, joint, face_to_skin, br)
    origin = np.array([0.0, 0.0, -face_to_skin - edge / 2])
    cells = subdivide(c, h, e, mr, n)
    keep = np.all(cells.c - origin > 0, axis=1)
    cells = cells.select(keep)
    ops = mirror_ops(origin)
    return solve(cells, chi_par, chi_perp, ops), ops


def axis_field(bfun, depths, step=5e-5):
    """|B| and d|B|/dz on the axis (x = y = 0) at the depths (m)."""
    z = np.asarray(depths, float)
    pts = np.zeros((3 * len(z), 3))
    pts[:, 2] = np.concatenate([z, z + step, z - step])
    b = np.linalg.norm(bfun(pts), axis=1).reshape(3, len(z))
    return b[0], (b[1] - b[2]) / (2 * step)


# ---------------------------------------------------------------------------------------------- forces
def _psi_phi(u, v, w):
    """Energy and force kernels of Akoun and Yonnet (magnetisation along w)."""
    w = np.where(w == 0.0, _TINY, w)
    r = np.sqrt(u * u + v * v + w * w)

    def xlog(coef, arg):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(coef == 0.0, 0.0, coef * np.log(np.where(arg > 0, arg, 1.0)))

    lu, lv = r - u, r - v
    with np.errstate(divide="ignore", invalid="ignore"):
        at = np.arctan(u * v / (r * w))
    psi = xlog(0.5 * u * (v * v - w * w), lu) + xlog(0.5 * v * (u * u - w * w), lv) + u * v * w * at + r / 6.0 * (u * u + v * v - 2 * w * w)
    fu = xlog(0.5 * (v * v - w * w), lu) + xlog(u * v, lv) + v * w * at + 0.5 * r * u
    fv = xlog(0.5 * (u * u - w * w), lv) + xlog(u * v, lu) + u * w * at + 0.5 * r * v
    fw = -xlog(u * w, lu) - xlog(v * w, lv) + u * v * at - r * w
    return psi, fu, fv, fw


def ay_pair(c1, h1, j1, c2, h2, j2):
    """Interaction energy (J) and force (N) on cuboid 2 from cuboid 1, both polarised along x (j1, j2 in tesla, signed).

    Closed form of Akoun and Yonnet, IEEE Trans. Magn. 20 (1984) 1962.  Arrays broadcast; returns (energy, force (..., 3)).
    """
    c1, h1, c2, h2 = (np.asarray(a, float) for a in (c1, h1, c2, h2))
    d = c2 - c1
    # Akoun-Yonnet axes (u, v, w) = (y, z, x): w is the direction of magnetisation
    al, be, ga = d[..., 1], d[..., 2], d[..., 0]
    a, b, c = h1[..., 1], h1[..., 2], h1[..., 0]
    aa, bb, cc = h2[..., 1], h2[..., 2], h2[..., 0]
    e = 0.0
    f = np.zeros(np.broadcast(al, a, aa).shape + (3,))
    for i, j, k, m, p, q in itertools.product((0, 1), repeat=6):
        sg = (-1.0) ** (i + j + k + m + p + q)
        u = al + (-1) ** j * aa - (-1) ** i * a
        v = be + (-1) ** m * bb - (-1) ** k * b
        w = ga + (-1) ** q * cc - (-1) ** p * c
        psi, fu, fv, fw = _psi_phi(u, v, w)
        e = e + sg * psi
        f[..., 1] += sg * fu
        f[..., 2] += sg * fv
        f[..., 0] += sg * fw
    k0 = np.asarray(j1) * np.asarray(j2) / (4 * math.pi * MU0)
    return -k0 * e, f * np.asarray(k0)[..., None]


def gauss_face(nq, panels=1):
    """Gauss nodes on the square [-1, 1]^2; with panels > 1 the panels are graded towards the edges."""
    x, w = np.polynomial.legendre.leggauss(nq)
    edges = -np.cos(np.linspace(0.0, math.pi, panels + 1))
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    x, w = (mid[:, None] + half[:, None] * x[None]).ravel(), (half[:, None] * w[None]).ravel()
    uu, vv = np.meshgrid(x, x, indexing="ij")
    return uu.ravel(), vv.ravel(), np.outer(w, w).ravel()


def charge_force_torque(c, h, jx, bfun, nq=12, panels=1):
    """Force (N) and torque about its centre (N m) on a cuboid polarised along x in the external field bfun.

    Surface-charge model: the charges sigma = +-J/mu0 on the two pole faces feel the external flux density.
    """
    u, v, w = gauss_face(nq, panels)
    f, t = np.zeros(3), np.zeros(3)
    for sgn in (1.0, -1.0):
        rel = np.stack([np.full_like(u, sgn * h[0]), u * h[1], v * h[2]], axis=1)
        b = bfun(c + rel)
        df = (sgn * jx / MU0) * b * (w * h[1] * h[2])[:, None]
        f += df.sum(axis=0)
        t += np.cross(rel, df).sum(axis=0)
    return f, t


def plane_nodes(inner, outer, n_inner, n_outer, nq=4):
    """Gauss nodes and weights on [0, outer]: n_inner equal panels to 'inner', n_outer geometric panels beyond."""
    edges = np.concatenate([np.linspace(0.0, inner, n_inner + 1), np.geomspace(inner, outer, n_outer + 1)[1:]])
    x, w = np.polynomial.legendre.leggauss(nq)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    return (mid[:, None] + half[:, None] * x[None]).ravel(), (half[:, None] * w[None]).ravel()


def maxwell_force_plane(bfun, axis, position, inner=0.08, outer=3.0, n_inner=40, n_outer=14, quadrant=True):
    """Force (N) along 'axis' on everything on the negative side of the plane axis = position.

    Integral of the Maxwell stress T_nn = (B_n^2 - B_t^2) / (2 mu0) over the plane; with quadrant=True the field
    magnitude is taken to be even in both in-plane coordinates and one quadrant is integrated.
    """
    s, w = plane_nodes(inner, outer, n_inner, n_outer)
    if not quadrant:
        s, w = np.concatenate([-s[::-1], s]), np.concatenate([w[::-1], w])
    aa, bb = np.meshgrid(s, s, indexing="ij")
    ww = np.outer(w, w).ravel()
    others = [k for k in range(3) if k != axis]
    pts = np.zeros((aa.size, 3))
    pts[:, axis] = position
    pts[:, others[0]] = aa.ravel()
    pts[:, others[1]] = bb.ravel()
    b = bfun(pts)
    bn2 = b[:, axis] ** 2
    bt2 = (b ** 2).sum(axis=1) - bn2
    return float(((bn2 - bt2) * ww).sum() / (2 * MU0) * (4.0 if quadrant else 1.0))


# ---------------------------------------------------------------------------------------------- inputs shared by S26 and S10
TEMPERATURE_RANGE_C = (5.0, 40.0)       # brief of package vp-plate; the design basis holds no temperature range for the head


def housing_outline(root: Path):
    """Outer size (m) of the head housing along B0, across, and normal to the skin.

    The design basis gives it only as text (DESIGN_BASIS.md 3.2, row 'Housing': 'about 126 x 118 x 38 mm', an
    estimate); design_basis.yaml has no key for it, so it is read from that row.
    """
    rows = [ln for ln in (root / "docs" / "design-basis" / "DESIGN_BASIS.md").read_text(encoding="utf-8").splitlines() if ln.startswith("| Housing |")]
    found = re.findall(r"about ([0-9.]+) x ([0-9.]+) x ([0-9.]+) mm", rows[0]) if len(rows) == 1 else []
    if len(found) != 1:
        raise ValueError("the housing row of DESIGN_BASIS.md 3.2 no longer reads 'about L x W x D mm'")
    return tuple(float(v) * 1e-3 for v in found[0])


def housing_back_of_thermal_study(root: Path):
    """Depth (m) of the outer back surface behind the skin in the head layout of system study s5 (34.2 mm)."""
    text = (root / "studies" / "design_basis" / "system" / "s5_head_thermal" / "run.py").read_text(encoding="utf-8")
    found = re.findall(r'region_mm\("housing_back", 0, R_FACE, -([0-9.]+), -[0-9.]+, "polycarbonate"\)', text)
    if len(found) != 1:
        raise ValueError("the housing back of system study s5 was not found")
    return float(found[0]) * 1e-3


def housing_distances(root: Path, outline_plate, face_to_skin):
    """Distance (m) from the magnet to each outer surface of the housing of the design basis.

    outline_plate: (length along B0, width, thickness) of the plate.  The housing is centred on the plate and its
    front is the skin plane.  The back is given twice: for the 38 mm of the design basis and for the layout of s5.
    """
    length, width, depth = housing_outline(root)
    return {"skin face": face_to_skin, "pole end": (length - outline_plate[0]) / 2, "side": (width - outline_plate[1]) / 2,
            "back": depth - face_to_skin - outline_plate[2],
            "back, layout of the thermal study": housing_back_of_thermal_study(root) - face_to_skin - outline_plate[2]}


# ---------------------------------------------------------------------------------------------- the gate guard
def waiver_guard(rec, named: dict, quick: bool) -> bool:
    """Ties every requirement line that is not met to the waiver of the study; returns True when all is in order.

    collect.py waives per requirement id: one entry in waivers.json covers every line of that requirement, so a
    line that turns wrong later would pass the gate unseen.  'named' lists, per requirement id, a piece of the
    quantity text of each line that the waiver text is about.  In a full run this function records a failed check
    (which the gate reports) when
      - a line is not met that 'named' does not list,
      - a listed line is met (the waiver is stale: remove it),
      - a requirement id is listed here but not in waivers.json, or the other way round.
    A quick run has other statistics and meshes; there the result is written as a note only.
    """
    try:
        waived = json.loads((rec.folder / "waivers.json").read_text(encoding="utf-8"))
    except OSError:
        waived = {}
    lines = rec.data["requirements"]
    hit = lambda r, key: r["id"] == key[0] and key[1] in r["quantity"]        # noqa: E731
    keys = [(i, text) for i, texts in named.items() for text in texts]
    problems = [f"not met and not named in the waiver: {r['id']}: {r['quantity']}" for r in lines
                if r["passed"] is False and not any(hit(r, k) for k in keys)]
    for k in keys:
        match = [r for r in lines if hit(r, k)]
        if len(match) != 1:
            problems.append(f"{k[0]}: '{k[1]}' names {len(match)} lines instead of one")
        elif match[0]["passed"] is not False:
            problems.append(f"named in the waiver but met: {k[0]}: {match[0]['quantity']}")
    problems += [f"{i}: lines are named here but waivers.json has no entry" for i in named if i not in waived]
    problems += [f"{i}: waivers.json has an entry but no line is named" for i in waived if i not in named]
    rec.output("requirement_lines_not_met", [dict(id=r["id"], quantity=r["quantity"], value=r["value"], limit=r["limit"]) for r in lines if r["passed"] is False])
    if quick:
        rec.note("quick run: the lines that are not met were not compared with waivers.json" + ("" if not problems else "; a full run would report: " + "; ".join(problems)))
        return True
    for text in problems:
        rec.note("gate: " + text)
    return rec.validate("gate: the requirement lines that are not met are exactly those that waivers.json is about (number of others)",
                        value=float(len(problems)), expected=0.0, tolerance=0.0, relative=False,
                        reference="list WAIVED_LINES in run.py against waivers.json; collect.py waives per requirement id only")
