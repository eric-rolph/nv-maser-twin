"""eslib - electrostatics of coil, screen and body, and the eddy loss of a slotted screen, for S03.

Three small solvers, each checked against a closed form in run.py:

  * AxiBEM: axisymmetric boundary elements (rings of surface charge) in a uniform dielectric; gives
    the capacitance matrix of the coil turns, the body and the shield.
  * comb_leak: finite elements on one cell of the slotted screen (a wire crossing the fingers at
    right angles above a grounded plane); gives the fraction of the wire-to-body charge that passes
    the slots.  This is the part of the screen that is not axisymmetric.
  * strip_array_eddy: integral equation across one finger of a periodic array of thin strips in a
    normal RF field; gives the eddy loss and the dipole moment per metre of finger.

SI units.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg, special

MU0 = 1.25663706127e-6
EPS0 = 8.8541878188e-12


# --------------------------------------------------------------------------- axisymmetric boundary elements
class AxiBEM:
    """Conductors of revolution made of straight segments in the (r, z) plane; constant charge density
    on each segment, collocation at the mid-point."""

    def __init__(self, eps_r: float = 1.0):
        self.eps = EPS0 * eps_r
        self.seg, self.cid, self.names = [], [], []

    def add(self, name: str, r1, z1, r2, z2) -> int:
        """Segments from (r1, z1) to (r2, z2) (arrays) that belong to one new conductor."""
        cid = len(self.names)
        self.names.append(name)
        s = np.column_stack([np.atleast_1d(r1), np.atleast_1d(z1), np.atleast_1d(r2), np.atleast_1d(z2)]).astype(float)
        self.seg.append(s)
        self.cid.append(np.full(len(s), cid))
        return cid

    def add_torus(self, name: str, rc: float, zc: float, a: float, n: int = 48) -> int:
        th = np.linspace(0, 2 * np.pi, n + 1)
        scale = math.sqrt((2 * math.pi / n) / math.sin(2 * math.pi / n))       # polygon of the circle's area
        r, z = rc + scale * a * np.cos(th), zc + scale * a * np.sin(th)
        return self.add(name, r[:-1], z[:-1], r[1:], z[1:])

    def add_disc(self, name: str, z0: float, r_edges) -> int:
        e = np.asarray(r_edges, float)
        return self.add(name, e[:-1], np.full(len(e) - 1, z0), e[1:], np.full(len(e) - 1, z0))

    def capacitance(self) -> np.ndarray:
        """Maxwell capacitance matrix C[i, j] = charge on conductor i for 1 V on conductor j, others at 0 V."""
        seg, cid = np.concatenate(self.seg), np.concatenate(self.cid)
        n = len(seg)
        rm, zm = 0.5 * (seg[:, 0] + seg[:, 2]), 0.5 * (seg[:, 1] + seg[:, 3])
        ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
        p = np.zeros((n, n))
        dist = np.hypot(rm[:, None] - rm[None, :], zm[:, None] - zm[None, :])
        for order, mask in ((4, dist >= 3 * ln[None, :]), (24, (dist < 3 * ln[None, :]) & ~np.eye(n, dtype=bool))):
            gx, gw = np.polynomial.legendre.leggauss(order)
            i, j = np.nonzero(mask)
            acc = np.zeros(len(i))
            for x, wgt in zip(0.5 * gx, 0.5 * gw):
                rs = rm[j] + x * (seg[j, 2] - seg[j, 0])
                zs = zm[j] + x * (seg[j, 3] - seg[j, 1])
                q = (rm[i] + rs) ** 2 + (zm[i] - zs) ** 2
                m1 = ((rm[i] - rs) ** 2 + (zm[i] - zs) ** 2) / q
                acc += wgt * rs * special.ellipkm1(m1) / np.sqrt(q)
            p[i, j] = acc * ln[j] / (np.pi * self.eps)
        # self term: K ~ ln(8 r / d) integrated over the segment, plus nothing else to leading order
        p[np.arange(n), np.arange(n)] = ln / (2 * np.pi * self.eps) * (np.log(16 * rm / ln) + 1.0)
        nc = len(self.names)
        v = np.zeros((n, nc))
        v[np.arange(n), cid] = 1.0
        sig = linalg.solve(p, v)
        area = 2 * np.pi * rm * ln
        c = np.zeros((nc, nc))
        for k in range(nc):
            c[k] = (sig[cid == k] * area[cid == k, None]).sum(axis=0)
        return c


# --------------------------------------------------------------------------- slotted screen: electrostatic leak
def grating_alpha(pitch: float, width: float) -> float:
    """Maxwell's equivalent length of a grating of coplanar strips (Treatise, art. 203-205, for wires of
    radius width / 4; closed form for strips): mean potential in the grating plane = alpha * (jump of
    the mean normal field)."""
    return pitch / (2 * math.pi) * math.log(1.0 / math.sin(math.pi * width / (2 * pitch)))


def grating_leak(pitch: float, width: float, d1: float, d2: float) -> float:
    """Charge on a grounded plane d2 behind a grounded strip grating, for a flat electrode d1 in front,
    relative to the charge without the grating (valid for pitch << d1, d2)."""
    al = grating_alpha(pitch, width)
    return al / (al + d1 * d2 / (d1 + d2))


def wire_array_capacitance(h: float, a: float, pitch: float) -> float:
    """Capacitance per metre of one wire (radius a, axis h above a grounded plane) in a row of equal
    wires at `pitch`, all at the same potential: 2 pi eps0 / (acosh(h / a) + ln(sinh(x) / x)),
    x = 2 pi s / pitch, s^2 = h^2 - a^2.  The first term is exact for one wire; the second is the
    potential of the other wires and their images taken as line charges (valid for a << pitch)."""
    x = 2 * math.pi * math.sqrt(h * h - a * a) / pitch
    return 2 * math.pi * EPS0 / (math.acosh(h / a) + math.log(math.sinh(x) / x))


def wire_grating_leak(pitch: float, width: float, gap: float, d_body: float, a: float, wire_pitch: float) -> float:
    """Closed form for what comb_leak computes when the wire is far from the grating (gap >> pitch): the
    grating passes the fraction alpha / (alpha + d_body) of the wire's charge (mean field through a
    grounded grating in front of a grounded plane), and towards the wire it acts as a grounded plane
    moved back by alpha d_body / (alpha + d_body).  Returns body charge with grating / without."""
    al = grating_alpha(pitch, width)
    back = al * d_body / (al + d_body)
    return al / (al + d_body) * wire_array_capacitance(gap + a + back, a, wire_pitch) / wire_array_capacitance(gap + a + d_body, a, wire_pitch)


def comb_leak(pitch: float, width: float, gap: float, d_body: float, wire_radius: float = 0.5e-3, half_span: float = 1.125e-3,
              flat_source: bool = False, n_x: int = 10, n_y: int = 44, n_z: int = 64, depth: float = None) -> dict:
    """Finite elements (trilinear bricks) on one cell of a wire that crosses the fingers of the screen.

    x: along the wire, half a finger pitch (finger from x = 0 to width / 2, slot beyond).
    y: across the wire, 0 (wire axis) to half_span (half the turn pitch; mirror plane).
    z: 0 at the body (grounded plane), screen at z = -d_body, wire surface `gap` below the screen.
    flat_source replaces the wire by a flat electrode (for the check against Maxwell's grating formula).
    Returns the charge on the body per volt and per metre of wire, with and without fingers."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import cg
    from skfem import Basis, ElementHex1, MeshHex, condense
    from skfem.models.poisson import laplace

    zc = -d_body - gap - wire_radius                       # wire axis
    depth = depth if depth is not None else d_body + gap + 2.6 * wire_radius
    def toward(a0, a1, n, beta=2.0):                      # n cells from a0 to a1, clustered at a0
        return a0 + (a1 - a0) * np.sinh(beta * np.linspace(0, 1, n + 1)) / math.sinh(beta)
    edge = width / 2                                       # cells clustered at the finger edge, in x and z
    n_f = max(3, int(round(n_x * width / pitch)))
    xs = np.unique(np.concatenate([toward(edge, 0.0, n_f), toward(edge, pitch / 2, max(3, n_x - n_f))]))
    y_fine = np.linspace(0, 1.2 * wire_radius, n_y // 2 + 1)
    ys = np.concatenate([y_fine, np.geomspace(y_fine[-1], half_span, n_y - n_y // 2 + 1)[1:]]) if half_span > y_fine[-1] else y_fine
    n_top, n_gap = (n_z // 2, n_z // 2) if flat_source else (max(8, n_z // 3), max(6, n_z // 6))
    z_up = toward(-d_body, 0.0, n_top, 3.0)                                                # screen to body
    z_gap = toward(-d_body, -d_body - gap, n_gap, 3.0 if flat_source else 2.0)[1:]                                 # screen to source
    zs = np.concatenate([z_up, z_gap])
    if not flat_source:
        rest = depth - d_body - gap
        zs = np.concatenate([zs, -d_body - gap - rest * np.sinh(2.2 * np.linspace(0, 1, n_z - n_top - n_gap + 1)[1:]) / math.sinh(2.2)])
    mesh = MeshHex.init_tensor(xs, ys, np.unique(zs))
    basis = Basis(mesh, ElementHex1(), intorder=3)         # two Gauss points per direction: exact for bricks, and an eighth of the default's memory
    k = laplace.assemble(basis).tocsr()
    x, y, z = mesh.p
    tol = 1e-12
    body = np.flatnonzero(np.abs(z) < tol)
    if flat_source:
        src = np.flatnonzero(np.abs(z + d_body + gap) < tol)
    else:
        src = np.flatnonzero(y**2 + (z - zc) ** 2 <= wire_radius**2 * (1 + 1e-9))
    out = {}
    for label, fingers in (("open", False), ("comb", True)):
        dirichlet = [body, src]
        if fingers:
            dirichlet.append(np.flatnonzero((np.abs(z + d_body) < tol) & (x <= width / 2 + tol)))
        d = np.unique(np.concatenate(dirichlet))
        u = np.zeros(k.shape[0])
        u[src] = 1.0
        a_c, b_c, u0, free = condense(k, x=u, D=d)
        sol, info = cg(a_c, b_c, rtol=1e-10, maxiter=40000, M=diags(1.0 / a_c.diagonal()))
        if info != 0:
            raise RuntimeError("conjugate gradients did not converge")
        u0[free] = sol
        q_body = -(k[body] @ u0).sum()                      # consistent flux into the body nodes
        out[label] = EPS0 * abs(q_body) / (pitch / 2) * 2   # both halves in y, per metre of wire, eps_r = 1
    out["leak"] = out["comb"] / out["open"]
    return out


# --------------------------------------------------------------------------- slotted screen: eddy loss of the fingers
def grating_moment_perfect(width: float, pitch: float) -> float:
    """Dipole moment per metre and per H0 of one strip in an array of perfectly conducting strips in a
    normal field.  The complex field -j H0 sin(pi z / p) / sqrt(sin^2(pi z / p) - sin^2(pi w / 2p)) is
    real on the strips and imaginary in the slots, which gives the sheet current
    K(x) = 2 H0 sin(pi x / p) / sqrt(sin^2(pi w / 2p) - sin^2(pi x / p)) and, integrated,
    m' = -(2 p^2 / pi) ln(1 / cos(pi w / 2p)) H0.  For p -> infinity this is -pi (w / 2)^2 H0."""
    return -(2 * pitch**2 / math.pi) * math.log(1.0 / math.cos(math.pi * width / (2 * pitch)))


def strip_array_eddy(width: float, pitch: float | None, sheet_conductance: float, f: float, n: int = 120) -> dict:
    """Thin strip (sheet conductance S = sigma t) in a uniform normal field of peak H0, alone (pitch
    None) or in an array of equal strips.  Unknown: sheet current K(x) along the strip, zero net
    current.  K / S = -j w A + c, A = mu0 H0 x + (mu0 / 2 pi) * integral of K(x') g(x - x') dx',
    g = -ln|x| or -ln|2 sin(pi x / pitch)|.
    Returns loss per metre per H0^2 [ohm m], and the dipole moment per metre per H0 [m^2] (complex)."""
    w = 2 * math.pi * f
    th = (np.arange(n) + 0.5) * math.pi / n
    x = -0.5 * width * np.cos(th)                               # cells clustered at the edges
    edges = -0.5 * width * np.cos(np.arange(n + 1) * math.pi / n)
    dx = np.diff(edges)
    gx, gw = np.polynomial.legendre.leggauss(8)
    xs = x[None, :, None] + 0.5 * dx[None, :, None] * gx[None, None, :]
    diff = x[:, None, None] - xs
    if pitch is None:
        g = -np.log(np.abs(diff))
    else:
        g = -np.log(np.abs(2 * np.sin(math.pi * diff / pitch)))
    kern = (g * (0.5 * gw)[None, None, :]).sum(axis=2) * dx[None, :]
    # self term: -ln|x| integrated exactly over the cell; the periodic kernel differs by a smooth term
    self_exact = dx * (1.0 - np.log(dx / 2))
    if pitch is not None:
        self_exact = self_exact - dx * math.log(2 * math.pi / pitch)
    kern[np.arange(n), np.arange(n)] = self_exact
    a = np.zeros((n + 1, n + 1), complex)
    a[:n, :n] = np.eye(n) / sheet_conductance + 1j * w * MU0 / (2 * math.pi) * kern
    a[:n, n] = -1.0
    a[n, :n] = dx
    rhs = np.zeros(n + 1, complex)
    rhs[:n] = -1j * w * MU0 * x                                 # per unit H0
    k = linalg.solve(a, rhs)[:n]
    loss = 0.5 * float(np.sum(np.abs(k) ** 2 * dx)) / sheet_conductance
    moment = complex(np.sum(k * x * dx))
    return dict(loss_per_m_per_H0sq=loss, moment_per_m_per_H0=moment, x=x, k=k)
