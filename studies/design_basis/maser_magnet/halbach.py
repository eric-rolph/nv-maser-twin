"""Finite-block Halbach dipole rings in magpylib, with exact packing checks, linear error
sensitivities for Monte Carlo, shim-coil arrays and a small moment-method solver for the
recoil permeability of the magnets.

Geometry convention: bore axis z, field at the centre along +x.  A block at azimuth phi carries
a magnetisation at angle theta = 2*phi + eps*sin(2*phi) (eps = 0 is the plain k = 1 Halbach
dipole; eps tunes the x^2 - y^2 term).  Square bars are rotated bodily by theta so that the
magnetisation stays normal to a bar face (catalogue bar, as the audit asks).  Wedges are
CylinderSegments fixed in space with a uniform magnetisation at theta.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import magpylib as magpy
import numpy as np
from scipy.optimize import brentq

MU0 = 4.0e-7 * math.pi


@dataclass
class Block:
    kind: str                     # "bar" or "wedge"
    dims: tuple                   # bar: (a, a, L); wedge: (r1, r2, L, phi1_deg, phi2_deg)
    pos: np.ndarray               # centre (bar) or axis point (wedge)
    theta: float                  # in-plane angle of the magnetisation (rad)
    br: float
    phi: float = 0.0              # azimuth of the block centre
    tag: str = ""

    def obj(self, pol_dir=None, shift=(0.0, 0.0, 0.0)):
        """magpylib source.  pol_dir overrides the magnetisation direction (lab frame, unit)."""
        if pol_dir is None:
            pol_dir = (math.cos(self.theta), math.sin(self.theta), 0.0)
        pol = tuple(self.br * np.asarray(pol_dir, float))
        pos = tuple(np.asarray(self.pos, float) + np.asarray(shift, float))
        if self.kind == "bar":
            m = magpy.magnet.Cuboid(polarization=(1.0, 0.0, 0.0), dimension=self.dims)
            m.rotate_from_angax(math.degrees(self.theta), "z")
            # express the requested lab-frame polarisation in the rotated body frame
            c, s = math.cos(self.theta), math.sin(self.theta)
            m.polarization = (c * pol[0] + s * pol[1], -s * pol[0] + c * pol[1], pol[2])
            m.position = pos
            return m
        if self.kind == "wedge":
            return magpy.magnet.CylinderSegment(polarization=pol, dimension=self.dims, position=pos)
        raise ValueError(self.kind)

    @property
    def volume(self) -> float:
        if self.kind == "bar":
            return float(np.prod(self.dims))
        r1, r2, h, p1, p2 = self.dims
        return 0.5 * (r2**2 - r1**2) * math.radians(p2 - p1) * h


def bar_ring(n, a, r_mid, length, z0, br, eps=0.0, ellip=0.0, tag="") -> list[Block]:
    """n identical square bars.  ellip stretches the ring radius as r_mid*(1 + ellip*cos(2 phi))."""
    out = []
    for i in range(n):
        phi = 2 * math.pi * i / n
        r = r_mid * (1 + ellip * math.cos(2 * phi))
        out.append(Block("bar", (a, a, length), np.array([r * math.cos(phi), r * math.sin(phi), z0]),
                         2 * phi + eps * math.sin(2 * phi), br, phi, tag))
    return out


def wedge_ring(n, r1, r2, length, z0, br, eps=0.0, web_deg=0.0, tag="") -> list[Block]:
    out = []
    dphi = 360.0 / n
    for i in range(n):
        phi = 2 * math.pi * i / n
        p1 = math.degrees(phi) - dphi / 2 + web_deg / 2
        p2 = math.degrees(phi) + dphi / 2 - web_deg / 2
        out.append(Block("wedge", (r1, r2, length, p1, p2), np.array([0.0, 0.0, z0]),
                         2 * phi + eps * math.sin(2 * phi), br, phi, tag))
    return out


def collection(blocks) -> magpy.Collection:
    return magpy.Collection(*[b.obj() for b in blocks])


def mass(blocks, rho) -> float:
    return float(sum(b.volume for b in blocks) * rho)


def dipole_moment(blocks) -> np.ndarray:
    """Net magnetic moment (A m^2) of the assembly."""
    m = np.zeros(3)
    for b in blocks:
        m += b.br / MU0 * b.volume * np.array([math.cos(b.theta), math.sin(b.theta), 0.0])
    return m


# ---------------------------------------------------------------- packing of rotated squares
def _square(c, a, ang):
    h = a / 2
    base = np.array([[h, h], [-h, h], [-h, -h], [h, -h]])
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    return base @ rot.T + c


def _sat_gap(p, q) -> float:
    """Signed separation of two convex polygons (separating-axis test); > 0 means a gap."""
    best = -1e9
    for poly in (p, q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            best = max(best, (q @ nrm).min() - (p @ nrm).max(), (p @ nrm).min() - (q @ nrm).max())
    return best


def ring_web(n, a, r_mid, eps=0.0) -> float:
    """Smallest wall between neighbouring bars of a ring (negative = collision)."""
    g = 1e9
    for i in range(n):
        p1, p2 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        s1 = _square(r_mid * np.array([math.cos(p1), math.sin(p1)]), a, 2 * p1 + eps * math.sin(2 * p1))
        s2 = _square(r_mid * np.array([math.cos(p2), math.sin(p2)]), a, 2 * p2 + eps * math.sin(2 * p2))
        g = min(g, _sat_gap(s1, s2))
    return g


def min_ring_radius(n, a, web) -> float:
    return brentq(lambda r: ring_web(n, a, r) - web, 0.3 * a, 30 * a)


def ring_radial_extent(n, a, r_mid, eps=0.0) -> tuple[float, float]:
    """(inner clear radius, outer radius) of a ring of rotated square bars."""
    rin, rout = 1e9, 0.0
    for i in range(n):
        p = 2 * math.pi * i / n
        c = _square(r_mid * np.array([math.cos(p), math.sin(p)]), a, 2 * p + eps * math.sin(2 * p))
        rout = max(rout, np.linalg.norm(c, axis=1).max())
        for k in range(4):
            a0, b0 = c[k], c[(k + 1) % 4]
            t = np.clip(-a0 @ (b0 - a0) / ((b0 - a0) @ (b0 - a0)), 0, 1)
            rin = min(rin, np.linalg.norm(a0 + t * (b0 - a0)))
    return rin, rout


# ---------------------------------------------------------------- sensitivities for Monte Carlo
def sensitivities(blocks, pts, h_pos=20e-6) -> dict:
    """Linear response of the field at pts (P, 3) to the errors of every block.

    Returns arrays (n_blocks, P, 3):
      b0      nominal contribution (strength error: delta * b0)
      b_ang   contribution per radian of in-plane magnetisation angle error
      b_tilt  contribution per radian of out-of-plane (axial) angle error
      j_r, j_t, j_z  field change per metre of block displacement (radial, tangential, axial)
    """
    n = len(blocks)
    p = len(pts)
    out = {k: np.zeros((n, p, 3)) for k in ("b0", "b_ang", "b_tilt", "j_r", "j_t", "j_z")}
    for i, b in enumerate(blocks):
        c, s = math.cos(b.theta), math.sin(b.theta)
        out["b0"][i] = b.obj().getB(pts)
        out["b_ang"][i] = b.obj(pol_dir=(-s, c, 0.0)).getB(pts)
        out["b_tilt"][i] = b.obj(pol_dir=(0.0, 0.0, 1.0)).getB(pts)
        er = np.array([math.cos(b.phi), math.sin(b.phi), 0.0])
        et = np.array([-math.sin(b.phi), math.cos(b.phi), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        for key, e in (("j_r", er), ("j_t", et), ("j_z", ez)):
            out[key][i] = (b.obj(shift=h_pos * e).getB(pts) - b.obj(shift=-h_pos * e).getB(pts)) / (2 * h_pos)
    return out


def draw_errors(rng, n_blocks, n_samples, sig_br, sig_ang_deg, sig_pos_m) -> dict:
    sa = math.radians(sig_ang_deg)
    return dict(
        d_br=rng.normal(0, sig_br, (n_samples, n_blocks)),
        ang=rng.normal(0, sa, (n_samples, n_blocks)),
        tilt=rng.normal(0, sa, (n_samples, n_blocks)),
        dr=rng.normal(0, sig_pos_m, (n_samples, n_blocks)),
        dt=rng.normal(0, sig_pos_m, (n_samples, n_blocks)),
        dz=rng.normal(0, sig_pos_m, (n_samples, n_blocks)),
    )


def perturbed_fields(sens, err) -> np.ndarray:
    """Field maps (n_samples, P, 3) for the drawn errors (first order in every error)."""
    b = sens["b0"].sum(axis=0)[None]
    b = b + np.einsum("sn,npc->spc", err["d_br"], sens["b0"])
    b = b + np.einsum("sn,npc->spc", err["ang"], sens["b_ang"])
    b = b + np.einsum("sn,npc->spc", err["tilt"], sens["b_tilt"])
    b = b + np.einsum("sn,npc->spc", err["dr"], sens["j_r"])
    b = b + np.einsum("sn,npc->spc", err["dt"], sens["j_t"])
    b = b + np.einsum("sn,npc->spc", err["dz"], sens["j_z"])
    return b


# ---------------------------------------------------------------- shim coil array on a former
@dataclass
class LoopArray:
    """Independent circular loops wound on a cylindrical former inside the bore (normals radial)
    plus optional axial loops.  One driver channel per loop."""
    former_radius: float
    loop_dia: float
    z_levels: tuple
    n_azimuth: int = 8
    turns: int = 20
    wire_dia: float = 0.2e-3
    axial_loops: tuple = ()        # ((z, radius), ...)
    loops: list = field(default_factory=list)

    def __post_init__(self):
        self.loops = []
        for z in self.z_levels:
            for k in range(self.n_azimuth):
                phi = 2 * math.pi * k / self.n_azimuth
                lp = magpy.current.Circle(current=float(self.turns), diameter=self.loop_dia)
                lp.rotate_from_angax(90.0, "y")
                lp.rotate_from_angax(math.degrees(phi), "z")
                lp.position = (self.former_radius * math.cos(phi), self.former_radius * math.sin(phi), z)
                self.loops.append((lp, math.pi * self.loop_dia * self.turns))
        for z, r in self.axial_loops:
            lp = magpy.current.Circle(current=float(self.turns), diameter=2 * r, position=(0, 0, z))
            self.loops.append((lp, 2 * math.pi * r * self.turns))

    @property
    def n(self) -> int:
        return len(self.loops)

    def response(self, pts) -> np.ndarray:
        """Field per ampere, (n_loops, P, 3)."""
        return np.stack([lp.getB(pts) for lp, _ in self.loops])

    def resistances(self, rho_cu=1.72e-8) -> np.ndarray:
        area = math.pi * (self.wire_dia / 2) ** 2
        return np.array([rho_cu * length / area for _, length in self.loops])


# ---------------------------------------------------------------- recoil permeability (moment method)
def subdivide(block: Block, n_ax=2, n_cross=2) -> list[Block]:
    """Split a bar into n_cross x n_cross x n_ax cells (same magnetisation)."""
    if block.kind != "bar":
        raise ValueError("subdivision implemented for bars only")
    a, _, length = block.dims
    c, s = math.cos(block.theta), math.sin(block.theta)
    ex, ey = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    cells = []
    for i in range(n_cross):
        for j in range(n_cross):
            for k in range(n_ax):
                off = (((i + 0.5) / n_cross - 0.5) * a * ex + ((j + 0.5) / n_cross - 0.5) * a * ey
                       + np.array([0, 0, ((k + 0.5) / n_ax - 0.5) * length]))
                cells.append(Block("bar", (a / n_cross, a / n_cross, length / n_ax), block.pos + off,
                                   block.theta, block.br, block.phi, block.tag))
    return cells


def solve_permeable(cells, chi_par=0.05, chi_perp=0.05) -> np.ndarray:
    """Self-consistent polarisation J (n, 3) of cells with susceptibility chi along / across the
    easy axis:  J = J0 + chi . mu0 H(J),  H evaluated at the cell centres (moment method, the
    scheme of magpylib-material-response with one collocation point per cell)."""
    n = len(cells)
    centres = np.array([c.pos for c in cells])
    q = np.zeros((3 * n, 3 * n))           # mu0*H at centre i per unit polarisation component of cell j
    unit = np.eye(3)
    for j, cj in enumerate(cells):
        for k in range(3):
            src = Block(cj.kind, cj.dims, cj.pos, cj.theta, 1.0).obj(pol_dir=unit[k])
            h = src.getH(centres) * MU0     # (n, 3) in tesla per tesla
            q[0::3, 3 * j + k] = h[:, 0]
            q[1::3, 3 * j + k] = h[:, 1]
            q[2::3, 3 * j + k] = h[:, 2]
    chi = np.zeros((3 * n, 3 * n))
    j0 = np.zeros(3 * n)
    for i, ci in enumerate(cells):
        e = np.array([math.cos(ci.theta), math.sin(ci.theta), 0.0])
        chi[3 * i:3 * i + 3, 3 * i:3 * i + 3] = chi_perp * np.eye(3) + (chi_par - chi_perp) * np.outer(e, e)
        j0[3 * i:3 * i + 3] = ci.br * e
    jsol = np.linalg.solve(np.eye(3 * n) - chi @ q, j0)
    return jsol.reshape(n, 3)


def field_of_cells(cells, pol, pts) -> np.ndarray:
    b = np.zeros((len(pts), 3))
    for c, p in zip(cells, pol):
        nrm = np.linalg.norm(p)
        b += Block(c.kind, c.dims, c.pos, c.theta, nrm).obj(pol_dir=p / nrm).getB(pts)
    return b
