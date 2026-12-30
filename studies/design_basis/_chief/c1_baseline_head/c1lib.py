"""Own solvers of the chief check c1 that are not taken from the imaging panel's calculator.

  cuboid_force     closed-form force between two cuboid magnets polarised along x (Akoun and Yonnet 1984)
  segment_field    Biot-Savart field of straight current segments
  gradient_coil    the two lateral gradient coils of the imaging memo as straight segments
  foil_factor      loss of a foil of finite thickness with field on one side, relative to thick copper
Each is validated in run.py (section V) against a closed form and against the independent numbers of the
second verification before it is used.
"""
import math

import numpy as np

MU0 = 4e-7 * math.pi


def _phi(u, v, w):
    """Akoun-Yonnet force functions for polarisation along the third axis; returns (phi_1, phi_2, phi_3)."""
    r = np.sqrt(u * u + v * v + w * w)

    def ln_r_minus(a, b2):                      # ln(r - a), with r^2 - a^2 = b2, stable for a > 0; 0 where it is multiplied by 0
        out = np.zeros_like(r)
        pos = a > 0
        ok = b2 > 0
        m1 = pos & ok
        out[m1] = np.log(b2[m1]) - np.log(r[m1] + a[m1])
        m2 = (~pos) & ((r - a) > 0)
        out[m2] = np.log(r[m2] - a[m2])
        return out

    lu = ln_r_minus(u, v * v + w * w)
    lv = ln_r_minus(v, u * u + w * w)
    at = np.arctan2(u * v, r * w)
    at = np.where((u * v == 0) & (w == 0), 0.0, at)
    p1 = 0.5 * (v * v - w * w) * lu + u * v * lv + v * w * at + 0.5 * r * u
    p2 = 0.5 * (u * u - w * w) * lv + u * v * lu + u * w * at + 0.5 * r * v
    p3 = -u * w * lu - v * w * lv + u * v * at - r * w
    return p1, p2, p3


def cuboid_force(pos1, dim1, j1, pos2, dim2, j2):
    """Force (N, 3 components) on cuboid 2 from cuboid 1; both polarised along x with polarisations j1, j2 (T).

    pos: centres (m), dim: full edge lengths (m), edges parallel to the axes.  Arrays broadcast over leading axes.
    The formulas of Akoun and Yonnet are written for polarisation along their z; here their (x, y, z) are our (y, z, x).
    """
    pos1, pos2 = np.asarray(pos1, float), np.asarray(pos2, float)
    dim1, dim2 = np.asarray(dim1, float), np.asarray(dim2, float)
    d = pos2 - pos1
    al, be, ga = d[..., 1], d[..., 2], d[..., 0]
    a, b, c = 0.5 * dim1[..., 1], 0.5 * dim1[..., 2], 0.5 * dim1[..., 0]
    aa, bb, cc = 0.5 * dim2[..., 1], 0.5 * dim2[..., 2], 0.5 * dim2[..., 0]
    f = np.zeros(np.broadcast(al, a, aa).shape + (3,))
    for i in (0, 1):
        for j in (0, 1):
            u = al + (-1) ** j * aa - (-1) ** i * a
            for k in (0, 1):
                for l_ in (0, 1):
                    v = be + (-1) ** l_ * bb - (-1) ** k * b
                    for p in (0, 1):
                        for q in (0, 1):
                            w = ga + (-1) ** q * cc - (-1) ** p * c
                            sgn = (-1) ** (i + j + k + l_ + p + q)
                            p1, p2, p3 = _phi(*np.broadcast_arrays(u, v, w))
                            f[..., 1] += sgn * p1
                            f[..., 2] += sgn * p2
                            f[..., 0] += sgn * p3
    return f * (np.asarray(j1) * np.asarray(j2) / (4 * math.pi * MU0))[..., None]


def force_between(src_pos, src_dim, src_j, tgt_pos, tgt_dim, tgt_j):
    """Total force on the set of target cuboids from the set of source cuboids (all polarised along x)."""
    sp, tp = np.asarray(src_pos, float)[:, None, :], np.asarray(tgt_pos, float)[None, :, :]
    sd, td = np.asarray(src_dim, float)[:, None, :], np.asarray(tgt_dim, float)[None, :, :]
    sj, tj = np.asarray(src_j, float)[:, None], np.asarray(tgt_j, float)[None, :]
    return cuboid_force(sp, sd, sj, tp, td, tj).sum(axis=(0, 1))


def segment_field(points, p0, p1, current=1.0):
    """B (N, 3) at points from straight segments p0 -> p1 (M, 3) carrying `current`."""
    pts = np.asarray(points, float)[:, None, :]
    r1 = pts - np.asarray(p0, float)[None, :, :]
    r2 = pts - np.asarray(p1, float)[None, :, :]
    n1 = np.linalg.norm(r1, axis=2)
    n2 = np.linalg.norm(r2, axis=2)
    cr = np.cross(r1, r2)
    den = n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=2))
    return MU0 * current / (4 * math.pi) * np.sum(cr * ((n1 + n2) / den)[:, :, None], axis=1)


def _section(x0, x1, y0, y1, sense, z, turns, pitch):
    p0, p1 = [], []
    for i in range(turns):
        a, c_, b, d = x0 + i * pitch, y0 + i * pitch, x1 - i * pitch, y1 - i * pitch
        v = np.array([[a, c_, z], [b, c_, z], [b, d, z], [a, d, z]])
        if sense < 0:
            v = v[::-1]
        p0.append(v)
        p1.append(np.roll(v, -1, axis=0))
    return np.concatenate(p0), np.concatenate(p1)


def gradient_coil(kind, z, turns, pitch, gx_section, gy_section):
    """Segments (p0, p1) of the Gx pair or the Gy quadrupole in the plane z (z < 0 is behind the skin)."""
    if kind == "Gx":
        x0, x1, y0, y1 = gx_section
        parts = [_section(x0, x1, y0, y1, +1, z, turns, pitch), _section(-x1, -x0, y0, y1, +1, z, turns, pitch)]
    else:
        x0, x1, y0, y1 = gy_section
        parts = [_section(x0, x1, y0, y1, +1, z, turns, pitch), _section(-x1, -x0, y0, y1, -1, z, turns, pitch),
                 _section(-x1, -x0, -y1, -y0, +1, z, turns, pitch), _section(x0, x1, -y1, -y0, -1, z, turns, pitch)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def gradient_efficiency(kind, z, depths, turns, pitch, gx_section, gy_section, h=0.25e-3):
    """|dBx/dx| (Gx) or |dBx/dy| (Gy) on the axis at the given depths, T/m per ampere."""
    p0, p1 = gradient_coil(kind, z, turns, pitch, gx_section, gy_section)
    ax = 0 if kind == "Gx" else 1
    e = np.zeros(3)
    e[ax] = h
    out = []
    for d in depths:
        p = np.array([0.0, 0.0, d])
        bp = segment_field([p + e], p0, p1)[0, 0]
        bm = segment_field([p - e], p0, p1)[0, 0]
        out.append(abs(bp - bm) / (2 * h))
    return np.array(out)


def track_length(kind, turns, pitch, gx_section, gy_section):
    p0, p1 = gradient_coil(kind, 0.0, turns, pitch, gx_section, gy_section)
    return float(np.linalg.norm(p1 - p0, axis=1).sum())


def foil_factor(thickness, f, rho):
    """Loss of a foil with field on one face over that of thick copper: (sinh 2x + sin 2x) / (cosh 2x - cos 2x), x = t / delta."""
    delta = math.sqrt(rho / (math.pi * f * MU0))
    x = thickness / delta
    return (math.sinh(2 * x) + math.sin(2 * x)) / (math.cosh(2 * x) - math.cos(2 * x))
