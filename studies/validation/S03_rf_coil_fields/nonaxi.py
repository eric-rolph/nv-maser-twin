"""nonaxi - what the axisymmetric model of S03 leaves out: the real spiral, its lead-out, and the
coupling to the gradient board.  Thin-filament Biot-Savart and Neumann integrals over polylines.

SI units; z = 0 is the skin.
"""
from __future__ import annotations

import numpy as np

MU0 = 1.25663706127e-6
_GX, _GW = np.polynomial.legendre.leggauss(2)
_GX, _GW = 0.5 * _GX + 0.5, 0.5 * _GW          # two-point Gauss rule on [0, 1]


def biot_savart(points, path, current: float = 1.0):
    """B (n, 3) of a polyline (m, 3) carrying `current`: exact field of each straight segment."""
    p = np.asarray(points, float)[:, None, :]
    a, b = path[None, :-1, :], path[None, 1:, :]
    r1, r2 = p - a, p - b
    n1, n2 = np.linalg.norm(r1, axis=2), np.linalg.norm(r2, axis=2)
    cr = np.cross(r1, r2)
    den = n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=2))
    return MU0 * current / (4 * np.pi) * np.sum(cr * ((n1 + n2) / np.maximum(den, 1e-300))[:, :, None], axis=1)


def neumann(path_a, path_b, chunk: int = 400) -> float:
    """Mutual inductance of two polylines (Neumann's double integral, two Gauss points per segment)."""
    da, db = np.diff(path_a, axis=0), np.diff(path_b, axis=0)
    total = 0.0
    pb = (path_b[:-1, None, :] + _GX[None, :, None] * db[:, None, :]).reshape(-1, 3)
    wb = (db[:, None, :] * _GW[None, :, None]).reshape(-1, 3)
    for i0 in range(0, len(da), chunk):
        sl = slice(i0, i0 + chunk)
        pa = (path_a[:-1][sl][:, None, :] + _GX[None, :, None] * da[sl][:, None, :]).reshape(-1, 3)
        wa = (da[sl][:, None, :] * _GW[None, :, None]).reshape(-1, 3)
        dist = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
        total += float(np.sum((wa @ wb.T) / dist))
    return MU0 / (4 * np.pi) * total


def self_inductance(path, wire_radius: float, image_z: float | None = None) -> float:
    """External self-inductance of a thin-wire path: mutual inductance between the centre line and the
    same line moved by one wire radius along z (the surface filament); with a perfectly conducting
    plane at image_z the mirrored path carries the opposite current."""
    shifted = path + np.array([0.0, 0.0, wire_radius])
    ind = neumann(path, shifted)
    if image_z is not None:
        ind -= neumann(path, mirror(path, image_z))
    return ind


def mirror(path, image_z: float):
    out = np.array(path, float)
    out[:, 2] = 2 * image_z - out[:, 2]
    return out


def resample(path, seg: float):
    """The same polyline with no segment longer than seg."""
    out = [path[:1]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / seg)))
        out.append(a[None, :] + (np.arange(1, n + 1) / n)[:, None] * (b - a)[None, :])
    return np.vstack(out)


def circle(radius: float, z: float, n: int = 240, x0: float = 0.0, y0: float = 0.0):
    ph = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([x0 + radius * np.cos(ph), y0 + radius * np.sin(ph), np.full(n + 1, z)])


def spiral(r_start: float, r_end: float, turns: int, z: float, seg: float = 0.4e-3):
    """Archimedean spiral centre line from r_start to r_end in `turns` turns, starting at azimuth 0."""
    n = int(round(turns * 2 * np.pi * 0.5 * (r_start + r_end) / seg))
    ph = np.linspace(0, 2 * np.pi * turns, n + 1)
    r = r_start + (r_end - r_start) * ph / ph[-1]
    return np.column_stack([r * np.cos(ph), r * np.sin(ph), np.full(n + 1, z)])


def spiral_with_lead(r_start: float, r_end: float, turns: int, z: float, drop: float, r_exit: float, seg: float = 0.4e-3):
    """The spiral plus its return lead: from the inner end down by `drop` behind the winding, radially
    out under the turns to r_exit, and from the outer end radially out to r_exit in the winding plane.
    Beyond r_exit the two leads run as a pair and are left out."""
    sp = spiral(r_start, r_end, turns, z, seg)
    n = max(2, int(round((r_exit - r_start) / seg)))
    xr = np.linspace(r_exit, r_start, n + 1)
    lead_in = np.column_stack([xr, np.zeros(n + 1), np.full(n + 1, z - drop)])
    n2 = max(2, int(round((r_exit - r_end) / seg)))
    xo = np.linspace(r_end, r_exit, n2 + 1)
    lead_out = np.column_stack([xo, np.zeros(n2 + 1), np.full(n2 + 1, z)])
    return np.vstack([lead_in, sp, lead_out[1:]])
