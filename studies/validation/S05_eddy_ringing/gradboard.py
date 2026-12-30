"""gradboard - conductor paths of the lateral gradient board, for S05 (and for the coupling check of S03).

The design basis gives the board by its efficiency, its position and "8 turns per section, legs at
+-10 mm"; the winding pattern is the one of the imaging memo (study imaging/s04_gradients):

  Gx (dBx/dx): two rectangular spirals side by side along x, same winding sense, working legs at
               |x| = 10 mm, return legs at |x| = 36 mm, |y| <= 30 mm, 8 turns at 0.8 mm pitch.
  Gy (dBx/dy): four rectangular spirals, one per quadrant, alternating sense, from 1 to 36 mm in x
               and 1 to 30 mm in y, 8 turns at 0.8 mm pitch.

B0 is along x; z = 0 is the skin.  SI units.
"""
from __future__ import annotations

import numpy as np

MU0 = 1.25663706127e-6
N_TURNS = 8
PITCH = 0.8e-3
X_WORK, X_RET, Y_HALF, X_IN = 10e-3, 36e-3, 30e-3, 1e-3


def rect_turns(x0, x1, y0, y1, n, pitch, sense, z):
    """n concentric rectangles shrinking inwards by pitch; sense +1 is counter-clockwise seen from +z.
    Returns a list of closed polylines (5, 3)."""
    out = []
    for i in range(n):
        a, b, c, d = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        v = np.array([[a, c, z], [b, c, z], [b, d, z], [a, d, z], [a, c, z]])
        out.append(v if sense > 0 else v[::-1])
    return out


def gx_paths(z: float):
    return (rect_turns(X_WORK, X_RET, -Y_HALF, Y_HALF, N_TURNS, PITCH, +1, z)
            + rect_turns(-X_RET, -X_WORK, -Y_HALF, Y_HALF, N_TURNS, PITCH, +1, z))


def gy_paths(z: float):
    return (rect_turns(X_IN, X_RET, X_IN, Y_HALF, N_TURNS, PITCH, +1, z)
            + rect_turns(-X_RET, -X_IN, X_IN, Y_HALF, N_TURNS, PITCH, -1, z)
            + rect_turns(-X_RET, -X_IN, -Y_HALF, -X_IN, N_TURNS, PITCH, +1, z)
            + rect_turns(X_IN, X_RET, -Y_HALF, -X_IN, N_TURNS, PITCH, -1, z))


def segments(paths):
    """All straight segments of a list of polylines: start points (n, 3) and end points (n, 3)."""
    a = np.vstack([p[:-1] for p in paths])
    b = np.vstack([p[1:] for p in paths])
    return a, b


def subdivide(a, b, max_len: float):
    """Cut segments into pieces no longer than max_len; returns mid-points (n, 3) and vectors (n, 3)."""
    mids, vecs = [], []
    for p, q in zip(a, b):
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / max_len)))
        t = (np.arange(n) + 0.5) / n
        mids.append(p[None, :] + t[:, None] * (q - p)[None, :])
        vecs.append(np.repeat(((q - p) / n)[None, :], n, axis=0))
    return np.vstack(mids), np.vstack(vecs)


def b_segments(points, a, b, current: float = 1.0):
    """B (n, 3) at points from straight segments a -> b carrying `current` (exact per segment)."""
    p = np.asarray(points, float)
    out = np.zeros_like(p)
    for i0 in range(0, len(a), 64):
        aa, bb = a[None, i0:i0 + 64, :], b[None, i0:i0 + 64, :]
        r1, r2 = p[:, None, :] - aa, p[:, None, :] - bb
        n1, n2 = np.linalg.norm(r1, axis=2), np.linalg.norm(r2, axis=2)
        den = n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=2))
        out += np.sum(np.cross(r1, r2) * ((n1 + n2) / np.maximum(den, 1e-300))[:, :, None], axis=1)
    return MU0 * current / (4 * np.pi) * out


def a_segments(points, a, b, current: float = 1.0):
    """Vector potential A (n, 3) at points from straight segments a -> b (exact per segment)."""
    p = np.asarray(points, float)
    out = np.zeros_like(p)
    for i0 in range(0, len(a), 64):
        aa, bb = a[None, i0:i0 + 64, :], b[None, i0:i0 + 64, :]
        ln = np.linalg.norm(bb - aa, axis=2)
        n1, n2 = np.linalg.norm(p[:, None, :] - aa, axis=2), np.linalg.norm(p[:, None, :] - bb, axis=2)
        lg = np.log((n1 + n2 + ln) / np.maximum(n1 + n2 - ln, 1e-300))
        out += np.sum(((bb - aa) / ln[:, :, None]) * lg[:, :, None], axis=1)
    return MU0 * current / (4 * np.pi) * out


def gradient_on_axis(paths, depth: float, axis: int, step: float = 0.25e-3) -> float:
    """d(Bx)/d(axis) per ampere on the coil axis at `depth` below the skin."""
    a, b = segments(paths)
    e = np.zeros(3)
    e[axis] = step
    p = np.array([[0.0, 0.0, depth]])
    return float((b_segments(p + e, a, b)[0, 0] - b_segments(p - e, a, b)[0, 0]) / (2 * step))
