"""The head of study S09 with the layers update 2 adds (front constructions, spreader sheets, pads, the air
gap of the exchangeable cassette).

Nothing of S09 is copied.  `fv3d.FV3D` (the solver) and `head.Head` (the head on tissue) are imported
from the study folder.  Two hooks are placed on the names `head.py` uses:

  * `lines`: extra grid lines, so that an added sheet has its own cell layer of the exact thickness;
  * `FV3D`: a subclass that paints the added regions after the head of S09 has been painted and
    before radiation and assembly, so that conduction, radiation across the gaps and the read-outs
    of S09 all see them.

Lengths in metres, z negative into the head (the convention of S09).
"""
from __future__ import annotations

import numpy as np

MM = 1e-3
_STATE = dict(axis=0, breaks=([], [], []), hooks=[])


def install(fv3d, head):
    """Place the two hooks on the module `head` of S09.  Returns the extended solver class."""
    base_lines = fv3d.lines

    class FVx(fv3d.FV3D):
        def _apply(self):
            if not getattr(self, "_added", False):
                self._added = True
                for hook in _STATE["hooks"]:
                    hook(self)

        def radiate(self, mask, *args, **kw):
            self._apply()
            return super().radiate(np.broadcast_to(mask, self.shape) & self.where("bay"), *args, **kw)

        def assemble(self):
            self._apply()
            return super().assemble()

    def lines(breaks, hmax):
        axis = _STATE["axis"] % 3
        _STATE["axis"] += 1
        return base_lines(list(breaks) + list(_STATE["breaks"][axis]), hmax)

    head.FV3D = FVx
    head.lines = lines
    return FVx


def build(head, spec, layers=()):
    """A `head.Head` for `spec` with added layers.

    layers: dictionaries with z0, z1 (metres, z0 < z1 <= 0), name, k (scalar or three values), cap, and the
    lateral extent as one of
        half=(hx, hy)            rectangle |x| < hx, |y| < hy
        ring=(r0, r1)            annulus r0 < r < r1
        outside=(hx, hy)         everything of the head outside that rectangle (inside the housing walls)
        pole=(hx, hy)            x > hx and y < hy  (the gap at a pole end of the plate)
        side=(hx, hy)            y > hy and x < hx  (the gap at a side of the plate)
    and optionally only=("bay", ...): region names of S09 that may be replaced (default: the air and
    the fill regions "bay", "front", "former"; never the coil, the walls or the tissue).
    """
    zs = sorted({round(float(v), 9) for la in layers for v in (la["z0"], la["z1"])})
    _STATE["axis"], _STATE["breaks"], _STATE["hooks"] = 0, ([], [], zs), []

    def hook(g):
        X, Y, Z = g.X, g.Y, g.Z
        R = np.sqrt(X**2 + Y**2)
        for la in layers:
            m = (Z > la["z0"]) & (Z < la["z1"])
            if "half" in la:
                m = m & (X < la["half"][0]) & (Y < la["half"][1])
            if "ring" in la:
                m = m & (R > la["ring"][0]) & (R < la["ring"][1])
            if "outside" in la:
                m = m & ~((X < la["outside"][0]) & (Y < la["outside"][1]))
            if "pole" in la:
                m = m & (X > la["pole"][0]) & (Y < la["pole"][1])
            if "side" in la:
                m = m & (Y > la["side"][1]) & (X < la["side"][0])
            allowed = np.zeros(g.shape, dtype=bool)
            for name in la.get("only", ("bay", "front", "former")):
                if name in g.names:
                    allowed |= g.where(name)
            m = np.broadcast_to(m, g.shape) & allowed & g.live
            la["cells"] = int(m.sum())
            la["volume_m3"] = float(4.0 * g.vol[m].sum())           # the model is one quarter
            if la["cells"]:
                g.paint(m, name=la["name"], k=la["k"], cap=la["cap"])

    _STATE["hooks"] = [hook]
    h = head.Head(spec)
    _STATE["hooks"], _STATE["breaks"] = [], ([], [], [])
    return h


class Case:
    """Steady unit responses of one head on one tissue, and what follows from them."""

    def __init__(self, head, spec, layers=(), t_blood=37.0):
        self.h = build(head, spec, layers)
        self.layers = layers
        self.t_blood = t_blood
        self._u = {}

    def unit(self, name):
        if name not in self._u:
            g = self.h.g
            self._u[name] = g.steady(g.rhs[name])
        return self._u[name]

    def field(self, p_wire, p_fe, p_board, t_room, p_foil=0.0, extra=None):
        u = self.t_blood * self.unit("blood") + t_room * self.unit("room") + p_wire * self.unit("coil") + p_fe * self.unit("front-end") + p_board * self.unit("board, even")
        if p_foil:
            u = u + p_foil * self.unit("foil")
        for name, p in (extra or {}).items():
            u = u + p * self.unit(name)
        return u

    def face(self, p_rf, p_fe, p_board, t_room, split=None):
        """Hottest point of the patient-contact plane.  split: shares (wire, foil, front-end) of the RF loss."""
        if split is None:
            return self.h.face_max(self.field(p_rf, p_fe, p_board, t_room))
        return self.h.face_max(self.field(p_rf * split[0], p_fe + p_rf * split[2], p_board, t_room, p_foil=p_rf * split[1]))

    def allowed(self, limit, p_fe, p_board, t_room, split=None):
        """Average RF power at which the hottest face point is at `limit` (bisection: the maximum is convex in the power)."""
        if self.face(0.0, p_fe, p_board, t_room, split) >= limit:
            return 0.0
        lo, hi = 0.0, 20.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.face(mid, p_fe, p_board, t_room, split) < limit else (lo, mid)
        return 0.5 * (lo + hi)

    def energy_error(self, t_room=25.0):
        """Heat of 1 W in the coil leaving through blood and films, against 1 W."""
        g = self.h.g
        u = self.unit("coil")
        out = g.film_flow(u, "room", 0.0) + g.film_flow(u, "blood", 0.0) + g.symmetry * float((g.perf * g.vol)[g.live] @ u)
        return abs(out - 1.0)
