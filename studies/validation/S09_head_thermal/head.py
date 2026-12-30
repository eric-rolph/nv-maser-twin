"""The imaging head on tissue as a three-dimensional heat model (study S09).

One quarter of the head (x >= 0 along B0, y >= 0 across) is painted on the grid of `fv3d.FV3D`;
both mid-planes are symmetry planes.  z is the depth below the skin plane: tissue at z > 0, the
head at z < 0.  Lengths in metres, temperatures in degrees Celsius.

Every design dimension arrives in a `Spec` that `run.py` fills from the design basis; this file
holds no design number of its own.  Material constants are in `MATERIALS` with their sources
recorded by `run.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from fv3d import FV3D, lines

MM = 1e-3
# conductivity W/m/K (in-plane, through-plane where they differ) and volumetric heat capacity J/m3/K
MATERIALS = {
    "plastic": dict(k=0.20, cap=1.5e6),                # polycarbonate housing, cover
    "air": dict(k=0.026, cap=1.2e3),                   # still air in the closed bays: conduction; radiation is added by Spec.bay
    "copper": dict(k=390.0, cap=3.45e6),
    "board": dict(k=(10.0, 10.0, 0.35), cap=2.0e6),    # laminate with copper tracks
    "magnet": dict(k=(5.9, 5.9, 6.75), cap=3.5e6),     # sintered NdFeB; in-plane lowered for the joints
    "tray": dict(k=0.4, cap=1.9e6),                    # glass-filled plastic
    "glue": dict(k=0.3, cap=1.8e6),
}
# tissue: conductivity, volumetric heat capacity, perfusion coefficient rho_b c_b w in W/m3/K
TISSUES = {
    "muscle-like (panel)": dict(k=0.50, cap=3.78e6, perf=2700.0),
    "skin": dict(k=0.37, cap=3.76e6, perf=7400.0),
    "fat": dict(k=0.21, cap=2.14e6, perf=1900.0),
    "muscle": dict(k=0.49, cap=3.73e6, perf=2700.0),
    "bone": dict(k=0.32, cap=2.51e6, perf=700.0),
    "poorly perfused": dict(k=0.30, cap=3.0e6, perf=1000.0),
}
# layer stacks: (depth to in mm, tissue); the last entry runs to the bottom of the model
STACKS = {
    "muscle-like (panel)": [(None, "muscle-like (panel)")],
    "skin 2 mm, fat 5 mm, muscle": [(2.0, "skin"), (7.0, "fat"), (None, "muscle")],
    "skin 2 mm, fat 15 mm, muscle": [(2.0, "skin"), (17.0, "fat"), (None, "muscle")],
    "skin 2 mm, muscle (lean)": [(2.0, "skin"), (None, "muscle")],
    "skin 3 mm over bone": [(3.0, "skin"), (None, "bone")],
    "poorly perfused": [(None, "poorly perfused")],
}


@dataclass
class Spec:
    """Dimensions of the head in metres (from the design basis) and the conditions of a case."""
    cube: float
    pitch: float
    n_along: int
    n_across: int
    face_to_skin: float
    cover: float
    wire_centre: float
    wire_diameter: float
    coil_r_in: float
    coil_r_out: float
    coil_turns: int
    shield_behind_coil: float
    shield_copper: float
    board_behind_skin: float
    housing: tuple            # outer length along B0, across, depth
    wall_pole: float
    wall_other: float
    former_diameter: float
    board_outline: tuple      # gradient board and foil, along B0 and across
    fe_board: tuple           # front-end board outline and thickness
    tray_wall: float
    grad_x_section: tuple     # x0, x1, y0, y1 of one rectangular spiral section
    grad_y_section: tuple
    grad_band: float          # width of the track bundle of a section
    # conditions
    former_k: float = 2.0
    former_cap: float = 2.0e6
    front: str = "hollow"     # "hollow": air between cover and foil outside the former; "solid": plastic
    front_extent: str = "face"       # a solid front fills the whole face, or only the outline of foil and gradient board ("board")
    stack: str = "skin 2 mm, fat 5 mm, muscle"
    bay: str = "still"               # air inside the housing: "still" (conduction only) or "radiating" (plus radiation across every gap)
    emissivity: dict = field(default_factory=dict)   # by region name, for bay = "radiating"
    radiation_h_black: float = 0.0   # 4 sigma T^3 at the mean temperature of the bay, W/m2/K
    bay_k: float | None = None       # one effective conductivity for all air of the bay (the method of the earlier models)
    front_k: float | None = None     # conductivity of whatever fills the front between cover and foil outside the former
    h_housing: float = 9.0
    h_skin: float = 8.0
    shape: str = "box"        # "disc": the equal-area body of revolution of the earlier models
    foil_bond: bool = True    # 0.1 mm foil cell: copper plus adhesive (True) or copper only through the thickness (False)
    fe_gap: float = 0.005     # front-end board behind the tray floor
    refine: float = 1.0
    tissue_depth: float = 0.080
    tissue_half_width: float = 0.150
    extra: dict = field(default_factory=dict)

    @property
    def turn_radii(self):
        return np.linspace(self.coil_r_in, self.coil_r_out, self.coil_turns)


class Head:
    def __init__(self, s: Spec):
        self.s = s
        r = s.refine
        hx0, hy0, depth = s.housing[0] / 2, s.housing[1] / 2, s.housing[2]
        px, py = s.n_along * s.pitch / 2, s.n_across * s.pitch / 2            # half plate
        z_wire0, z_wire1 = -(s.wire_centre + s.wire_diameter / 2), -(s.wire_centre - s.wire_diameter / 2)
        z_foil = -(s.wire_centre + s.shield_behind_coil)
        z_foil_back = z_foil - 0.1 * MM                                     # the foil is carried in a 0.1 mm cell
        z_mag = -s.face_to_skin
        z_glue = z_mag + 0.2 * MM
        z_mag_back = z_mag - s.cube
        z_tray = z_mag_back - s.tray_wall
        z_back = -depth
        z_fe1 = z_tray - s.fe_gap
        z_fe0 = z_fe1 - s.fe_board[2]
        r_form = s.former_diameter / 2
        r_fine = s.coil_r_out + 1.5 * MM
        if s.shape == "disc":                                                 # equal-area body of revolution
            hx0 = hy0 = float(np.sqrt(s.housing[0] * s.housing[1] / np.pi))
            px = py = float(np.sqrt(4 * px * py / np.pi))
        self.z = dict(wire0=z_wire0, wire1=z_wire1, foil=z_foil, mag=z_mag, mag_back=z_mag_back, back=z_back, former_back=z_foil)
        self.half = (hx0, hy0)

        def hlat(x):
            if x < r_fine:
                return 0.5 * MM / r
            if x < r_form + 0.5 * MM:
                return 1.0 * MM / r
            if x < max(hx0, hy0):
                return 2.0 * MM / r
            return (4.0 if x < 0.080 else (8.0 if x < 0.110 else 14.0)) * MM / min(r, 1.0)

        def hz(z):
            if z >= 0:
                return (0.25 if z < 2 * MM else (0.5 if z < 7 * MM else (1.0 if z < 17 * MM else (3.0 if z < 35 * MM else 9.0)))) * MM / r
            if z > -s.cover:
                return s.cover / 3 / r * 1.0001
            if z > z_wire0:
                return 0.25 * MM / r
            if z > z_foil:
                return 0.5 * MM / r
            if z > z_mag:
                return 0.5 * MM / r
            if z > z_mag_back:
                return (0.6 if z > z_mag - 1.5 * MM else 2.3) * MM / r
            return 2.4 * MM / r

        cubes_x = [i * s.pitch for i in range(1, s.n_along // 2 + 1)] if s.shape == "box" else []
        cubes_y = [i * s.pitch for i in range(1, s.n_across // 2 + 1)] if s.shape == "box" else []
        gx, gy, band = s.grad_x_section, s.grad_y_section, s.grad_band
        xb = [0, r_fine, r_form, px, px + s.tray_wall, hx0 - s.wall_pole, hx0, s.tissue_half_width, s.board_outline[0] / 2, s.fe_board[0] / 2,
              gx[0], gx[0] + band, gx[1] - band, gx[1]] + cubes_x
        yb = [0, r_fine, r_form, py, py + s.tray_wall, hy0 - s.wall_other, hy0, s.tissue_half_width, s.board_outline[1] / 2, s.fe_board[1] / 2,
              gx[3] - band, gx[3]] + cubes_y
        if s.shape == "disc":
            xb = yb = [0, r_fine, r_form, px, hx0, s.tissue_half_width]
        zb = [z_back, z_back + s.wall_other, z_fe0, z_fe1, z_tray, z_mag_back, z_mag - 1.5 * MM, z_mag, z_glue, -s.board_behind_skin, z_foil_back, z_foil, z_wire0, z_wire1,
              -s.cover, 0.0, 2 * MM, 7 * MM, 17 * MM, 35 * MM, s.tissue_depth]
        zb = [z for z in zb if z_back - 1e-12 <= z <= s.tissue_depth + 1e-12]
        g = FV3D(lines(xb, hlat), lines(yb, hlat), lines(zb, hz))
        self.g = g
        X, Y, Z = g.X, g.Y, g.Z
        R = np.sqrt(X**2 + Y**2)
        inside = (Z < 0) & ((X < hx0) & (Y < hy0) if s.shape == "box" else (R < hx0))
        wall_pole = s.wall_pole if s.shape == "box" else s.wall_other
        self.inside = np.broadcast_to(inside, g.shape)
        m = MATERIALS

        def lat(ax, ay):
            return (X < ax) & (Y < ay) if s.shape == "box" else (R < ax)

        # ---- tissue
        z0 = 0.0
        for z1, name in STACKS[s.stack]:
            z1 = s.tissue_depth + 1.0 if z1 is None else z1 * MM
            g.paint((Z > z0) & (Z < z1), name="tissue", **TISSUES[name])
            z0 = z1
        # ---- head, from the outside inwards
        g.paint((Z < 0) & ~inside, name="room", void=True)
        air = dict(m["air"])
        if s.bay_k:
            air["k"] = s.bay_k
        g.paint(inside, name="housing", **m["plastic"])
        cavity = inside & lat(hx0 - wall_pole, hy0 - s.wall_other) & (Z > z_back + s.wall_other) & (Z < -s.cover)
        g.paint(cavity, name="bay", **air)
        front = cavity & (Z > z_foil)
        fill = dict(m["plastic"] if s.front == "solid" else m["air"])
        if s.front_k:
            fill["k"] = s.front_k
        if s.front == "solid" and s.front_extent == "board":                  # air outside the outline of foil and gradient board
            g.paint(front, name="bay", **air)
            front = front & lat(s.board_outline[0] / 2, s.board_outline[1] / 2)
        g.paint(front, name="front" if (s.front == "solid" or s.front_k) else "bay", **fill)
        g.paint(front & (R < r_form), name="former", k=s.former_k, cap=s.former_cap)
        g.paint(inside & lat(px + s.tray_wall, py + s.tray_wall) & (Z > z_tray) & (Z < z_glue), name="tray", **m["tray"])
        mag = inside & lat(px, py) & (Z > z_mag_back) & (Z < z_mag)
        g.paint(mag, name="magnet", **m["magnet"])
        g.paint(inside & lat(px, py) & (Z > z_mag) & (Z < z_glue), name="glue", **m["glue"])
        bx, by = s.board_outline[0] / 2, s.board_outline[1] / 2
        if s.shape == "disc":
            bx = by = float(np.sqrt(4 * bx * by / np.pi))
        board = inside & lat(bx, by) & (Z > z_glue) & (Z < z_foil_back)
        g.paint(board, name="board", **m["board"])
        t_cu = s.shield_copper
        k_through = 0.1 * MM / (t_cu / m["copper"]["k"] + (0.1 * MM - t_cu) / m["glue"]["k"]) if s.foil_bond else m["copper"]["k"]
        k_in = m["copper"]["k"] * t_cu / (0.1 * MM)
        g.paint(inside & lat(bx, by) & (Z > z_foil_back) & (Z < z_foil), name="foil", k=(k_in, k_in, k_through), cap=m["copper"]["cap"] * t_cu / (0.1 * MM) + 1.0e6)
        fe = inside & (Z > z_fe0) & (Z < z_fe1) & ((X < s.fe_board[0] / 2) & (Y < s.fe_board[1] / 2) if s.shape == "box" else (R < s.fe_board[0] / 2))
        g.paint(fe, name="front-end", **m["board"])
        # ---- coil: square turns of the wire diameter
        self.turns = []
        coil = np.zeros(g.shape, dtype=bool)
        for rt in s.turn_radii:
            t = np.broadcast_to((np.abs(R - rt) < s.wire_diameter / 2) & (Z > z_wire0) & (Z < z_wire1), g.shape)
            g.paint(t, name="coil", **m["copper"])
            self.turns.append(t)
            coil |= t
        # ---- radiation across the air gaps inside the housing
        self.gas = g.where("bay")
        if s.bay == "radiating":
            g.radiate(self.gas, s.emissivity, s.radiation_h_black, mirror=(True, True, False), longest=z_tray - (z_back + s.wall_other))
        # ---- sources, 1 W each
        for t, rt in zip(self.turns, s.turn_radii):
            g.sources["coil"] = g.sources.get("coil", 0.0) + g.vol * t / (g.vol * t).sum() * rt / s.turn_radii.sum()
        g.source("front-end", fe)
        g.source("foil", g.where("foil") & (R < s.coil_r_out * 1.6))                 # eddy loss of the RF image current
        g.source("board, even", board)
        if s.shape == "box":
            ring = lambda x0, x1, y0, y1: ((X > x0) & (X < x1) & (Y > y0) & (Y < y1)  # noqa: E731
                                           & ~((X > x0 + band) & (X < x1 - band) & (Y > y0 + band) & (Y < y1 - band)))
            g.source("Gx tracks", board & ring(gx[0], gx[1], -gx[3], gx[3]))
            g.source("Gy tracks", board & ring(gy[0], gy[1], gy[2], gy[3]))
        self.coil, self.magnet, self.board = coil, np.broadcast_to(mag, g.shape), np.broadcast_to(board, g.shape)
        # ---- boundaries
        g.void_film = lambda name: (s.h_skin if name == "tissue" else s.h_housing, "room")
        g.film(np.ones(g.shape, dtype=bool), 2, +1, None, "blood")                    # body core at the bottom
        g.film(self.inside, 2, -1, s.h_housing, "room")                               # back of the housing (edge of the grid)
        g.symmetry = 4
        g.assemble()
        self.j_skin = int(np.nonzero(g.c[2] < 0)[0][-1])                              # last head layer; its upper face is the skin plane
        self.under = (self.inside[:, :, self.j_skin]) & True
        # ---- cubes of the plate (quarter): masks and how many cubes of the full plate each stands for
        self.cubes = []
        if s.shape == "box":
            for i in range(s.n_along // 2):
                for j in range(s.n_across // 2):
                    cm = self.magnet & (X > i * s.pitch) & (X < (i + 1) * s.pitch) & (Y > j * s.pitch) & (Y < (j + 1) * s.pitch)
                    self.cubes.append(((i + 0.5) * s.pitch, (j + 0.5) * s.pitch, np.broadcast_to(cm, g.shape)))

        # ---- read-outs as fixed index and weight arrays (they are evaluated at every recorded time step)
        wa, wb = g.interface_weights(2, self.j_skin)
        self._face = (g.idx[:, :, self.j_skin][self.under], g.idx[:, :, self.j_skin + 1][self.under], wa[self.under], wb[self.under])
        self._magnet = (g.idx[self.magnet], g.vol[self.magnet] / g.vol[self.magnet].sum())
        self.bands = {}                                                               # mean temperature of the track bundle of a gradient channel
        for name in ("Gx", "Gy"):
            if f"{name} tracks" in g.sources:
                w = g.sources[f"{name} tracks"][g.live]
                self.bands[name] = (np.nonzero(w)[0], w[w > 0] / w.sum())

    # ------------------------------------------------------------------ read-outs
    def face(self, u):
        """Temperature of the patient-contact plane under the head, one value per face cell of the quarter."""
        ia, ib, wa, wb = self._face
        return wa * u[ia] + wb * u[ib]

    def face_max(self, u):
        return float(self.face(u).max())

    def magnet_mean(self, u):
        return float(u[self._magnet[0]] @ self._magnet[1])

    def band_mean(self, u, name):
        ii, w = self.bands[name]
        return float(u[ii] @ w)
