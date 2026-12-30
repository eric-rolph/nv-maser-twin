"""The gradient board of the head: wire paths of its two copper layers and their efficiency.

B0 is parallel to the skin (x). Lateral encoding needs gradients of the
component of the coil field along B0:

``gx``
    ``dBx/dx`` from an anti-parallel pair: two rectangular spiral sections
    side by side along x, wound in the same sense, working legs at
    ``|x| = 10 mm``;
``gy``
    ``dBx/dy`` from a quadrupole: four quadrant sections of alternating sense.

The two coils overlap in plan, so each has a copper layer of the board to
itself. This module is the single source of the wire paths: the eddy-current
and coil studies of the validation plan and the board generator of the
hardware repository read them from here (``exports/hardware/geometry/gradient_paths.csv``).

A section is modelled as concentric closed rectangular turns, as the imaging
memo (section 4.6) drew it; the series connection from turn to turn and the
vias are for the board layout. The planes of the layers and the number of
turns are read from the design basis where it has keys for them; the plan
dimensions of the sections are those of the memo (see
:mod:`nv_maser.imaging._inputs`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _inputs
from ._const import MU0

LAYERS = ("gx", "gy")
#: Half step of the central difference that gives the gradient on the axis, m.
DIFFERENCE_STEP_M = 0.25e-3


@dataclass(frozen=True)
class Turn:
    """One closed rectangular turn; the vertices run the way a positive current flows."""

    layer: str
    section: int
    turn: int
    vertices_m: tuple[tuple[float, float, float], ...]
    """Five points: the corners and the first corner again."""


def segment_field(points: Any, p0: Any, p1: Any, current: float = 1.0) -> Any:
    """B (N,3) at *points* from straight segments p0 -> p1 (M,3) carrying *current* (Biot-Savart)."""
    pts = np.asarray(points, float)[:, None, :]
    r1 = pts - np.asarray(p0, float)[None, :, :]
    r2 = pts - np.asarray(p1, float)[None, :, :]
    n1 = np.linalg.norm(r1, axis=2)
    n2 = np.linalg.norm(r2, axis=2)
    cr = np.cross(r1, r2)
    den = n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=2))
    return MU0 * current / (4 * math.pi) * np.sum(cr * ((n1 + n2) / den)[:, :, None], axis=1)


def _section(
    layer: str, number: int, x0: float, x1: float, y0: float, y1: float, sense: int, z: float,
    turns: int, pitch: float,
) -> list[Turn]:
    """Concentric rectangular turns shrinking inward by *pitch*; sense +1 is counter-clockwise seen from +z."""
    out = []
    for i in range(turns):
        a, b, c, d = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        corners = [(a, c, z), (b, c, z), (b, d, z), (a, d, z)]
        if sense < 0:
            corners = corners[::-1]
        out.append(Turn(layer, number, i, (*corners, corners[0])))
    return out


@dataclass(frozen=True)
class GradientBoard:
    """The two gradient coils, each on its own copper layer."""

    z_gx_m: float
    """Plane of the gx layer (negative: behind the skin)."""
    z_gy_m: float
    turns_per_section: int
    pitch_m: float
    gx_section_m: tuple[float, float, float, float]
    """x0, x1, y0, y1 of the section at positive x; the other is its mirror image."""
    gy_section_m: tuple[float, float, float, float]
    """x0, x1, y0, y1 of the quadrant at positive x and y."""

    @classmethod
    def from_basis(cls, **changes: Any) -> GradientBoard:
        """The board of the design basis.

        An issue of the basis that gives each copper layer its own plane
        (``grad_x_layer_behind_skin_m``, ``grad_y_layer_behind_skin_m``) is
        followed; the first issue has one plane for the board,
        ``grad_board_behind_skin_m``, and both coils are computed in it.
        """
        board = _inputs.number("grad_board_behind_skin_m")
        values: dict[str, Any] = dict(
            z_gx_m=-_inputs.number_or("grad_x_layer_behind_skin_m", board),
            z_gy_m=-_inputs.number_or("grad_y_layer_behind_skin_m", board),
            turns_per_section=int(
                _inputs.number_or("grad_turns_per_section_count", _inputs.GRAD_TURNS_PER_SECTION)
            ),
            pitch_m=_inputs.GRAD_PITCH_M,
            gx_section_m=_inputs.GRAD_GX_SECTION_M,
            gy_section_m=_inputs.GRAD_GY_SECTION_M,
        )
        values.update(changes)
        return cls(**values)

    def plane_m(self, layer: str) -> float:
        return {"gx": self.z_gx_m, "gy": self.z_gy_m}[layer]

    def turns(self, layer: str) -> list[Turn]:
        """The wire paths of one layer, section by section, outermost turn first."""
        n, p = self.turns_per_section, self.pitch_m
        if layer == "gx":
            x0, x1, y0, y1 = self.gx_section_m
            z = self.z_gx_m
            return [
                *_section("gx", 0, x0, x1, y0, y1, +1, z, n, p),
                *_section("gx", 1, -x1, -x0, y0, y1, +1, z, n, p),
            ]
        if layer == "gy":
            x0, x1, y0, y1 = self.gy_section_m
            z = self.z_gy_m
            return [
                *_section("gy", 0, x0, x1, y0, y1, +1, z, n, p),
                *_section("gy", 1, -x1, -x0, y0, y1, -1, z, n, p),
                *_section("gy", 2, -x1, -x0, -y1, -y0, +1, z, n, p),
                *_section("gy", 3, x0, x1, -y1, -y0, -1, z, n, p),
            ]
        raise ValueError(f"the board has the layers {LAYERS}, not {layer!r}")

    def segments(self, layer: str) -> tuple[Any, Any]:
        """Start and end points (M,3) of every straight piece of one layer."""
        vertices = np.array([turn.vertices_m for turn in self.turns(layer)])
        return vertices[:, :-1, :].reshape(-1, 3), vertices[:, 1:, :].reshape(-1, 3)

    def field(self, layer: str, points: Any) -> Any:
        """B per ampere (N,3) of one layer at *points*, T/A."""
        p0, p1 = self.segments(layer)
        return segment_field(points, p0, p1)

    def gradient(self, layer: str, depth_m: float) -> float:
        """``dBx/dx`` (gx) or ``dBx/dy`` (gy) on the axis at a depth, T/m per ampere, with its sign."""
        step = np.zeros(3)
        step[0 if layer == "gx" else 1] = DIFFERENCE_STEP_M
        centre = np.array([0.0, 0.0, depth_m])
        b = self.field(layer, [centre + step, centre - step])[:, 0]
        return float((b[0] - b[1]) / (2 * DIFFERENCE_STEP_M))

    def efficiency(self, layer: str, depths_m: Any) -> list[float]:
        """Magnitude of the gradient per ampere at the depths, T/m/A."""
        return [abs(self.gradient(layer, float(d))) for d in depths_m]

    def nonlinearity(self, layer: str, depth_m: float, half_m: float = 10e-3) -> float:
        """Largest deviation of Bx from the linear field over +-half_m, relative to the field at the edge."""
        s = np.linspace(-half_m, half_m, 41)
        pts = np.zeros((41, 3))
        pts[:, 0 if layer == "gx" else 1] = s
        pts[:, 2] = depth_m
        bx = self.field(layer, pts)[:, 0]
        g0 = self.gradient(layer, depth_m)
        return float(np.max(np.abs(bx - g0 * s)) / (abs(g0) * half_m))

    def track_length_m(self, layer: str) -> float:
        p0, p1 = self.segments(layer)
        return float(np.linalg.norm(p1 - p0, axis=1).sum())


def efficiency_key(layer: str) -> str:
    """The key of the design basis that holds the model efficiency of a layer.

    A later issue separates the model value from the minimum it requires; the
    first issue has the model value, rounded, under the ``min`` key only.
    """
    axis = {"gx": "x", "gy": "y"}[layer]
    model = f"grad_{axis}_efficiency_model_T_per_m_per_A"
    return model if _inputs.has(model) else f"grad_{axis}_efficiency_min_T_per_m_per_A"
