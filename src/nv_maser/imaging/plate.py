"""The magnet of the head: a flat plate of stock cubes magnetised along one in-plane direction.

Frame: x along B0 (the direction the cubes are magnetised in), y across, z
depth; z = 0 is the skin, the magnet face is the plane ``z = -face_to_skin``.
Every dimension is read from the design basis; :meth:`Plate.from_basis` with
``cubes_along_b0=7`` or ``6`` gives the drop-in cassettes of the same frame.

The cubes are ideal here: uniform magnetisation along x, relative
permeability 1, nominal joints. The plate as built (permeability, cube
tolerances, cube sorting) is the validation item S01.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import magpylib as magpy
import numpy as np

from . import _inputs

#: Step of the central difference for the gradient on the axis, m.
GRADIENT_STEP_M = 0.05e-3


@dataclass(frozen=True)
class Block:
    """One cube: centre, edge lengths and polarisation (T), all as (x, y, z)."""

    position_m: tuple[float, float, float]
    dimension_m: tuple[float, float, float]
    polarisation_T: tuple[float, float, float]


@dataclass(frozen=True)
class Plate:
    """``cubes_along_b0`` x ``cubes_across`` x ``cubes_deep`` cubes, all polarised +x."""

    cubes_along_b0: int
    cubes_across: int
    cubes_deep: int
    cube_edge_m: float
    joint_m: float
    remanence_T: float
    face_to_skin_m: float
    cube_mass_kg: float
    joint_across_m: float | None = None
    """Joint between neighbouring chains, if it differs from the joint inside a chain."""

    @classmethod
    def from_basis(cls, cubes_along_b0: int | None = None, **changes: Any) -> Plate:
        """The plate of the design basis, or one of its cassettes; *changes* replace fields."""
        along = int(_inputs.number("plate_cubes_along_b0_count"))
        if cubes_along_b0 is not None:
            allowed = (along, *(int(n) for n in _inputs.numbers("plate_alternative_cubes_along_b0_count")))
            if cubes_along_b0 not in allowed:
                raise ValueError(
                    f"the frame of the design basis takes cassettes with {allowed} cubes along B0, "
                    f"not {cubes_along_b0}"
                )
            along = cubes_along_b0
        values: dict[str, Any] = dict(
            cubes_along_b0=along,
            cubes_across=int(_inputs.number("plate_cubes_across_count")),
            cubes_deep=int(_inputs.number("plate_cubes_deep_count")),
            cube_edge_m=_inputs.number("plate_cube_edge_m"),
            joint_m=_inputs.number("plate_joint_nominal_m"),
            remanence_T=_inputs.number("plate_remanence_T"),
            face_to_skin_m=_inputs.number("plate_face_to_skin_m"),
            cube_mass_kg=_inputs.number("plate_mass_kg") / _inputs.number("plate_cube_count"),
        )
        values.update(changes)
        return cls(**values)

    # ── geometry ─────────────────────────────────────────────────────────────
    @property
    def name(self) -> str:
        return f"{self.cubes_along_b0}x{self.cubes_across}x{self.cubes_deep}"

    @property
    def cube_count(self) -> int:
        return self.cubes_along_b0 * self.cubes_across * self.cubes_deep

    @property
    def mass_kg(self) -> float:
        return self.cube_count * self.cube_mass_kg

    @property
    def pitch_m(self) -> float:
        return self.cube_edge_m + self.joint_m

    @property
    def outline_m(self) -> tuple[float, float, float]:
        """Outside dimensions along B0, across and deep."""
        across = self.cube_edge_m + (self.joint_m if self.joint_across_m is None else self.joint_across_m)
        return (
            self.cubes_along_b0 * self.pitch_m - self.joint_m,
            self.cubes_across * across - (across - self.cube_edge_m),
            self.cubes_deep * self.pitch_m - self.joint_m,
        )

    def blocks(self) -> list[Block]:
        """The cubes, along B0 outermost, then across, then deep."""
        edge = self.cube_edge_m
        px = edge + self.joint_m
        py = edge + (self.joint_m if self.joint_across_m is None else self.joint_across_m)
        nx, ny = self.cubes_along_b0, self.cubes_across
        return [
            Block(
                position_m=(
                    (i - (nx - 1) / 2) * px,
                    (j - (ny - 1) / 2) * py,
                    -self.face_to_skin_m - edge / 2 - k * px,
                ),
                dimension_m=(edge, edge, edge),
                polarisation_T=(self.remanence_T, 0.0, 0.0),
            )
            for i in range(nx)
            for j in range(ny)
            for k in range(self.cubes_deep)
        ]

    def collection(self) -> Any:
        """The plate as a magpylib collection of cuboids."""
        return magpy.Collection(
            *[
                magpy.magnet.Cuboid(
                    polarization=b.polarisation_T, dimension=b.dimension_m, position=b.position_m
                )
                for b in self.blocks()
            ]
        )

    # ── field ────────────────────────────────────────────────────────────────
    def b0(self, pts: Any) -> Any:
        """B0 (N,3) in tesla at the points *pts* (N,3) in metres."""
        return np.atleast_2d(self._cached_collection().getB(np.asarray(pts, float)))

    def _cached_collection(self) -> Any:
        cache = self.__dict__.get("_collection")
        if cache is None:
            cache = self.collection()
            object.__setattr__(self, "_collection", cache)
        return cache

    def axis_field(self, depths_m: Any, h: float = GRADIENT_STEP_M) -> tuple[Any, Any]:
        """|B0| (T) and d|B0|/dz (T/m, negative: the field falls with depth) on the axis."""
        z = np.asarray(depths_m, float)

        def magnitude(zz: Any) -> Any:
            return np.linalg.norm(self.b0(np.stack([0 * zz, 0 * zz, zz], 1)), axis=1)

        b = magnitude(z)
        g = (magnitude(z + h) - magnitude(z - h)) / (2 * h)
        return b, g


def plate_from_cubes(cube_list: Any, cube_edge_m: float, remanence_T: float) -> Any:
    """A magpylib collection from an explicit list of cubes.

    Each entry has ``pos_mm`` (centre, millimetres) and ``pol`` (unit
    polarisation), as the lattice study of the imaging panel wrote them.
    """
    parts = [
        magpy.magnet.Cuboid(
            polarization=tuple(remanence_T * np.array(c["pol"])),
            dimension=(cube_edge_m, cube_edge_m, cube_edge_m),
            position=tuple(np.array(c["pos_mm"]) * 1e-3),
        )
        for c in cube_list
    ]
    return magpy.Collection(*parts)
