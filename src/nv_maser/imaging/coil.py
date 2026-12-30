"""RF coils made of circular turns: fields, inductance and the loss terms.

Conventions (as everywhere in :mod:`nv_maser.imaging`): SI units; z is depth,
z = 0 the skin, z > 0 tissue, the probe at z < 0. A coil field B1 per ampere
with a component ``B1p`` perpendicular to B0 nutates spins at
``gamma B1p I / 2`` and receives with sensitivity ``B1p`` (reciprocity).

The loss model is the first-order one of the imaging panel: exact round-wire
skin effect, proximity loss from the field of the other turns at the wire
centre, a thick perfect-conductor image plane for the shield, quasi-static
eddy loss in a conducting half space for the body. The second verification of
the design basis found the proximity term and the loss of a thin foil
under-estimated by this model (resistance 6 to 9 % low for the head of the
basis); the coil study of the validation plan (S03) carries the solved coil.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, special

from . import _inputs
from ._const import MU0, RHO_CU

Array = NDArray[np.float64]
Turn = tuple[float, float, float, float, float]
"""One circular turn with its axis along +z: (x0, y0, z0, radius, sign)."""


def loop_fields(
    xyz: Any, a: float, centre: Any, current: float = 1.0, want_a: bool = False
) -> Any:
    """B (N,3) [T] and optionally A (N,3) [T m] of a circular filament loop (axis +z).

    Exact elliptic-integral expressions (Smythe / Jackson); series for the
    vector potential near the axis where the closed form cancels.
    """
    p = np.asarray(xyz, float)
    dx = p[:, 0] - centre[0]
    dy = p[:, 1] - centre[1]
    dz = p[:, 2] - centre[2]
    rho = np.hypot(dx, dy)
    rs = np.maximum(rho, 1e-12)
    q = (a + rho) ** 2 + dz**2
    m = np.clip(4.0 * a * rho / q, 0.0, 1.0 - 1e-13)
    kk = special.ellipk(m)
    ee = special.ellipe(m)
    d2 = np.maximum((a - rho) ** 2 + dz**2, 1e-24)
    pref = MU0 * current / (2 * np.pi * np.sqrt(q))
    bz = pref * (kk + (a * a - rho**2 - dz**2) / d2 * ee)
    brho = pref * dz / rs * (-kk + (a * a + rho**2 + dz**2) / d2 * ee)
    b = np.stack([brho * dx / rs, brho * dy / rs, bz], axis=1)
    if not want_a:
        return b
    small = m < 1e-3
    g = np.where(small, np.pi * m**2 / 32.0 * (1.0 + 0.75 * m), (1.0 - 0.5 * m) * kk - ee)
    aphi = MU0 * current / np.pi * np.sqrt(a / rs) * g / np.sqrt(np.maximum(m, 1e-300))
    avec = np.stack([-aphi * dy / rs, aphi * dx / rs, np.zeros_like(aphi)], axis=1)
    return b, avec


def wire_skin_prox(d_wire: float, f: float, rho: float = RHO_CU) -> tuple[float, float, float]:
    """Exact round-wire AC resistance per metre, proximity factor D and skin depth.

    ``R' = Re[k rho / (2 pi a) J0(ka) / J1(ka)]``, ``k = (1 - j) / delta``.
    Loss per metre in a uniform transverse field of peak amplitude H0:
    ``P' = 2 pi rho H0^2 D``, ``D = -Re[ka J1(ka) / J0(ka)]`` (``a / delta`` at
    high frequency, ``(a / delta)^4 / 4`` at low frequency).
    """
    a = 0.5 * d_wire
    delta = math.sqrt(rho / (math.pi * f * MU0))
    z = (1 - 1j) * a / delta
    j0 = special.jve(0, z)
    j1 = special.jve(1, z)
    r_ac = ((1 - 1j) / delta * rho / (2 * math.pi * a) * j0 / j1).real
    d_fac = -(z * j1 / j0).real
    return float(r_ac), float(d_fac), delta


@dataclass
class Coil:
    """Planar coil made of circular turns, all with their axis along +z.

    wire: ``("solid", d)`` or ``("litz", n_strands, d_strand, d_bundle)``.
    shield_z: z of a perfect-conductor RF shield plane behind the coil (image
    currents), or None.
    """

    turns: list[Turn]
    wire: tuple[Any, ...] = ("solid", 1.0e-3)
    shield_z: float | None = None
    name: str = "coil"
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False)

    # ---- geometry helpers
    def loops(self, images: bool = True) -> list[Turn]:
        out = [tuple(t) for t in self.turns]
        if images and self.shield_z is not None:
            out += [(x, y, 2 * self.shield_z - z, a, -s) for (x, y, z, a, s) in self.turns]
        return out  # type: ignore[return-value]

    def b1(self, xyz: Any) -> Array:
        """Field per ampere at the points *xyz* (N,3), T/A, shield image included."""
        b = np.zeros((len(xyz), 3))
        for x, y, z, a, s in self.loops():
            b += s * loop_fields(xyz, a, (x, y, z))
        return b

    def a_vec(self, xyz: Any) -> Array:
        """Vector potential per ampere at the points *xyz* (N,3), T m/A."""
        av = np.zeros((len(xyz), 3))
        for x, y, z, a, s in self.loops():
            av += s * loop_fields(xyz, a, (x, y, z), want_a=True)[1]
        return av

    def _wire_radius(self) -> float:
        return float(0.5 * (self.wire[1] if self.wire[0] == "solid" else self.wire[3]))

    @staticmethod
    def _loop_points(x: float, y: float, z: float, a: float, n: int = 48) -> tuple[Array, Array]:
        ph = (np.arange(n) + 0.5) * 2 * np.pi / n
        pts = np.stack([x + a * np.cos(ph), y + a * np.sin(ph), np.full(n, z)], axis=1)
        tan = np.stack([-np.sin(ph), np.cos(ph), np.zeros(n)], axis=1)
        return pts, tan

    def inductance(self) -> float:
        """Self terms ``mu0 a (ln(8a / rw) - 2)`` plus numerically integrated mutuals (images included)."""
        if "L" in self._cache:
            return float(self._cache["L"])
        rw = self._wire_radius()
        loops = self.loops()
        n_real = len(self.turns)
        total = 0.0
        for i in range(n_real):
            xi, yi, zi, ai, si = loops[i]
            total += MU0 * ai * (math.log(8 * ai / rw) - 2.0)
            pts, tan = self._loop_points(xi, yi, zi, ai, 96)
            dl = 2 * np.pi * ai / len(pts)
            for j, (xj, yj, zj, aj, sj) in enumerate(loops):
                if j == i:
                    continue
                av = loop_fields(pts, aj, (xj, yj, zj), want_a=True)[1]
                total += si * sj * float(np.sum(av * tan) * dl)
        self._cache["L"] = total
        return total

    # ---- losses
    def r_conductor(self, f: float) -> tuple[float, float]:
        """(R_skin, R_prox) of the winding at frequency f, first-order proximity model."""
        loops = self.loops()
        if self.wire[0] == "solid":
            r_ac, d_fac, _ = wire_skin_prox(self.wire[1], f)
            n_s, h_int2 = 1, 0.0
        else:
            _, n_s, d_s, d_b = self.wire
            r_ac, d_fac, _ = wire_skin_prox(d_s, f)
            r_ac /= n_s
            h_int2 = 1.0 / (8 * np.pi**2 * (0.5 * d_b) ** 2)
        r_skin = r_prox = 0.0
        for i, (xi, yi, zi, ai, _si) in enumerate(self.turns):
            pts, tan = self._loop_points(xi, yi, zi, ai, 32)
            h = np.zeros_like(pts)
            for j, (xj, yj, zj, aj, sj) in enumerate(loops):
                if j == i:
                    continue
                h += sj * loop_fields(pts, aj, (xj, yj, zj)) / MU0
            h_perp2 = np.sum(h**2, axis=1) - np.sum(h * tan, axis=1) ** 2
            length = 2 * np.pi * ai
            r_skin += length * r_ac
            r_prox += length * 4 * np.pi * RHO_CU * d_fac * n_s * (float(np.mean(h_perp2)) + h_int2)
        return float(r_skin), float(r_prox)

    def r_shield(self, f: float, rho_shield: float = RHO_CU) -> float:
        """Loss in the shield plane: ``Rs * integral |2 H_tan / I|^2 dS`` (thick good conductor)."""
        if self.shield_z is None:
            return 0.0
        key = "shield_int"
        if key not in self._cache:
            zc = np.mean([t[2] for t in self.turns])
            h = abs(zc - self.shield_z)
            ext = max(abs(t[0]) + t[3] for t in self.turns) + 10 * h
            ext = max(ext, max(abs(t[1]) + t[3] for t in self.turns) + 10 * h)
            step = min(h / 4.0, ext / 60.0)
            ax = np.arange(-ext, ext + step / 2, step)
            gx, gy = np.meshgrid(ax, ax, indexing="ij")
            pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, self.shield_z)], axis=1)
            hh = np.zeros_like(pts)
            for x, y, z, a, s in self.turns:
                hh += s * loop_fields(pts, a, (x, y, z)) / MU0
            self._cache[key] = float(np.sum(4.0 * (hh[:, 0] ** 2 + hh[:, 1] ** 2)) * step * step)
        rs = math.sqrt(math.pi * f * MU0 * rho_shield)
        return float(rs * self._cache[key])

    def body_integral(self, z_skin: float = 0.0, n: int = 110, beta: float = 5.0) -> float:
        """Integral over the half space z > z_skin of ``|A / I|^2 dV`` [T^2 m^5 / A^2].

        ``R_body = sigma w^2 * integral``. Exact for planar coils parallel to a
        uniform half space in the quasi-static limit: A is tangential, so no
        charge builds up on the surface and E = -dA/dt. One quadrant of a
        sinh-stretched grid (the coil must be mirror symmetric in x and y) out
        to 30 coil sizes, plus the analytic dipole tail
        ``(mu0 m / 4 pi)^2 * 4 pi / (3 R)`` beyond it.
        """
        key = ("body", round(z_skin, 6), n, beta)
        if key in self._cache:
            return float(self._cache[key])
        rmax = max(max(abs(t[0]), abs(t[1])) + t[3] for t in self.turns)
        lift = max(abs(z_skin - t[2]) for t in self.turns)
        ext = 30.0 * max(rmax, lift)
        u = (np.arange(n) + 0.5) / n
        x = ext * np.sinh(beta * u) / np.sinh(beta)
        dx = ext * beta * np.cosh(beta * u) / np.sinh(beta) / n
        gx, gy, gz = np.meshgrid(x, x, z_skin + x, indexing="ij")
        wx, wy, wz = np.meshgrid(dx, dx, dx, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        a2 = np.sum(self.a_vec(pts) ** 2, axis=1)
        integral = 4.0 * float(np.sum(a2 * (wx * wy * wz).ravel()))
        mom = sum(s * np.pi * a * a for (_, _, _, a, s) in self.loops())
        integral += (MU0 * mom / (4 * np.pi)) ** 2 * 4 * np.pi / (3 * 1.1 * ext)
        self._cache[key] = integral
        return float(integral)

    def sar_10g_factor(self, z_skin: float = 0.0, step: float = 0.5e-3) -> tuple[float, float]:
        """Largest 10 g cube average and point maximum of ``|A / I|^2`` in tissue [T^2 m^2 / A^2].

        Local SAR (time average) = ``sigma w^2 |A / I|^2 I_pk^2 duty / (2 rho_tissue)``.
        """
        key = ("sar", round(z_skin, 6), step)
        if key in self._cache:
            cached: tuple[float, float] = self._cache[key]
            return cached
        rmax = max(max(abs(t[0]), abs(t[1])) + t[3] for t in self.turns)
        ext = rmax + 12e-3
        ax = np.arange(-ext + step / 2, ext, step)
        az = z_skin + (np.arange(int(round(30e-3 / step))) + 0.5) * step
        gx, gy, gz = np.meshgrid(ax, ax, az, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        a2 = np.sum(self.a_vec(pts) ** 2, axis=1).reshape(gx.shape)
        side = (0.010 / 1050.0) ** (1.0 / 3.0)  # 10 g cube of tissue at 1050 kg/m3: 21.2 mm
        nn = max(1, int(round(side / step)))
        avg = ndimage.uniform_filter(a2, size=nn, mode="constant")
        res = (float(np.max(avg)), float(np.max(a2)))
        self._cache[key] = res
        return res

    def resistances(
        self,
        f: float,
        sigma_body: float = _inputs.TISSUE_CONDUCTIVITY_S_PER_M,
        z_skin: float = 0.0,
        q_cap: float = _inputs.CAPACITOR_Q,
        r_lead: float = _inputs.LEAD_RESISTANCE_OHM,
    ) -> dict[str, float]:
        """Series resistances at frequency f.

        ``R_circ = w L / q_cap`` (tuning-capacitor loss) ``+ r_lead`` (joints
        and leads); both are engineering estimates and count as 300 K loss.
        Their values, like the conductivity of the tissue, are inputs without
        a key of the design basis (:mod:`nv_maser.imaging._inputs`).
        """
        r_skin, r_prox = self.r_conductor(f)
        r_sh = self.r_shield(f)
        w = 2 * np.pi * f
        r_body = sigma_body * w * w * self.body_integral(z_skin)
        ind = self.inductance()
        r_circ = w * ind / q_cap + r_lead
        r_tot = r_skin + r_prox + r_sh + r_circ + r_body
        return dict(
            f=f, R_skin=r_skin, R_prox=r_prox, R_shield=r_sh, R_circ=r_circ, R_body=r_body,
            R_total=r_tot, L=ind, Q=w * ind / r_tot, Q_unloaded=w * ind / (r_tot - r_body),
        )


def spiral_coil(
    r_in: float,
    r_out: float,
    n_turns: int,
    z0: float,
    wire: tuple[Any, ...] = ("solid", 1.0e-3),
    shield_z: float | None = None,
    x0: float = 0.0,
    sign: float = 1.0,
    name: str = "spiral",
) -> Coil:
    """A flat spiral as concentric turns with radii spread evenly from r_in to r_out."""
    radii = np.linspace(r_in, r_out, n_turns) if n_turns > 1 else np.array([0.5 * (r_in + r_out)])
    return Coil([(x0, 0.0, z0, float(r), sign) for r in radii], wire, shield_z, name)


def figure8_coil(
    r_in: float,
    r_out: float,
    n_turns: int,
    z0: float,
    gap: float = 1.0e-3,
    wire: tuple[Any, ...] = ("solid", 1.0e-3),
    shield_z: float | None = None,
    name: str = "figure8",
) -> Coil:
    """Two counter-wound spiral lobes side by side along x; B1 on the central axis is along x."""
    c = r_out + 0.5 * gap
    radii = np.linspace(r_in, r_out, n_turns) if n_turns > 1 else np.array([0.5 * (r_in + r_out)])
    turns: list[Turn] = [(-c, 0.0, z0, float(r), +1.0) for r in radii]
    turns += [(+c, 0.0, z0, float(r), -1.0) for r in radii]
    return Coil(turns, wire, shield_z, name)
