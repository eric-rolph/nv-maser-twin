"""sslib - first-principles calculator for single-sided (unilateral) NMR/MRI probes.

Design-basis study, key "imaging".  Everything here is independent of the maser.

Conventions
-----------
* SI units inside; millimetres only in function names that say so.
* z is depth: z = 0 is the skin surface, z > 0 is tissue, the probe is at z < 0.
* Signal is the peak EMF amplitude at the coil terminals; noise is the rms voltage of the
  total series resistance.  SNR = peak signal / rms noise (the usual MRI convention).
* A linearly polarised coil field B1 (per ampere) with component B1p perpendicular to B0
  nutates spins at w1 = gamma * B1p * I / 2 and receives with sensitivity B1p (reciprocity).

Main entry points
-----------------
m0_per_tesla, loop_fields, Coil, cpmg_table, Probe.evaluate, sequence_optimum.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, special

GAMMA = 2.6752218708e8          # proton gyromagnetic ratio, rad/s/T (CODATA 2022)
GAMMA_BAR = GAMMA / (2 * np.pi)  # 42.577 MHz/T
MU0 = 1.25663706127e-6
KB = 1.380649e-23
HBAR = 1.054571817e-34
NA = 6.02214076e23
RHO_CU = 1.72e-8                # ohm m, copper at 20 C
NDFEB_DENSITY = 7500.0          # kg/m3
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- magnetisation
def proton_density_water(temp_c: float = 37.0) -> float:
    """Protons per m3 in water (density 993.3 kg/m3 at 37 C, 998.2 at 20 C; linear between)."""
    rho = 998.2 + (993.3 - 998.2) * (temp_c - 20.0) / 17.0
    return 2.0 * rho / 0.01801528 * NA


def m0_per_tesla(temp_k: float = 310.15, n_h: float | None = None) -> float:
    """Curie-law equilibrium magnetisation per tesla, A/m/T: n g^2 hbar^2 I(I+1) / (3 k T), I = 1/2."""
    if n_h is None:
        n_h = proton_density_water(temp_k - 273.15)
    return n_h * GAMMA**2 * HBAR**2 * 0.75 / (3.0 * KB * temp_k)


# --------------------------------------------------------------------------- tissues
# pd: visible proton density relative to water (E, see memo); t2 in s (field independent to first order);
# t1 = A * f^B (Bottomley 1984 fit as quoted by O'Reilly & Webb 2021) or constant; d in m2/s.
TISSUES = {
    "muscle": dict(pd=0.80, t1_ab=(0.000455, 0.4203), t2=0.039, d=1.5e-9, sigma=0.55),
    "fat":    dict(pd=0.90, t1_ab=(0.0113, 0.1743), t2=0.090, d=1.0e-11, sigma=0.03),
    "marrow": dict(pd=0.90, t1_ab=(0.0113, 0.1743), t2=0.090, d=1.0e-11, sigma=0.03),
    "skin":   dict(pd=0.65, t1_ab=(0.000455, 0.4203), t2=0.025, d=1.0e-9, sigma=0.20),
    "blood":  dict(pd=0.85, t1_ab=(0.00362, 0.3082), t2=0.180, d=2.2e-9, sigma=0.80),
    "water":  dict(pd=1.00, t1_ab=None, t1=3.0, t2=2.0, d=3.0e-9, sigma=0.0),
}


def tissue_t1(name: str, b0: float) -> float:
    t = TISSUES[name]
    if t.get("t1_ab") is None:
        return t["t1"]
    a, b = t["t1_ab"]
    return a * (GAMMA_BAR * b0) ** b


# --------------------------------------------------------------------------- loop fields
def loop_fields(xyz: np.ndarray, a: float, centre, current: float = 1.0, want_a: bool = False):
    """B (N,3) [T] and optionally A (N,3) [T m] of a circular filament loop (axis +z).

    Exact elliptic-integral expressions (Smythe / Jackson); series for the vector potential
    near the axis where the closed form cancels.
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


# --------------------------------------------------------------------------- conductors
def wire_skin_prox(d_wire: float, f: float, rho: float = RHO_CU):
    """Exact round-wire AC resistance per metre and proximity factor D.

    R' = Re[k rho/(2 pi a) J0(ka)/J1(ka)], k = (1-j)/delta.
    Loss per metre in a uniform transverse field of peak amplitude H0: P' = 2 pi rho H0^2 D,
    D = -Re[ka J1(ka)/J0(ka)]  (-> a/delta at high frequency, (a/delta)^4/4 at low frequency).
    """
    a = 0.5 * d_wire
    delta = math.sqrt(rho / (math.pi * f * MU0))
    z = (1 - 1j) * a / delta
    j0 = special.jve(0, z)
    j1 = special.jve(1, z)
    r_ac = ((1 - 1j) / delta * rho / (2 * math.pi * a) * j0 / j1).real
    d_fac = -(z * j1 / j0).real
    return r_ac, d_fac, delta


@dataclass
class Coil:
    """Planar coil made of circular turns (x0, y0, z0, radius, sign), all with axis +z.

    wire: ("solid", d) or ("litz", n_strands, d_strand, d_bundle).
    shield_z: z of a perfect-conductor RF shield plane behind the coil (image currents), or None.
    """
    turns: list
    wire: tuple = ("solid", 1.0e-3)
    shield_z: float | None = None
    name: str = "coil"
    _cache: dict = field(default_factory=dict, repr=False)

    # ---- geometry helpers
    def loops(self, images: bool = True):
        out = [tuple(t) for t in self.turns]
        if images and self.shield_z is not None:
            out += [(x, y, 2 * self.shield_z - z, a, -s) for (x, y, z, a, s) in self.turns]
        return out

    def b1(self, xyz):
        b = np.zeros((len(xyz), 3))
        for (x, y, z, a, s) in self.loops():
            b += s * loop_fields(xyz, a, (x, y, z))
        return b

    def a_vec(self, xyz):
        av = np.zeros((len(xyz), 3))
        for (x, y, z, a, s) in self.loops():
            av += s * loop_fields(xyz, a, (x, y, z), want_a=True)[1]
        return av

    def _wire_radius(self):
        return 0.5 * (self.wire[1] if self.wire[0] == "solid" else self.wire[3])

    @staticmethod
    def _loop_points(x, y, z, a, n=48):
        ph = (np.arange(n) + 0.5) * 2 * np.pi / n
        pts = np.stack([x + a * np.cos(ph), y + a * np.sin(ph), np.full(n, z)], axis=1)
        tan = np.stack([-np.sin(ph), np.cos(ph), np.zeros(n)], axis=1)
        return pts, tan

    def inductance(self) -> float:
        """L = sum of self terms mu0 a (ln(8a/rw) - 2) plus numerically integrated mutuals (incl. images)."""
        if "L" in self._cache:
            return self._cache["L"]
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
    def r_conductor(self, f: float):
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
        for i, (xi, yi, zi, ai, si) in enumerate(self.turns):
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
        return r_skin, r_prox

    def r_shield(self, f: float, rho_shield: float = RHO_CU) -> float:
        """Loss in the shield plane: R = Rs * integral |2 H_tan / I|^2 dS (thick good conductor)."""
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
            for (x, y, z, a, s) in self.turns:
                hh += s * loop_fields(pts, a, (x, y, z)) / MU0
            self._cache[key] = float(np.sum(4.0 * (hh[:, 0] ** 2 + hh[:, 1] ** 2)) * step * step)
        rs = math.sqrt(math.pi * f * MU0 * rho_shield)
        return rs * self._cache[key]

    def body_integral(self, z_skin: float = 0.0, n: int = 110, beta: float = 5.0) -> float:
        """integral over the half space z > z_skin of |A/I|^2 dV  [T^2 m^5 / A^2].

        R_body = sigma w^2 * integral.  Exact for planar coils parallel to a uniform half space in
        the quasi-static limit: A is tangential, so no charge builds up on the surface and E = -dA/dt.
        One quadrant of a sinh-stretched grid (the coil must be mirror symmetric in x and y) out to
        30 coil sizes, plus the analytic dipole tail (mu0 m / 4 pi)^2 * 4 pi / (3 R) beyond it.
        """
        key = ("body", round(z_skin, 6), n, beta)
        if key in self._cache:
            return self._cache[key]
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
        return integral

    def sar_10g_factor(self, z_skin: float = 0.0, step: float = 0.5e-3):
        """Largest 10 g cube average and point maximum of |A/I|^2 in tissue  [T^2 m^2 / A^2].

        Local SAR (time average) = sigma w^2 |A/I|^2 I_pk^2 duty / (2 rho_tissue).
        """
        key = ("sar", round(z_skin, 6), step)
        if key in self._cache:
            return self._cache[key]
        rmax = max(max(abs(t[0]), abs(t[1])) + t[3] for t in self.turns)
        ext = rmax + 12e-3
        ax = np.arange(-ext + step / 2, ext, step)
        az = z_skin + (np.arange(int(round(30e-3 / step))) + 0.5) * step
        gx, gy, gz = np.meshgrid(ax, ax, az, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        a2 = np.sum(self.a_vec(pts) ** 2, axis=1).reshape(gx.shape)
        side = (0.010 / 1050.0) ** (1.0 / 3.0)              # 10 g cube of tissue at 1050 kg/m3: 21.2 mm
        nn = max(1, int(round(side / step)))
        avg = ndimage.uniform_filter(a2, size=nn, mode="constant")
        res = (float(avg.max()), float(a2.max()))
        self._cache[key] = res
        return res

    def resistances(self, f: float, sigma_body: float = 0.55, z_skin: float = 0.0,
                    q_cap: float = 2000.0, r_lead: float = 0.010) -> dict:
        """Series resistances at frequency f.  R_circ = w L / q_cap (tuning-capacitor loss) + r_lead
        (joints and leads); both are engineering estimates and count as 300 K loss."""
        r_skin, r_prox = self.r_conductor(f)
        r_sh = self.r_shield(f)
        w = 2 * np.pi * f
        r_body = sigma_body * w * w * self.body_integral(z_skin)
        ind = self.inductance()
        r_circ = w * ind / q_cap + r_lead
        r_tot = r_skin + r_prox + r_sh + r_circ + r_body
        return dict(f=f, R_skin=r_skin, R_prox=r_prox, R_shield=r_sh, R_circ=r_circ, R_body=r_body, R_total=r_tot,
                    L=ind, Q=w * ind / r_tot, Q_unloaded=w * ind / (r_tot - r_body))


def spiral_coil(r_in, r_out, n_turns, z0, wire=("solid", 1.0e-3), shield_z=None, x0=0.0, sign=1.0, name="spiral"):
    radii = np.linspace(r_in, r_out, n_turns) if n_turns > 1 else np.array([0.5 * (r_in + r_out)])
    return Coil([(x0, 0.0, z0, float(r), sign) for r in radii], wire, shield_z, name)


def figure8_coil(r_in, r_out, n_turns, z0, gap=1.0e-3, wire=("solid", 1.0e-3), shield_z=None, name="figure8"):
    """Two counter-wound spiral lobes side by side along x; B1 on the central axis is along x."""
    c = r_out + 0.5 * gap
    radii = np.linspace(r_in, r_out, n_turns) if n_turns > 1 else np.array([0.5 * (r_in + r_out)])
    turns = [(-c, 0.0, z0, float(r), +1.0) for r in radii] + [(+c, 0.0, z0, float(r), -1.0) for r in radii]
    return Coil(turns, wire, shield_z, name)


# --------------------------------------------------------------------------- CPMG response
def _q_mul(q2, q1):
    """Quaternion product q2*q1 (apply q1 first), arrays (..., 4) as (w, x, y, z)."""
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    return np.stack([w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
                     w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
                     w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
                     w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1], axis=-1)


def _q_axis(angle, ax):
    h = 0.5 * angle
    return np.concatenate([np.cos(h)[..., None], np.sin(h)[..., None] * ax], axis=-1)


def _q_rot(q, v):
    """Rotate vector v (...,3) by unit quaternion q (...,4)."""
    w = q[..., :1]
    u = q[..., 1:]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def cpmg_asymptote(delta, s, ratio90: float = 0.5, n_phi: int = 48):
    """Asymptotic CPMG echo magnetisation for rectangular pulses in inhomogeneous B0 and B1.

    delta = (w0 - w_rf) / w1_nom, s = w1 / w1_nom (arrays of equal shape), w1_nom * t180 = pi,
    t90 = ratio90 * t180, excitation about x, refocusing about y, Hurlimann timing correction
    (first free interval shortened by 2 t90 / pi).  The magnetisation locks to the axis n of the
    refocusing cycle: m_echo = n (n . m_start); the result is averaged over the fast phase
    phi = (w0 - w_rf)(TE - t180)/2, which is uniform for TE >> t180.

    Returns complex transverse magnetisation (m_x + i m_y per unit M0; the echo is along -y) and
    <n_z^2 * (-m_y)>, used for the signal-weighted T1/T2 mixing of the echo-train decay.
    """
    delta = np.asarray(delta, float)
    s = np.asarray(s, float)
    shp = delta.shape
    d = delta.ravel()[:, None]
    sv = s.ravel()[:, None]
    phi = ((np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi)[None, :]
    om = np.sqrt(sv**2 + d**2) + 1e-300                 # effective field / w1_nom
    zero = np.zeros_like(om)
    # excitation about x:  axis (s, 0, delta)/om, angle om * pi * ratio90
    q_exc = _q_axis(om * np.pi * ratio90, np.stack([sv / om, zero, d / om], axis=-1))
    zax = np.stack([zero, zero, np.ones_like(om)], axis=-1)
    q_corr = _q_axis(-d * 2.0 * ratio90 * np.ones_like(om), zax)      # -delta * w1 * 2 t90/pi = -2 delta ratio90
    m0 = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q_exc.shape[:-1] + (3,))
    m_start = _q_rot(q_corr, _q_rot(q_exc, m0))                       # (N,1,3)
    # refocusing cycle: free(phi) - pulse about y - free(phi)
    q_p = _q_axis(om * np.pi, np.stack([zero, sv / om, d / om], axis=-1))   # (N,1,4)
    n_pts, n_p = d.shape[0], phi.shape[1]
    zax_f = np.zeros((n_pts, n_p, 3))
    zax_f[..., 2] = 1.0
    q_f = _q_axis(np.broadcast_to(phi, (n_pts, n_p)), zax_f)          # (N,P,4)
    q_c = _q_mul(q_f, _q_mul(np.broadcast_to(q_p, q_f.shape), q_f))
    u = q_c[..., 1:]
    nrm = np.linalg.norm(u, axis=-1, keepdims=True)
    n = u / np.maximum(nrm, 1e-300)
    proj = np.sum(n * m_start, axis=-1, keepdims=True)
    m_e = n * proj                                                    # (N,P,3)
    mxy = (m_e[..., 0] + 1j * m_e[..., 1]).mean(axis=1)
    nz2 = (n[..., 2] ** 2 * (-m_e[..., 1])).mean(axis=1)      # weighted by the in-phase (-y) echo component
    return mxy.reshape(shp), nz2.reshape(shp)


_TABLE = {}


def cpmg_table(ratio90: float = 0.5, dmax: float = 10.0, nd: int = 801, smax: float = 4.0, ns: int = 161):
    """Tabulated asymptotic response on a (delta, s) grid; cached in memory and on disk."""
    key = (ratio90, dmax, nd, smax, ns)
    if key in _TABLE:
        return _TABLE[key]
    path = os.path.join(HERE, "out", f"cpmg_table_r{ratio90:.2f}.npz")
    if os.path.exists(path):
        z = np.load(path)
        if z["meta"].tolist() == [ratio90, dmax, nd, smax, ns]:
            _TABLE[key] = (z["d"], z["s"], z["m"], z["nz2"])
            return _TABLE[key]
    d = np.linspace(-dmax, dmax, nd)
    s = np.linspace(0.0, smax, ns)
    dd, ss = np.meshgrid(d, s, indexing="ij")
    m, nz2 = cpmg_asymptote(dd, ss, ratio90)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, d=d, s=s, m=m, nz2=nz2, meta=np.array([ratio90, dmax, nd, smax, ns]))
    _TABLE[key] = (d, s, m, nz2)
    return _TABLE[key]


def table_lookup(delta, s, ratio90: float = 0.5):
    d, sg, m, nz2 = cpmg_table(ratio90)
    ci = (np.asarray(delta) - d[0]) / (d[1] - d[0])
    cj = np.asarray(s) / (sg[1] - sg[0])
    inside = (ci >= 0) & (ci <= len(d) - 1) & (cj <= len(sg) - 1)
    coords = np.stack([np.clip(ci, 0, len(d) - 1), np.clip(cj, 0, len(sg) - 1)])
    re = ndimage.map_coordinates(m.real, coords, order=1)
    im = ndimage.map_coordinates(m.imag, coords, order=1)
    n2 = ndimage.map_coordinates(nz2, coords, order=1)
    return np.where(inside, re + 1j * im, 0.0), np.where(inside, n2, 0.0)


# --------------------------------------------------------------------------- probe model
@dataclass
class Limits:
    p_peak: float = 100.0        # W, RF peak power available at the coil
    p_avg: float = 3.0           # W, average RF power into the coil (heating of a skin-contact probe)
    t_pre: float = 75.0          # K, preamplifier noise temperature (NF 1 dB)
    t_coil: float = 300.0        # K
    t_body: float = 310.0        # K
    n_tau: float = 20.0          # ring-down time constants needed before acquisition
    k_damp: float = 1.0          # active damping factor on Q during ring-down (1 = passive)
    t_fix: float = 10e-6         # s, T/R switch and preamplifier recovery
    te_min: float = 60e-6        # s, lower bound on echo spacing
    eta_diff: float = 1.0        # multiplier on the direct-echo diffusion rate
    n_slices_max: int = 8        # interleaved slices per repetition
    slice_pitch: float = 1.3     # slice spacing in units of slice FWHM
    ratio90: float = 0.5         # t90 / t180 (same amplitude)


def make_grid(depth: float, half_xy: float = 18e-3, dxy: float = 1.5e-3, zspan: float = 6e-3, dz: float = 0.25e-3,
              quadrant: bool = True):
    """Cell-centred lateral grid (optionally one quadrant, weight 4) and a z line through the target depth."""
    if quadrant:
        ax = np.arange(dxy / 2, half_xy, dxy)
        wq = 4.0
    else:
        ax = np.arange(-half_xy + dxy / 2, half_xy, dxy)
        wq = 1.0
    z0 = max(0.1e-3, depth - zspan)
    nz = int(round((depth + zspan - z0) / dz)) + 1
    z = z0 + np.arange(nz) * dz
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    cols = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return dict(cols=cols, z=z, area=dxy * dxy * wq, dz=dz)


@dataclass
class Probe:
    """A magnet (callable b0(xyz)->(N,3) tesla) plus a transmit/receive coil."""
    b0_func: object
    coil: Coil
    name: str = "probe"

    def fields(self, depth: float, grid: dict):
        cols, z = grid["cols"], grid["z"]
        nc, nz = len(cols), len(z)
        pts = np.concatenate([np.repeat(cols, nz, axis=0), np.tile(z, nc)[:, None]], axis=1)
        b0 = self.b0_func(pts)
        b0m = np.linalg.norm(b0, axis=1)
        b1 = self.coil.b1(pts)
        bhat = b0 / b0m[:, None]
        b1p = np.linalg.norm(b1 - np.sum(b1 * bhat, axis=1, keepdims=True) * bhat, axis=1)
        # on-axis reference values and a fine on-axis line (for slice thickness)
        zl = np.stack([np.zeros(3), np.zeros(3), depth + np.array([-0.05e-3, 0.0, 0.05e-3])], axis=1)
        b0l = np.linalg.norm(self.b0_func(zl), axis=1)
        b0v = self.b0_func(zl[1:2])[0]
        b1c = self.coil.b1(zl[1:2])[0]
        bh = b0v / np.linalg.norm(b0v)
        b1p_c = float(np.linalg.norm(b1c - np.dot(b1c, bh) * bh))
        zz = depth + np.linspace(-8e-3, 8e-3, 1601)
        zz = zz[zz > 0.05e-3]
        pl = np.stack([np.zeros_like(zz), np.zeros_like(zz), zz], axis=1)
        b0a = self.b0_func(pl)
        b0am = np.linalg.norm(b0a, axis=1)
        b1a = self.coil.b1(pl)
        bha = b0a / b0am[:, None]
        b1pa = np.linalg.norm(b1a - np.sum(b1a * bha, axis=1, keepdims=True) * bha, axis=1)
        return dict(b0=b0m.reshape(nc, nz), b1p=b1p.reshape(nc, nz), b0_c=float(b0l[1]),
                    g_c=float((b0l[2] - b0l[0]) / 0.1e-3), b1p_c=b1p_c, b1_c=float(np.linalg.norm(b1c)),
                    axis_z=zz, axis_b0=b0am, axis_b1p=b1pa)

    @staticmethod
    def _subsample(df, sr, w, f_max, df_sub, n_cap=3000):
        f0, f1 = df[:, :-1], df[:, 1:]
        inband = (np.minimum(f0, f1) < f_max) & (np.maximum(f0, f1) > -f_max)
        ii, jj = np.nonzero(inband)
        if len(ii) == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        span = np.abs(f1[ii, jj] - f0[ii, jj])
        nsub = int(min(n_cap, max(1, math.ceil(float(span.max()) / df_sub))))
        while nsub * len(ii) > 6_000_000 and nsub > 1:
            nsub = max(1, nsub // 2)
        t = (np.arange(nsub) + 0.5) / nsub
        fs = f0[ii, jj][:, None] + (f1[ii, jj] - f0[ii, jj])[:, None] * t
        ss = sr[ii, jj][:, None] + (sr[ii, jj + 1] - sr[ii, jj])[:, None] * t
        ws = (w[ii, jj][:, None] + (w[ii, jj + 1] - w[ii, jj])[:, None] * t) / nsub
        keep = np.abs(fs) < f_max
        return fs[keep], ss[keep], ws[keep]

    def echo(self, fld: dict, grid: dict, depth: float, t180: float, lim: Limits, window=None, n_t: int = 192):
        """Asymptotic echo of a CPMG train with rectangular pulses, integrated over the 3D fields.

        Returns the echo time axis, complex echo per unit (w0 M0) [T m^3 / A -> EMF = w0 M0 * s],
        the slice FWHM on axis and the signal-weighted <n_z^2>.
        window = (half_thickness, radius) restricts the counted region to |z-depth| <= half_thickness,
        rho <= radius (None counts everything on the grid).
        """
        cols, z = grid["cols"], grid["z"]
        f_rf = GAMMA_BAR * fld["b0_c"]
        df = GAMMA_BAR * fld["b0"] - f_rf
        sr = fld["b1p"] / fld["b1p_c"]
        w = fld["b1p"] * grid["area"] * grid["dz"]
        if window is not None:
            hz, rr = window
            mask = (np.abs(z[None, :] - depth) <= hz + 1e-12) & (np.hypot(cols[:, 0], cols[:, 1])[:, None] <= rr)
            w = w * mask
        f1 = 1.0 / (2.0 * t180)                     # w1_nom / 2 pi
        f_max = 9.5 * f1
        t_max = 12.0 * t180
        while True:
            dfb = 1.0 / (8.0 * t_max)
            nb = int(round(2 * f_max / dfb))
            kk = int(t_max * f_max)
            k = np.arange(-kk, kk + 1)
            t = k / (2.0 * f_max)
            fs, ss, ws = self._subsample(df, sr, w, f_max, dfb)
            if len(fs) == 0:
                return dict(t=t, s=np.zeros(len(t), complex), nz2=0.0, fwhm=float("nan"), f_rf=f_rf)
            mxy, nz2 = table_lookup(fs / f1, ss, lim.ratio90)
            ib = np.clip(((fs + f_max) / dfb).astype(int), 0, nb - 1)
            spec = (np.bincount(ib, weights=ws * mxy.real, minlength=nb)
                    + 1j * np.bincount(ib, weights=ws * mxy.imag, minlength=nb))
            # s(t_k) = sum_b S_b exp(2 pi i f_b t_k), f_b = -f_max + (b + 1/2) dfb, t_k = k / (2 f_max)
            full = np.fft.ifft(spec) * nb
            sig = ((-1.0) ** k) * np.exp(1j * np.pi * k / nb) * full[k % nb]
            p = np.abs(sig) ** 2
            ne = max(1, len(t) // 8)
            if (p[:ne].sum() + p[-ne:].sum()) < 0.03 * p.sum() or t_max >= 3.0e-3:
                break
            t_max = min(3.0e-3, 4.0 * t_max)
        tot = float(np.sum(ws * (-mxy.imag)))
        nz2_w = float(np.clip(np.sum(ws * nz2) / max(tot, 1e-300), 0.0, 1.0))
        return dict(t=t, s=sig, nz2=nz2_w, fwhm=self.slice_fwhm(fld, depth, t180, lim), f_rf=f_rf)

    @staticmethod
    def slice_fwhm(fld: dict, depth: float, t180: float, lim: Limits) -> float:
        """Full width at half maximum of the on-axis signal density along z (m)."""
        zz, b0m, b1p = fld["axis_z"], fld["axis_b0"], fld["axis_b1p"]
        f1 = 1.0 / (2.0 * t180)
        zf = np.linspace(zz[0], zz[-1], 40001)
        dfr = GAMMA_BAR * (np.interp(zf, zz, b0m) - fld["b0_c"])
        srf = np.interp(zf, zz, b1p) / fld["b1p_c"]
        mxy, _ = table_lookup(dfr / f1, srf, lim.ratio90)
        dens = np.abs(mxy) * srf
        icf = int(np.argmin(np.abs(zf - depth)))
        thr = 0.5 * dens[max(0, icf - 5): icf + 6].max()
        above = dens >= thr
        lo = icf
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = icf
        while hi < len(zf) - 1 and above[hi + 1]:
            hi += 1
        return float(zf[hi] - zf[lo])


def noise_density(res: dict, lim: Limits) -> float:
    """One-sided voltage noise power density of the coil circuit, V^2/Hz, preamplifier included."""
    r_loss = res["R_total"] - res["R_body"]
    return 4 * KB * (lim.t_coil * r_loss + lim.t_body * res["R_body"] + lim.t_pre * res["R_total"])


def sequence_optimum(probe: Probe, depth: float, tissue: str = "muscle", lim: Limits | None = None, grid: dict | None = None,
                     window=(1.0e-3, 7.5e-3), t180_list=None, body_sigma: float = 0.55, temp_k: float = 310.15,
                     full_output: bool = False) -> dict:
    """Best CPMG protocol (pulse length, acquisition window, train, repetition, interleaved slices)
    for SNR per square-root second from the target window, under peak and average RF power limits.
    """
    lim = lim or Limits()
    if grid is None:
        if window is None:
            grid = make_grid(depth)
        else:                                            # integrate only over the target window
            grid = make_grid(depth, half_xy=window[1] + 0.5e-3, dxy=1.0e-3, zspan=window[0] + 0.125e-3, dz=0.125e-3)
    fld = probe.fields(depth, grid)
    b0c, gc, b1pc = fld["b0_c"], fld["g_c"], fld["b1p_c"]
    f0 = GAMMA_BAR * b0c
    w0 = 2 * np.pi * f0
    res = probe.coil.resistances(f0, body_sigma)
    n0 = noise_density(res, lim)
    tis = TISSUES[tissue]
    t1 = tissue_t1(tissue, b0c)
    t2 = tis["t2"]
    emf_scale = w0 * m0_per_tesla(temp_k) * tis["pd"] * b0c          # V per (T m^3 / A)
    q0 = res["Q"]
    tau_ring = 2.0 * (q0 / lim.k_damp) / w0
    t_dead = lim.t_fix + lim.n_tau * tau_ring
    if t180_list is None:
        t180_list = np.geomspace(6e-6, 600e-6, 14)
    best = None
    rows = []
    for t180 in t180_list:
        if t180 < 3.0 * q0 / w0:                        # coil cannot follow a shorter pulse
            continue
        i_pk = 2 * np.pi / (GAMMA * b1pc * t180)
        p_pk = 0.5 * i_pk**2 * res["R_total"]
        if p_pk > lim.p_peak:
            continue
        e = probe.echo(fld, grid, depth, t180, lim, window)
        t, sg = e["t"], e["s"] * emf_scale
        dt = t[1] - t[0]
        p = np.abs(sg) ** 2
        mid = len(t) // 2
        fw = e["fwhm"]
        e180 = p_pk * t180                               # RF energy per refocusing pulse
        for mult in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 11.0, 18.0, 30.0, 50.0, 90.0, 160.0):
            half = int(round(0.5 * mult * t180 / dt))
            if half < 1 or half > mid:
                continue
            t_acq = 2 * half * dt
            en = float(p[mid - half: mid + half + 1].sum() * dt)
            snr_echo = math.sqrt(en / n0)
            te = max(lim.te_min, t180 + 2 * t_dead + t_acq)
            r2 = (1 - e["nz2"]) / t2 + e["nz2"] / t1 + lim.eta_diff * (GAMMA * gc * te) ** 2 * tis["d"] / 12.0
            q = math.exp(-2 * te * r2)
            for x_train in (0.6, 1.0, 1.5, 2.2):
                n_e = max(1, int(round(x_train / (r2 * te))))
                snr_train = snr_echo * math.sqrt(q * (1 - q**n_e) / (1 - q))
                t_train = n_e * te
                n_tile = 1 if (window is None or not np.isfinite(fw) or fw <= 0) else max(1, int(2 * window[0] / (lim.slice_pitch * fw)))
                for x_rec in (0.4, 0.7, 1.0, 1.26, 1.8, 2.5):
                    tr = t_train + x_rec * t1
                    rec = 1 - math.exp(-x_rec)
                    n_max = min(lim.n_slices_max, n_tile, max(1, int(tr / t_train)))
                    n_pow = int(lim.p_avg * tr / (n_e * e180))
                    if n_pow < 1:
                        # power limited even for one slice: stretch the repetition time
                        tr_p = n_e * e180 / lim.p_avg
                        rec = 1 - math.exp(-(tr_p - t_train) / t1)
                        tr = tr_p
                        n_sl = 1
                    else:
                        n_sl = min(n_max, n_pow)
                    val = snr_train * rec * math.sqrt(n_sl) / math.sqrt(tr)
                    row = dict(snr_rt_s=val, t180=t180, t_acq=t_acq, te=te, n_echo=n_e, tr=tr, n_slices=n_sl,
                               snr_echo=snr_echo, snr_train=snr_train, p_peak=p_pk, i_peak=i_pk,
                               p_avg=n_sl * n_e * e180 / tr, r2eff=r2, slice_fwhm=fw, nz2=e["nz2"])
                    if full_output:
                        rows.append(row)
                    if best is None or val > best["snr_rt_s"]:
                        best = row
    out = dict(name=probe.name, depth=depth, tissue=tissue, b0=b0c, f0=f0, grad=gc, b1p_per_a=b1pc,
               t1=t1, t2=t2, t_dead=t_dead, noise_v_rthz=math.sqrt(n0), **{k: res[k] for k in res})
    if best is None:
        out.update(snr_rt_s=0.0, feasible=False)
    else:
        out.update(best)
        out["feasible"] = True
    if full_output:
        out["rows"] = rows
    return out


def dump_json(path: str, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=conv)


# --------------------------------------------------------------------------- brute-force Bloch (validation)
def _rodrigues(m, ax, ang):
    """Rotate vectors m (N,3) about unit axes ax (N,3) by angles ang (N,)."""
    c = np.cos(ang)[:, None]
    s = np.sin(ang)[:, None]
    return m * c + np.cross(ax, m) * s + ax * np.sum(ax * m, axis=1, keepdims=True) * (1 - c)


def bloch_cpmg(delta, s, n_echo: int, te_t180: float = 8.0, ratio90: float = 0.5, r1: float = 0.0, r2: float = 0.0):
    """Explicit hard-pulse CPMG: 90x - [180y]n with finite rectangular pulses, isochromats (delta, s).

    Time unit is t180 (w1_nom t180 = pi).  r1, r2: relaxation rates per t180 applied in the free
    intervals.  Returns complex transverse magnetisation at each echo centre, shape (n_echo, N).
    """
    d = np.asarray(delta, float).ravel() * np.pi
    w1 = np.asarray(s, float).ravel() * np.pi
    n = d.size
    om = np.sqrt(w1**2 + d**2) + 1e-300
    zax = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    m = zax.copy()
    m = _rodrigues(m, np.stack([w1 / om, 0 * om, d / om], axis=1), om * ratio90)
    half = 0.5 * (te_t180 - 1.0)

    def free(mm, t):
        mm = _rodrigues(mm, zax, d * t)
        if r1 or r2:
            e2, e1 = math.exp(-r2 * t), math.exp(-r1 * t)
            mm = mm * np.array([e2, e2, e1]) + np.array([0.0, 0.0, 1.0 - e1])
        return mm

    m = free(m, half - 2.0 * ratio90 / np.pi)
    ax180 = np.stack([0 * om, w1 / om, d / om], axis=1)
    out = np.zeros((n_echo, n), complex)
    for k in range(n_echo):
        m = _rodrigues(m, ax180, om)
        m = free(m, half)
        out[k] = m[:, 0] + 1j * m[:, 1]
        m = free(m, half)
    return out
