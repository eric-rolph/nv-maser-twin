"""Shared physics for the receive-architecture design-basis studies.

Everything here is small, closed-form or a short quadrature, and each solver
has a validation function that the study scripts call and report.

Conventions
-----------
* SI units. Currents and EMFs are peak amplitudes; noise is a one-sided power
  spectral density (V^2/Hz) unless stated.
* A "source temperature" is the temperature T for which 4 k T R_series equals
  the series-EMF noise density of the tuned coil loop.
* All added noise is referred to that series EMF, so
  SNR ~ emf / sqrt(4 k (T_source R_source) + added terms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ellipe, ellipk, jv

KB = 1.380649e-23
MU0 = 4e-7 * math.pi
HBAR = 1.054571817e-34
HPLANCK = 6.62607015e-34
GAMMA_P = 2 * math.pi * 42.577478518e6  # proton, rad/s/T
GAMMA_E_HZ = 28.024951e9  # free-electron g=2.0023, Hz/T
T0 = 290.0

# Copper: linear resistivity model. rho(293 K)=1.678e-8 Ohm m, alpha=0.00404/K.
# It reproduces the tabulated pure-copper values 1.046e-8 (200 K) and
# 0.215e-8 (80 K) to within 3 %; do not use below ~70 K or for RRR-limited wire.
RHO_CU_293 = 1.678e-8
ALPHA_CU = 0.00404
N_H_WATER_310 = 6.64e28  # protons per m^3 in water at 37 C


# ----------------------------------------------------------------- basics
def rho_cu(temp_k: float) -> float:
    return RHO_CU_293 * (1.0 + ALPHA_CU * (temp_k - 293.15))


def skin_depth(freq_hz: float, rho: float) -> float:
    return math.sqrt(rho / (math.pi * freq_hz * MU0))


def larmor_hz(b0_t: float) -> float:
    return GAMMA_P * b0_t / (2 * math.pi)


def m0_water(b0_t: float, temp_k: float = 310.0, n_h: float = N_H_WATER_310) -> float:
    """Equilibrium proton magnetisation (A/m): n gamma^2 hbar^2 B0 / (4 k T)."""
    return n_h * GAMMA_P**2 * HBAR**2 * b0_t / (4 * KB * temp_k)


def nf_db_to_temp(nf_db: float) -> float:
    return T0 * (10 ** (nf_db / 10) - 1)


def temp_to_nf_db(t_k: float) -> float:
    return 10 * math.log10(1 + t_k / T0)


def loss_db_noise(loss_db: float, phys_temp_k: float) -> tuple[float, float]:
    """Matched attenuator: (linear loss factor L>=1, input-referred noise temp)."""
    lin = 10 ** (loss_db / 10)
    return lin, (lin - 1) * phys_temp_k


# ------------------------------------------------------------ loop fields
def loop_aphi(a: float, rho, z):
    """Vector potential A_phi per ampere of a filamentary loop (radius a)."""
    rho = np.asarray(rho, dtype=float)
    z = np.asarray(z, dtype=float)
    rho_s = np.maximum(rho, 1e-12)
    k2 = 4 * a * rho_s / ((a + rho_s) ** 2 + z**2)
    k2 = np.clip(k2, 0.0, 1 - 1e-14)
    k = np.sqrt(k2)
    out = MU0 / (math.pi * k) * np.sqrt(a / rho_s) * ((1 - k2 / 2) * ellipk(k2) - ellipe(k2))
    return np.where(rho < 1e-12, 0.0, out)


def loop_b(a: float, rho, z):
    """(B_rho, B_z) per ampere of a filamentary loop of radius a at (rho, z)."""
    rho = np.asarray(rho, dtype=float)
    z = np.asarray(z, dtype=float)
    rho_s = np.maximum(np.abs(rho), 1e-12)
    d2 = (a + rho_s) ** 2 + z**2
    k2 = np.clip(4 * a * rho_s / d2, 0.0, 1 - 1e-14)
    kk, ee = ellipk(k2), ellipe(k2)
    den = (a - rho_s) ** 2 + z**2
    pref = MU0 / (2 * math.pi * np.sqrt(d2))
    bz = pref * (kk + (a**2 - rho_s**2 - z**2) / den * ee)
    brho = pref * z / rho_s * (-kk + (a**2 + rho_s**2 + z**2) / den * ee)
    brho = np.where(np.abs(rho) < 1e-12, 0.0, brho)
    return brho, bz


def mutual_inductance(a: float, b: float, d: float) -> float:
    """Mutual inductance of two coaxial filamentary loops (Maxwell)."""
    return float(2 * math.pi * b * loop_aphi(a, b, d))


def self_inductance_loop(a: float, wire_radius: float) -> float:
    """Round-wire loop at high frequency (no internal inductance)."""
    return MU0 * a * (math.log(8 * a / wire_radius) - 2.0)


# ---------------------------------------------------------------- the coil
@dataclass
class Conductor:
    """Conductor model. kind: 'solid' (round wire), 'pcb' (strip), 'litz'."""

    kind: str = "solid"
    diameter: float = 1.0e-3  # round wire or litz bundle diameter (m)
    width: float = 1.5e-3  # pcb trace width (m)
    thickness: float = 70e-6  # pcb copper thickness (m)
    n_strands: int = 420  # litz
    strand_d: float = 32e-6  # litz strand diameter (AWG 48)
    edge_factor: float = 1.4  # pcb lateral current crowding (engineering value)


@dataclass
class Coil:
    """Multi-turn circular coil made of coaxial loops.

    `zs` are the set-back distances of each turn behind the coil front face
    (0 = front layer, nearest to the subject). Default: single layer.
    """

    radii: list[float]
    conductor: Conductor = field(default_factory=Conductor)
    zs: list[float] | None = None
    temp_k: float = 300.0
    cap_q: float = 3000.0  # tuning-capacitor Q (ESR at ambient temperature)
    cap_temp_k: float = 300.0

    @property
    def n_turns(self) -> int:
        return len(self.radii)

    @property
    def z_list(self) -> list[float]:
        return list(self.zs) if self.zs is not None else [0.0] * len(self.radii)

    def wire_radius(self) -> float:
        c = self.conductor
        if c.kind == "pcb":
            return 0.25 * (c.width + c.thickness)  # equal-GMD round equivalent
        return c.diameter / 2

    def inductance(self) -> float:
        rw = self.wire_radius()
        zs = self.z_list
        total = 0.0
        for i, ai in enumerate(self.radii):
            total += self_inductance_loop(ai, rw)
            for j, aj in enumerate(self.radii):
                if i != j:
                    total += mutual_inductance(ai, aj, zs[i] - zs[j])
        return total

    def b1_axis(self, depth: float) -> float:
        """|B1|/I on the axis at distance `depth` from the coil front face (T/A)."""
        return float(
            sum(MU0 * a**2 / (2 * (a**2 + (depth + z0) ** 2) ** 1.5) for a, z0 in zip(self.radii, self.z_list))
        )

    def field(self, rho, z):
        """(B_rho, B_z) per ampere at (rho, z), z measured from the front face."""
        br = np.zeros(np.broadcast(rho, z).shape)
        bz = np.zeros_like(br)
        for a, z0 in zip(self.radii, self.z_list):
            r, zz = loop_b(a, rho, np.asarray(z) + z0)
            br, bz = br + r, bz + zz
        return br, bz

    def _h_ext_per_amp(self) -> list[float]:
        """|H| at each turn produced by the other turns (A/m per A)."""
        out = []
        zs = self.z_list
        for i, ai in enumerate(self.radii):
            br = bz = 0.0
            for j, aj in enumerate(self.radii):
                if i != j:
                    r, z = loop_b(aj, ai, zs[i] - zs[j])
                    br, bz = br + float(r), bz + float(z)
            out.append(math.hypot(br, bz) / MU0)
        return out

    def resistance(self, freq_hz: float) -> dict:
        """Series AC resistance, split into skin, proximity and capacitor ESR."""
        c = self.conductor
        rho = rho_cu(self.temp_k)
        delta = skin_depth(freq_hz, rho)
        omega = 2 * math.pi * freq_hz
        h_ext = self._h_ext_per_amp()
        r_skin = r_prox = 0.0
        for a, h in zip(self.radii, h_ext):
            length = 2 * math.pi * a
            if c.kind == "solid":
                r_dc = rho * length / (math.pi * (c.diameter / 2) ** 2)
                r_skin += r_dc * round_wire_skin_factor(c.diameter / 2, delta)
                r_prox += 2 * round_wire_prox_g(c.diameter / 2, delta, rho) * h**2 * length
            elif c.kind == "pcb":
                t_eff = 2 * delta * math.tanh(c.thickness / (2 * delta))
                r_skin += rho * length / (c.width * t_eff) * c.edge_factor
            elif c.kind == "litz":
                n, ds = c.n_strands, c.strand_d
                r_dc = 1.03 * 4 * rho * length / (n * math.pi * ds**2)
                f_int = n**2 * omega**2 * MU0**2 * ds**6 / (512 * rho**2 * c.diameter**2)
                r_skin += r_dc * (1 + f_int)
                # strand-level loss in the field of the other turns
                r_prox += 2 * n * math.pi * omega**2 * MU0**2 * h**2 * ds**4 / (128 * rho) * length
            else:
                raise ValueError(c.kind)
        ind = self.inductance()
        r_cap = omega * ind / self.cap_q
        return {
            "skin": r_skin,
            "proximity": r_prox,
            "capacitor_esr": r_cap,
            "coil": r_skin + r_prox,
            "total": r_skin + r_prox + r_cap,
            "inductance": ind,
            "skin_depth": delta,
        }


def round_wire_skin_factor(radius: float, delta: float) -> float:
    """R_ac/R_dc of an isolated round wire (exact Bessel solution)."""
    ka = (1 - 1j) * radius / delta
    return float(np.real(ka / 2 * jv(0, ka) / jv(1, ka)))


def round_wire_prox_g(radius: float, delta: float, rho: float) -> float:
    """Proximity loss factor G (W/m per (A/m)^2 of peak transverse field).

    P' = G H^2. Exact Bessel solution; limits pi w^2 mu0^2 a^4/(8 rho) (thin)
    and 2 pi a rho/delta (thick) are checked in validate_wire_models().
    """
    ka = (1 - 1j) * radius / delta
    return float(-2 * math.pi * rho * np.real(ka * jv(1, ka) / jv(0, ka)))


def spiral_radii(r_out: float, n_turns: int, pitch: float) -> list[float]:
    return [r_out - i * pitch for i in range(n_turns)]


def layered_coil(r_out: float, turns_per_layer: int, n_layers: int, pitch: float, **kw) -> "Coil":
    """Coil wound as n_layers flat layers of turns_per_layer turns each."""
    radii, zs = [], []
    for layer in range(n_layers):
        radii += spiral_radii(r_out, turns_per_layer, pitch)
        zs += [layer * pitch] * turns_per_layer
    return Coil(radii=radii, zs=zs, **kw)


# ------------------------------------------------------------- body noise
def body_resistance(
    coil: Coil, freq_hz: float, sigma: float = 0.5, liftoff: float = 2e-3, n_grid: int = 420, extent: float = 40.0
) -> float:
    """Series resistance induced by a conducting half-space z >= liftoff.

    Quasi-static (tissue skin depth ~0.5 m at 2 MHz): E_phi = -j w A_phi is
    purely azimuthal for a coil parallel to the surface, so no surface charge.
    R = sigma w^2 Int |A_phi/I|^2 dV, integrated on a geometric grid and closed
    with the analytic dipole tail.
    """
    omega = 2 * math.pi * freq_hz
    a_max = max(coil.radii)
    rho = np.concatenate([[0.0], np.geomspace(a_max * 1e-3, a_max * extent, n_grid)])
    zrel = np.concatenate([[0.0], np.geomspace(a_max * 1e-4, a_max * extent, n_grid)])
    z = liftoff + zrel
    rr, zz = np.meshgrid(rho, z, indexing="ij")
    aphi = np.zeros_like(rr)
    for a, z0 in zip(coil.radii, coil.z_list):
        aphi += loop_aphi(a, rr, zz + z0)
    integrand = aphi**2 * 2 * math.pi * rr
    inner = np.trapezoid(integrand, z, axis=1)
    box = float(np.trapezoid(inner, rho))
    # dipole tail outside the box (rho>rho_max or z>z_max), from the exact
    # dipole half-space integral minus the dipole integral over the same box
    m_per_amp = sum(math.pi * a**2 for a in coil.radii)
    dip = (MU0 * m_per_amp / (4 * math.pi)) ** 2
    a_dip = dip * rr**2 / (rr**2 + zz**2) ** 3 * 2 * math.pi * rr
    box_dip = float(np.trapezoid(np.trapezoid(a_dip, z, axis=1), rho))
    full_dip = dip * math.pi / (2 * liftoff) if liftoff > 0 else float("nan")
    tail = max(full_dip - box_dip, 0.0) if liftoff > 0 else 0.0
    return sigma * omega**2 * (box + tail)


def body_resistance_dipole(m_per_amp: float, freq_hz: float, sigma: float, height: float) -> float:
    """Analytic far limit (height >> coil radius): sigma w^2 mu0^2 m^2/(32 pi h)."""
    omega = 2 * math.pi * freq_hz
    return sigma * omega**2 * MU0**2 * m_per_amp**2 / (32 * math.pi * height)


# ------------------------------------------------------------- pre-amplifier
@dataclass
class VoltagePreamp:
    """High-impedance amplifier across the tuning capacitor.

    en: voltage noise (V/rtHz); in_: current noise (A/rtHz), uncorrelated.
    Referred to the series loop EMF these are en*(R_loop/X) and in_*X, with
    X = w L and R_loop the total series resistance (see s1 proof).
    """

    name: str
    en: float
    in_: float = 0.0

    def series_noise_psd(self, r_loop: float, x_l: float) -> float:
        return (self.en * r_loop / x_l) ** 2 + (self.in_ * x_l) ** 2

    def noise_temp(self, r_loop: float, x_l: float, r_source: float | None = None) -> float:
        r_src = r_loop if r_source is None else r_source
        return self.series_noise_psd(r_loop, x_l) / (4 * KB * r_src)


# ------------------------------------------------------- maser amplifier
def maser_reflection(kappa_e: float, kappa_i: float, kappa_s: float, n_i: float, n_s: float = 0.0) -> dict:
    """One-port (reflection) maser amplifier at resonance.

    Day et al. 2024 Eq. 6-8 (identical to the classical negative-resistance
    result and to Wang et al. 2024 Eq. 2 with kappa = w/Q).
    kappa_s > 0 is the spin emission rate. Stable amplifier: kappa_s < kappa_e+kappa_i.
    n_i, n_s: thermal occupations of the loss bath and of the (inverted) spins.
    Returns power gain and the input-referred added noise in photons.
    """
    stable = kappa_s < kappa_e + kappa_i
    num = kappa_e - kappa_i + kappa_s
    den = kappa_e + kappa_i - kappa_s
    gain = (num / den) ** 2 if stable else float("nan")
    n_add = 4 * kappa_e * (kappa_s * (n_s + 0.5) + kappa_i * (n_i + 0.5)) / num**2
    return {"stable": stable, "gain": gain, "n_added": n_add, "bandwidth_rate": den}


def photons_thermal(temp_k: float, freq_hz: float) -> float:
    x = HPLANCK * freq_hz / (KB * temp_k)
    return 1.0 / math.expm1(x)


def photons_to_temp(n: float, freq_hz: float) -> float:
    """Invert the Bose-Einstein relation (Day et al. convention)."""
    return HPLANCK * freq_hz / (KB * math.log1p(1.0 / n))


def maser_noise_temp_q(q_e: float, q_0: float, q_m: float, t_bath: float, t_spin_abs: float) -> float:
    """Rayleigh-Jeans form of the same result in Q factors."""
    return 4 / q_e * (t_bath / q_0 + t_spin_abs / q_m) / (1 / q_e - 1 / q_0 + 1 / q_m) ** 2


# ---------------------------------------------- parametric up-converter
def upconverter(
    f1: float,
    f2: float,
    r1: float,
    r2: float,
    x2: float,
    r_load: float | None = None,
    t_source: float = 300.0,
    t_diode: float = 300.0,
    r_s1: float = 0.0,
) -> dict:
    """Upper-sideband varactor up-converter driven by a tuned coil (3-frequency
    conversion-matrix model, both loops at resonance).

    V1 = Z11 I1 + S/(j w2) I2 ;  V2 = S/(j w1) I1 + Z22 I2
    x2 = S^2/(w1 w2) is the coupling in Ohm^2 (already including the
    participation of the varactor in each loop).
    r1: source (coil) series resistance; r_s1: extra loss in the signal loop at
    t_diode; r2: loss in the sideband loop at t_diode; r_load: output load.
    Returns transducer gain and noise temperatures referred to the source.
    """
    if r_load is None:  # maximum-gain load
        r_load = r2 + x2 / (r1 + r_s1)
    ra = r1 + r_s1
    den = ra * (r2 + r_load) + x2
    gain = (f2 / f1) * 4 * r1 * r_load * x2 / den**2
    t_r2 = t_diode * (f1 / f2) * r1 * r2 / x2  # exact for any r_load when r_s1 = 0
    if r_s1 > 0:
        t_r2 = t_diode * 4 * r2 * r_load * ra**2 / den**2 / gain
    t_rs1 = t_diode * r_s1 / r1
    return {
        "gain": gain,
        "gain_db": 10 * math.log10(gain),
        "manley_rowe_db": 10 * math.log10(f2 / f1),
        "t_added": t_rs1 + t_r2,
        "t_from_sideband_loss": t_r2,
        "t_from_signal_loss": t_rs1,
        "r_load": r_load,
        "r_in_parametric": x2 / (r2 + r_load),
    }


# ------------------------------------------------------------ validation
def validate_loop_field() -> dict:
    a = 0.015
    z = np.array([0.005, 0.015, 0.03])
    _, bz = loop_b(a, 1e-9, z)
    exact = MU0 * a**2 / (2 * (a**2 + z**2) ** 1.5)
    err_axis = float(np.max(np.abs(bz / exact - 1)))
    # mutual inductance against a brute-force Neumann integral
    b, d = 0.012, 0.004
    phi = np.linspace(0, 2 * math.pi, 20001)
    dist = np.sqrt(a**2 + b**2 - 2 * a * b * np.cos(phi) + d**2)
    neumann = MU0 / (4 * math.pi) * a * b * 2 * math.pi * np.trapezoid(np.cos(phi) / dist, phi)
    err_m = abs(mutual_inductance(a, b, d) / neumann - 1)
    return {"on_axis_rel_err": err_axis, "mutual_vs_neumann_rel_err": float(err_m)}


def validate_wire_models() -> dict:
    rho = RHO_CU_293
    out = {}
    # skin: thick-wire asymptote a/(2 delta) + 1/4
    a, delta = 0.5e-3, 46e-6
    out["skin_thick_rel_err"] = abs(round_wire_skin_factor(a, delta) / (a / (2 * delta) + 0.25) - 1)
    out["skin_dc_limit"] = round_wire_skin_factor(1e-6, 46e-6)
    # proximity: thin limit and thick limit
    f = 2e6
    w = 2 * math.pi * f
    a_thin = 5e-6
    d_thin = skin_depth(f, rho)
    g_thin = math.pi * w**2 * MU0**2 * a_thin**4 / (8 * rho)
    out["prox_thin_rel_err"] = abs(round_wire_prox_g(a_thin, d_thin, rho) / g_thin - 1)
    a_thick = 2e-3
    g_thick = 2 * math.pi * a_thick * rho / d_thin
    out["prox_thick_rel_err"] = abs(round_wire_prox_g(a_thick, d_thin, rho) / g_thick - 1)
    return {k: float(v) for k, v in out.items()}


def validate_body_resistance() -> dict:
    a, f, sigma = 0.015, 2.129e6, 0.5
    coil = Coil(radii=[a])
    out = {}
    for h_over_a in (5.0, 10.0):
        h = h_over_a * a
        num = body_resistance(coil, f, sigma, liftoff=h)
        ana = body_resistance_dipole(math.pi * a**2, f, sigma, h)
        out[f"rel_err_h_{h_over_a:g}a"] = abs(num / ana - 1)
    # grid convergence at a realistic lift-off
    r1 = body_resistance(coil, f, sigma, liftoff=2e-3, n_grid=300)
    r2 = body_resistance(coil, f, sigma, liftoff=2e-3, n_grid=600)
    out["grid_change_300_to_600"] = abs(r1 / r2 - 1)
    out["coefficient_c_h2mm"] = r2 / (sigma * MU0**2 * (2 * math.pi * f) ** 2 * a**3)
    return {k: float(v) for k, v in out.items()}
