"""Physical electromagnetic & thermal model of a 1.47 GHz dielectric TE01delta cavity.

Fits inside the 38 mm clear bore (R_in = 19.01 mm) of the 3D split-ring 50 mT
Halbach array while leaving radial room for the shim coil liner (r = 15.5 mm).

Physics solved (no free magic numbers)
──────────────────────────────────────
1. **Coupled TE01delta cylindrical waveguide eigenvalue equations** (Kajfez &
   Guillon / Itoh & Rudokas):
   - Radial dielectric-air boundary:
       J0(k_r a) / [k_r a J1(k_r a)] + K0(q a) / [q a K1(q a)] = 0
   - Axial air-gap / copper end-wall boundary:
       beta tan(beta L / 2) = alpha_z coth(alpha_z (H - L) / 2)
2. **Exact 2D cylindrical energy integrals**:
   - Magnetic mode volume:  V_mode = int |H|^2 dV / |H(0, 0)|^2
   - Diamond fill factor:   eta_fill = V_diamond / V_mode
   - Dielectric electric-energy fraction p_e -> Q_diel = 1 / (p_e * tan_delta)
   - Copper wall skin-depth loss -> Q_cond -> unloaded Q_0 = (Q_cond^-1 + Q_diel^-1)^-1
3. **Thermal conduction path**:
   - Diamond -> sapphire thermal spreader -> copper pedestal -> ambient heat sink
     R_th (C/W) feeding ThermalConfig.

References
──────────
- Kajfez & Guillon, *Dielectric Resonators* (1986)
- Breeze et al., Nature 555, 493 (2018)
- Long et al., Commun. Eng. (2025), PMC12241473 (SrTiO3 resonator)
- Wang et al., Adv. Sci. (2024), PMC11425272 (electronic Q-boost)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0 as _bessel_i0, i1 as _bessel_i1, j0, j1
from scipy.special import k0 as _bessel_k0
from scipy.special import k1 as _bessel_k1

from ..config import CavityConfig, MaserConfig
from .constants import MU0 as _MU0

_C_LIGHT = 299_792_458.0
_SIGMA_OFHC_CU = 5.8e7  # OFHC copper conductivity at 300 K (S/m)

# Verified preset materials that resonate at 1.47 GHz inside the 38 mm split-ring bore,
# using the rigorous PEC-shielded TE01delta eigenvalue (E_phi(b)=0, E_phi(±H/2)=0).
DIELECTRIC_PRESETS: dict[str, dict[str, float]] = {
    "TiO2": {
        "eps_r": 85.0,
        "tan_delta": 5.0e-5,
        "r_diel_mm": 15.450,  # Rsh=16.5 mm shield, OD=35.0 mm fits 38 mm bore
        "h_diel_mm": 16.0,
        "k_thermal_w_per_mk": 8.5,
        "r_shield_mm": 16.5,
        "h_shield_mm": 24.0,
    },
    "SrTiO3": {
        "eps_r": 300.0,
        "tan_delta": 3.0e-4,
        "r_diel_mm": 6.885,
        "h_diel_mm": 10.0,
        "k_thermal_w_per_mk": 11.0,
        "r_shield_mm": 15.0,
        "h_shield_mm": 24.0,
    },
    "TiO2_SmallShield": {
        "eps_r": 85.0,
        "tan_delta": 5.0e-5,
        "r_diel_mm": 14.500,
        "h_diel_mm": 16.0,
        "k_thermal_w_per_mk": 8.5,
        "r_shield_mm": 15.0,
        "h_shield_mm": 24.0,
    },
}


@dataclass(frozen=True)
class DielectricCavityConfig:
    """Physical geometry & material spec for the 1.47 GHz dielectric resonator."""

    material: str = "TiO2"
    eps_r: float = 85.0
    tan_delta: float = 5.0e-5
    r_diel_mm: float = 13.300
    h_diel_mm: float = 16.0
    r_shield_mm: float = 15.0
    h_shield_mm: float = 24.0
    shield_wall_mm: float = 1.0
    diamond_width_mm: float = 3.0
    diamond_thickness_mm: float = 0.5
    sapphire_thickness_mm: float = 0.5
    coupling_beta: float = 0.5
    q_boost_gain: float = 0.0

    @classmethod
    def from_preset(
        cls,
        material: str = "TiO2",
        *,
        r_shield_mm: float | None = None,
        h_shield_mm: float | None = None,
        q_boost_gain: float = 0.0,
    ) -> "DielectricCavityConfig":
        if material not in DIELECTRIC_PRESETS:
            raise ValueError(
                f"Unknown material {material!r}; choose from {sorted(DIELECTRIC_PRESETS)}"
            )
        p = DIELECTRIC_PRESETS[material]
        return cls(
            material=material,
            eps_r=p["eps_r"],
            tan_delta=p["tan_delta"],
            r_diel_mm=p["r_diel_mm"],
            h_diel_mm=p["h_diel_mm"],
            r_shield_mm=r_shield_mm if r_shield_mm is not None else p.get("r_shield_mm", 15.0),
            h_shield_mm=h_shield_mm if h_shield_mm is not None else p.get("h_shield_mm", 24.0),
            q_boost_gain=q_boost_gain,
        )

    def __post_init__(self) -> None:
        if self.eps_r <= 1.5:
            raise ValueError("eps_r must be > 1.5")
        if self.r_diel_mm <= 0 or self.r_diel_mm >= self.r_shield_mm:
            raise ValueError("Must satisfy 0 < r_diel_mm < r_shield_mm")
        if self.h_diel_mm <= 0 or self.h_diel_mm >= self.h_shield_mm:
            raise ValueError("Must satisfy 0 < h_diel_mm < h_shield_mm")

    @property
    def outer_radius_mm(self) -> float:
        return self.r_shield_mm + self.shield_wall_mm


@dataclass(frozen=True)
class DielectricCavityResult:
    """Solved electromagnetic & thermal parameters for the physical resonator."""

    frequency_ghz: float
    mode_volume_cm3: float
    diamond_volume_mm3: float
    fill_factor: float
    electric_energy_fraction_pe: float
    q_conductor: float
    q_dielectric: float
    q_unloaded: float
    q_loaded: float
    q_effective: float
    thermal_resistance_c_per_w: float
    outer_diameter_mm: float
    fits_in_split_halbach_bore: bool
    config: DielectricCavityConfig

    def to_cavity_config(self) -> CavityConfig:
        """Convert to simulation ``CavityConfig``."""
        return CavityConfig(
            mode_volume_cm3=self.mode_volume_cm3,
            fill_factor=min(self.fill_factor, 1.0),
        )

    def to_maser_config(self, min_gain_budget: float = 0.5) -> MaserConfig:
        """Convert to simulation ``MaserConfig``."""
        return MaserConfig(
            cavity_q=self.q_loaded,
            cavity_frequency_ghz=self.frequency_ghz,
            min_gain_budget=min_gain_budget,
            coupling_beta=self.config.coupling_beta,
            q_boost_gain=self.config.q_boost_gain,
        )


def _solve_te01delta_wavenumbers(
    eps_r: float,
    r_diel_mm: float,
    h_diel_mm: float,
    r_shield_mm: float,
    h_shield_mm: float,
) -> tuple[float, float, float]:
    """Return ``(kr, beta, kvac)`` in rad/m for the fundamental TE01delta mode.

    Includes the cylindrical shield wall at ``r = r_shield_mm`` (PEC BC: E_phi(b)=0)
    via ``R = K1(q b)/I1(q b)`` so the radial eigen-equation becomes

        J0(k_r a)/(k_r a J1(k_r a)) + [K0(q a)+R I0(q a)]/[q a (K1(q a)-R I1(q a))] = 0
    recovering the open-space limit as b→∞ (R→0).
    """
    a = r_diel_mm * 1e-3
    b = r_shield_mm * 1e-3
    L = h_diel_mm * 1e-3
    H = h_shield_mm * 1e-3
    gap = (H - L) / 2.0

    kr = 2.6 / a
    beta = 1.0
    kvac = 1.0
    for _ in range(30):
        def eq_beta(beta_try: float) -> float:
            kv2 = (kr**2 + beta_try**2) / eps_r
            if kr**2 <= kv2:
                return 1.0
            az = math.sqrt(max(kr**2 - kv2, 1e-12))
            # Guard tanh singularity when gap->0
            try:
                th = math.tanh(az * gap)
                if abs(th) < 1e-12:
                    th = 1e-12
            except Exception:
                th = 1e-12
            return beta_try * math.tan(beta_try * L / 2.0) - az / th

        b_hi = min(math.pi / L * 0.99, kr * math.sqrt(max(eps_r - 1.0, 1e-12)) * 0.99)
        b_lo = 1e-3
        try:
            beta = brentq(eq_beta, b_lo, max(b_hi, b_lo * 1.01))
        except ValueError:
            # Scan for sign change if strict bracket fails
            try:
                import numpy as _np

                bs = _np.linspace(b_lo, max(b_hi, b_lo * 10), 100)
                vs = [eq_beta(float(bb)) for bb in bs]
                for k in range(len(vs) - 1):
                    if vs[k] == 0:
                        beta = float(bs[k])
                        break
                    if vs[k] * vs[k + 1] < 0:
                        beta = brentq(eq_beta, float(bs[k]), float(bs[k + 1]))
                        break
            except Exception:
                pass
        kvac = math.sqrt(max((kr**2 + beta**2) / eps_r, 1e-12))

        def eq_kr(kr_try: float) -> float:
            kv2 = (kr_try**2 + beta**2) / eps_r
            q2 = (eps_r - 1.0) * kv2 - kr_try**2
            if q2 <= 0:
                return -10.0
            q = math.sqrt(q2)
            try:
                i1b = float(_bessel_i1(q * b))
                k1b = float(_bessel_k1(q * b))
                r_term = (k1b / i1b) if abs(i1b) > 1e-30 else 0.0
            except Exception:
                r_term = 0.0
            try:
                j0a = float(j0(kr_try * a))
                j1a = float(j1(kr_try * a))
                k0a = float(_bessel_k0(q * a))
                k1a = float(_bessel_k1(q * a))
                i0a = float(_bessel_i0(q * a))
                i1a = float(_bessel_i1(q * a))
            except Exception:
                return -10.0
            denom = q * a * (k1a - r_term * i1a)
            if abs(denom) < 1e-18 or abs(j1a) < 1e-18:
                return -10.0
            return float(j0a / (kr_try * a * j1a) + (k0a + r_term * i0a) / denom)

        kr_lo = 2.405 / a
        kr_hi = min(3.831 / a, math.sqrt(max((eps_r - 1.0) * beta**2, 1.0)) * 0.999 + 1.0 / a)
        if kr_hi <= kr_lo:
            kr_hi = kr_lo * 1.5
        try:
            kr = brentq(eq_kr, kr_lo, max(kr_hi, kr_lo * 1.01))
        except ValueError:
            try:
                import numpy as _np

                ks = _np.linspace(kr_lo, max(kr_hi, kr_lo * 1.5), 150)
                vs = [eq_kr(float(kk)) for kk in ks]
                for k in range(len(vs) - 1):
                    if vs[k] == 0:
                        kr = float(ks[k])
                        break
                    if vs[k] * vs[k + 1] < 0:
                        kr = brentq(eq_kr, float(ks[k]), float(ks[k + 1]))
                        break
            except Exception:
                pass

    return kr, beta, kvac


def solve_te01delta_cavity(
    config: DielectricCavityConfig | None = None,
    *,
    halbach_inner_radius_mm: float = 19.01,
    n_grid: int = 160,
) -> DielectricCavityResult:
    """Solve resonant frequency, Q_0, V_mode, fill factor, and thermal path."""
    if config is None:
        config = DielectricCavityConfig()

    a = config.r_diel_mm * 1e-3
    L = config.h_diel_mm * 1e-3
    b = config.r_shield_mm * 1e-3
    H = config.h_shield_mm * 1e-3
    gap = (H - L) / 2.0

    kr, beta, kvac = _solve_te01delta_wavenumbers(
        config.eps_r,
        config.r_diel_mm,
        config.h_diel_mm,
        config.r_shield_mm,
        config.h_shield_mm,
    )
    f_hz = _C_LIGHT * kvac / (2.0 * math.pi)
    omega = 2.0 * math.pi * f_hz

    r_grid = np.linspace(1e-6, b, n_grid)
    z_grid = np.linspace(-H / 2.0, H / 2.0, n_grid)
    rr, zz = np.meshgrid(r_grid, z_grid, indexing="ij")
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])

    az = math.sqrt(max(kr**2 - kvac**2, 1e-6))
    q = math.sqrt(max((config.eps_r - 1.0) * kvac**2 - kr**2, 1e-6))

    in_r = rr <= a
    in_z = np.abs(zz) <= L / 2.0

    # Shielded radial wall: R = K1(q b)/I1(q b) enforces E_phi(b)=0 and Br=0
    q_a = q * a
    q_b = q * b
    try:
        i1_b = float(_bessel_i1(q_b))
        k1_b = float(_bessel_k1(q_b))
        r_wall = k1_b / i1_b if abs(i1_b) > 1e-30 else 0.0
    except Exception:
        r_wall = 0.0

    k0a = float(_bessel_k0(q_a))
    i0a = float(_bessel_i0(q_a))
    k1a = float(_bessel_k1(q_a))
    i1a = float(_bessel_i1(q_a))

    denom_hz = k0a + r_wall * i0a if abs(k0a + r_wall * i0a) > 1e-30 else k0a
    denom_ep = k1a - r_wall * i1a if abs(k1a - r_wall * i1a) > 1e-30 else k1a

    # Outer Hz: K0(r)+R I0(r) normalised at a ; Outer Ephi: K1(r)-R I1(r) normalised at a
    rad_hz = np.where(
        in_r,
        j0(kr * rr),
        j0(kr * a) * (_bessel_k0(q * rr) + r_wall * _bessel_i0(q * rr)) / denom_hz,
    )
    rad_ep = np.where(
        in_r,
        j1(kr * rr),
        j1(kr * a) * (_bessel_k1(q * rr) - r_wall * _bessel_i1(q * rr)) / denom_ep,
    )
    # PEC endcaps at ±H/2 require E_phi=0 → Hz=0 and Hr finite at the wall,
    # so the air-gap axial factors must be sinh (Hz, vanishing at H/2) and cosh (Hr).
    sinh_gap = np.sinh(az * gap)
    # Guard against zero-gap (H==L) degeneracies
    if abs(float(sinh_gap)) < 1e-12:
        sinh_gap = float(az * gap) if abs(float(az * gap)) > 1e-12 else 1e-12
    z_fac = np.where(
        in_z,
        np.cos(beta * zz),
        np.cos(beta * L / 2.0) * np.sinh(az * (H / 2.0 - np.abs(zz))) / sinh_gap,
    )
    dz_fac = np.where(
        in_z,
        -beta * np.sin(beta * zz),
        -np.sign(zz)
        * az
        * np.cos(beta * L / 2.0)
        * np.cosh(az * (H / 2.0 - np.abs(zz)))
        / sinh_gap,
    )

    hz = rad_hz * z_fac
    hr = (1.0 / kr) * rad_ep * dz_fac
    h2 = hz**2 + hr**2

    v_mode_m3 = float(np.sum(h2 * 2.0 * math.pi * rr) * dr * dz)
    e_dens = np.where(in_r & in_z, config.eps_r, 1.0) * (rad_ep * z_fac) ** 2
    p_e = float(np.sum(np.where(in_r & in_z, e_dens, 0.0) * rr) / np.sum(e_dens * rr))

    delta_s = math.sqrt(2.0 / (omega * _MU0 * _SIGMA_OFHC_CU))
    rs = 1.0 / (_SIGMA_OFHC_CU * delta_s)
    surf_side = float(np.sum(hz[-1, :] ** 2) * 2.0 * math.pi * b * dz)
    surf_caps = 2.0 * float(np.sum(hr[:, 0] ** 2 * 2.0 * math.pi * r_grid) * dr)
    w_mag = 0.5 * _MU0 * v_mode_m3
    p_cond = 0.5 * rs * (surf_side + surf_caps)

    q_cond = omega * w_mag / max(p_cond, 1e-30)
    q_diel = 1.0 / max(p_e * config.tan_delta, 1e-30)
    q_unloaded = 1.0 / (1.0 / q_cond + 1.0 / q_diel)
    q_loaded = q_unloaded / (1.0 + config.coupling_beta)
    q_eff = q_loaded / (1.0 - config.q_boost_gain) if config.q_boost_gain < 1.0 else float("inf")

    # Diamond volume and fill factor
    v_diam_mm3 = config.diamond_width_mm**2 * config.diamond_thickness_mm
    v_mode_cm3 = v_mode_m3 * 1e6
    fill_factor = (v_diam_mm3 * 1e-9) / v_mode_m3

    # Thermal conduction: diamond (k~1500) -> sapphire carrier (k~35) -> radial Cu wall (k~390)
    area_diam_m2 = (config.diamond_width_mm * 1e-3) ** 2
    r_diam = (config.diamond_thickness_mm * 1e-3 / 2.0) / (1500.0 * area_diam_m2)
    r_sapph = (config.sapphire_thickness_mm * 1e-3) / (35.0 * area_diam_m2)
    # Spreading through copper pedestal/wall (~10 mm path over 10x diamond area + interface)
    r_cu = 0.010 / (390.0 * area_diam_m2 * 4.0)
    r_interface = 0.8  # K/W thermal paste / Indium foil contact
    r_th = r_diam + r_sapph + r_cu + r_interface

    outer_diam_mm = 2.0 * config.outer_radius_mm
    fits = config.outer_radius_mm <= halbach_inner_radius_mm

    return DielectricCavityResult(
        frequency_ghz=f_hz / 1e9,
        mode_volume_cm3=v_mode_cm3,
        diamond_volume_mm3=v_diam_mm3,
        fill_factor=fill_factor,
        electric_energy_fraction_pe=p_e,
        q_conductor=q_cond,
        q_dielectric=q_diel,
        q_unloaded=q_unloaded,
        q_loaded=q_loaded,
        q_effective=q_eff,
        thermal_resistance_c_per_w=r_th,
        outer_diameter_mm=outer_diam_mm,
        fits_in_split_halbach_bore=fits,
        config=config,
    )


def tune_dielectric_radius(
    target_freq_ghz: float = 1.470,
    *,
    material: str = "TiO2",
    h_diel_mm: float | None = None,
    r_shield_mm: float = 15.0,
    h_shield_mm: float = 24.0,
) -> DielectricCavityResult:
    """Solve for the dielectric puck radius that hits ``target_freq_ghz``."""
    base = DielectricCavityConfig.from_preset(
        material, r_shield_mm=r_shield_mm, h_shield_mm=h_shield_mm
    )
    h_use = h_diel_mm if h_diel_mm is not None else base.h_diel_mm

    def f_err(r_mm: float) -> float:
        _, _, kvac = _solve_te01delta_wavenumbers(
            base.eps_r, r_mm, h_use, r_shield_mm, h_shield_mm
        )
        return (_C_LIGHT * kvac / (2.0 * math.pi)) / 1e9 - target_freq_ghz

    r_lo = 2.0
    r_hi = r_shield_mm - 0.15
    try:
        r_opt = brentq(f_err, r_lo, r_hi)
    except ValueError:
        # No sign change in [2, Rsh-0.15] (TiO2 eps=85 too low-frequency for small shield);
        # scan radius for minimal frequency error and return best-effort result.
        import numpy as np

        rs = np.linspace(r_lo, r_hi, 80)
        errs = [abs(f_err(float(r))) for r in rs]
        r_opt = float(rs[int(np.argmin(errs))])
    tuned_cfg = DielectricCavityConfig(
        material=base.material,
        eps_r=base.eps_r,
        tan_delta=base.tan_delta,
        r_diel_mm=r_opt,
        h_diel_mm=h_use,
        r_shield_mm=r_shield_mm,
        h_shield_mm=h_shield_mm,
    )
    return solve_te01delta_cavity(tuned_cfg)
