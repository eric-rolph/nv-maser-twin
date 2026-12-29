"""s1: requirements on the maser bias magnet, derived from the spin line (gain-medium memo).

Outputs results.json and fig_requirements.png next to this file.  Runs in a few seconds.

Checks first (validation):
  V1  aligned line frequency against gamma*B - D
  V2  tilted line against the gain-medium panel's nvgm.levels (independent implementation)
  V3  tilt coefficient against second-order perturbation theory
Then the requirement table: field spread, gradient, angle, drift in kHz / uT / ppm / mK for
each magnet material.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "gain_medium"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mmlib as mm

out: dict = {"validation": {}, "requirements": {}}

# ---------------------------------------------------------------- validation
b = np.linspace(0.11, 0.6, 50)
f = mm.line_frequency_mhz(np.column_stack([b, 0 * b, 0 * b]), (1, 0, 0))
out["validation"]["V1_aligned_max_err_mhz"] = float(np.max(np.abs(f - (mm.GAMMA_MHZ_PER_MT * b * 1e3 - mm.D_MHZ))))

try:
    from nvgm import levels

    errs = []
    for b0 in (0.15486, 0.4521):
        for th in (0.0, 0.2, 0.5, 1.0, 3.0):
            ref = levels.pair_at_angle(b0 * 1e3, th).f_mhz
            mine = mm.line_frequency_mhz([[b0 * math.cos(math.radians(th)), b0 * math.sin(math.radians(th)), 0]],
                                         (1, 0, 0))[0]
            errs.append(abs(ref - mine))
    out["validation"]["V2_vs_nvgm_max_err_mhz"] = float(max(errs))
except Exception as exc:  # pragma: no cover
    out["validation"]["V2_vs_nvgm_max_err_mhz"] = f"nvgm not importable: {exc}"


def tilt_coeff(b0):
    """MHz per degree^2 from exact diagonalisation at 0.1 degree."""
    th = math.radians(0.1)
    f0 = mm.line_frequency_mhz([[b0, 0, 0]], (1, 0, 0))[0]
    f1 = mm.line_frequency_mhz([[b0 * math.cos(th), b0 * math.sin(th), 0]], (1, 0, 0))[0]
    return (f1 - f0) / 0.1**2


def tilt_coeff_pt(b0):
    """Second-order perturbation theory for the 0 <-> -1 line with B at angle theta from the axis:
    f = gB cos(th) - D + (g B sin th)^2/2 * [ 2/(gB-D)... ] evaluated numerically below."""
    g = mm.GAMMA_MHZ_PER_MT * b0 * 1e3
    d = mm.D_MHZ
    # level shifts from the transverse term g sin(th) Sx: couples 0 with +1 and -1 (matrix element 1/sqrt2)
    # E(+1) = D + g, E(0) = 0, E(-1) = D - g  (aligned, cos th ~ 1 - th^2/2)
    dth2 = math.radians(1.0) ** 2
    e0 = (g**2 / 2) * (1 / (0 - (d + g)) + 1 / (0 - (d - g)))
    em = (g**2 / 2) * (1 / ((d - g) - 0))
    return (e0 - em) * dth2 + (g * (-0.5) * dth2) * (-1) * (-1)  # last term: -g cos(th) on E(-1) -> f loses g th^2/2


out["validation"]["V3_tilt_coeff"] = {
    f"{b0*1e3:.2f}mT": dict(exact_mhz_per_deg2=float(tilt_coeff(b0)), perturbation=float(tilt_coeff_pt(b0)))
    for b0 in (mm.B_L_BAND_T, mm.B_X_BAND_T)
}

# ---------------------------------------------------------------- requirements
slope_khz_per_ut = mm.GAMMA_MHZ_PER_MT            # 28.025 MHz/mT = 28.025 kHz/uT
dd_dt_khz_per_k = -74.2                           # gain-medium constants (Acosta 2010, UNVERIFIED there)
alpha_struct = 12e-6                              # steel / titanium frame expansion, 1/K (E)

req = {}
for name, b0, diamond in (("X_band", mm.B_X_BAND_T, (2.0e-3, 2.0e-3, 2.0e-3)),
                          ("L_band", mm.B_L_BAND_T, (2.1e-3, 2.1e-3, 4.1e-3))):
    k = tilt_coeff(b0)
    r = dict(
        b0_mt=b0 * 1e3,
        line_ghz=(mm.GAMMA_MHZ_PER_MT * b0 * 1e3 - mm.D_MHZ) / 1e3,
        slope_khz_per_ut=slope_khz_per_ut,
        diamond_mm=[s * 1e3 for s in diamond],
        sigma_req_ut=mm.SIGMA_REQ_T * 1e6, sigma_req_khz=mm.SIGMA_REQ_T * 1e6 * slope_khz_per_ut,
        sigma_req_ppm=mm.SIGMA_REQ_T / b0 * 1e6,
        sigma_goal_ut=mm.SIGMA_GOAL_T * 1e6, sigma_goal_ppm=mm.SIGMA_GOAL_T / b0 * 1e6,
        # a uniform gradient G along one edge L of a cuboid gives sigma = G L / sqrt(12)
        gradient_limit_mt_per_m={f"along_{ax}": mm.SIGMA_REQ_T * math.sqrt(12) / s * 1e3
                                 for ax, s in zip("xyz", diamond)},
        # a pure second-order term c2 * x^2 over an edge L gives sigma = c2 L^2 / (6 sqrt(5))
        curvature_limit_t_per_m2={f"along_{ax}": mm.SIGMA_REQ_T * 6 * math.sqrt(5) / s**2
                                  for ax, s in zip("xyz", diamond)},
        tilt_coeff_mhz_per_deg2=k,
        static_tilt_req_deg=0.5 if name == "X_band" else 0.3,
        static_tilt_line_shift_mhz=k * (0.5 if name == "X_band" else 0.3) ** 2,
        # direction spread allowed at the static tilt limit so that 2 k th0 dth < 10 % of 0.64 MHz
        dir_spread_limit_deg=0.064 / (2 * k * (0.5 if name == "X_band" else 0.3)),
        drift_req_ut=mm.DRIFT_REQ_T * 1e6, drift_req_khz=mm.DRIFT_REQ_T * 1e6 * slope_khz_per_ut,
        drift_req_ppm=mm.DRIFT_REQ_T / b0 * 1e6,
        diamond_temperature_equiv_k=mm.DRIFT_REQ_T * 1e6 * slope_khz_per_ut / abs(dd_dt_khz_per_k),
    )
    mat = {}
    for g, p in mm.MAGNET_GRADES.items():
        mat[g] = dict(alpha_ppm_per_k=p["alpha"] * 1e6,
                      line_drift_mhz_per_k=p["alpha"] * b0 * 1e3 * mm.GAMMA_MHZ_PER_MT,
                      field_drift_ut_per_k=p["alpha"] * b0 * 1e6,
                      allowed_dt_mk_without_lock=mm.DRIFT_REQ_T / (abs(p["alpha"]) * b0) * 1e3,
                      trim_for_pm5k_mt=abs(p["alpha"]) * b0 * 5 * 1e3)
    r["materials"] = mat
    r["structure_expansion_line_drift_mhz_per_k"] = -alpha_struct * b0 * 1e3 * mm.GAMMA_MHZ_PER_MT
    r["d_shift_line_drift_mhz_per_k"] = -dd_dt_khz_per_k / 1e3   # D falls, f = gB - D rises
    req[name] = r
out["requirements"] = req

# direction spread that goes with a magnitude gradient (Maxwell): a gradient dBx/dy = G implies
# dBy/dx = G, i.e. a direction change G L / B0 across L.
out["direction_spread_from_gradient_deg"] = {
    n: math.degrees(req[n]["gradient_limit_mt_per_m"]["along_x"] * 1e-3 * 2e-3 / req[n]["b0_mt"] * 1e3)
    for n in req}

mm.save_json(HERE / "results.json", out)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
dt = np.logspace(-3, 1, 100)
for g, p in mm.MAGNET_GRADES.items():
    ax[0].loglog(dt, abs(p["alpha"]) * mm.B_X_BAND_T * dt * 1e6, label=g)
ax[0].axhline(mm.DRIFT_REQ_T * 1e6, color="k", ls="--", label="GM-06: 2.3 uT")
ax[0].set_xlabel("magnet temperature change (K)")
ax[0].set_ylabel("field change at 452.1 mT (uT)")
ax[0].legend(fontsize=7)
ax[0].set_title("Drift without a lock")
th = np.linspace(0, 2, 81)
for b0, lab in ((mm.B_X_BAND_T, "452.1 mT"), (mm.B_L_BAND_T, "154.86 mT")):
    f0 = mm.line_frequency_mhz([[b0, 0, 0]], (1, 0, 0))[0]
    ft = [mm.line_frequency_mhz([[b0 * math.cos(math.radians(t)), b0 * math.sin(math.radians(t)), 0]],
                                (1, 0, 0))[0] - f0 for t in th]
    ax[1].plot(th, ft, label=lab)
ax[1].set_xlabel("tilt of B0 from <111> (degree)")
ax[1].set_ylabel("line shift (MHz)")
ax[1].legend()
ax[1].set_title("Misalignment shift")
fig.tight_layout()
fig.savefig(HERE / "fig_requirements.png", dpi=130)

print("validation:", out["validation"])
for n, r in req.items():
    print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "materials"})
    for g, m_ in r["materials"].items():
        print("   ", g, {k: round(v, 3) for k, v in m_.items()})
print("direction spread implied by the gradient limit (deg):", out["direction_spread_from_gradient_deg"])
