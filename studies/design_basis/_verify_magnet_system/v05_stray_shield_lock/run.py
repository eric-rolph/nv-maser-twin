"""v05: coexistence with the imaging magnet, shields and the lock (claims MM conclusions 8 and 10, D1, D5, MM-20,
MM-22, MM-23; SYS conclusions 2 and 3, D1, SYS-30).

Own formulation
  A  stray field of both imaging magnets at the old maser bay and at a distance: the twin's three-block
     magnet (built with the twin's own builder, which is the specification) and the 48-cube plate of the
     imaging memo (closed-form cuboids)
  B  the 1 mm mu-metal can: closed-form linear shell plus a flux-capacity argument for saturation (no finite
     elements): the shell at angle theta must carry (3/2) B R sin(theta) per unit length of circumference
  C  the 1.5 mm steel can of MM-23: closed-form shells (infinite cylinder in a transverse field, sphere) with
     the permeability that the memo's interpolated B-H table implies at low field, and with the initial
     permeability of annealed low-carbon iron (300 to 500, NETIC S3-6 data sheet; Rayleigh region)
  D  separation distance for a 2.3 uT swing as a function of the shielding factor
  E  the lock: frequency-domain residual and a time-domain loop with a saturating discriminator
Validation: far field of each magnet against its point dipole; shell formulas against their thin-wall limits;
loop simulation against the closed-form residual of an integrator loop.
Run: python v05_stray_shield_lock/run.py   (about 40 s)   -> results.json
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "src"))
import vlib as v

t0 = time.time()
MU0 = v.MU0
B0 = 0.45210
out = {"validation": {}}
CUBE = v.cube_points(2e-3, 6)

# ------------------------------------------------------------------ A stray fields
from nv_maser.physics.halbach_3d import MarbleMagnetConfig, build_marble_single_sided_magnet

cfg = MarbleMagnetConfig()
marble = build_marble_single_sided_magnet(cfg)
m_marble = cfg.remanence_tesla * (2 * cfg.w_out_mm * cfg.h_out_mm + cfg.w_ctr_mm * cfg.h_ctr_mm) * cfg.length_y_mm * 1e-9 / MU0
# plate of the imaging memo: 48 N52 cubes of 12.7 mm (1.45 T), 6 along x (magnetisation) x 8 along y, front face 6 mm behind the skin
a = 12.7e-3
cs = [[(i - 2.5) * a, (j - 3.5) * a, -6e-3 - a / 2] for i in range(6) for j in range(8)]
plate = v.Bars(cs, np.zeros(48), a, a, np.tile([1.45, 0, 0], (48, 1)))
m_plate = 48 * 1.45 * a ** 3 / MU0
fields = {"twin_three_block": (lambda p: np.atleast_2d(marble.getB(np.atleast_2d(p))), m_marble), "plate_48_cubes": (plate.field, m_plate)}
out["moments_am2"] = dict(twin_three_block=m_marble, plate_48_cubes=m_plate, twin_mass_kg=cfg.mass_kg)
for name, (fb, mom) in fields.items():
    far = fb(np.array([[0, 0, -5.0]]))[0]
    out["validation"][f"{name}_far_field_over_dipole_at_5m"] = float(far[0] / (-MU0 * mom / (4 * math.pi * 125.0)))
    out.setdefault("sweet_spot_mt", {})[name] = (fb(np.array([[0, 0, 0.015]]))[0] * 1e3).tolist()


def bay(fb, z_mm):
    c = np.array([0.0, 0.0, -z_mm * 1e-3])
    b = fb(c[None, :])[0]
    h = 0.2e-3
    g = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        g[:, j] = (fb((c + e)[None, :])[0] - fb((c - e)[None, :])[0]) / (2 * h)
    bs = fb(CUBE + c)
    row = dict(b_mt=float(np.linalg.norm(b) * 1e3), gradient_t_per_m=float(np.linalg.svd(g, compute_uv=False)[0]))
    for ax, u in zip("xyz", np.eye(3)):
        tot = B0 * u[None, :] + bs
        row[f"sigma_ut_b0_along_{ax}"] = float(np.linalg.norm(tot, axis=1).std() * 1e6)
        par = b @ u
        row[f"tilt_deg_b0_along_{ax}"] = float(math.degrees(math.atan2(np.linalg.norm(b - par * u), B0 + par)))
    row["sigma_ut_stray_alone"] = float(np.linalg.norm(bs, axis=1).std() * 1e6)
    return row


stray = {}
for name, (fb, mom) in fields.items():
    stray[name] = {f"{z} mm behind the face": bay(fb, z) for z in (72, 83, 106)}
    far = {}
    for d in (0.3, 0.5, 1.0, 1.5, 2.0, 3.0):
        b_ax = float(np.linalg.norm(fb(np.array([[d, 0, 0]]))) * 1e6)
        b_eq = float(np.linalg.norm(fb(np.array([[0, 0, -d]]))) * 1e6)
        far[f"{d} m"] = dict(on_dipole_axis_ut=b_ax, broadside_ut=b_eq, swing_on_reversal_ut=2 * b_ax)
    stray[name]["distance"] = far
    stray[name]["distance_for_2p3ut_swing_unshielded_m"] = (4e-7 * mom / 2.3e-6) ** (1 / 3)
out["stray"] = stray
for name in stray:
    print(name, {k: {kk: round(vv, 2) for kk, vv in val.items()} for k, val in stray[name].items() if "behind" in k}, flush=True)
    print("   ", stray[name]["distance"]["1.0 m"], round(stray[name]["distance_for_2p3ut_swing_unshielded_m"], 3))

# ------------------------------------------------------------------ B mu-metal can (sphere 27 / 28 mm)
def sphere_factor(mu, a_in, b_out):
    """Exact shielding factor of a linear spherical shell in a uniform field."""
    return ((2 * mu + 1) * (mu + 2) - 2 * (a_in / b_out) ** 3 * (mu - 1) ** 2) / (9 * mu)


def cylinder_factor(mu, a_in, b_out):
    """Exact shielding factor of a linear, infinitely long cylindrical shell in a transverse field."""
    return ((mu + 1) ** 2 - (a_in / b_out) ** 2 * (mu - 1) ** 2) / (4 * mu)


out["validation"]["sphere_formula_vs_thin_wall_limit"] = float(sphere_factor(5e4, 0.027, 0.028) / (1 + (2 / 3) * 5e4 * (1 - (27 / 28) ** 3) / 3 * 1.0) - 1) if False else \
    float(sphere_factor(1e5, 0.1, 0.1001) / (1 + (2 / 3) * 1e5 * 0.0001 / 0.1) - 1)
out["validation"]["cylinder_formula_vs_thin_wall_limit"] = float(cylinder_factor(1e5, 0.1, 0.1001) / (1 + 1e5 * 0.0001 / (2 * 0.1)) - 1)

MU_I_MUMETAL, BSAT_MUMETAL = 5.0e4, 0.75          # the memo's own inputs
a_in, b_out = 27e-3, 28e-3
r_mid, t_wall = 27.5e-3, 1e-3


def frohlich_mu(b_wall):
    """Permeability B / (mu0 H) on the Froehlich curve B = H / (a + c H) + mu0 H (memo's model), from B."""
    a_ = 1.0 / (MU0 * (MU_I_MUMETAL - 1.0))
    c_ = 1.0 / BSAT_MUMETAL
    # solve H from B numerically
    lo, hi = 0.0, 1e7
    for _ in range(200):
        h = 0.5 * (lo + hi)
        if h / (a_ + c_ * h) + MU0 * h < b_wall:
            lo = h
        else:
            hi = h
    return b_wall / (MU0 * h)


mu_rows = {}
for be in (1e-3, 5e-3, 10e-3, 14e-3, 17e-3, 20e-3, 30e-3, 58e-3):
    # (1) below saturation: iterate the linear factor with the permeability at the equator flux density
    mu = MU_I_MUMETAL
    for _ in range(200):
        s = sphere_factor(mu, a_in, b_out)
        b_eq = 1.5 * be * r_mid / t_wall * (1 - 1 / s)            # flux the wall carries at the equator
        mu_new = frohlich_mu(min(b_eq, 0.999 * (BSAT_MUMETAL + MU0 * 1e7)))
        mu = 0.5 * mu + 0.5 * mu_new
    s_iter = sphere_factor(mu, a_in, b_out)
    # (2) flux capacity: the wall cannot carry more than B_sat t per unit length; what it cannot carry goes through the inside
    need = 1.5 * be * r_mid
    cap = BSAT_MUMETAL * t_wall
    s_cap = 1.0 / (1.0 - cap / need) if need > cap else float("inf")
    mu_rows[f"{be*1e3:.0f} mT"] = dict(self_consistent_equator_mu=mu, factor_self_consistent=s_iter, wall_b_equator_t=1.5 * be * r_mid / t_wall * (1 - 1 / s_iter),
                                       factor_flux_capacity=s_cap, factor_estimate=min(s_iter, s_cap))
out["mumetal_can_1mm_r27"] = dict(rows=mu_rows, small_signal_factor=sphere_factor(MU_I_MUMETAL, a_in, b_out),
                                  small_signal_db=20 * math.log10(sphere_factor(MU_I_MUMETAL, a_in, b_out)),
                                  saturation_onset_mt=BSAT_MUMETAL * t_wall / (1.5 * r_mid) * 1e3,
                                  memo_table={"1": 1149, "5": 859, "10": 561, "14": 311, "17": 102, "20": 11.6, "30": 2.8, "58": 1.5})
print("mu-metal", {k: (round(val["factor_estimate"], 1), round(val["wall_b_equator_t"], 2)) for k, val in mu_rows.items()},
      "onset mT", round(out["mumetal_can_1mm_r27"]["saturation_onset_mt"], 1), flush=True)

# ------------------------------------------------------------------ C steel can 1.5 mm, inner radius 70 mm
# permeability that a table starting at (100 A/m, 0.32 T) gives at low field when joined to the origin
h_tab = np.array([0.0, 100.0, 500.0, 1000.0])
b_tab = np.array([0.0, 0.32, 1.29, 1.49])
mu_chord = b_tab[1] / (MU0 * h_tab[1])
d1, d2 = (h_tab[1] - h_tab[0]) / (b_tab[1] - b_tab[0]), (h_tab[2] - h_tab[1]) / (b_tab[2] - b_tab[1])
h1, h2 = b_tab[1] - b_tab[0], b_tab[2] - b_tab[1]
nu0 = ((2 * h1 + h2) * d1 - h1 * d2) / (h1 + h2)                      # shape-preserving three-point end slope of H(B)
mu_pchip = 1.0 / (MU0 * nu0)
steel = {"permeability_of_the_interpolated_table_at_zero_field": dict(chord_to_first_point=mu_chord, pchip_end_slope=mu_pchip),
         "data_sheet": dict(xc06_hc_a_per_m="<= 100", xc06_first_table_point="0.32 T at 100 A/m", netic_s3_6_initial_permeability=[300, 500],
                            netic_s3_6_maximum_permeability=[3500, 6000]), "cases": {}}
for r_in in (60e-3, 70e-3, 75e-3):
    for mu in (mu_pchip, 1000.0, 500.0, 300.0, 150.0):
        s_cyl = cylinder_factor(mu, r_in, r_in + 1.5e-3)
        s_sph = sphere_factor(mu, r_in, r_in + 1.5e-3)
        # wall flux density when 50 uT is applied (cylinder, transverse): B_wall ~ 2 B R / t (1 - 1/S); H in the wall
        bw = 2 * 50e-6 * r_in / 1.5e-3 * (1 - 1 / s_cyl)
        steel["cases"][f"r {r_in*1e3:.0f} mm, mu {mu:.0f}"] = dict(cylinder_transverse=s_cyl, sphere=s_sph, wall_b_mt_at_50ut=bw * 1e3,
                                                                    wall_h_a_per_m_at_50ut=bw / (MU0 * mu))
steel["memo_planar_fe_factor"] = {"60 mm": 34, "70 mm": 30, "75 mm": 28}
# factor against the applied field for a permeability curve that starts at the data-sheet initial value and joins the
# XC06 table at its first point (linear rise in H below 100 A/m, the Rayleigh form; table chords above) - illustration (E)
h_full = np.array([100.0, 500.0, 1000.0, 2000.0, 5000.0])
b_full = np.array([0.32, 1.29, 1.49, 1.61, 1.73])


def mu_of_h(h, mu_i):
    if h <= 100.0:
        return mu_i + (mu_chord - mu_i) * h / 100.0
    return float(np.interp(h, h_full, b_full)) / (MU0 * h)


amp = {}
for mu_i in (300.0, 500.0):
    row = {}
    for be in (10e-6, 50e-6, 200e-6, 1e-3, 5e-3):
        mu = mu_i
        for _ in range(300):
            s_c = cylinder_factor(mu, 70e-3, 71.5e-3)
            h_w = 2 * be * 70e-3 / 1.5e-3 * (1 - 1 / s_c) / (MU0 * mu)
            mu = 0.7 * mu + 0.3 * mu_of_h(h_w, mu_i)
        row[f"{be*1e6:.0f} uT"] = dict(factor=cylinder_factor(mu, 70e-3, 71.5e-3), wall_h_a_per_m=h_w, permeability=mu)
    amp[f"initial permeability {mu_i:.0f}"] = row
steel["factor_against_applied_field_r70"] = amp
print("steel factor against applied field", {k: {kk: round(vv["factor"], 1) for kk, vv in val.items()} for k, val in amp.items()}, flush=True)
out["steel_can"] = steel
print("steel table mu at zero field: chord", round(mu_chord), "pchip", round(mu_pchip))
for k, val in steel["cases"].items():
    if "r 70" in k:
        print("  ", k, {kk: round(vv, 2) for kk, vv in val.items()}, flush=True)

# leakage of the XA ring on candidate can surfaces (can radius = half length), to judge where mu-metal could sit
xa = v.halbach_rings([(12, 18.1622e-3), (18, 29.6575e-3)], 7e-3, 36e-3, 0.4789e-3, 1.105 * 0.9745)
leak = {}
for r_can in (60e-3, 70e-3, 85e-3, 100e-3, 120e-3):
    ph = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    zs = np.linspace(-r_can, r_can, 21)
    side = np.array([[r_can * math.cos(p), r_can * math.sin(p), z] for z in zs for p in ph])
    rr = np.linspace(2e-3, r_can, 12)
    cap = np.array([[r * math.cos(p), r * math.sin(p), r_can] for r in rr for p in ph])
    bs = np.linalg.norm(xa.field(side), axis=1)
    bc = np.linalg.norm(xa.field(cap), axis=1)
    leak[f"{r_can*1e3:.0f} mm"] = dict(side_wall_mean_mt=float(bs.mean() * 1e3), side_wall_max_mt=float(bs.max() * 1e3), end_cap_max_mt=float(bc.max() * 1e3),
                                       wall_flux_density_bound_t_for_1mm=float(2 * bs.mean() * r_can / 1e-3))
out["xa_leakage_on_can_surfaces"] = dict(rows=leak, memo={"60 mm": [2.4, 25], "70 mm": [1.3, 10]},
                                         note="free-space field of the ring where the can would be; bound 2 B R / t is the memo's own upper estimate")
print("XA leakage on cans", {k: (round(val["side_wall_mean_mt"], 2), round(val["end_cap_max_mt"], 1), round(val["wall_flux_density_bound_t_for_1mm"], 3)) for k, val in leak.items()}, flush=True)
# what a 1 mm mu-metal can of larger radius would give if its incremental permeability stays at 2e4 to 5e4 (E)
out["mumetal_can_larger_radius_estimate"] = {f"r {r*1e3:.0f} mm, mu {mu:.0f}": cylinder_factor(mu, r, r + 1e-3) for r in (85e-3, 100e-3, 120e-3) for mu in (1e4, 2e4, 5e4)}

# ------------------------------------------------------------------ D distance for a 2.3 uT swing against the shielding factor
dist = {}
for name, mom in (("twin_three_block_146", m_marble), ("plate_48_cubes_113", m_plate)):
    dist[name] = {f"S = {s:g}": (4e-7 * mom / (s * 2.3e-6)) ** (1 / 3) for s in (1, 4.1, 6.2, 11.4, 30)}
    dist[name]["swing_at_1m_ut"] = 4e-7 * mom * 1e6
out["distance_for_2p3ut_swing_m"] = dist
print("distance", dist, flush=True)

# ------------------------------------------------------------------ E lock
TAU_LIA, TAU_COIL, TAU_EDDY, CAPTURE = 3e-3, 1.85e-3, 0.4e-3, 11.0


def residual_analytic(fc, f_dist, amp, noise):
    """rms error of the loop for a sine disturbance (uT peak) plus white discriminator noise (uT/rtHz, one-sided)."""
    def loop(f):
        s = 2j * math.pi * f
        return (2 * math.pi * fc / s) / ((1 + s * TAU_LIA) * (1 + s * TAU_COIL) * (1 + s * TAU_EDDY))
    sine = amp / math.sqrt(2) * abs(1 / (1 + loop(f_dist)))
    ff = np.geomspace(1e-3, 5e3, 20000)
    tn = np.abs(loop(ff) / (1 + loop(ff))) ** 2
    nrms = noise * math.sqrt(float(np.trapezoid(tn, ff)))
    pm = 180 + math.degrees(np.angle(loop(_unity(loop))))
    return sine, nrms, math.hypot(sine, nrms), pm


def _unity(loop):
    ff = np.geomspace(0.1, 2000, 200000)
    return float(ff[np.argmin(np.abs(np.abs(loop(ff)) - 1))])


def simulate(fc, amp, noise, f_dist=1.0, t_end=30.0, dt=2e-4, seed=0, tau=(TAU_LIA, TAU_COIL, TAU_EDDY), capture=CAPTURE):
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    t = np.arange(n) * dt
    dist_ = amp * np.sin(2 * math.pi * f_dist * t)
    nz = rng.normal(0, noise / math.sqrt(2 * dt), n)
    ki = 2 * math.pi * fc
    y1 = integ = bc = bf = 0.0
    err = np.empty(n)
    lost = False
    for k in range(n):
        e = dist_[k] + bf
        meas = e / (1 + (e / capture) ** 2) + nz[k]
        y1 += dt / tau[0] * (meas - y1)
        integ -= ki * y1 * dt
        bc += dt / tau[1] * (integ - bc)
        bf += dt / tau[2] * (bc - bf)
        err[k] = e
        if abs(e) > 3 * capture:
            lost = True
    return float(np.sqrt(np.mean(err[t > 5] ** 2))), float(np.abs(err[t > 5]).max()), lost


chk = simulate(10.0, 29.0, 0.0, tau=(1e-5, 1e-5, 1e-5), capture=1e9, dt=1e-5, t_end=8.0)
out["validation"]["loop_simulation_vs_closed_form"] = float(chk[0] / (29.0 / math.sqrt(1 + 100.0) / math.sqrt(2)) - 1)
lock = {}
swing_1m_peak = 29.0                # uT, memo: the stray field of the 146 A m2 magnet on its axis at 1 m, waved at 1 Hz
for s_can in (34.0, 30.0, 11.4, 6.2, 4.1, 1.0):
    for fc in (3.0, 10.0, 30.0):
        for noise in (0.4, 0.1):
            amp = swing_1m_peak / s_can
            sine, nrms, tot, pm = residual_analytic(fc, 1.0, amp, noise)
            rms_td, peak_td, lost = simulate(fc, amp, noise)
            lock[f"S {s_can:g}, fc {fc:g} Hz, noise {noise:g}"] = dict(disturbance_ut_peak=amp, analytic_sine_rms_ut=sine, analytic_noise_rms_ut=nrms,
                                                                        analytic_total_rms_ut=tot, phase_margin_deg=pm,
                                                                        time_domain_rms_ut=rms_td, time_domain_peak_ut=peak_td, lost_lock=lost)
out["lock_at_1m"] = dict(cases=lock, memo_values_can_factor_34={"3 Hz": [0.94, 0.30], "10 Hz": [1.75, 0.43]},
                         memo_values_unshielded={"3 Hz": "lost", "10 Hz": [3.1, 2.2], "30 Hz": [3.7, 1.06]})
for k, val in lock.items():
    print(k, "rms analytic %.2f, time domain %.2f, peak %.1f, lost %s, PM %.0f" % (val["analytic_total_rms_ut"], val["time_domain_rms_ut"],
                                                                                 val["time_domain_peak_ut"], val["lost_lock"], val["phase_margin_deg"]), flush=True)

out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("validation", out["validation"])
print("seconds", round(out["run_seconds"], 1))
