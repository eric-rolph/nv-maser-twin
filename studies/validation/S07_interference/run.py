"""S07 - interference at the Larmor frequencies with the body as antenna, and what removes it.

  V  solver checks: capacitance of a sphere, of a sphere over a ground plane and of guarded
     parallel plates (panel method); coaxial cylinders, layered plates and a ring wire over a plane
     (finite volumes); coil inductance; least-squares cancellation against its theoretical residual
  A  near field: capacitance of every coil turn, of the electrostatic screen and of the RF foil to
     the skin, with and without a slotted screen (finite volumes in r, z with the real dielectrics)
  B  far field: capacitance matrix of body, head, tether braid with base unit, and earth, and the
     charge a vertical field induces on each (panel method, standing and lying subject)
  C  circuit: body-to-head voltage per volt per metre, EMF in the coil, hardware rejection against
     ground-contact impedance, screen leakage and coil balance
  D  sources: man-made noise (ITU-R P.372), carriers, converters; interference over thermal noise
  E  virtual receiver in the time domain: signal channel, reference coil and skin electrode,
     coupling that drifts with motion, weights fitted per shot or stale, number of references
     against number of interferers, converter harmonics, the 2.5 MHz carrier
  F  what the acceptance test T-V16 must contain to catch a defective head

Run:   python studies/validation/S07_interference/run.py            (about 2 min, 2 threads)
       python studies/validation/S07_interference/run.py --quick    (coarser meshes, under a minute)
Writes results.json and fig_*.png next to this file.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import emlib as em  # noqa: E402
from vp import Record, basis  # noqa: E402

QUICK = "--quick" in sys.argv
SEED = 7
t_start = time.time()
b = basis()
rec = Record("S07", "Interference with the body as antenna", __file__, quick=QUICK, seed=SEED)
rng = np.random.default_rng(SEED)
KB, T0, C_LIGHT, MM = 1.380649e-23, 290.0, 2.99792458e8, 1e-3


def say(*a):
    print(f"[{time.time() - t_start:6.1f} s]", *a, flush=True)


# ====================================================================== inputs
F_ST = np.array(b["plate_larmor_Hz"])
DEPTH = np.array(b["plate_depth_m"])
R_COIL = np.array(b["coil_resistance_total_ohm"])
L_COIL = b["coil_inductance_H"]
BW_SLICE = np.array(b["seq_slice_bandwidth_Hz"])
T_SYS = b["rx_system_noise_temperature_max_K"]
LIMIT, GOAL = b["emi_noise_with_subject_max_ratio"], b["emi_noise_with_subject_goal_ratio"]
REJ_MIN_DB = b["emi_hardware_rejection_min_dB"]
N_REF_MIN = b["emi_reference_channels_min_count"]
F_STD = b["emi_standard_frequency_inside_band_Hz"]
emi2 = b["requirements"]["REQ-EMI-002"]["value"]
import re  # noqa: E402

Z_GC, LEAK, BAL = (float(re.search(p, emi2).group(1)) for p in (r"contact ([\d.]+) ohm", r"leakage ([\d.]+) %", r"balance ([\d.]+) %"))
LEAK, BAL = LEAK / 100, BAL / 100
GUARD_HZ = float(re.search(r"f0 \+- ([\d.]+) kHz", b["requirements"]["REQ-EMI-005"]["value"]).group(1)) * 1e3
for key in ("plate_larmor_Hz", "plate_depth_m", "coil_resistance_total_ohm", "coil_inductance_H", "coil_q_model", "seq_slice_bandwidth_Hz", "seq_echo_spacing_s",
            "seq_echo_count", "seq_repetition_time_s", "rf_dead_time_passive_s", "rf_pulse_180_s", "rx_system_noise_temperature_max_K",
            "emi_noise_with_subject_max_ratio", "emi_noise_with_subject_goal_ratio", "emi_hardware_rejection_min_dB", "emi_reference_channels_min_count",
            "emi_standard_frequency_inside_band_Hz", "coil_turns_count", "coil_radius_inner_m", "coil_radius_outer_m", "coil_wire_diameter_m",
            "coil_wire_centre_to_skin_m", "head_cover_thickness_m", "rf_shield_behind_coil_m", "sys_tether_length_m", "plate_gradient_T_per_m"):
    rec.input(key, b[key], "design_basis.yaml")
rec.input("ground contact ohm, screen leakage, coil balance, converter guard band Hz", [Z_GC, LEAK, BAL, GUARD_HZ], "parsed from the texts of REQ-EMI-002 and REQ-EMI-005")
R_COIL_V2 = np.array([0.1163, 0.1124, 0.1081, 0.1036])
rec.input("coil resistance of the second verification ohm", R_COIL_V2, "signal report 4.2 (35 um foil); used for the second case of the thermal reference")
GEO = dict(board=(0.082, 0.106), former_r=0.022, eps_cover=2.9, eps_former=4.5, screen_gap=0.13e-3, housing_depth=0.038, tether_d=0.013,
           base=(0.30, 0.25, 0.12), body=(0.35, 0.20, 1.75), sole=0.02, couch=0.60)
rec.input("geometry and dielectrics not in the YAML", GEO,
          "board 82 x 106 mm, former 44 mm, permittivities 2.9 and 4.5, 0.13 mm more for the screen: second verification, safety report 4.6 and 4.7 (E); "
          "housing depth, tether 13 mm, base unit 300 x 250 x 120 mm: system memo 4.2 (E); body as a box 0.35 x 0.20 x 1.75 m (E), soles 20 mm, couch 0.6 m (E)")
ITU = {"business": (76.8, 27.7, 11.0, 8.4), "residential": (72.5, 27.7, 10.6, 5.8), "rural": (67.2, 27.7, 9.2, 6.8)}
rec.input("man-made noise: c, d of Fam = c - d log10(f/MHz); upper decile with time and with location, dB", ITU,
          "L: Rec. ITU-R P.372-7, Table 1 and Table 2, read in the PDF (the rural location decile 6.8 is from memory, UNVERIFIED); later editions keep the table")
ALLOC = [(2065, 2107, "maritime mobile"), (2107, 2170, "fixed, mobile"), (2170, 2173.5, "maritime mobile"), (2173.5, 2190.5, "mobile, distress and calling (2182 kHz)"),
         (2190.5, 2194, "maritime mobile"), (2194, 2300, "fixed, mobile"), (2300, 2495, "fixed, mobile, broadcasting (120 m tropical band)"),
         (2495, 2505, "standard frequency and time signal (2500 kHz)"), (2505, 2850, "fixed, mobile"), (2850, 3025, "aeronautical mobile (R)"),
         (3025, 3155, "aeronautical mobile (OR)"), (3155, 3230, "fixed, mobile")]
rec.input("allocations 2065 to 3230 kHz, Region 2 and United States", ALLOC, "L: FCC Online Table of Frequency Allocations, 47 CFR 2.106, read in the PDF")
P_WWV = 2500.0
rec.input("standard-frequency transmitter on 2.5 MHz, W", P_WWV, "L: NIST page of radio station WWV, as cited by the design basis (not re-opened here)")
CISPR_QP_DBUV = 56.0
rec.input("conducted emission limit of class B equipment, 0.5 to 5 MHz, quasi-peak dB(uV) in 9 kHz", CISPR_QP_DBUV,
          "CISPR 32 / 15 as quoted by two application notes found by search; the standard itself was not opened: UNVERIFIED")
EL_NOISE, REFCOIL = 5e-9, dict(turns=10, radius=0.005, q=30.0, preamp=1.0e-9)
rec.input("reference channels: electrode buffer noise V/rtHz; reference coil", [EL_NOISE, REFCOIL], "E: junction-FET buffer class; a 10-turn 10 mm coil, tuned (Q 30) or not")
C_ISO = {"floating, 100 pF across the isolation": 100e-12, "floating, 1 nF across the isolation": 1e-9, "base unit earthed": None}
rec.input("base unit to earth", {k: v for k, v in C_ISO.items()}, "E: capacitance across a supply with two means of patient protection is of the order 0.1 to 1 nF; no data sheet opened")
LIT = dict(unmitigated=(55.0, 85.0), mitigated=(1.2, 1.25))
rec.input("published noise with a subject, x thermal: unshielded, and after grounding and shielding", LIT, "L via the receive memo 4.6 and VI claim 26 (Lena 2026); not re-opened here")
DRIFT = dict(breathing_hz=0.25, breathing=0.05, tremor_hz=(8.0, 12.0), tremor=0.005)
rec.input("motion: breathing and tremor as fractions of the body voltage and of the coil-to-skin coupling", DRIFT, "E: no measured data opened; swept below")

# ====================================================================== V solver checks
say("V solver checks")
NS = 8 if QUICK else 12
c_s, _ = em.Bem({"s": em.sphere(0.1, NS)}, ground=False).solve()
rec.validate("capacitance of a sphere, panel method", c_s[0, 0], 4 * math.pi * em.EPS0 * 0.1, 1e-2, "4 pi eps0 R")
hh, al = 0.25, math.acosh(2.5)
c_g, s_g = em.Bem({"s": em.sphere(0.1, NS, centre=(0, 0, hh))}, ground=True).solve()
rec.validate("capacitance of a sphere over a ground plane (image charges)", c_g[0, 0],
             4 * math.pi * em.EPS0 * 0.1 * math.sinh(al) * sum(1 / math.sinh(k * al) for k in range(1, 200)), 1e-2, "image series, Smythe 5.08")
ln = em.graded(0.2, 0.02, (0.0, 0.06, 0.01))
bm = em.Bem({n: em.plate((0, 0, 0.5 + k * 0.005), (1, 0, 0), (0, 1, 0), 0.2, 0.2, 0.02, lines_u=ln, lines_v=ln) for n, k in (("lo", -1), ("mid", 0), ("hi", 1))}, ground=False)
q = np.linalg.solve(bm.matrix(), (bm.owner == 1).astype(float))
cen = (bm.owner == 1) & (np.abs(bm.p["c"][:, 0]) < 0.02) & (np.abs(bm.p["c"][:, 1]) < 0.02)
rec.validate("parallel plates: charge density at the centre of a plate between two earthed plates 5 mm away", q[cen].sum() / (4 * bm.p["a"] * bm.p["b"])[cen].sum(),
             2 * em.EPS0 / 0.005, 1e-2, "2 eps0 V / d")
ax = em.Axi(em.lines([0, 0.001, 0.004, 0.005], lambda r: 2.5e-5 if r < 0.002 else 1e-4), np.linspace(0, 0.01, 11))
ax.conductor("in", ax.R < 0.001)
ax.conductor("out", ax.R > 0.004)
rec.validate("coaxial cylinders, finite volumes", -ax.solve()[0, 1], 2 * math.pi * em.EPS0 * 0.01 / math.log(4.0), 1e-2, "2 pi eps0 L / ln(b/a)")
ax = em.Axi(np.linspace(0, 0.02, 41), em.lines([0, 0.0007, 0.002], lambda z: 5e-5))
ax.eps[ax.Z < 0.0007] = 2.9
ax.boundary(-1, "lo")
ax.boundary(1, "hi")
rec.validate("parallel plates with two dielectric layers, finite volumes", -ax.solve()[0, 1], em.EPS0 * math.pi * 0.02**2 / (0.0007 / 2.9 + 0.0013), 1e-6, "series capacitors")
H_NEAR = 5e-5 if QUICK else 2.5e-5
ax = em.Axi(em.lines([0, 0.0105, 0.0165, 0.04], lambda r: H_NEAR if abs(r - 0.0135) < 0.003 else 4e-4), em.lines([0, 0.004, 0.03], lambda z: H_NEAR if z < 0.004 else 5e-4))
ax.conductor("wire", (ax.R - 0.0135) ** 2 + (ax.Z - 0.0012) ** 2 < 0.0005**2)
ax.boundary(-1, "plane")
rec.validate("ring of round wire over a plane, finite volumes on the cell size of the study", -ax.solve()[0, 1],
             2 * math.pi * 0.0135 * 2 * math.pi * em.EPS0 / math.acosh(2.4), 1e-2, "wire over a plane, 2 pi eps0 / acosh(h/a) per length")


def itu_field(f, env, excess_db=0.0):
    """Median man-made noise field, V/m per root hertz (short vertical monopole over ground, P = E^2 lambda^2 / (640 pi^2))."""
    c, d = ITU[env][:2]
    fam = c - d * math.log10(f / 1e6) + excess_db
    return math.sqrt(10 ** (fam / 10) * KB * T0 * 640 * math.pi**2) / (C_LIGHT / f)


rec.validate("field strength of F_a = 0 dB at 1 MHz in 1 Hz (dB below 1 uV/m)", -20 * math.log10(itu_field(1e6, "business", -76.8) / 1e-6), 95.5, 0.05,
             "Rec. ITU-R P.372-7 equation (7): E_n = F_a + 20 log f_MHz + B - 95.5", relative=False)


# ---- least-squares cancellation against theory
def cn(n, k=None):
    shape = (n,) if k is None else (k, n)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)


def fit(primary, refs, taps=1):
    """Least-squares weights of the references (with `taps` shifts each) that best explain the primary."""
    cols = [np.roll(r, d) for r in refs for d in range(-(taps // 2), taps // 2 + 1)]
    a = np.array(cols).T
    w, *_ = np.linalg.lstsq(a, primary, rcond=None)
    return w


def apply(primary, refs, w, taps=1):
    cols = [np.roll(r, d) for r in refs for d in range(-(taps // 2), taps // 2 + 1)]
    return primary - np.array(cols).T @ w


def theory(h, g, sig_r=1.0, n=None, k=None):
    """Residual r.m.s. over thermal for interferers of unit power: couplings h (primary) and g (references x interferers)."""
    h, g = np.atleast_1d(h).astype(complex), np.atleast_2d(g).astype(complex)
    e = 1.0 + np.real(h @ np.linalg.solve(np.eye(len(h)) + g.conj().T @ g / sig_r**2, h.conj()))
    if n:
        e *= 1 - k / n
    return math.sqrt(e)


NV = 40000
for label, h, g in (("one interferer, one reference", [85.0], [[100.0]]), ("one interferer, weak reference", [30.0], [[20.0]]),
                    ("two interferers, two references", [60.0, 40.0 * np.exp(1j)], [[80.0, 30.0j], [20.0, 90.0]])):
    h, g = np.array(h, dtype=complex), np.array(g, dtype=complex)
    s = cn(NV, len(h))
    prim = cn(NV) + h @ s
    refs = [cn(NV) + g[j] @ s for j in range(len(g))]
    res = apply(prim, refs, fit(prim, refs))
    rec.validate(f"cancellation of synthetic interference of known coupling: {label}", float(np.sqrt(np.mean(np.abs(res) ** 2))), theory(h, g, 1.0, NV, len(g)),
                 5e-2, "Wiener residual 1 + h^T (I + G^H G / s^2)^-1 h*, times (1 - K/N) for the fit on the same record")


# ====================================================================== A near field
say("A near field between coil and skin")
N_T = b["coil_turns_count"]
R_T = np.linspace(b["coil_radius_inner_m"], b["coil_radius_outer_m"], N_T)
A_W = b["coil_wire_diameter_m"] / 2
COVER = b["head_cover_thickness_m"]
D_SH = b["rf_shield_behind_coil_m"]
R_BOARD = math.sqrt(GEO["board"][0] * GEO["board"][1] / math.pi)


def near_field(screen=None, front_eps=1.0, h=H_NEAR, lift=0.0):
    """Capacitances (F) between turns, screen, skin and foil.  screen = (pitch, slot) of a comb of rings 35 um thick on the cover, or None;
    lift = air gap between the skin and the cover (the head not pressed on)."""
    zc = b["coil_wire_centre_to_skin_m"] + (GEO["screen_gap"] if screen else 0.0) + lift
    z_foil = zc + D_SH
    t_s = 5e-5
    cover0, cover1 = lift, lift + COVER
    fine_r = (lambda r: h) if screen else (lambda r: h if R_T[0] - 1.5 * MM < r < R_T[-1] + 1.5 * MM else 2e-4)
    rl = em.lines([0, R_T[0] - 1.5 * MM, R_T[-1] + 1.5 * MM, GEO["former_r"], R_BOARD], lambda r: fine_r(r) if r < GEO["former_r"] else 4e-4)
    zl = em.lines([0, cover0, cover1, cover1 + t_s, zc + A_W + 0.3 * MM, z_foil], lambda z: h if z < zc + A_W + 0.3 * MM else 1.5e-4)
    a = em.Axi(rl, zl)
    a.eps[:] = front_eps
    a.eps[(a.R < GEO["former_r"]) & (a.Z > cover1)] = GEO["eps_former"]
    a.eps[(a.Z > cover0) & (a.Z < cover1)] = GEO["eps_cover"]
    for i, rt in enumerate(R_T):
        a.conductor(f"turn {i + 1}", (a.R - rt) ** 2 + (a.Z - zc) ** 2 < A_W**2)
    if screen:
        pitch, slot = screen
        a.conductor("screen", (a.Z > cover1) & (a.Z < cover1 + t_s) & (a.R < GEO["former_r"]) & (np.mod(a.R, pitch) > slot))
    a.boundary(-1, "skin")
    a.boundary(1, "foil")
    cap = a.solve()
    nm = a.names
    sk, fo = nm.index("skin"), nm.index("foil")
    out = {"turn_skin": np.array([-cap[nm.index(f"turn {i + 1}"), sk] for i in range(N_T)]), "foil_skin": -cap[fo, sk],
           "turn_foil": np.array([-cap[nm.index(f"turn {i + 1}"), fo] for i in range(N_T)]), "cells": a.shape, "asymmetry": a.asymmetry}
    if screen:
        sc = nm.index("screen")
        out["screen_skin"] = -cap[sc, sk]
        out["turn_screen"] = np.array([-cap[nm.index(f"turn {i + 1}"), sc] for i in range(N_T)])
    return out


nf = {"no screen, hollow front": near_field(None, 1.0), "no screen, solid front": near_field(None, GEO["eps_cover"])}
SCREENS = {"comb 2 mm pitch, 0.5 mm slots": (2e-3, 0.5e-3), "comb 2 mm pitch, 0.2 mm slots": (2e-3, 0.2e-3), "comb 1 mm pitch, 0.1 mm slots": (1e-3, 0.1e-3)}
if QUICK:
    SCREENS = {k: SCREENS[k] for k in list(SCREENS)[:2]}
for k, v in SCREENS.items():
    nf[k] = near_field(v, 1.0)
    say(f"  {k}: coil to skin {nf[k]['turn_skin'].sum() * 1e12:.3f} pF, screen to skin {nf[k]['screen_skin'] * 1e12:.1f} pF")
# turn voltages from the inductance matrix with the image of every turn in the foil
m_ind = np.array([[(em.loop_self(R_T[i], A_W) if i == j else em.loop_mutual(R_T[i], R_T[j], 0.0)) - em.loop_mutual(R_T[i], R_T[j], 2 * D_SH) for j in range(N_T)]
                  for i in range(N_T)])
l_model = float(m_ind.sum())
rec.validate("inductance of the five turns over the foil (H)", l_model, L_COIL, 2e-2, "coil_inductance_H of the basis; loops with images, elliptic integrals")
v_turn = m_ind.sum(axis=1) / l_model
p_turn = np.cumsum(v_turn) - v_turn / 2                                   # mean potential of each turn over the tank voltage, inner end earthed
base_nf = nf["no screen, hollow front"]
c_sum = float(base_nf["turn_skin"].sum())
c_eff_se = float(base_nf["turn_skin"] @ p_turn)
p_null = c_eff_se / c_sum                                                 # electrical zero that nulls the coil for a common body voltage
c_eff_sym = float(abs(base_nf["turn_skin"] @ (p_turn - 0.5)))
A_ = {"coil_to_skin_pF_per_turn": (base_nf["turn_skin"] * 1e12).tolist(), "coil_to_skin_pF": c_sum * 1e12, "turn_voltage_shares": v_turn.tolist(),
      "effective_pF_single_ended_inner_end_earthed": c_eff_se * 1e12, "effective_pF_symmetric_feed": c_eff_sym * 1e12,
      "balance_single_ended": c_eff_se / c_sum, "balance_symmetric_feed": c_eff_sym / c_sum, "electrical_zero_that_nulls_the_coil": p_null,
      "foil_to_skin_pF": {k: v["foil_skin"] * 1e12 for k, v in nf.items()},
      "screens": {k: {"coil_to_skin_pF": nf[k]["turn_skin"].sum() * 1e12, "leakage": float(nf[k]["turn_skin"] @ p_turn) / c_eff_se,
                      "leakage_of_the_total": nf[k]["turn_skin"].sum() / c_sum, "screen_to_skin_pF": nf[k]["screen_skin"] * 1e12,
                      "coil_to_screen_pF": nf[k]["turn_screen"].sum() * 1e12} for k in SCREENS},
      "coil_to_foil_pF": base_nf["turn_foil"].sum() * 1e12, "cells": list(base_nf["cells"])}
LIFTS = (0.05e-3, 0.1e-3, 0.3e-3, 1.0e-3)
lifted = {lf: near_field(None, 1.0, lift=lf) for lf in LIFTS}
A_["effective_capacitance_over_its_value_pressed_on_when_the_head_lifts_by_mm"] = {f"{lf * 1e3:g}": float(v["turn_skin"] @ p_turn) / c_eff_se for lf, v in lifted.items()}
CONTACT_PER_01MM = 1 - float(lifted[0.1e-3]["turn_skin"] @ p_turn) / c_eff_se
rec.output("near_field", A_)
say(f"  coil to skin {c_sum * 1e12:.1f} pF, effective {c_eff_se * 1e12:.1f} pF single-ended, {c_eff_sym * 1e12:.2f} pF with a symmetric feed; L {l_model * 1e9:.1f} nH")

# ====================================================================== B far field
say("B far field: body, head, tether and base unit over earth")
HF, HC = (0.012, 0.09) if QUICK else (0.007, 0.06)
GAP = b["coil_wire_centre_to_skin_m"] + D_SH


def scene(posture):
    bx, by, bz = GEO["body"]
    e = np.eye(3)
    if posture == "standing":
        zc = GEO["sole"] + bz / 2
        zh = 1.10
        body = em.box((0, 0, zc), (bx, by, bz), HC, fine=(1, 1.0, (zh - zc, 0.0), 0.16, HF))
        head = em.plate((0, by / 2 + GAP, zh), e[0], e[2], GEO["board"][0], GEO["board"][1], HF)
        y0, zt = by / 2 + GAP + GEO["housing_depth"], zh
    else:
        zc = GEO["couch"] + by / 2
        body = em.box((0, 0, zc), (bz, bx, by), HC, fine=(2, 1.0, (0.2, 0.0), 0.16, HF))
        head = em.plate((0.2, 0, zc + by / 2 + GAP), e[0], e[1], GEO["board"][0], GEO["board"][1], HF)
        y0, zt = 0.06, zc + by / 2 + GAP + GEO["housing_depth"]
    x0 = 0.0 if posture == "standing" else 0.2
    ell, d = b["sys_tether_length_m"], GEO["tether_d"]
    tube = [em.plate((x0 + sx * d / 2, y0 + ell / 2, zt + sz * d / 2), e[1], e[2] if sx else e[0], ell, d, 0.05, d) for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    base = em.box((x0, y0 + ell + GEO["base"][1] / 2, zt - 0.06), GEO["base"], 0.06)
    return em.Bem({"body": body, "head": head, "tether and base unit": em.join(tube + [base])}, ground=True)


far = {}
for posture in ("standing", "lying on a couch"):
    bm = scene("standing" if posture == "standing" else "lying")
    cap, s = bm.solve()
    far[posture] = dict(cap=cap, s=s, panels=bm.n)
    v_oc = -np.linalg.solve(cap, s)                                       # potentials of the floating conductors per V/m
    far[posture]["open_circuit_m"] = v_oc
    say(f"  {posture}: {bm.n} panels; body to earth {(cap[0].sum()) * 1e12:.0f} pF, body to head plate {-cap[0, 1] * 1e12:.1f} pF, "
        f"body alone floats at {abs(s[0] / cap[0, 0]):.2f} V per V/m")
st = far["standing"]
f_mid = float(np.sqrt(F_ST[0] * F_ST[-1]))
i_sc_model = 2 * math.pi * 1e6 * abs(st["s"][0]) * 1e3                    # mA per V/m per MHz, body earthed
i_sc_gandhi = 0.108 * GEO["body"][2] ** 2
B_ = {p: {"panels": v["panels"], "maxwell_matrix_pF": (v["cap"] * 1e12).tolist(), "order": ["body", "head plate", "tether and base unit"],
          "body_to_earth_pF": float(v["cap"][0].sum() * 1e12), "body_to_head_plate_pF": float(-v["cap"][0, 1] * 1e12),
          "body_to_tether_and_base_pF": float(-v["cap"][0, 2] * 1e12), "tether_and_base_to_earth_pF": float(v["cap"][2].sum() * 1e12),
          "induced_charge_pC_per_V_per_m": (v["s"] * 1e12).tolist(), "floating_potentials_V_per_V_per_m": np.abs(v["open_circuit_m"]).tolist()} for p, v in far.items()}
B_["short_circuit_current_of_the_earthed_standing_body_mA_per_V_per_m_per_MHz"] = {"panel model (box 0.35 x 0.20 x 1.75 m)": i_sc_model,
                                                                                   "0.108 h^2 (empirical, Gandhi and others)": i_sc_gandhi}
rec.output("far_field", B_)
rec.note(f"Plausibility of the body model, not a solver check: the earthed standing box draws {i_sc_model:.2f} mA per V/m per MHz; the empirical "
         f"expression 0.108 h^2 f E gives {i_sc_gandhi:.2f} (known to this study only through a search summary of a National Academies report: UNVERIFIED).")


# ====================================================================== C circuit
say("C circuit")
L_BRAID = 2e-7 * b["sys_tether_length_m"] * (math.log(2 * b["sys_tether_length_m"] / (GEO["tether_d"] / 2)) - 1.0)
AREA_BOARD = GEO["board"][0] * GEO["board"][1]


def delta_v(f, posture="standing", near="no screen, hollow front", z_gc=None, iso="floating, 100 pF across the isolation"):
    """Body minus head-ground voltage, and current in the braid, per V/m of vertical field (complex)."""
    w = 2 * math.pi * f
    cap = far[posture]["cap"].copy()
    extra = nf[near]["foil_skin"] + nf[near]["turn_skin"].sum() + nf[near].get("screen_skin", 0.0) - em.EPS0 * AREA_BOARD / GAP
    cap[0, 0] += extra                                                    # the real layers between skin and head ground replace the vacuum gap of the panel model
    cap[1, 1] += extra
    cap[0, 1] -= extra
    cap[1, 0] -= extra
    y = np.zeros((3, 3), dtype=complex)

    def link(i, j, adm):
        y[i, i] += adm
        if j is not None:
            y[j, j] += adm
            y[i, j] -= adm
            y[j, i] -= adm

    if z_gc is not None:
        link(0, 1, 1 / z_gc)
    link(1, 2, 1 / (1j * w * L_BRAID + 0.05))
    link(2, None, 1j * w * C_ISO[iso] if C_ISO[iso] is not None else 1 / 0.1)
    v = np.linalg.solve(1j * w * cap + y, -1j * w * far[posture]["s"])
    return v[0] - v[1], (v[1] - v[2]) / (1j * w * L_BRAID + 0.05), v


def emf_per_field(f, c_eff, **kw):
    """EMF in series with the coil per V/m: the current w C_eff dV injected along the winding, times w L."""
    dv, _, _ = delta_v(f, **kw)
    return (2 * math.pi * f) ** 2 * L_COIL * c_eff * abs(dv)


def c_eff(near="no screen, hollow front", balance=None):
    """Effective coil-to-skin capacitance: single-ended (balance None) or a fraction `balance` of the total capacitance."""
    ts = nf[near]["turn_skin"]
    return float(ts @ p_turn) if balance is None else float(balance * ts.sum())


E_TH = np.sqrt(4 * KB * T_SYS * R_COIL)                                   # V per root hertz in series with the coil
E_TH_V2 = np.sqrt(4 * KB * T_SYS * R_COIL_V2)
SCREEN_REQ = min(SCREENS, key=lambda k: abs(A_["screens"][k]["leakage"] - LEAK))
C_ = {"braid_inductance_uH": L_BRAID * 1e6, "thermal_emf_pV_per_rtHz": (E_TH * 1e12).tolist(), "thermal_emf_second_verification_pV_per_rtHz": (E_TH_V2 * 1e12).tolist()}
unmit = {}
for posture in far:
    for iso in C_ISO:
        dv, i_br, v = delta_v(f_mid, posture, iso=iso)
        unmit[f"{posture}; {iso}"] = {"body_minus_head_ground_V_per_V_per_m": abs(dv), "body_V_per_V_per_m": abs(v[0]),
                                      "emf_nV_per_V_per_m": emf_per_field(f_mid, c_eff(), posture=posture, iso=iso) * 1e9}
C_["unmitigated_at_2.5_MHz"] = unmit
REF_CASE = dict(posture="standing", iso="floating, 100 pF across the isolation")
e0 = emf_per_field(f_mid, c_eff(), **REF_CASE)


def rejection_db(z_gc=None, screen=None, balance=None, leak=None, **kw):
    """Hardware rejection of the body path relative to the head with no electrode, no screen and a single-ended coil."""
    kw = {**REF_CASE, **kw}
    near = screen or "no screen, hollow front"
    ce = c_eff(near, balance)
    if leak is not None:                                                    # a screen specified by its leakage alone, with the capacitance of the 2 mm comb
        near = SCREEN_REQ
        ce = (c_eff() if balance is None else balance * c_sum) * leak
    return 20 * math.log10(e0 / emf_per_field(f_mid, ce, near=near, z_gc=z_gc, **kw))


zs = [None, 1000.0, 300.0, 100.0, Z_GC, 20.0, 5.0]
C_["rejection_dB_by_ground_contact_alone"] = {("open" if z is None else f"{z:g} ohm"): rejection_db(z_gc=z) for z in zs}
C_["rejection_dB_by_ground_contact_alone_lying_or_earthed_base"] = {f"{p}; {iso}": 20 * math.log10(
    emf_per_field(f_mid, c_eff(), posture=p, iso=iso) / emf_per_field(f_mid, c_eff(), posture=p, iso=iso, z_gc=Z_GC)) for p in far for iso in C_ISO}
C_["rejection_dB_by_screen_alone"] = {**{k: rejection_db(screen=k) for k in SCREENS}, f"leakage {LEAK:g} as required": rejection_db(leak=LEAK)}
C_["rejection_dB_by_balance_alone"] = {"symmetric feed, equal capacitors": rejection_db(balance=c_eff_sym / c_sum), f"balance {BAL:g} as required": rejection_db(balance=BAL),
                                       "balance 0.5 %": rejection_db(balance=0.005)}
combo = {"all three at the values of the requirement": rejection_db(z_gc=Z_GC, leak=LEAK, balance=BAL),
         "ground contact and screen, single-ended coil": rejection_db(z_gc=Z_GC, leak=LEAK),
         "ground contact and balance, no screen": rejection_db(z_gc=Z_GC, balance=BAL),
         "screen and balance, ground contact open": rejection_db(leak=LEAK, balance=BAL),
         "screen absent or its ground lost, contact and balance kept": rejection_db(z_gc=Z_GC, balance=BAL),
         "all three, base unit earthed": rejection_db(z_gc=Z_GC, leak=LEAK, balance=BAL, iso="base unit earthed"),
         "all three, subject lying": rejection_db(z_gc=Z_GC, leak=LEAK, balance=BAL, posture="lying on a couch")}
C_["rejection_dB_combined"] = combo
grid = {f"contact {('open' if z is None else f'{z:g} ohm')}, leakage {lk:g}, balance {bl:g}": rejection_db(z_gc=z, leak=lk, balance=bl)
        for z in (None, 300.0, Z_GC) for lk in (0.1, LEAK, 0.01) for bl in (0.1, BAL)}
C_["rejection_dB_grid"] = grid
rec.output("circuit", C_)
say(f"  unmitigated: {abs(delta_v(f_mid, **REF_CASE)[0]):.3f} V between body and head ground per V/m; rejection with all three {combo['all three at the values of the requirement']:.0f} dB; "
    f"ground contact alone {C_['rejection_dB_by_ground_contact_alone'][f'{Z_GC:g} ohm']:.1f} dB")

# ====================================================================== D sources
say("D sources")
A_COIL = float(np.pi * (R_T**2).sum())                                    # turns times area
# A uniform RF field normal to a perfectly conducting disc of radius R (the foil): close to the disc B_z = B0 (2 z / pi) (2 R^2 - r^2) / (R^2 - r^2)^1.5
# (potential flow past a disc; on the axis the exact value is 1 - (2/pi) (acot(z/R) - (z/R) / (1 + (z/R)^2))).
foil_bz = lambda r, z: 2 * z / math.pi * (2 * R_BOARD**2 - r**2) / (R_BOARD**2 - r**2) ** 1.5  # noqa: E731
rec.validate("field in front of a conducting disc in a uniform field: near-disc expansion against the exact value on the axis", foil_bz(0.0, D_SH),
             1 - 2 / math.pi * (math.atan(R_BOARD / D_SH) - (D_SH / R_BOARD) / (1 + (D_SH / R_BOARD) ** 2)), 1e-2, "oblate-spheroidal solution of a disc broadside to a uniform field")
FOIL_FACTOR = float(sum(foil_bz(r, D_SH) * r**2 for r in R_T) / sum(r**2 for r in R_T))
rec.output("share_of_a_uniform_rf_field_that_reaches_the_coil_in_front_of_its_foil", FOIL_FACTOR)
D_ = {"stations": []}
for i, f in enumerate(F_ST):
    band = next((n for lo, hi, n in ALLOC if lo * 1e3 <= f < hi * 1e3), "outside the table read")
    row = {"depth_mm": DEPTH[i] * 1e3, "f_MHz": f / 1e6, "allocation": band, "thermal_nV_in_the_slice_band": float(E_TH[i] * math.sqrt(BW_SLICE[i]) * 1e9)}
    for env in ITU:
        en = itu_field(f, env)
        row[f"{env}: field nV/m/rtHz"] = en * 1e9
        row[f"{env}: body path over thermal, unmitigated, standing"] = emf_per_field(f, c_eff(), **REF_CASE) * en / E_TH[i]
        row[f"{env}: body path over thermal, unmitigated, lying"] = emf_per_field(f, c_eff(), posture="lying on a couch", iso=REF_CASE["iso"]) * en / E_TH[i]
        row[f"{env}: magnetic pickup over thermal"] = 2 * math.pi * f * A_COIL * FOIL_FACTOR * en / C_LIGHT / E_TH[i]
    D_["stations"].append(row)
i_ref = 2                                                                   # the 15 mm station, nearest to 2.5 MHz
k_res = emf_per_field(F_ST[i_ref], c_eff(), **REF_CASE) * itu_field(F_ST[i_ref], "residential") / E_TH[i_ref]
D_["indoor_excess_dB_that_gives_the_published_55_and_85_x_thermal"] = {p: [20 * math.log10(x / (emf_per_field(F_ST[i_ref], c_eff(), posture=p, iso=REF_CASE["iso"])
                                                                                               * itu_field(F_ST[i_ref], "residential") / E_TH[i_ref])) for x in LIT["unmitigated"]] for p in far}
# a compliant switching supply on the mains wiring of the room
v_cispr = 10 ** (CISPR_QP_DBUV / 20) * 1e-6
D_["class_B_converter_on_the_room_wiring"] = {"voltage_on_the_wiring_mV_in_9_kHz": v_cispr * 1e3, "field_mV_per_m_at_1_m_if_the_wiring_acts_as_a_1_m_monopole": v_cispr * 1e3,
                                              "body_path_over_thermal_in_9_kHz_unmitigated": emf_per_field(F_ST[i_ref], c_eff(), **REF_CASE) * v_cispr / (E_TH[i_ref] * math.sqrt(9e3))}
# carriers: field that makes a carrier equal to the thermal noise of the slice band, and of one 5 kHz bin of an echo spectrum
car = {}
for label, kw in (("unmitigated", {}), ("hardware as required", dict(z_gc=Z_GC, leak=LEAK, balance=BAL))):
    near = SCREEN_REQ if kw else "no screen, hollow front"
    ce = BAL * c_sum * LEAK if kw else c_eff()
    e1 = emf_per_field(F_STD, ce, near=near, z_gc=kw.get("z_gc"), **REF_CASE)
    car[label] = {"emf_nV_per_mV_per_m": e1 * 1e-3 * 1e9, "field_uV_per_m_equal_to_thermal_in_the_slice_band": E_TH[i_ref] * math.sqrt(BW_SLICE[i_ref]) / e1 * 1e6,
                  "field_uV_per_m_equal_to_thermal_in_a_5_kHz_bin": E_TH[i_ref] * math.sqrt(5e3) / e1 * 1e6}
D_["carrier_at_2.5_MHz"] = car
D_["standard_frequency_station_free_space_field_uV_per_m"] = {f"{d:g} km": math.sqrt(30 * P_WWV * 1.64) / (d * 1e3) * 1e6 for d in (100, 300, 1000, 3000)}
g10, g15 = b["plate_gradient_T_per_m"][1], b["plate_gradient_T_per_m"][2]
depth_std = float(np.interp(F_STD, F_ST[::-1], DEPTH[::-1]))
D_["depth_of_2.5_MHz_mm"] = depth_std * 1e3
rec.output("sources", D_)
say(f"  residential median, standing: {k_res:.2f} x thermal unmitigated; published 55 to 85 x needs "
    f"{D_['indoor_excess_dB_that_gives_the_published_55_and_85_x_thermal']['standing'][0]:.0f} to {D_['indoor_excess_dB_that_gives_the_published_55_and_85_x_thermal']['standing'][1]:.0f} dB more")

# ====================================================================== E virtual receiver
say("E virtual receiver")
FS = 250e3
ST = 1                                                                      # the 10 mm station carries the reference runs
TE, N_ECHO, TR = b["seq_echo_spacing_s"][ST], b["seq_echo_count"][ST], b["seq_repetition_time_s"][ST]
T_ACQ = TE - b["rf_pulse_180_s"][ST] - b["rf_dead_time_passive_s"][ST]
N_PER, N_WIN = int(round(TE * FS)), int(round(T_ACQ * FS))
N_SHOT = N_PER * N_ECHO
WIN = np.zeros(N_SHOT, dtype=bool)
for k in range(N_ECHO):
    WIN[k * N_PER + (N_PER - N_WIN) // 2: k * N_PER + (N_PER - N_WIN) // 2 + N_WIN] = True
T_AX = np.arange(N_SHOT) / FS
ECHO = np.zeros(N_SHOT)
for k in range(N_ECHO):
    c0 = k * N_PER + N_PER // 2
    ECHO[c0 - N_WIN // 2: c0 + N_WIN // 2] = np.exp(-0.5 * ((np.arange(-(N_WIN // 2), N_WIN // 2)) / (N_WIN / 6)) ** 2)
rec.output("receiver_model", {"sample_rate_Hz": FS, "station_mm": DEPTH[ST] * 1e3, "samples_per_shot": int(N_SHOT), "samples_in_the_acquisition_windows": int(WIN.sum()),
                              "window_s": T_ACQ, "echoes": int(N_ECHO)})


def sources(kinds, t0=0.0):
    """Unit-power complex baseband interferers over one shot."""
    out = []
    for kind in kinds:
        if kind == "noise":                                                # broadband man-made noise with a few impulsive bursts
            s = cn(N_SHOT) * (1 + 3.0 * (rng.random(N_SHOT) < 0.02))
        elif kind == "carrier":                                            # amplitude-modulated carrier, 7.6 kHz from the station centre
            s = (1 + 0.5 * np.sin(2 * math.pi * 600.0 * (T_AX + t0))) * np.exp(2j * math.pi * (7.6e3 * (T_AX + t0) + rng.random()))
        elif kind == "comb":                                               # converter harmonics every 31 kHz with slow frequency wander
            ph = 2 * math.pi * 31e3 * (T_AX + t0) + 3.0 * np.cumsum(rng.standard_normal(N_SHOT)) / math.sqrt(N_SHOT) + 2 * math.pi * rng.random()
            s = sum(np.exp(1j * m * ph) / (1 + abs(m)) for m in (-3, -2, -1, 1, 2, 3))
        else:                                                              # coloured noise
            s = np.convolve(cn(N_SHOT), np.hanning(9), mode="same")
        out.append(s / np.sqrt(np.mean(np.abs(s) ** 2)))
    return np.array(out)


def motion(t0, depth, phase=0.0):
    """A slow breathing term and hand tremor over one shot starting at t0, relative to the mean: 1 + depth (breathing) + tremor."""
    t = T_AX + t0
    return 1 + depth * np.sin(2 * math.pi * DRIFT["breathing_hz"] * t + phase) + DRIFT["tremor"] * depth / DRIFT["breathing"] * np.sin(2 * math.pi * 10.0 * t + 1.3 * phase)


def shot(t0, inr_e, inr_b, ref_gain_e, ref_gain_b, kinds=("noise",), mix=None, phase=0.0, stray=0.02, dispersion=0.15, body=DRIFT["breathing"], contact=0.05):
    """One shot: primary, [reference coil, electrode], and the thermal noise of the primary alone.

    Far sources: source k reaches the body with e_k and the coils with b_k.  The body voltage v = m_body(t) sum e_k s_k is what the electrode reads;
    the primary sees inr_e c(t) v, where c(t) is the coil-to-skin coupling that moves when the head lifts or tilts, plus inr_b sum b_k s_k;
    the reference coil sees ref_gain_b inr_b sum b_k s_k and a stray share of the body voltage.  mix = (e, b) fixes the complex shares;
    near sources are modelled by giving every channel its own shares (mix of shape (3, K)).
    """
    s = sources(kinds, t0)
    m_body, m_con = motion(t0, body, phase), motion(t0, contact, phase + 1.0)
    thermal = cn(N_SHOT)
    if len(mix) == 2:
        e_part, b_part = m_body * (mix[0] @ s), mix[1] @ s
        prim_i = inr_e * m_con * (e_part + dispersion * np.roll(e_part, 1)) + inr_b * (b_part + dispersion * np.roll(b_part, 1))
        r_el = cn(N_SHOT) + ref_gain_e * inr_e * e_part
        r_co = cn(N_SHOT) + ref_gain_b * inr_b * b_part + stray * ref_gain_e * inr_e * e_part
    else:
        tot = math.hypot(inr_e, inr_b)
        prim_i = tot * m_con * (mix[0] @ s)
        r_co = cn(N_SHOT) + ref_gain_b * tot * (mix[1] @ s)
        r_el = cn(N_SHOT) + ref_gain_e * tot * m_body * (mix[2] @ s)
    return thermal + prim_i, [r_co, r_el], thermal


def far_mix(k):
    """Complex shares of k far sources in the body voltage and in the uniform field: unit norm each, independent of each other."""
    e, bb = cn(k), cn(k)
    return e / np.linalg.norm(e), bb / np.linalg.norm(bb)


def taps_of(refs, taps):
    """Every reference with its `taps` shifts, built over the whole shot and then cut to the acquisition windows."""
    return [np.roll(r, d)[WIN] for r in refs for d in range(-(taps // 2), taps // 2 + 1)]


def run_shots(n_shots, use=(0, 1), taps=5, mode="per shot", echo_amp=0.0, **kw):
    """Noise after cancellation over thermal noise (r.m.s. in the acquisition windows), mean over shots; the echo amplitude kept; the list per shot.

    mode "per shot": weights fitted on the windows of every shot; "stale": the weights of the first shot are kept.
    """
    out, kept, w_old = [], [], None
    phase = 2 * math.pi * rng.random()
    if kw.get("mix") is None:
        kw["mix"] = far_mix(len(kw.get("kinds", ("noise",))))
    for j in range(n_shots):
        prim, refs, thermal = shot(j * TR, phase=phase, **kw)
        prim = prim + echo_amp * ECHO
        th, ec = thermal[WIN], ECHO[WIN]
        if not use:
            out.append(float(np.sqrt(np.mean(np.abs(prim[WIN] - echo_amp * ec) ** 2)) / np.sqrt(np.mean(np.abs(th) ** 2))))
            continue
        pw, rw = prim[WIN], taps_of([refs[i] for i in use], taps)
        if mode == "per shot" or w_old is None:
            w_old = fit(pw, rw)
        clean = apply(pw, rw, w_old)
        out.append(float(np.sqrt(np.mean(np.abs(clean - echo_amp * ec) ** 2)) / np.sqrt(np.mean(np.abs(th) ** 2))))
        if echo_amp:
            kept.append(float(np.real(np.vdot(ec, clean)) / np.real(np.vdot(ec, ec)) / echo_amp))
    return (float(np.mean(out)), float(np.mean(kept)) if kept else None, out)


NS_ = 6 if QUICK else 24
# what the references see, relative to the primary, from the physics above
dv_th = E_TH[ST] / ((2 * math.pi * F_ST[ST]) ** 2 * L_COIL)                 # body-to-ground voltage per unit effective capacitance that equals thermal
gain_e = {"no hardware rejection": dv_th / c_eff() / EL_NOISE, "hardware as required": dv_th / (BAL * c_sum * LEAK) / EL_NOISE}
b_th = E_TH[ST] / (2 * math.pi * F_ST[ST] * A_COIL * FOIL_FACTOR)           # uniform field that equals thermal in the primary
a_ref = REFCOIL["turns"] * math.pi * REFCOIL["radius"] ** 2
gain_b = {"untuned reference coil": b_th * 2 * math.pi * F_ST[ST] * a_ref / REFCOIL["preamp"],
          "tuned reference coil": b_th * 2 * math.pi * F_ST[ST] * a_ref * REFCOIL["q"] / REFCOIL["preamp"]}
E_ = {"reference_sensitivity_over_primary": {"electrode": gain_e, "reference coil": gain_b}}
HW = 10 ** (-combo["all three at the values of the requirement"] / 20)
U_REF = LIT["unmitigated"][1]                                               # the worst published level with a subject
MAG_SHARE = float(D_["stations"][ST]["residential: magnetic pickup over thermal"] / D_["stations"][ST]["residential: body path over thermal, unmitigated, standing"])
INR_B = U_REF * MAG_SHARE                                                   # magnetic share of the interference in the primary, as for a far source
E_["magnetic_share_of_the_unmitigated_interference_far_source"] = MAG_SHARE
base_kw = dict(kinds=("noise", "carrier", "comb"))
rng = np.random.default_rng(SEED)
cases = {
    "no mitigation at all": dict(use=(), inr_e=U_REF, inr_b=INR_B, ref_gain_e=0, ref_gain_b=0),
    "hardware as required, no references": dict(use=(), inr_e=U_REF * HW, inr_b=INR_B, ref_gain_e=0, ref_gain_b=0),
    "hardware as required, electrode and tuned coil, per shot": dict(use=(0, 1), inr_e=U_REF * HW, inr_b=INR_B, ref_gain_e=gain_e["hardware as required"],
                                                                    ref_gain_b=gain_b["tuned reference coil"]),
    "hardware as required, electrode and untuned coil, per shot": dict(use=(0, 1), inr_e=U_REF * HW, inr_b=INR_B, ref_gain_e=gain_e["hardware as required"],
                                                                      ref_gain_b=gain_b["untuned reference coil"]),
    "no hardware rejection, electrode and tuned coil, per shot": dict(use=(0, 1), inr_e=U_REF, inr_b=INR_B, ref_gain_e=gain_e["no hardware rejection"],
                                                                     ref_gain_b=gain_b["tuned reference coil"]),
    "no hardware rejection, electrode only, per shot": dict(use=(1,), inr_e=U_REF, inr_b=INR_B, ref_gain_e=gain_e["no hardware rejection"],
                                                           ref_gain_b=gain_b["tuned reference coil"]),
    "no hardware rejection, coil only, per shot": dict(use=(0,), inr_e=U_REF, inr_b=INR_B, ref_gain_e=gain_e["no hardware rejection"],
                                                      ref_gain_b=gain_b["tuned reference coil"]),
    "screen only (ground contact open, single-ended), electrode and tuned coil": dict(
        use=(0, 1), inr_e=U_REF * 10 ** (-rejection_db(leak=LEAK) / 20), inr_b=INR_B, ref_gain_e=dv_th / (c_eff() * LEAK) / EL_NOISE, ref_gain_b=gain_b["tuned reference coil"]),
}
res_cases = {}
for label, kw in cases.items():
    r, kept, _ = run_shots(NS_, echo_amp=1.0, **base_kw, **kw)
    res_cases[label] = {"noise_x_thermal": r, "echo_amplitude_kept": kept}
    say(f"  {label:72s} {r:8.3f} x thermal, echo kept {kept}")
E_["noise_after_mitigation_at_85_x_unmitigated"] = res_cases
FULL = cases["hardware as required, electrode and tuned coil, per shot"]
NOHW = cases["no hardware rejection, electrode and tuned coil, per shot"]

# taps
E_["taps_per_reference_no_hardware_rejection"] = {str(t): run_shots(NS_, taps=t, **base_kw, **NOHW)[0] for t in (1, 3, 5, 9)}

# stale weights against per-shot weights: what goes stale is the coil-to-skin coupling (the head lifts or tilts), not the body voltage
stale = {}
for hw_db in (0.0, 20.0, combo["all three at the values of the requirement"]):
    hw = 10 ** (-hw_db / 20)
    kw = dict(use=(0, 1), inr_e=U_REF * hw, inr_b=INR_B, ref_gain_e=dv_th / (c_eff() * hw) / EL_NOISE, ref_gain_b=gain_b["tuned reference coil"])
    for con in (0.02, 0.05, 0.2):
        fresh = run_shots(NS_, contact=con, **base_kw, **kw)[0]
        old = run_shots(NS_, mode="stale", contact=con, **base_kw, **kw)
        stale[f"hardware {hw_db:.0f} dB, coupling of the coil to the skin moves by {con:g}"] = {"weights per shot": fresh, "weights of the first shot kept": old[0],
                                                                                           "worst shot with kept weights": float(max(old[2]))}
body_only = run_shots(NS_, mode="stale", contact=0.0, body=0.2, **base_kw, **NOHW)
stale["no hardware rejection, body voltage moves by 0.2 and the coil coupling not at all, kept weights"] = {"weights of the first shot kept": body_only[0]}
E_["stale_weights"] = stale

# number of references against number of interferers: far sources (two paths) and near sources (every channel its own mix)
kinds_all = ("noise", "carrier", "comb", "coloured")
count = {}
for model in ("far sources", "near sources"):
    for k in (1, 2, 3, 4):
        for label, use in (("coil", (0,)), ("electrode", (1,)), ("coil and electrode", (0, 1))):
            if model == "far sources":
                mix = far_mix(k)
                kw = dict(inr_e=U_REF, inr_b=U_REF * 0.3, ref_gain_e=gain_e["no hardware rejection"], ref_gain_b=gain_b["tuned reference coil"])
            else:
                mix = cn(k, 3) if k > 1 else cn(1, 3)
                mix = mix / np.linalg.norm(mix, axis=1, keepdims=True)
                kw = dict(inr_e=U_REF, inr_b=0.0, ref_gain_e=gain_e["no hardware rejection"], ref_gain_b=gain_e["no hardware rejection"])
            count[f"{model}: {k} interferers, {label}"] = run_shots(max(4, NS_ // 3), use=use, kinds=kinds_all[:k], mix=mix, **kw)[0]
E_["references_against_interferers_no_hardware_rejection"] = count


# converter harmonic near the band: a line at an offset df from the station centre, at the level a class B supply may put on the tether
def decim_response(df):
    """Amplitude response at df of the receive filter: tank of the station and a windowed-sinc decimation filter to the slice band."""
    q = b["coil_q_model"][ST]
    tank = 1 / math.sqrt(1 + (2 * q * df / F_ST[ST]) ** 2)
    n = np.arange(-200, 201)
    hfir = np.sinc(n * 1.2 * BW_SLICE[ST] / FS) * np.kaiser(len(n), 9.0)
    hfir = hfir / hfir.sum()
    return tank * abs(np.sum(hfir * np.exp(-2j * math.pi * df * n / FS)))


conv = {}
line_cm_volt = v_cispr                                                      # a line of the class B limit between body and head ground: a pessimistic bound
for df in (0.0, 20e3, 50e3, GUARD_HZ, 150e3):
    for label, ce in (("unmitigated", c_eff()), ("hardware as required", BAL * c_sum * LEAK)):
        emf = (2 * math.pi * F_ST[ST]) ** 2 * L_COIL * ce * line_cm_volt * decim_response(df) / decim_response(0.0)
        th = E_TH[ST] * math.sqrt(BW_SLICE[ST])
        conv[f"line {df / 1e3:g} kHz from the centre, {label}"] = math.sqrt(1 + (emf / th) ** 2)
E_["converter_line_of_class_B_level_between_body_and_head_ground_noise_x_thermal"] = conv
E_["receive_filter_response_dB"] = {f"{df / 1e3:g} kHz": 20 * math.log10(decim_response(df) / decim_response(0.0)) for df in (20e3, 50e3, GUARD_HZ, 150e3)}
v_tol = E_TH[ST] * math.sqrt(BW_SLICE[ST]) * math.sqrt(GOAL**2 - 1) / ((2 * math.pi * F_ST[ST]) ** 2 * L_COIL)
E_["in_band_line_between_body_and_head_ground_that_costs_the_goal_uV"] = {"unmitigated": v_tol / c_eff() * 1e6, "hardware as required": v_tol / (BAL * c_sum * LEAK) * 1e6}

# the 2.5 MHz carrier at the station that contains it
carrier = {}
for field in (10e-6, 100e-6, 1e-3, 10e-3):
    for label, hw, ge in (("unmitigated", 1.0, gain_e["no hardware rejection"]), ("hardware as required", HW, gain_e["hardware as required"])):
        inr = emf_per_field(F_STD, c_eff(), **REF_CASE) * field * hw / (E_TH[i_ref] * math.sqrt(FS))      # carrier amplitude over thermal r.m.s. per sample
        raw = run_shots(max(4, NS_ // 3), use=(), kinds=("carrier",), inr_e=inr, inr_b=0.0, ref_gain_e=0, ref_gain_b=0)[0]
        can = run_shots(max(4, NS_ // 3), use=(0, 1), kinds=("carrier",), inr_e=inr, inr_b=0.0, ref_gain_e=ge, ref_gain_b=gain_b["tuned reference coil"])[0]
        carrier[f"{field * 1e6:g} uV/m, {label}"] = {"noise_x_thermal_without_references": raw, "with_references": can,
                                                     "carrier_over_thermal_in_a_5_kHz_bin_without_references": inr * math.sqrt(FS / 5e3)}
E_["carrier_at_2.5_MHz_in_the_band_of_its_station"] = carrier
rec.output("virtual_receiver", E_)

# ====================================================================== F acceptance test T-V16
say("F acceptance test")
FAULTS = {"no fault": dict(z_gc=Z_GC, leak=LEAK, balance=BAL), "ground contact open": dict(leak=LEAK, balance=BAL),
          "screen not connected": dict(z_gc=Z_GC, balance=BAL), "coil single-ended": dict(z_gc=Z_GC, leak=LEAK), "only the screen works": dict(leak=LEAK)}
ROOMS = {"quiet room (residential median)": 0.0, "typical room (20 dB above it)": 20.0, "published unshielded scanner (85 x thermal with no mitigation)": None}
tv16 = {}
for fault, kw in FAULTS.items():
    rej = rejection_db(**kw)
    row = {"hardware_rejection_dB": rej}
    for room, ex in ROOMS.items():
        u = U_REF if ex is None else k_res * 10 ** (ex / 20)
        hw = 10 ** (-rej / 20)
        ce = (c_eff() if "balance" not in kw else BAL * c_sum) * (LEAK if "leak" in kw else 1.0)
        raw = math.sqrt(1 + (u * hw) ** 2)
        with_refs = run_shots(max(4, NS_ // 3), **base_kw, use=(0, 1), inr_e=u * hw, inr_b=u * MAG_SHARE, ref_gain_e=dv_th / ce / EL_NOISE, ref_gain_b=gain_b["tuned reference coil"])[0]
        row[room] = {"noise_x_thermal_references_off": raw, "references_on": with_refs, "passes_as_written": bool(with_refs <= LIMIT)}
    tv16[fault] = row
# the injected test: a tone between a plate on the subject and the head ground, read as a line in the spectrum of one shot with the references off
V_INJ = 0.1
rec.input("injected test tone between subject and head ground, V r.m.s.", V_INJ, "E: 0.25 mA through the 150 pF between skin and head ground, far below the 10 mA of REQ-SAF-005")
bin_hz = 1 / (N_ECHO * T_ACQ)
th_bin = E_TH[ST] * math.sqrt(bin_hz)
inj = {}
for fault in FAULTS:
    emf_line = (2 * math.pi * F_ST[ST]) ** 2 * L_COIL * c_eff() * V_INJ * 10 ** (-tv16[fault]["hardware_rejection_dB"] / 20)
    inj[fault] = {"line_nV": emf_line * 1e9, "line_over_thermal_in_its_bin": emf_line / th_bin, "rejection_read_dB": tv16[fault]["hardware_rejection_dB"],
                  "relative_error_of_the_reading": th_bin / emf_line / math.sqrt(2)}
tv16["injection"] = {"tone_V_rms": V_INJ, "current_through_the_subject_mA": 2 * math.pi * F_ST[ST] * (nf[SCREEN_REQ]["screen_skin"] + nf[SCREEN_REQ]["foil_skin"]) * V_INJ * 1e3,
                     "bin_width_Hz": bin_hz, "line_on_a_head_without_mitigation_uV": (2 * math.pi * F_ST[ST]) ** 2 * L_COIL * c_eff() * V_INJ * 1e6, "by_fault": inj}
tv16["ambient_test_passes_every_fault"] = bool(all(tv16[f][r]["passes_as_written"] for f in FAULTS for r in ROOMS))
tv16["head_lift_that_changes_the_coupling"] = A_["effective_capacitance_over_its_value_pressed_on_when_the_head_lifts_by_mm"]
# how well one shot measures a noise ratio
n_eff = WIN.sum() * BW_SLICE[ST] / FS
tv16["statistics"] = {"independent_samples_per_shot": float(n_eff), "relative_error_of_a_noise_ratio_from_one_shot": float(1 / math.sqrt(2 * n_eff)),
                      "shots_to_tell_the_limit_from_the_goal_at_3_sigma": float(max(1.0, (3 * math.sqrt(2) / math.sqrt(2 * n_eff) / math.log(LIMIT / GOAL)) ** 2))}
rec.output("acceptance_test_T_V16", tv16)

# ====================================================================== requirements
full = res_cases["hardware as required, electrode and tuned coil, per shot"]["noise_x_thermal"]
rec.require("REQ-EMI-001", f"noise after all mitigation in a room that gives {U_REF:g} x thermal with none (hardware at the values of REQ-EMI-002, electrode and tuned "
            "reference coil, weights per shot, coupling drifting with breathing and tremor)", full, "x thermal", LIMIT, "<=",
            f"goal {GOAL:g}; the {U_REF:g} x is the worst published level with a subject")
rec.require("REQ-EMI-001", "the same with the hardware rejection absent (references alone)",
            res_cases["no hardware rejection, electrode and tuned coil, per shot"]["noise_x_thermal"], "x thermal", note="information")
rec.require("REQ-EMI-001", "the same with the references absent (hardware alone)", res_cases["hardware as required, no references"]["noise_x_thermal"], "x thermal",
            note="information; the remainder is the magnetic share, which no screen or balance removes")
rec.require("REQ-EMI-002", f"hardware rejection of the body path with ground contact {Z_GC:g} ohm, screen leakage {LEAK:g} and coil balance {BAL:g}",
            combo["all three at the values of the requirement"], "dB", REJ_MIN_DB, ">=", "standing subject, isolated base unit; capacitance-matrix model")
rec.require("REQ-EMI-002", "the same with one of the three lost: ground contact / screen / balance",
            [combo["screen and balance, ground contact open"], combo["screen absent or its ground lost, contact and balance kept"],
             combo["ground contact and screen, single-ended coil"]], "dB", note="information")
rec.require("REQ-EMI-002", f"share of the rejection that the {Z_GC:g} ohm ground contact gives on its own", C_["rejection_dB_by_ground_contact_alone"][f"{Z_GC:g} ohm"], "dB",
            note="information: the foil and the screen already tie the head ground to the skin capacitively")
rec.require("REQ-EMI-002", "coil balance of a symmetric feed with equal capacitors (the requirement asks for 0.02)", c_eff_sym / c_sum, "-", BAL, "<=",
            f"the outer turns carry more capacitance; the null lies at {p_null:.3f} of the tank voltage, not at one half")
far2 = count["far sources: 4 interferers, coil and electrode"]
near2 = count["near sources: 3 interferers, coil and electrode"]
rec.require("REQ-EMI-003", "noise with one coil and one electrode against four far interferers, no hardware rejection", far2, "x thermal", LIMIT, "<=",
            "far sources reach the head by two paths only (body voltage, uniform field), so two references serve any number of them")
rec.require("REQ-EMI-003", "noise with one coil and one electrode against three near interferers with independent couplings", near2, "x thermal",
            note="information: as many references as independent couplings are needed, which is the wording of the requirement")
rec.require("REQ-EMI-003", "reference channels used in the reference configuration", 2, "-", N_REF_MIN, ">=")
key_st = "hardware 0 dB, coupling of the coil to the skin moves by 0.05"
rec.require("REQ-EMI-004", "noise with weights fitted on every shot, no hardware rejection, coil-to-skin coupling moving by 5 %", stale[key_st]["weights per shot"],
            "x thermal", LIMIT, "<=", f"a lift of 0.1 mm changes that coupling by {CONTACT_PER_01MM * 100:.0f} %")
rec.require("REQ-EMI-004", "noise with the weights of the first shot kept, same case (mean over the shots; worst shot)",
            [stale[key_st]["weights of the first shot kept"], stale[key_st]["worst shot with kept weights"]], "x thermal",
            note="information: this is why the weights are re-fitted; with the full hardware rejection kept weights cost little")
rec.require("REQ-EMI-005", f"noise with a converter line of class B level {GUARD_HZ / 1e3:g} kHz from the station centre, no mitigation",
            conv[f"line {GUARD_HZ / 1e3:g} kHz from the centre, unmitigated"], "x thermal", GOAL, "<=", "the line is taken at the full conducted limit between body and head ground")
rec.require("REQ-EMI-005", "noise with the same line at the station centre: no mitigation; hardware as required",
            [conv["line 0 kHz from the centre, unmitigated"], conv["line 0 kHz from the centre, hardware as required"]], "x thermal",
            note="information: inside the band the line must be absent, blanked or cancelled")
c1 = carrier["1000 uV/m, hardware as required"]
rec.require("REQ-EMI-006", f"noise at the station that contains 2.5 MHz ({depth_std * 1e3:.1f} mm) with a 1 mV/m carrier, hardware as required and references", c1["with_references"],
            "x thermal", LIMIT, "<=", "1 mV/m is above the free-space field of the 2.5 kW station beyond 350 km")
rec.require("REQ-EMI-006", "depth at which the Larmor frequency is 2.5 MHz", depth_std * 1e3, "mm", note="information; the basis says about 13.9 mm")
rec.require("REQ-EMI-006", "allocations at the four stations (5 / 10 / 15 / 20 mm)", [r["allocation"] for r in D_["stations"]], "-",
            note="information: the 20 mm station lies in the distress and calling band around 2182 kHz, the 5 mm station in an aeronautical mobile (R) band")

# ====================================================================== figures
say("figures")
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
names = list(combo)
axs[0].barh(names, [combo[k] for k in names], color="tab:blue")
axs[0].axvline(REJ_MIN_DB, color="k", lw=0.8)
axs[0].invert_yaxis()
axs[0].tick_params(axis="y", labelsize=7)
axs[0].set_xlabel("hardware rejection of the body path (dB); line: requirement")
zz = np.logspace(0, 3.5, 60)
for lk, bl, ls in ((1.0, None, "-"), (LEAK, None, "--"), (LEAK, BAL, ":")):
    axs[1].semilogx(zz, [rejection_db(z_gc=z, leak=lk if lk < 1 else None, balance=bl) for z in zz], ls,
                    label=f"screen leakage {lk:g}, " + ("single-ended" if bl is None else f"balance {bl:g}"))
axs[1].axvline(Z_GC, color="k", lw=0.8)
axs[1].axhline(REJ_MIN_DB, color="k", lw=0.8)
axs[1].set_xlabel("ground-contact impedance at the Larmor frequency (ohm)")
axs[1].set_ylabel("rejection (dB)")
axs[1].legend(fontsize=7)
fig.savefig(HERE / "fig_rejection.png", dpi=110)
plt.close(fig)
rec.figure("fig_rejection.png")

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
names = list(res_cases)
axs[0].barh(names, [res_cases[k]["noise_x_thermal"] for k in names], color="tab:green")
axs[0].set_xscale("log")
axs[0].axvline(LIMIT, color="k", lw=0.8)
axs[0].axvline(GOAL, color="k", lw=0.8, ls=":")
axs[0].invert_yaxis()
axs[0].tick_params(axis="y", labelsize=6)
axs[0].set_xlabel("noise over thermal noise in a room that gives 85 x with no mitigation")
tab = np.array([[count[f"{m}: {k} interferers, {u}"] for k in (1, 2, 3, 4)] for m in ("far sources", "near sources") for u in ("coil", "electrode", "coil and electrode")])
im = axs[1].imshow(np.log10(tab), cmap="viridis", aspect="auto")
axs[1].set_xticks(range(4), ["1", "2", "3", "4"])
axs[1].set_yticks(range(6), [f"{m}: {u}" for m in ("far", "near") for u in ("coil", "electrode", "both")], fontsize=7)
for (i, j), v in np.ndenumerate(tab):
    axs[1].text(j, i, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="center", color="w", fontsize=7)
axs[1].set_xlabel("number of interferers (no hardware rejection)")
axs[1].set_title("noise over thermal after cancellation", fontsize=9)
fig.savefig(HERE / "fig_cancellation.png", dpi=110)
plt.close(fig)
rec.figure("fig_cancellation.png")

fig, ax_ = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
ff = np.linspace(2.05e6, 3.25e6, 400)
for env, col in (("business", "tab:red"), ("residential", "tab:orange"), ("rural", "tab:green")):
    ax_.semilogy(ff / 1e6, [emf_per_field(f, c_eff(), **REF_CASE) * itu_field(f, env) / math.sqrt(4 * KB * T_SYS * np.interp(f, F_ST[::-1], R_COIL[::-1])) for f in ff],
                 color=col, label=f"{env}, outdoor median, no mitigation")
    ax_.semilogy(ff / 1e6, [emf_per_field(f, c_eff(), **REF_CASE) * itu_field(f, env, 30.0) / math.sqrt(4 * KB * T_SYS * np.interp(f, F_ST[::-1], R_COIL[::-1])) for f in ff],
                 color=col, ls="--", lw=0.8)
for lo, hi, n in ALLOC:
    if any(w in n for w in ("distress", "broadcasting", "standard", "aeronautical mobile (R)")):
        ax_.axvspan(lo / 1e3, hi / 1e3, color="0.85")
        ax_.text((lo + hi) / 2e3, 150, n.split(" (")[0].split(",")[-1].strip(), rotation=90, fontsize=6, ha="center", va="top")
for f, d in zip(F_ST, DEPTH):
    ax_.axvline(f / 1e6, color="k", lw=0.6)
    ax_.text(f / 1e6, 0.012, f"{d * 1e3:g} mm", fontsize=7, ha="center")
ax_.axhspan(*LIT["unmitigated"], color="tab:purple", alpha=0.2)
ax_.set_ylim(0.01, 200)
ax_.set_xlabel("frequency (MHz); grey: bands with broadcast, distress, time-signal or aeronautical use")
ax_.set_ylabel("body-coupled interference over thermal noise")
ax_.legend(fontsize=7, loc="lower right")
ax_.set_title("Standing subject, no mitigation; dashed: 30 dB above the outdoor median; band: published 55 to 85 x", fontsize=9)
fig.savefig(HERE / "fig_sources.png", dpi=110)
plt.close(fig)
rec.figure("fig_sources.png")

rec.note("Model, not measurement. The geometry is simplified (the body is a box, the housing is represented by the foil and the screen), the motion of the coupling "
         "and the indoor excess over the outdoor noise median are assumptions that were swept, and the magnetic share of the interference is an estimate.")
rec.write()
for v in rec.data["validation"]:
    print(f"  {'ok  ' if v['passed'] else 'FAIL'} {v['name']}: {v['value']:.6g} against {v['expected']:.6g} (error {v['error']:.2e}, tolerance {v['tolerance']:g})")
for r in rec.data["requirements"]:
    print(f"  {'info' if r['passed'] is None else ('met ' if r['passed'] else 'NOT ')} {r['id']} {r['quantity']}: {r['value']} {r['unit']} (limit {r['comparison']} {r['limit']})")
say("done")
