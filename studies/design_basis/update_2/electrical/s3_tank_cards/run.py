"""s3 - tank cards: tuning rule, tuning range, receive trim, parts kit, bench step, second resonance.

Design-basis update 2, part "head electrical", task 3.  REQ-RFC-006 asks every card to resonate within
5 kHz of its station frequency in the transmit state, REQ-RFC-019 within 11 kHz of it in the receive
state.  With the numbers of the re-issue DB-2026-12-29-R1:

  A  the two resonances of a card in closed form (checked against the circuit of S04), and why the
     receive resonance sits about 5 kHz below the transmit one
  B  the receive trim that needs no extra part: the capacitor of the quarter-wave section at the gate
     6 to 9 % smaller (or its inductor wound that much short); S04 circuit: resonance, receiver noise,
     match and second resonance with either trim
  C  what each part moves, in kHz per per cent
  D  Monte Carlo over heads as built (coil inductance and Q, plate field) and over the way a card is
     populated: table values, values computed from the measured coil with parts as bought (1, 2, 5 %),
     parts measured before soldering, and one bench trim with pads; yield of the two limits
  E  the tuning range and the kit: how far the values leave the table, how many parts a card carries
  F  the second resonance of the receive network (1.20 to 1.23 f0): what a damper would cost
  G  the switched capacitor bank of build 3 against the limits of the re-issue: the off-state
     resistance its diodes must have (closed forms of S11)

Run:   python studies/design_basis/update_2/electrical/s3_tank_cards/run.py            about 1 min, one thread
       python studies/design_basis/update_2/electrical/s3_tank_cards/run.py --quick    under 30 s
       python studies/design_basis/update_2/electrical/s3_tank_cards/run.py --check    full run compared with results.json
Nothing here has been built or measured.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                # one thread: the machine is shared, and a record does not depend on the thread count

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as cm  # noqa: E402

SEED = 20261229
rec = cm.Record("U2-ELE-s3", "Tank cards: tuning rule, range, receive trim, kit, bench step, second resonance", __file__, seed=SEED)
QUICK = rec.quick
b, b_src = cm.reissue_basis()
rec.source("design basis, re-issue", b_src)
_, s04_src = cm.use_study("S04_txrx_chain", ("circuit.py", "frontend.py", "parts.py"))
rec.source("study S04 (circuit solver, front-end, parts)", s04_src)
import frontend as fe  # noqa: E402
import parts as pt  # noqa: E402

c1_res, c1_src = cm.c1_results()
rec.source("chief check c1 of the re-issue (stored results)", c1_src)
C1_ROWS = c1_res["cassettes"]["8x8x1"]["B_one_frequency_passive"]
T_ACQ = [r["t_acq_us"] * 1e-6 for r in C1_ROWS]
R_BODY = [r["R_terms_mohm"]["tissue"] * 1e-3 for r in C1_ROWS]
STS = fe.stations(b)
DEPTHS = [st["depth_mm"] for st in STS]
TOL = b["rf_tank_resonance_tolerance_Hz"]
TOL_RX = b["rf_tank_receive_resonance_tolerance_Hz"]
Q_C = pt.C0G["q_used"]
Q_L = pt.INVERTER_L["q"]
Z0Q = pt.INVERTER_L["z0_ohm"]
C_D1 = 2 * 6.0 * pt.DIODE_MODEL["CJO"]


def base(k, **kw):
    return dict(r_body=R_BODY[k], t_acq=T_ACQ[k], **kw)


# ====================================================================================================== closed forms
def _zc(w, c):
    return 1.0 / (1j * w * c) + 1.0 / (w * c * Q_C)


def rx_gain(f, L, r, c_par, c_ser, c_qa, l_q, c_g, q_l=Q_L, r_bias=1.0e6):
    """Gate voltage per volt induced in the coil, receive state (diodes off): coil, C_par, C_ser, the pi section, the gate."""
    w = 2 * np.pi * f
    z_g = 1.0 / (1.0 / _zc(w, c_g) + 1.0 / r_bias)
    z_br = 1j * w * l_q + w * l_q / q_l + z_g
    z_a = 1.0 / (1.0 / _zc(w, c_qa) + 1.0 / z_br + 1.0 / (_zc(w, C_D1) + 50.0))
    z_right = _zc(w, c_ser) + z_a
    z_tl = 1.0 / (1.0 / _zc(w, c_par) + 1.0 / z_right)
    return z_tl / (z_tl + 1j * w * L + r) * z_a / z_right * z_g / z_br


def tx_gain(f, L, r, c_par, c_ser, c_qa, l_q, q_l=Q_L, r_s=50.0, r_d1=0.3, r_d2=0.6):
    """Coil current per volt of amplifier EMF, transmit state (both diode groups conducting), and the impedance the amplifier sees."""
    w = 2 * np.pi * f
    y_a = 1.0 / _zc(w, c_qa) + 1.0 / (1j * w * l_q + w * l_q / q_l + r_d2)
    z_t = 1.0 / (1.0 / _zc(w, c_par) + 1.0 / (1j * w * L + r))
    z_right = _zc(w, c_ser) + z_t
    z_a = 1.0 / (y_a + 1.0 / z_right)
    return z_a / (r_s + r_d1 + z_a) / z_right * z_t / (1j * w * L + r), r_d1 + z_a


def peak(f, g):
    """Frequency of the largest |g| along the last axis (parabola through the three highest points)."""
    a = np.abs(g)
    i = np.clip(np.argmax(a, axis=-1), 1, a.shape[-1] - 2)
    idx = np.arange(a.shape[0]) if a.ndim == 2 else None
    y0, y1, y2 = (a[idx, i - 1], a[idx, i], a[idx, i + 1]) if a.ndim == 2 else (a[i - 1], a[i], a[i + 1])
    fi = f[idx, i] if f.ndim == 2 else f[i]
    step = (f[idx, 1] - f[idx, 0]) if f.ndim == 2 else (f[1] - f[0])
    return fi + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * step


def resonances(f_c, L, r, c_par, c_ser, c_qa, l_q, c_g, span=0.02, n=801):
    """Transmit and receive resonance of many cards at once (arrays over builds), searched within +-span of f_c."""
    f = np.asarray(f_c)[:, None] * (1.0 + np.linspace(-span, span, n))[None, :]
    col = lambda x: np.asarray(x, float)[:, None] if np.ndim(x) else x  # noqa: E731
    g_tx, _ = tx_gain(f, col(L), col(r), col(c_par), col(c_ser), col(c_qa), col(l_q))
    g_rx = rx_gain(f, col(L), col(r), col(c_par), col(c_ser), col(c_qa), col(l_q), col(c_g))
    return peak(f, g_tx), peak(f, g_rx)


def match(f, L, r):
    """The two capacitors that match the coil to 50 ohm at f (arrays): the rule of the design basis (c1, S04)."""
    w = 2 * np.pi * f
    den = r * r + (w * L) ** 2
    g, bb = r / den, w * L / den
    x = -np.sqrt(np.maximum(g / 50.0 - g * g, 0.0))
    return (bb + x) / w, g / (-x * 50.0 * w)


def r_coil_of(st):
    w0 = 2 * math.pi * st["f0"]
    return st["r_tot"] - 1.0 / (w0 * (st["c_par"] + st["c_ser"]) * Q_C)


_BUILD = fe.build


class gate_capacitor:
    """The front-end of S04 with the capacitance at the gate changed by the factor `scale` (its section capacitor fitted smaller or larger).

    S04 fits that capacitor so that the gate sees exactly the section value; here the fitted part is changed after the circuit is built,
    and every analysis of S04 (poles, noise) then runs on the changed circuit.
    """

    def __init__(self, scale):
        self.scale = scale

    def __enter__(self):
        def build(d, pulse=None, emf=0.0, scale=self.scale):
            c = _BUILD(d, pulse, emf)
            for e in c.cap:
                if e["name"] == "q2":
                    e["value"] += (scale - 1.0) * d["c_q"]
            c.compile()
            return c
        fe.build = build

    def __exit__(self, *a):
        fe.build = _BUILD


# ====================================================================================================== solver checks
rec.say("solver checks")
EPS_CHECK = (0.0, 0.065)
for k, st in enumerate(STS):
    for eps in EPS_CHECK:
        d = fe.design(st, **base(k))
        d["l_q_actual"] = d["l_q"] * (1.0 - eps)
        f_rx, _, _ = fe.tank_pole(fe.build(d), st["f0"])
        txm = fe.tx_metrics(d)
        ftx, frx = resonances([st["f0"]], [st["L"]], [r_coil_of(st)], [st["c_par"]], [st["c_ser"]], [d["c_q"]], [d["l_q_actual"]], [d["c_q"]], span=0.02, n=1601)
        rec.validate(f"transmit resonance of the {st['depth_mm']} mm card, section inductor {eps:.1%} short: closed form against the pole of the S04 circuit (Hz from the station)",
                     ftx[0] - st["f0"], txm["f"] - st["f0"], 100.0, "pole of the linearised transmit network of S04", relative=False)
        rec.validate(f"receive resonance of the {st['depth_mm']} mm card, section inductor {eps:.1%} short: closed form against the pole of the S04 circuit (Hz from the station)",
                     frx[0] - st["f0"], f_rx - st["f0"], 500.0, "pole of the linearised receive network of S04 (JFET, clamp and bias network included)", relative=False)
for k, st in enumerate(STS):
    d = fe.design(st, **base(k))
    with gate_capacitor(0.93):
        f_rx = fe.tank_pole(fe.build(d), st["f0"])[0]
    _, frx = resonances([st["f0"]], [st["L"]], [r_coil_of(st)], [st["c_par"]], [st["c_ser"]], [d["c_q"]], [d["l_q"]], [0.93 * d["c_q"]], n=1601)
    rec.validate(f"receive resonance of the {st['depth_mm']} mm card, capacitance at the gate 7 % low: closed form against the pole of the S04 circuit (Hz from the station)",
                 frx[0] - st["f0"], f_rx - st["f0"], 500.0, "pole of the linearised receive network of S04 with its gate capacitor changed", relative=False)
for k, st in enumerate(STS):
    cp, cs = match(np.array([st["f0"]]), st["L"], st["r_tot"])
    cp0, cs0 = fe.two_capacitor_match(st["f0"], st["L"], st["r_tot"])
    rec.validate(f"capacitor rule of this study against the one of S04, {st['depth_mm']} mm (F, parallel)", cp[0], cp0, 1e-12, "S04 frontend.two_capacitor_match")
    rec.validate(f"capacitors of the basis table against that rule, {st['depth_mm']} mm (F, parallel)", st["c_par"], cp0, 2e-3, "closed form of the two-capacitor match")

# ====================================================================================================== A, B: offset and receive trim
rec.say("A, B receive offset and the trim by the section inductor")


def rx_minus_tx(st, k, eps=0.0, x=0.0):
    """Receive pole minus transmit pole of the S04 circuit with the section inductor eps short and the gate capacitance x low."""
    d = fe.design(st, **base(k))
    d["l_q_actual"] = d["l_q"] * (1.0 - eps)
    with gate_capacitor(1.0 - x):
        f_rx = fe.tank_pole(fe.build(d), st["f0"])[0]
    return f_rx - fe.tx_metrics(d)["f"], d


def state(st, k, eps=0.0, x=0.0):
    off, d = rx_minus_tx(st, k, eps, x)
    with gate_capacitor(1.0 - x):
        rn = fe.receive_noise(d, [st["f0"]])
        band = fe.receive_noise(d, st["f0"] + np.linspace(-0.5, 0.5, 21) * st["slice_bw"])
        sm = fe.section_mode(fe.build(d), st["f0"])
    tm = fe.tx_metrics(d)
    return dict(receive_minus_transmit_resonance_Hz=off, t_rx_K=float(rn["t_rx"][0]), front_end_K=float(rn["t_front_end"][0]),
                t_sys_mean_over_the_slice_band_K=float(np.mean(band["t_sys"])), gate_voltage_per_coil_volt=float(abs(rn["h_gate"][0])),
                transmit_return_loss_dB=tm["return_loss_db"], transmit_loaded_q=tm["q"], second_resonance_over_larmor=sm[0] / st["f0"], second_resonance_q=sm[1])


trim = {}
for k, st in enumerate(STS):
    dp = str(st["depth_mm"])
    eps0 = brentq(lambda e_: rx_minus_tx(st, k, eps=e_)[0], 0.0, 0.15, xtol=1e-5)
    x0 = brentq(lambda x_: rx_minus_tx(st, k, x=x_)[0], 0.0, 0.15, xtol=1e-5)
    d0 = fe.design(st, **base(k))
    rows = {"as designed (quarter-wave values)": state(st, k), "section inductor short": state(st, k, eps=eps0), "capacitance at the gate low": state(st, k, x=x0)}
    for row in rows.values():
        row["snr_over_the_slice_band_against_as_designed"] = math.sqrt(rows["as designed (quarter-wave values)"]["t_sys_mean_over_the_slice_band_K"] / row["t_sys_mean_over_the_slice_band_K"])
    trim[dp] = dict(states=rows, basis_model_of_the_offset_Hz=b["rf_tank_receive_offset_grounded_model_Hz"][k],
                    transmit_resonance_minus_station_with_table_capacitors_Hz=fe.tx_metrics(d0)["f"] - st["f0"],
                    inductor_short_by_fraction=eps0, gate_capacitance_low_by_fraction=x0,
                    section_inductance_H=d0["l_q"], section_capacitance_F=d0["c_q"], gate_capacitance_trimmed_F=d0["c_q"] * (1.0 - x0),
                    shift_per_percent_of_gate_capacitance_Hz=(rx_minus_tx(st, k, x=x0 - 0.01)[0] - rx_minus_tx(st, k, x=x0 + 0.01)[0]) / 2.0,
                    shift_per_percent_of_section_inductance_Hz=(rx_minus_tx(st, k, eps=eps0 - 0.01)[0] - rx_minus_tx(st, k, eps=eps0 + 0.01)[0]) / 2.0)
    r0, r1, r2 = rows.values()
    rec.say(f"  {dp} mm: receive {r0['receive_minus_transmit_resonance_Hz']:.0f} Hz from transmit as designed; zero with the gate capacitance {x0:.1%} low "
            f"(receiver {r0['t_rx_K']:.2f} -> {r2['t_rx_K']:.2f} K) or the inductor {eps0:.1%} short ({r1['t_rx_K']:.2f} K)")
rec.output("receive_trim", trim)
# what the place of the receive resonance is worth: SNR over the slice band against the offset from the transmit resonance
worth = {}
for k in ([1] if QUICK else [0, 1, 2, 3]):
    st = STS[k]
    rows = []
    for x in np.linspace(-0.08, 0.14, 5 if QUICK else 12):
        r_ = state(st, k, x=float(x))
        rows.append(dict(gate_capacitance_low_by=float(x), receive_minus_transmit_resonance_Hz=r_["receive_minus_transmit_resonance_Hz"], t_rx_K=r_["t_rx_K"],
                         t_sys_mean_over_the_slice_band_K=r_["t_sys_mean_over_the_slice_band_K"]))
    best = min(r_["t_sys_mean_over_the_slice_band_K"] for r_ in rows)
    for r_ in rows:
        r_["snr_over_the_slice_band_against_the_best"] = math.sqrt(best / r_["t_sys_mean_over_the_slice_band_K"])
    worth[str(st["depth_mm"])] = rows
rec.output("snr_against_the_place_of_the_receive_resonance", worth)
X0 = [trim[str(d_)]["gate_capacitance_low_by_fraction"] for d_ in DEPTHS]

# ====================================================================================================== C: sensitivities
rec.say("C sensitivities")
sens = {}
for k, st in enumerate(STS):
    args = dict(L=st["L"], r=r_coil_of(st), c_par=st["c_par"], c_ser=st["c_ser"], c_qa=1.0 / (2 * math.pi * st["f0"] * Z0Q), l_q=Z0Q / (2 * math.pi * st["f0"]),
                c_g=(1.0 - X0[k]) / (2 * math.pi * st["f0"] * Z0Q))
    f0x = resonances([st["f0"]], *[[args[n]] for n in ("L", "r", "c_par", "c_ser", "c_qa", "l_q", "c_g")], n=1601)
    row = {}
    for name, label in (("L", "coil inductance"), ("c_par", "parallel capacitor"), ("c_ser", "series capacitor"), ("l_q", "section inductor"),
                        ("c_qa", "section capacitor at the switch node"), ("c_g", "capacitance at the gate"), ("r", "coil resistance")):
        a2 = dict(args, **{name: args[name] * 1.01})
        f1x = resonances([st["f0"]], *[[a2[n]] for n in ("L", "r", "c_par", "c_ser", "c_qa", "l_q", "c_g")], n=1601)
        row[label] = dict(transmit_Hz_per_percent=float(f1x[0][0] - f0x[0][0]), receive_Hz_per_percent=float(f1x[1][0] - f0x[1][0]))
    sens[str(st["depth_mm"])] = row
rec.output("shift_of_the_resonances_per_percent", sens)
rec.output("capacitance_step_for_1_kHz_F", {str(st["depth_mm"]): 2.0 * (st["c_par"] + st["c_ser"]) * 1e3 / st["f0"] for st in STS})

# ====================================================================================================== D, E: Monte Carlo
rec.say("D Monte Carlo over heads and ways of populating a card")
N = 400 if QUICK else 3000
E24 = np.array([1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1])
E12 = E24[::2]
KIT = np.sort(np.concatenate([E24 * 10.0 ** e for e in (-11, -10, -9)]))          # 10 pF to 9.1 nF
KIT = KIT[KIT <= 4.7e-9 + 1e-15]                                                  # largest single part of the card: 4.7 nF
PADS = np.sort(np.concatenate([E12 * 10.0 ** e for e in (-11, -10)]))             # 10 to 820 pF
MC = dict(coil_inductance_tolerance=b["coil_inductance_tolerance_fraction"], coil_q_range=[b["coil_q_min"] + 5.0, max(b["coil_q_model"]) + 7.0],
          plate_frequency_as_built=0.035, plate_frequency_after_scale_factor=0.02, inductance_measurement_sigma=0.003, frequency_from_hall_map=0.003,
          frequency_from_nmr=0.0002, lcr_meter_fraction=0.002, lcr_meter_floor_F=0.5e-12, resonance_reading_Hz=500.0, pad_tolerance=0.05,
          section_inductor_as_wound=0.02, section_capacitor_tolerance=0.01, drift_in_use_Hz=600.0, populate_low_by=0.025, kit_largest_part_F=4.7e-9,
          builds=N)
rec.input("Monte Carlo of the card", MC, "E: tolerances of the basis where it has them (coil inductance, Q range, plate field as built and after the scale factor, "
          "the latter two decided by the other part of update 2); instrument figures are engineering values to be confirmed on the bench")


def compose(target, kit, n_max, stop):
    """Greedy sum of kit values that ends at or below the target: the nominal parts of one capacitor position group."""
    parts, left = [], target
    for _ in range(n_max):
        ok = kit[kit <= left * (1.0 + 1e-9)]
        if not len(ok) or left <= stop:
            break
        parts.append(float(ok[-1]))
        left -= parts[-1]
    return parts


def populate(rng, target, tol, measured, n_max=5):
    """One capacitor group as soldered: (actual value, number of parts).  measured: every part read on an LCR meter first."""
    out_c, out_n = np.empty(len(target)), np.empty(len(target), int)
    for i, tg in enumerate(target):
        parts = np.array(compose(tg, KIT, n_max, 0.004 * tg))
        actual = parts * (1.0 + rng.uniform(-tol, tol, len(parts)))
        if measured:                                                       # the last part is chosen for the measured sum: the error is that of the meter
            actual = np.array([tg * (1.0 + rng.uniform(-MC["lcr_meter_fraction"], MC["lcr_meter_fraction"])) + rng.uniform(-1, 1) * MC["lcr_meter_floor_F"] * len(parts)])
        out_c[i], out_n[i] = actual.sum(), len(parts)
    return out_c, out_n


def pads_for(rng, delta_c):
    """Up to two pads from the E12 pad list for a wanted addition (arrays); what is really added, and how many pads."""
    add, cnt = np.zeros(len(delta_c)), np.zeros(len(delta_c), int)
    for i, dc in enumerate(delta_c):
        left = dc
        for _ in range(2):
            if left < 0.5 * PADS[0]:
                break
            p = PADS[np.argmin(np.abs(PADS - left))] if left < PADS[-1] else PADS[-1]
            if p > left + 0.5 * PADS[0]:
                smaller = PADS[PADS <= left + 1e-15]
                p = smaller[-1] if len(smaller) else PADS[0]
            add[i] += p * (1.0 + rng.uniform(-MC["pad_tolerance"], MC["pad_tolerance"]))
            cnt[i] += 1
            left -= p
    return add, cnt


WINDOW = (-12.0e3, 0.0)          # proposed place of the receive resonance relative to the transmit resonance of the same card, Hz
rec.input("proposed window of the receive resonance relative to the transmit resonance, Hz", list(WINDOW),
          "this study: the SNR over the slice band stays within 0.3 % of its best value over this window (output snr_against_the_place_of_the_receive_resonance)")


def run_station(k, plate_tol):
    st = STS[k]
    rng = np.random.default_rng([SEED, k, int(round(plate_tol * 1e4))])
    L = st["L"] * (1.0 + rng.uniform(-MC["coil_inductance_tolerance"], MC["coil_inductance_tolerance"], N))
    f_s = st["f0"] * (1.0 + rng.uniform(-plate_tol, plate_tol, N))
    q = rng.uniform(*MC["coil_q_range"], N)
    r = 2 * np.pi * f_s * L / q
    l_q0 = Z0Q / (2 * np.pi * f_s)
    c_q0 = 1.0 / (2 * np.pi * f_s * Z0Q)
    drift = rng.uniform(-MC["drift_in_use_Hz"], MC["drift_in_use_Hz"], N)
    L_meas = L * (1.0 + rng.normal(0.0, MC["inductance_measurement_sigma"], N))
    out, extra = {}, {}

    def judge(name, c_par, c_ser, c_qa, l_q, c_g, span=0.02):
        ftx, frx = resonances(f_s, L, r, c_par, c_ser, c_qa, l_q, c_g, span=span, n=1201 if span > 0.05 else 801)
        dtx, drx, rel = ftx - f_s + drift, frx - f_s + drift, frx - ftx
        ok_tx, ok_rx, ok_win = np.abs(dtx) <= TOL, np.abs(drx) <= TOL_RX, (rel >= WINDOW[0]) & (rel <= WINDOW[1])
        out[name] = dict(yield_transmit=float(ok_tx.mean()), yield_receive_within_the_tolerance_of_the_basis=float(ok_rx.mean()),
                         yield_both_as_the_basis_words_it=float((ok_tx & ok_rx).mean()),
                         yield_receive_in_the_window_below_transmit=float(ok_win.mean()), yield_both_with_the_window=float((ok_tx & ok_win).mean()),
                         transmit_offset_p95_Hz=float(np.percentile(np.abs(dtx), 95)), transmit_offset_max_Hz=float(np.abs(dtx).max()),
                         receive_offset_from_the_station_Hz=[float(drx.min()), float(np.median(drx)), float(drx.max())],
                         receive_minus_transmit_Hz=[float(rel.min()), float(np.median(rel)), float(rel.max())])
        return ftx, frx

    sec_tol = lambda: 1.0 + rng.uniform(-MC["section_capacitor_tolerance"], MC["section_capacitor_tolerance"], N)  # noqa: E731
    wound = lambda: 1.0 + rng.uniform(-MC["section_inductor_as_wound"], MC["section_inductor_as_wound"], N)  # noqa: E731
    # 0 the table of the basis on every head
    cp, _ = populate(rng, np.full(N, st["c_par"]), 0.01, False)
    cs, _ = populate(rng, np.full(N, st["c_ser"]), 0.01, False)
    judge("cards with the values of the basis table, 1 % parts", cp, cs, 1.0 / (2 * np.pi * st["f0"] * Z0Q) * sec_tol(), Z0Q / (2 * np.pi * st["f0"]) * wound(),
          1.0 / (2 * np.pi * st["f0"] * Z0Q) * sec_tol(), span=0.16)
    # 1 computed from the measured coil and the plate map; parts as bought
    f_hall = f_s * (1.0 + rng.uniform(-MC["frequency_from_hall_map"], MC["frequency_from_hall_map"], N))
    cp_t, cs_t = match(f_hall, L_meas, r)
    for tol, cls in ((0.01, "1 %"), (0.02, "2 %"), (0.05, "5 %")):
        cp, n_par = populate(rng, cp_t, tol, False)
        cs, n_ser = populate(rng, cs_t, tol, False)
        judge(f"values from the measured coil and the plate map, parts as bought ({cls})", cp, cs, c_q0 * sec_tol(), l_q0 * wound(), c_q0 * sec_tol(), span=0.06)
    extra["parts_of_the_parallel_group"] = dict(mean=float(n_par.mean()), most=int(n_par.max()))
    extra["parts_of_the_series_group"] = dict(mean=float(n_ser.mean()), most=int(n_ser.max()))
    # 2 every part read on an LCR meter before soldering
    cp, _ = populate(rng, cp_t, 0.01, True)
    cs, _ = populate(rng, cs_t, 0.01, True)
    judge("the same with every part measured before soldering", cp, cs, c_q0 * sec_tol(), l_q0 * wound(), c_q0 * sec_tol())
    # 3 the bench step: populated low on purpose, resonance read in the head, pads added; station frequency from the map, then from an echo
    for src, f_known in (("plate map", f_hall), ("first echo", f_s * (1.0 + rng.uniform(-MC["frequency_from_nmr"], MC["frequency_from_nmr"], N)))):
        cp, _ = populate(rng, cp_t * (1.0 - MC["populate_low_by"]), 0.01, False)
        cs, _ = populate(rng, cs_t, 0.01, True)
        c_qa, l_q = c_q0 * sec_tol(), l_q0 * wound()
        c_g_nom, c_g_low = c_q0 * sec_tol(), c_q0 * (1.0 - X0[k]) * sec_tol()
        pad_total, pad_count = np.zeros(N), np.zeros(N, int)
        for _ in range(3):                                               # read the transmit resonance, add pads; again while still off
            ftx, _ = resonances(f_s, L, r, cp + pad_total, cs, c_qa, l_q, c_g_nom, span=0.04)
            read = ftx + rng.uniform(-MC["resonance_reading_Hz"], MC["resonance_reading_Hz"], N)
            want = (cp + pad_total + cs) * ((read / f_known) ** 2 - 1.0)
            add, cnt = pads_for(rng, np.where(want > 0, want, 0.0))
            pad_total += add
            pad_count += cnt
        judge(f"bench step: populated {MC['populate_low_by']:.1%} low, transmit resonance read in the head, pads added; station frequency from the {src}; "
              "section at its quarter-wave values", cp + pad_total, cs, c_qa, l_q, c_g_nom)
        judge(f"the same with the capacitance at the gate low by the receive trim; station frequency from the {src}", cp + pad_total, cs, c_qa, l_q, c_g_low)
        extra[f"pads, station frequency from the {src}"] = dict(largest_total_F=float(pad_total.max()), mean_total_F=float(pad_total.mean()), most_pads=int(pad_count.max()))
    return out, extra


def tuning_range(k, plate_tol):
    """How far the two capacitors and the section leave the table over heads as built (closed form of the match)."""
    st = STS[k]
    rng = np.random.default_rng([SEED, 77, k, int(round(plate_tol * 1e4))])
    n = 20000
    L = st["L"] * (1.0 + rng.uniform(-MC["coil_inductance_tolerance"], MC["coil_inductance_tolerance"], n))
    f_s = st["f0"] * (1.0 + rng.uniform(-plate_tol, plate_tol, n))
    r = 2 * np.pi * f_s * L / rng.uniform(*MC["coil_q_range"], n)
    cp, cs = match(f_s, L, r)
    return dict(parallel_over_table=[float((cp / st["c_par"]).min()), float((cp / st["c_par"]).max())], series_over_table=[float((cs / st["c_ser"]).min()), float((cs / st["c_ser"]).max())],
                parallel_F=[float(cp.min()), float(cp.max())], series_F=[float(cs.min()), float(cs.max())],
                section_inductance_H=[float(Z0Q / (2 * np.pi * f_s.max())), float(Z0Q / (2 * np.pi * f_s.min()))],
                section_capacitance_F=[float(1.0 / (2 * np.pi * f_s.max() * Z0Q)), float(1.0 / (2 * np.pi * f_s.min() * Z0Q))])


mc, mc_extra = {}, {}
for k in ([1] if QUICK else [0, 1, 2, 3]):
    dp = str(DEPTHS[k])
    mc[dp], mc_extra[dp] = run_station(k, MC["plate_frequency_as_built"])
    rec.say(f"  {dp} mm (transmit and receive as the basis words it / with the window): "
            + "; ".join(f"{v['yield_both_as_the_basis_words_it']:.0%} / {v['yield_both_with_the_window']:.0%}" for v in mc[dp].values()))
rec.output("procedures", list(mc[next(iter(mc))].keys()))
rec.output("yield_of_the_tuning_limits", mc)
rec.output("kit", mc_extra)
ranges = {f"plate within {tol:.1%}": {str(DEPTHS[k]): tuning_range(k, tol) for k in range(4)} for tol in (MC["plate_frequency_as_built"], MC["plate_frequency_after_scale_factor"])}
rec.output("tuning_range", ranges)
wide = ranges[f"plate within {MC['plate_frequency_as_built']:.1%}"]
rec.output("range_over_all_stations", dict(parallel_F=[min(v["parallel_F"][0] for v in wide.values()), max(v["parallel_F"][1] for v in wide.values())],
                                           series_F=[min(v["series_F"][0] for v in wide.values()), max(v["series_F"][1] for v in wide.values())],
                                           parallel_over_table=[min(v["parallel_over_table"][0] for v in wide.values()), max(v["parallel_over_table"][1] for v in wide.values())],
                                           series_over_table=[min(v["series_over_table"][0] for v in wide.values()), max(v["series_over_table"][1] for v in wide.values())],
                                           section_inductance_H=[min(v["section_inductance_H"][0] for v in wide.values()), max(v["section_inductance_H"][1] for v in wide.values())],
                                           kit=dict(values="E24 from 10 pF to 4.7 nF", count=int(len(KIT)), pads="E12 from 10 pF to 820 pF", pad_count=int(len(PADS)))))
# current and voltage of the largest part of a card at the model pulse
load = {}
for k, st in enumerate(STS):
    w0 = 2 * math.pi * st["f0"]
    load[str(st["depth_mm"])] = dict(tank_voltage_peak_V=st["v_model"], current_in_a_4n7_part_peak_A=st["v_model"] * w0 * 4.7e-9,
                                     current_in_a_4n7_part_at_the_voltage_rating_A=b["rf_tank_voltage_rating_min_V"] * w0 * 4.7e-9,
                                     heat_in_a_4n7_part_during_the_pulse_W=0.5 * (st["v_model"] * w0 * 4.7e-9) ** 2 / (w0 * 4.7e-9 * 1000.0),
                                     mean_heat_at_the_duty_limit_W=0.5 * (st["v_model"] * w0 * 4.7e-9) ** 2 / (w0 * 4.7e-9 * 1000.0) * b["rf_duty_max_fraction"])
rec.output("load_of_the_largest_card_part", load)
rec.note("Heat in a card capacitor is computed with the data-sheet maximum of the dissipation factor (0.1 %, Q 1000), not with the Q of 2000 used for the noise.")

# ====================================================================================================== F: second resonance
rec.say("F second resonance and what a damper would cost")
second = {}
for k in ([1] if QUICK else [0, 1, 2, 3]):
    st = STS[k]
    rows = {}
    for r_mode in (None, 20e3, 5e3, 2e3):
        d = fe.design(st, **base(k), r_mode=r_mode)
        rn = fe.receive_noise(d, [st["f0"]])
        sm = fe.section_mode(rn["circuit"], st["f0"])
        rows["no damper" if r_mode is None else f"{r_mode / 1e3:g} kohm across the switch node"] = dict(
            frequency_over_larmor=sm[0] / st["f0"] if sm else None, q=sm[1] if sm else None, time_constant_s=sm[2] if sm else None, t_rx_K=float(rn["t_rx"][0]))
    second[str(st["depth_mm"])] = rows
    rec.say(f"  {st['depth_mm']} mm: " + "; ".join(f"{n}: Q {v['q']:.0f}, {v['t_rx_K']:.2f} K" if v["q"] else f"{n}: no resonance, {v['t_rx_K']:.2f} K" for n, v in rows.items()))
rec.output("second_resonance", second)

# ====================================================================================================== G: the switched bank
rec.say("G switched bank against the limits of the re-issue")
s11_dir, s11_src = cm.use_study("S11_capacitor_bank", ("run.py", "results.json"))
rec.source("study S11 (closed forms of the bank, data-sheet limits of the diode)", s11_src)
s11 = cm.load_module("s11_run", s11_dir / "run.py")
R11 = json.loads((s11_dir / "results.json").read_text(encoding="utf-8"))
BASIS_1 = yaml.safe_load((cm.reissue_root() / "studies" / "design_basis" / "_chief" / "first_issue" / "design_basis.yaml").read_text(encoding="utf-8"))
R_ADD_MAX, Q_BANK_MIN = b["rf_bank_added_resistance_max_ohm"], b["rf_bank_q_min"]
RS_MAX, RS_TYP, RP_MIN = pt.MA4P7470F["rs_max_ohm"], 0.35, pt.MA4P7470F["rp_min_ohm"]
rec.input("series resistance of a conducting diode, ohm: data-sheet maximum and typical curve at 100 mA, 100 MHz", [RS_MAX, RS_TYP], "L: MACOM DC-0007026 Rev. V3 (S11 README)")
rec.input("off-state resistance of an open diode, ohm: data-sheet minimum at -10 V, 100 MHz", RP_MIN, "L: MACOM DC-0007026 Rev. V3; nothing is stated for 2 to 3 MHz")


def bank_rows(basis_, rs, n_series, q_min, r_max):
    """Added resistance and Q per station at the data-sheet floor of the off-state resistance, and the off-state resistance that keeps both limits."""
    bank_ = s11.bank_design(basis_, pt.MA4P7470F["ct_F"] / n_series)
    rows_ = []
    for k_ in range(4):
        w_ = 2 * math.pi * basis_["plate_larmor_Hz"][k_]
        r_tot = basis_["coil_resistance_total_ohm"][k_]
        on, feed, loss = s11.closed_form(basis_, bank_, k_, rs, rp=RP_MIN, n_series=n_series)
        room = min(r_max, w_ * basis_["coil_inductance_H"] / q_min - r_tot) - on - feed
        rows_.append(dict(added_ohm_at_the_data_sheet_floor=on + feed + loss, q_at_the_data_sheet_floor=w_ * basis_["coil_inductance_H"] / (r_tot + on + feed + loss),
                          added_ohm_without_off_state_loss=on + feed, off_state_resistance_needed_per_diode_ohm=loss * RP_MIN / room if room > 0 else None))
    return rows_


LIMITS_1 = dict(q_min=65.0, added_ohm=0.020)
rec.input("limits of REQ-RFC-014 in the first issue, used only to reproduce S11", LIMITS_1, "requirement text of the first issue (it had no keys for them)")
got11 = bank_rows(BASIS_1, RS_MAX, 1, LIMITS_1["q_min"], LIMITS_1["added_ohm"])
for k_, row_ in enumerate(got11):
    rec.validate(f"added resistance of the bank on the first issue at {DEPTHS[k_]} mm, data-sheet limits (ohm)", row_["added_ohm_at_the_data_sheet_floor"],
                 R11["outputs"]["stations"][k_]["added_resistance_ohm"], 1e-3, "results.json of S11")
    rec.validate(f"off-state resistance that keeps the limits of the first issue at {DEPTHS[k_]} mm (ohm)", row_["off_state_resistance_needed_per_diode_ohm"],
                 R11["outputs"]["verdict"]["off_state_resistance_needed_ohm"][k_], 1e-3, "results.json of S11")
bank = {}
for n_series in (1, 2):
    for rs, lab in ((RS_MAX, "R_S at its maximum"), (RS_TYP, "R_S typical")):
        rows_ = bank_rows(b, rs, n_series, Q_BANK_MIN, R_ADD_MAX)
        name_ = f"{n_series} diode{'s in series' if n_series > 1 else ''} per branch, {lab}"
        bank[name_] = {str(d_): r_ for d_, r_ in zip(DEPTHS, rows_)}
        need_ = [r_["off_state_resistance_needed_per_diode_ohm"] for r_ in rows_]
        rec.say(f"  {name_}: off-state resistance needed " + " / ".join("none" if v is None else f"{v / 1e3:.0f}" for v in need_) + " kohm per diode; at the data-sheet floor Q "
                + " / ".join(f"{r_['q_at_the_data_sheet_floor']:.0f}" for r_ in rows_))
rec.output("switched_bank_against_the_limits_of_the_re_issue", dict(added_resistance_max_ohm=R_ADD_MAX, q_min=Q_BANK_MIN, cases=bank))

# ====================================================================================================== figure
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)
    names = list(mc["10"].keys())
    short = ["table values", "from measured coil, 1 % parts", "2 % parts", "5 % parts", "parts measured", "+ pads (plate map)", "+ gate capacitance low (map)", "+ pads (first echo)",
             "+ gate capacitance low (echo)"]
    y = np.arange(len(names))
    for i, (dp, colr) in enumerate(zip(("5", "10", "15", "20"), ("tab:blue", "tab:green", "tab:orange", "tab:red"))):
        axs[0].barh(y + (i - 1.5) * 0.2, [mc[dp][n]["yield_both_with_the_window"] * 100 for n in names], 0.2, color=colr, label=f"{dp} mm")
        axs[0].plot([mc[dp][n]["yield_both_as_the_basis_words_it"] * 100 for n in names], y + (i - 1.5) * 0.2, "k|", ms=6)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(short, fontsize=7)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("cards inside the limits (%): bars with the receive window, ticks as the basis words it")
    axs[0].legend(fontsize=7)
    st = STS[1]
    f = st["f0"] + np.linspace(-40e3, 40e3, 801)
    lq = Z0Q / (2 * math.pi * st["f0"])
    cq = 1.0 / (2 * math.pi * st["f0"] * Z0Q)
    gt = np.abs(tx_gain(f, st["L"], r_coil_of(st), st["c_par"], st["c_ser"], cq, lq)[0])
    axs[1].plot((f - st["f0"]) / 1e3, gt / gt.max(), "k-", label="transmit: coil current")
    for x_, ls in ((0.0, "--"), (X0[1], "-")):
        g = np.abs(rx_gain(f, st["L"], r_coil_of(st), st["c_par"], st["c_ser"], cq, lq, cq * (1 - x_)))
        axs[1].plot((f - st["f0"]) / 1e3, g / g.max(), ls, color="tab:blue", label=f"receive: gate voltage, capacitance at the gate {x_:.1%} low")
    axs[1].axvspan(-TOL / 1e3, TOL / 1e3, color="0.9")
    axs[1].axvspan(WINDOW[0] / 1e3, WINDOW[1] / 1e3, ymin=0.0, ymax=0.06, color="tab:blue", alpha=0.5)
    axs[1].set_xlabel("frequency from the station (kHz), 10 mm card with the table capacitors")
    axs[1].set_ylabel("response (normalised)")
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3)
    cm.save_figure(fig, HERE / "fig_tank_cards.png")
    rec.figure("fig_tank_cards.png")
    plt.close(fig)
elif not QUICK:
    rec.d["figures"] = ["fig_tank_cards.png"]

sys.exit(rec.write())
