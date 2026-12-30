"""s2 - loss between the coil and the first transistor: where it comes from, the part that meets 0.15 dB.

Design-basis update 2, part "head electrical", task 2.  Study S04 found 0.21 dB against the 0.15 dB of
REQ-RCV-003 with a section inductor whose Q of 100 was an estimate.  Here, with the numbers of the
re-issue DB-2026-12-29-R1:

  A  the loss budget of the receive path element by element (noise solver of S04), and the closed form
     that explains its largest term: the inductor of the quarter-wave section
  B  the map over inductor Q, section impedance and number of input devices: what meets 0.15 dB, what
     the receiver noise temperature is, where its minimum lies
  C  build 2 (feedback damping): receiver noise against the number of input devices and the stage behind
     them, with the feedback capacitors designed again for each case
  D  the inductor itself: Q of wound air-core coils of 11.8 and 14.6 uH at 2 to 3 MHz from the
     conductor-resolved ring solver of S03 (skin and proximity effect solved, not estimated): solid wire
     and Litz, free, inside a copper can, and wound as two opposed halves that need no can
  E  what the limit is worth: SNR against front-end loss
  F  the stability margin of the first stage with its feedback (REQ-RCV-010): return ratio of the
     transistor pair, phase margin and distance from the critical point, over the spread of the coil,
     the card, the feedback capacitors and the transistors

Run:   python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py            about 4 min, one thread
       python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py --quick    under a minute
       python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py --check    full run compared with results.json
Nothing here has been built or measured.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                # one thread: the machine is shared, and a record does not depend on the thread count

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as cm  # noqa: E402

rec = cm.Record("U2-ELE-s2", "Loss between the coil and the first transistor; the section inductor that meets it", __file__)
QUICK = rec.quick
b, b_src = cm.reissue_basis()
rec.source("design basis, re-issue", b_src)
_, s04_src = cm.use_study("S04_txrx_chain", ("circuit.py", "frontend.py", "parts.py", "ngspice_check.py"))
rec.source("study S04 (circuit and noise solver, front-end, parts)", s04_src)
_, s03_src = cm.use_study("S03_rf_coil_fields", ("rflib.py",))
rec.source("study S03 (ring solver for conductors with skin and proximity effect)", s03_src)
import circuit as ck  # noqa: E402
import frontend as fe  # noqa: E402
import ngspice_check as ngc  # noqa: E402
import parts as pt  # noqa: E402
import rflib as rf  # noqa: E402

c1_res, c1_src = cm.c1_results()
rec.source("chief check c1 of the re-issue (stored results)", c1_src)
C1_ROWS = c1_res["cassettes"]["8x8x1"]["B_one_frequency_passive"]
T_ACQ = [r["t_acq_us"] * 1e-6 for r in C1_ROWS]
R_BODY = [r["R_terms_mohm"]["tissue"] * 1e-3 for r in C1_ROWS]
STS = fe.stations(b)
DEPTHS = [st["depth_mm"] for st in STS]
SEL = [1] if QUICK else [0, 1, 2, 3]
LIMIT_DB = b["rx_front_end_loss_max_dB"]
T_REF = 300.0                                    # the loss is stated as 10 log10(1 + T_front_end / 300 K), as S04 does
T_LIMIT = T_REF * (10 ** (LIMIT_DB / 10.0) - 1.0)
EN_JFE = pt.JFE150["en_5mA_V_rtHz"]
rec.input("acquisition window of one echo per station, s", T_ACQ, "c1 of the re-issue, B_one_frequency_passive, t_acq_us")
rec.input("tissue part of the coil resistance per station, ohm", R_BODY, "c1 of the re-issue, R_terms_mohm.tissue")
rec.input("reference temperature of the loss figure, K", T_REF, "definition used by S04: loss = 10 log10(1 + T_front_end / 300 K)")
rec.input("voltage noise of one JFE150 at 5 mA, V/rtHz", EN_JFE, "L: S04 parts.py (data sheet, typical, at 1 kHz); not stated at 2 to 3 MHz")
rec.input("Q of the C0G capacitors", pt.C0G["q_used"], "E: S04 parts.py")
rec.input("section inductor assumed by S04", dict(z0_ohm=pt.INVERTER_L["z0_ohm"], q=pt.INVERTER_L["q"]), "E: S04 parts.py (a target, no part)")


R_LOAD_2 = 220.0                                 # drain load of S04 for two devices; scaled so that the d.c. drop stays the same
rec.input("drain load of the first stage, ohm", "220 x 2 / number of devices", "S04 uses 220 ohm for two devices at 5 mA each on 5 V; with more devices the same load "
          "would take the transistors out of saturation")


def base(k, **kw):
    return dict(r_body=R_BODY[k], t_acq=T_ACQ[k], **kw)


def loss_db(t_fe):
    return 10.0 * math.log10(1.0 + t_fe / T_REF)


def noise_row(d, st):
    rn = fe.receive_noise(d, [st["f0"]])
    t_fe = float(rn["t_front_end"][0])
    return dict(t_front_end_K=t_fe, front_end_loss_dB=loss_db(t_fe), t_rx_K=float(rn["t_rx"][0]), t_sys_K=float(rn["t_sys"][0]),
                t_source_K=float(rn["t_src"][0])), rn


# ====================================================================================================== ring solver: coils
MESH = dict(h0=0.5, growth=1.5, aspect=2.2, depth=5.0)
MESH_FINE = dict(h0=0.3, growth=1.3, aspect=1.6, depth=9.0)
RHO = rf.RHO_CU
LITZ = dict(strands=100, d_strand=40e-6, d_bundle=0.60e-3, lay=1.03)
rec.input("mesh of a wire cross-section in the ring solver", MESH, "this study; checked against the fine mesh of S03 below")
rec.input("Litz wire of the wound candidates", LITZ, "E: 100 strands of 0.040 mm, bundle 0.60 mm (copper fill 0.44), lay factor 1.03; no catalogue part opened")


def can_cells(r_can, half_len, f, n_wall=60, n_cap=30):
    """A closed copper can around the coil: wall and two end caps as strips with the surface impedance of thick copper."""
    zs = lambda ff: (1 + 1j) * RHO / rf.skin_depth(ff)          # noqa: E731
    ze = np.linspace(-half_len, half_len, n_wall + 1)
    zm, dz = 0.5 * (ze[1:] + ze[:-1]), np.diff(ze)
    wall = rf.Cells("can wall", "sheet", np.full(n_wall, r_can), zm, dz, np.zeros(n_wall), np.full(n_wall, 0.5 * math.pi), conductor=np.full(n_wall, -1), zs=zs)
    re = np.linspace(0.02 * r_can, r_can, n_cap + 1)
    return [wall, rf.sheet_cells("can cap 1", -half_len, re, zs), rf.sheet_cells("can cap 2", half_len, re, zs)]


def turn_positions(n_turns, pitch, halves=1, gap=0.0):
    if halves == 1:
        return (np.arange(n_turns) - 0.5 * (n_turns - 1)) * pitch, np.ones(n_turns)
    n_h = n_turns // 2
    z1 = (np.arange(n_h) - 0.5 * (n_h - 1)) * pitch
    off = 0.5 * ((n_h - 1) * pitch + gap)
    return np.concatenate([z1 - off, z1 + off]), np.concatenate([np.ones(n_h), -np.ones(n_h)])


def inductance_filaments(d_coil, d_wire, zs, sign):
    """Inductance of the winding with each turn as one ring (Maxwell's mutuals, round-wire self term): used to find the number of turns."""
    rc = 0.5 * d_coil
    m = rf.ring_mutual(rc, zs[:, None], rc, zs[None, :] + 1e-12)
    np.fill_diagonal(m, rf.loop_self_inductance(rc, 0.5 * d_wire))
    return float(sign @ m @ sign)


def turns_for(l_target, d_coil, d_wire, pitch, halves=1, gap=0.0):
    best = None
    for n in range(4, 160, halves):
        zs, sg = turn_positions(n, pitch, halves, gap)
        ind = inductance_filaments(d_coil, d_wire, zs, sg)
        if best is None or abs(ind - l_target) < abs(best[1] - l_target):
            best = (n, ind)
        if ind > 1.2 * l_target:
            break
    return best[0]


def coil(d_coil, d_wire, pitch, n_turns, f, halves=1, gap=0.0, can=None, litz=None, mesh=None, strand_loss=1.0):
    """Impedance of a single-layer air-core coil at f: L, R, Q and where the loss is.

    Solid wire: every turn is meshed and the current distribution is solved (skin and proximity effect).
    Litz: the bundle carries a uniform current density; the strand loss is the skin-effect resistance of the
    strands plus the proximity loss of each strand in the field of all turns and of its own bundle (as S03 does).
    can: (diameter, length) of a closed copper can; halves=2: two opposed halves in series, `gap` apart.
    """
    rc = 0.5 * d_coil
    delta = rf.skin_depth(f)
    zs, sign = turn_positions(n_turns, pitch, halves, gap)
    parts = []
    for k, z in enumerate(zs):
        if litz:
            cells = rf.bundle_cells(f"turn{k}", rc, float(z), 0.5 * litz["d_bundle"], k)
            cells.share = cells.share * sign[k]
        else:
            cells = rf.wire_cells(f"turn{k}", rc, float(z), 0.5 * d_wire, delta, k, **(mesh or MESH))
        parts.append(cells)
    if can:
        parts += can_cells(0.5 * can[0], 0.5 * can[1], f)
    system = rf.RingSystem(parts)
    w = 2 * math.pi * f
    if litz:
        sol = system.solve(f)
        z_coil = sol["Z"]
        cur = sol["I"]
        g_strand = 4 * math.pi * RHO * rf.wire_prox_factor(litz["d_strand"], f)
        r_dc_m = litz["lay"] * rf.wire_z_per_m(litz["d_strand"], f).real / litz["strands"]
        a_b = 0.5 * litz["d_bundle"]
        r_skin = r_prox = 0.0
        for k, z in enumerate(zs):
            sl = system.slices[f"turn{k}"]
            other = np.ones(system.n, bool)
            other[sl] = False
            _, br, bz = rf.fields(system.r[other], system.z[other], cur[other], system.r[sl], system.z[sl])
            dr, dz = system.r[sl] - rc, system.z[sl] - z
            own = sign[k] if litz.get("own_field", True) else 0.0      # a single strand: its own field is in its skin-effect resistance already
            hr, hz = br / rf.MU0 + own * dz / (2 * math.pi * a_b**2), bz / rf.MU0 - own * dr / (2 * math.pi * a_b**2)
            h2 = float(np.sum(np.abs(system.share[sl]) * (np.abs(hr) ** 2 + np.abs(hz) ** 2)))
            r_skin += 2 * math.pi * rc * r_dc_m
            r_prox += 2 * math.pi * rc * litz["strands"] * g_strand * h2
        r_can = z_coil.real
        r_tot = strand_loss * (r_skin + r_prox) + r_can
        ind = z_coil.imag / w
        split = dict(strands_skin_ohm=r_skin, strands_proximity_ohm=r_prox, can_ohm=r_can,
                     q_with_twice_the_ideal_strand_loss=float(w * ind / (2.0 * (r_skin + r_prox) + r_can)))
    else:
        sol = system.solve(f, 1.0, turn_currents={k: float(s) for k, s in enumerate(sign)})
        z_coil = sum(sign[k] * sol["V_turns"][k] for k in range(n_turns))
        r_tot, ind = z_coil.real, z_coil.imag / w
        r_wire = sum(sol["R_parts"][f"turn{k}"] for k in range(n_turns))
        r_straight = n_turns * 2 * math.pi * rc * rf.wire_z_per_m(d_wire, f).real
        split = dict(wire_ohm=r_wire, wire_if_straight_and_alone_ohm=r_straight, proximity_factor=r_wire / r_straight, can_ohm=r_tot - r_wire)
    length = (zs.max() - zs.min()) + (litz["d_bundle"] if litz else d_wire)
    return dict(turns=int(n_turns), inductance_H=float(ind), resistance_ohm=float(r_tot), q=float(w * ind / r_tot), length_m=float(length), diameter_m=d_coil,
                outer_diameter_m=d_coil + (litz["d_bundle"] if litz else d_wire), wire_length_m=float(n_turns * 2 * math.pi * rc), unknowns=int(system.n), **split)


# ====================================================================================================== solver checks
rec.say("solver checks")
st1 = STS[1]
f1 = st1["f0"]
w1 = 2 * math.pi * f1
# 1 the noise solver against the closed form of the largest term (a series noise source in the inductor branch, gate open)
d1 = fe.design(st1, **base(1))
row1, rn1 = noise_row(d1, st1)
za = 1 / (1j * w1 * st1["c_ser"]) + 1 / (1j * w1 * st1["c_par"] + 1 / (1j * w1 * st1["L"] + st1["r_tot"]))
r_l = w1 * d1["l_q"] / d1["q_lq"]
zc = 1 / (1j * w1 * d1["c_q"])
zl = 1j * w1 * d1["l_q"] + r_l
zb = zl + zc
gain_n = abs(zc / (zl + zc + za * zc / (za + zc))) ** 2
gain_s = abs((zc / zb) * ((zc * zb / (zc + zb)) / (za + zc * zb / (zc + zb)))) ** 2
t_ind_cf = T_REF * r_l * gain_n / (za.real * gain_s)
rec.validate("noise of the section inductor at 10 mm from the noise solver of S04 against the closed form of a pi section (K)",
             float(rn1["names"]["lq"][0]), t_ind_cf, 0.02, "closed form: series noise source in the inductor branch of a C-L-C section between the tank impedance and an open gate")
rec.validate("the same against the short rule T Z0 / (Q_L R_a) (1 + (R_a / Z0)^2) (K)", float(rn1["names"]["lq"][0]),
             T_REF * d1["z0q"] / (d1["q_lq"] * za.real) * (1 + (abs(za) / d1["z0q"]) ** 2), 0.03, "closed form, short rule")
# 2 the ring solver with the mesh used here: one turn against the Bessel solution and the loop formula; mesh against the fine mesh of S03
for a_w in (0.2e-3, 0.4e-3):
    cells = rf.wire_cells("w", 40e-3, 0.0, a_w, rf.skin_depth(f1), 0, **MESH)
    s = rf.RingSystem([cells]).solve(f1)
    rec.validate(f"resistance of one turn of {2e3 * a_w:.1f} mm wire, 80 mm across, against the Bessel solution of a straight wire (ohm)", s["R"],
                 2 * math.pi * 40e-3 * rf.wire_z_per_m(2 * a_w, f1).real, 0.025, "closed form (Bessel functions), skin effect of a round wire")
    rec.validate(f"inductance of the same turn against the loop formula (H)", s["L"], rf.loop_self_inductance(40e-3, a_w, f1), 0.005,
                 "closed form mu0 a (ln(8 a / r_w) - 2) plus the internal part")
ref = coil(12e-3, 0.5e-3, 0.75e-3, 12, f1, mesh=MESH_FINE)
got = coil(12e-3, 0.5e-3, 0.75e-3, 12, f1)
rec.validate("resistance of a 12-turn coil (12 mm, 0.5 mm wire at 0.75 mm pitch) with the mesh used here against the fine mesh of S03 (ohm)",
             got["resistance_ohm"], ref["resistance_ohm"], 0.03, "the same solver with the mesh that S03 validated (layers of 0.3 skin depths)")
zs12, sg12 = turn_positions(12, 0.75e-3)
low = coil(12e-3, 0.5e-3, 0.75e-3, 12, 100.0, mesh=dict(MESH_FINE, depth=1e9))
rec.validate("inductance of that coil at 100 Hz against Maxwell's sum over the turns with the self-inductance of a round wire (H)", low["inductance_H"],
             inductance_filaments(12e-3, 0.5e-3, zs12, sg12), 0.005, "closed form: Maxwell's mutual inductance of coaxial circles, mu0 a (ln(8 a / r_w) - 7/4) for each turn")
rec.output("inductance_at_the_larmor_frequency_over_low_frequency_12_turn_coil", got["inductance_H"] / low["inductance_H"])
rec.note("At 2 to 3 MHz the current of a wound coil sits on the inner side of each wire, so the inductance is 4 to 7 % below the low-frequency value "
         "and below Wheeler's formula; the number of turns of every candidate is therefore set on the solved value.")
# 3 the strand-loss rule of a Litz bundle against the solved current of thin solid wires far apart (one strand per turn)
thin = dict(strands=1, d_strand=0.10e-3, d_bundle=0.10e-3, lay=1.0, own_field=False)
ref_t = coil(10e-3, 0.10e-3, 0.40e-3, 10, f1, mesh=MESH_FINE)
got_t = coil(10e-3, 0.10e-3, 0.40e-3, 10, f1, litz=thin)
rec.validate("strand-loss rule (skin effect plus proximity loss in the field of the other turns) against the solved current: 10 turns of 0.10 mm wire at 0.40 mm (ohm)",
             got_t["resistance_ohm"] - 0.0, ref_t["resistance_ohm"], 0.05, "the ring solver with every wire meshed")

# ====================================================================================================== A: budget
rec.say("A loss budget")
LABEL = {"lq": "inductor of the section", "cq1": "capacitor of the section at the switch node", "cq2": "capacitor of the section at the gate", "bias": "gate bias resistor",
         "2a": "clamp diodes D2", "2b": "clamp diodes D2", "1a": "series diodes D1", "1b": "series diodes D1", "pa": "amplifier output through the open series diodes"}
budget = {}
for k in SEL:
    st = STS[k]
    row, rn = noise_row(fe.design(st, **base(k)), st)
    terms = {}
    for name, lab in LABEL.items():
        terms[lab] = terms.get(lab, 0.0) + float(rn["names"].get(name, [0.0])[0])
    wk = 2 * math.pi * st["f0"]
    za_k = 1 / (1j * wk * st["c_ser"]) + 1 / (1j * wk * st["c_par"] + 1 / (1j * wk * st["L"] + st["r_tot"]))
    row.update(terms_K=terms, share_of_the_inductor=terms["inductor of the section"] / row["t_front_end_K"], tank_impedance_at_the_switch_node_ohm=[za_k.real, za_k.imag],
               source_resistance_at_the_gate_ohm=pt.INVERTER_L["z0_ohm"] ** 2 / za_k.real, jfet_K=float(rn["groups"]["JFET"][0]),
               later_stages_K=float(rn["groups"]["second stage"][0] + rn["groups"]["digitiser"][0]),
               limit_K=T_LIMIT, snr_against_a_front_end_at_the_limit=math.sqrt((row["t_sys_K"] - row["t_front_end_K"] + T_LIMIT) / row["t_sys_K"]),
               snr_against_a_lossless_front_end=math.sqrt((row["t_sys_K"] - row["t_front_end_K"]) / row["t_sys_K"]))
    budget[str(st["depth_mm"])] = row
    rec.say(f"  {st['depth_mm']} mm: loss {row['front_end_loss_dB']:.3f} dB ({row['t_front_end_K']:.2f} K, inductor {terms['inductor of the section']:.2f} K), "
            f"receiver {row['t_rx_K']:.2f} K")
rec.output("stations_mm", [DEPTHS[k] for k in SEL])
rec.output("loss_budget_build_1_as_S04_assumed", budget)

# ====================================================================================================== B: map
rec.say("B map over inductor Q, section impedance and input devices")
QS = [100.0, 150.0, 200.0] if QUICK else [75.0, 100.0, 125.0, 150.0, 200.0, 300.0]
Z0S = [150.0, 200.0] if QUICK else [120.0, 150.0, 200.0, 250.0, 300.0]
NS = [2, 4] if QUICK else [2, 3, 4]
maps, q_need = {}, {}
for k in SEL:
    st = STS[k]
    dp = str(st["depth_mm"])
    maps[dp] = {}
    for n in NS:
        grid = []
        for z0 in Z0S:
            for q in QS:
                row, _ = noise_row(fe.design(st, n_jfet=n, **base(k), z0q=z0, q_lq=q, r_load=R_LOAD_2 * 2.0 / n), st)
                grid.append(dict(section_impedance_ohm=z0, inductor_q=q, front_end_loss_dB=round(row["front_end_loss_dB"], 4), t_rx_K=round(row["t_rx_K"], 3)))
        maps[dp][f"{n} devices"] = grid
    need = {}
    for z0 in ([200.0] if QUICK else [150.0, 200.0, 250.0]):
        fn = lambda q, z0=z0, st=st, k=k: noise_row(fe.design(st, **base(k), z0q=z0, q_lq=q), st)[0]["front_end_loss_dB"] - LIMIT_DB  # noqa: E731
        need[f"{z0:.0f} ohm"] = float(brentq(fn, 40.0, 2000.0, xtol=0.05)) if fn(40.0) > 0 > fn(2000.0) else None
    q_need[dp] = need
    rec.say(f"  {dp} mm: inductor Q for {LIMIT_DB} dB: " + ", ".join(f"{z}: {v:.0f}" if v else f"{z}: none" for z, v in need.items()))
rec.output("map_build_1", maps)
rec.output("inductor_q_needed_for_the_limit", q_need)
# the section impedance that gives the least receiver noise, per number of devices and inductor Q (10 mm)
best = {}
for n in NS:
    for q in QS:
        rows = [g for g in maps["10"][f"{n} devices"] if g["inductor_q"] == q]
        g = min(rows, key=lambda r: r["t_rx_K"])
        best[f"{n} devices, inductor Q {q:.0f}"] = dict(section_impedance_ohm=g["section_impedance_ohm"], t_rx_K=g["t_rx_K"], front_end_loss_dB=g["front_end_loss_dB"])
rec.output("least_receiver_noise_at_10_mm", best)

# ====================================================================================================== C: build 2
rec.say("C build 2: receiver noise against input devices and the stage behind them")
build2 = {}
STAGES = {"one JFE150 behind the first stage": EN_JFE, "two JFE150 in parallel behind the first stage": EN_JFE / math.sqrt(2.0)}
for k in SEL:
    st = STS[k]
    dp = str(st["depth_mm"])
    rows = {}
    for n in NS:
        for q in ([150.0] if QUICK else [100.0, 150.0]):
            for label, en2 in STAGES.items():
                if QUICK and "two" in label:
                    continue
                bq = base(k, en2=en2, q_lq=q, r_load=R_LOAD_2 * 2.0 / n)
                cold = fe.design_cold(st, dict(bq, n_jfet=n), ngc.DAMP_K)
                d = fe.design(st, n_jfet=n, **bq, cold=cold)
                row, rn = noise_row(d, st)
                poles = rn["circuit"].poles()
                bw, _ = fe.snr_bandwidth(d)
                row.update(receive_q=cold["q"], damping_factor=cold["q_passive"] / cold["q"], feedback_c_m_F=cold["c_m"], feedback_c_l_F=cold["c_l"],
                           first_stage_gain=float(rn["gain_first"][0]), jfet_K=float(rn["groups"]["JFET"][0]), second_stage_K=float(rn["groups"]["second stage"][0]),
                           all_poles_in_the_left_half_plane=bool(np.all(poles.real < 0)),
                           least_damped_pole_q=float(np.max(np.abs(poles.imag) / (2 * np.abs(poles.real) + 1e-300))),
                           snr_bandwidth_Hz=float(bw), drain_current_total_A=n * d["i_bias"])
                rows[f"{n} devices, inductor Q {q:.0f}, {label}"] = row
    build2[dp] = rows
    rec.say(f"  {dp} mm: " + "; ".join(f"{name.replace(' behind the first stage', '')}: {r['t_rx_K']:.1f} K" for name, r in rows.items()))
rec.output("build_2_feedback_damping", build2)
rec.input("damping factor designed for in build 2", ngc.DAMP_K, "S04 (its build 2 is designed for Q / 6, a margin over the Q / 4 of REQ-RFC-013)")

# ====================================================================================================== D: the inductor
rec.say("D the inductor as a wound part")
L_TARGET = {str(st["depth_mm"]): pt.INVERTER_L["z0_ohm"] / (2 * math.pi * st["f0"]) for st in STS}
rec.output("inductance_of_the_section_at_200_ohm_H", L_TARGET)
CANDIDATES = [
    # name, coil diameter, wire (or bundle) diameter, pitch, kind, variants beyond the free coil
    ("solid 0.4 mm wire on 10 mm (the part S04 assumed)", 10e-3, 0.4e-3, 0.5e-3, "solid", ("can",)),
    ("solid 0.6 mm wire on 15 mm", 15e-3, 0.6e-3, 0.9e-3, "solid", ()),
    ("Litz 100 x 0.04 mm on 12 mm", 12e-3, 0.6e-3, 0.66e-3, "litz", ("can",)),
    ("Litz 100 x 0.04 mm on 16 mm", 16e-3, 0.6e-3, 0.66e-3, "litz", ("can", "halves")),
    ("Litz 100 x 0.04 mm on 20 mm", 20e-3, 0.6e-3, 0.66e-3, "litz", ("can", "halves")),
]
if QUICK:
    CANDIDATES = [CANDIDATES[0][:5] + ((),), CANDIDATES[3]]
FREE, CAN, HALVES = "free", "in a closed copper can of twice the coil diameter", "two opposed halves, one coil diameter apart, no can"


def wound(lt, dc, dw, pitch, f, lz, halves=1, gap=0.0, can=False):
    """The coil of inductance lt: turns from the filament sum, then corrected on the solved value (twice at most)."""
    n = turns_for(lt, dc, dw, pitch, halves, gap)
    r = None
    for _ in range(1 if (QUICK and not lz) else 3):
        r = coil(dc, dw, pitch, n, f, halves=halves, gap=gap, litz=lz, can=(2.0 * dc, (n - 1) * pitch + dw + dc) if can else None)
        n_new = int(round(n * math.sqrt(lt / r["inductance_H"]) / halves)) * halves
        if abs(r["inductance_H"] / lt - 1.0) < 0.015 or n_new == n:
            break
        n = n_new
    if can:
        r["can_diameter_m"], r["can_length_m"] = 2.0 * dc, (r["turns"] - 1) * pitch + dw + dc
    return r


inductor = {}
for dp in (["10"] if QUICK else ["10", "20"]):
    st = STS[DEPTHS.index(int(dp))]
    f, lt = st["f0"], L_TARGET[dp]
    rows = {}
    for name, dc, dw, pitch, kind, extra in CANDIDATES:
        lz = LITZ if kind == "litz" else None
        variants = {FREE: wound(lt, dc, dw, pitch, f, lz)}
        if "can" in extra:
            variants[CAN] = wound(lt, dc, dw, pitch, f, lz, can=True)
        if "halves" in extra:
            variants[HALVES] = wound(lt, dc, dw, pitch, f, lz, halves=2, gap=dc)
        rows[name] = variants
        rec.say(f"  {dp} mm, {name}: " + "; ".join(
            f"{vn.split(',')[0]}: {v['turns']} turns, {v['inductance_H'] * 1e6:.1f} uH, Q {v['q']:.0f}"
            + (f" ({v['q_with_twice_the_ideal_strand_loss']:.0f} at twice the strand loss)" if lz else "") + f", {v['length_m'] * 1e3:.0f} mm long"
            for vn, v in variants.items()))
    inductor[dp] = rows
rec.output("section_inductor_candidates", inductor)
# what an unscreened single coil picks up next to the RF coil: turns-area of each, referred to the gate
na_coil = b["coil_turns_count"] * math.pi * (0.5 * (b["coil_radius_inner_m"] + b["coil_radius_outer_m"])) ** 2
pick = {}
for name in inductor["10"]:
    some = inductor["10"][name][FREE]
    na_ind = some["turns"] * math.pi * (0.5 * some["diameter_m"]) ** 2
    pick[name] = dict(turns_area_m2=na_ind, pickup_over_that_of_the_rf_coil=na_ind * math.sqrt(gain_n) / (na_coil * math.sqrt(gain_s) * math.sqrt(za.real / st1["r_tot"])))
rec.output("pickup_of_a_uniform_field_by_a_single_unscreened_inductor", dict(turns_area_of_the_rf_coil_m2=na_coil, gain_to_the_gate_from_the_coil=math.sqrt(gain_s * za.real / st1["r_tot"]),
                                                                          gain_to_the_gate_from_the_inductor=math.sqrt(gain_n), inductors=pick))

# ====================================================================================================== E: what the limit is worth
rec.say("E SNR against front-end loss")
worth = {}
for k in SEL:
    st = STS[k]
    row, _ = noise_row(fe.design(st, **base(k)), st)
    t_other = row["t_sys_K"] - row["t_front_end_K"]
    worth[str(st["depth_mm"])] = {f"{x:.2f} dB": math.sqrt((t_other + T_LIMIT) / (t_other + T_REF * (10 ** (x / 10.0) - 1)))
                                  for x in (0.10, 0.15, 0.20, 0.25, 0.30)}
rec.output("snr_relative_to_a_front_end_at_0p15_dB", worth)
rec.output("receiver_temperature_used_by_the_snr_table_of_the_basis_K", b["rx_preamp_noise_temperature_budget_K"])

# ====================================================================================================== F: stability margin
rec.say("F stability margin of the first stage")
PM_MIN = math.degrees(b["rx_stability_phase_margin_min_rad"])


class Loop:
    """Return ratio of the transconductance of the input transistors in the linearised receive network of S04.

    The conductance matrix is split as G = G0 + g_m u w^T (u: current from drain to source, w: gate-source voltage).
    Return ratio T(s) = g_m w^T (G0 + s C)^-1 u; the characteristic determinant is that of the network without the
    transconductance times 1 + T(s), so the stage is stable if T(j w) does not encircle -1 (G0 is passive)."""

    def __init__(self, c):
        x = c.dc(0.0)
        self.g, self.c = c.small_signal(x)
        j = c.jfet[0]
        m = c.models[j["model"]]
        at = lambda n: float(x[n]) if n >= 0 else 0.0                       # noqa: E731
        _, self.gm, _ = ck.jfet_ids(at(j["g"]) - at(j["s"]), at(j["d"]) - at(j["s"]), m["BETA"] * j["area"], m["VTO"], m.get("LAMBDA", 0.0))
        n = self.g.shape[0]
        self.u, self.w = np.zeros(n), np.zeros(n)
        for node, vec, sign in ((j["d"], self.u, 1.0), (j["s"], self.u, -1.0), (j["g"], self.w, 1.0), (j["s"], self.w, -1.0)):
            if node >= 0:
                vec[node] += sign
        self.g0 = self.g - self.gm * np.outer(self.u, self.w)

    def ratio(self, freqs):
        a = self.g0[None, :, :] + 2j * math.pi * np.asarray(freqs)[:, None, None] * self.c[None, :, :]
        rhs = np.broadcast_to(self.u.astype(complex)[None, :, None], (len(freqs), len(self.u), 1))
        return self.gm * np.einsum("k,fk->f", self.w, np.linalg.solve(a, rhs)[:, :, 0])

    def determinant_ratio(self, f):
        s1, l1 = np.linalg.slogdet(self.g + 2j * math.pi * f * self.c)
        s0, l0 = np.linalg.slogdet(self.g0 + 2j * math.pi * f * self.c)
        return s1 / s0 * math.exp(l1 - l0)


def margins(t, freqs, gm_scale=1.0):
    """Smallest phase margin over all crossings of |T| = 1 (degrees), its frequency, the smallest distance |1 + T|, the largest |T|."""
    t = t * gm_scale
    a = np.abs(t)
    worst = (180.0, None)
    for i in np.flatnonzero((a[1:] - 1.0) * (a[:-1] - 1.0) < 0):
        z = t[i] + (1.0 - a[i]) / (a[i + 1] - a[i]) * (t[i + 1] - t[i])
        pm = 180.0 - abs(math.degrees(np.angle(z)))
        if pm < worst[0]:
            worst = (pm, float(freqs[i]))
    return worst[0], worst[1], float(np.min(np.abs(1.0 + t))), float(a.max())


SPREAD = dict(coil_q_factor=[0.65, 1.0, 1.2], coil_inductance_factor_with_the_card_unchanged=[0.975, 1.0, 1.025], feedback_capacitor_c_m_factor=[0.9, 1.1],
              load_capacitor_c_l_factor=[0.9, 1.1], transconductance_factor=[0.7, 1.3])
if QUICK:
    SPREAD = dict(SPREAD, coil_q_factor=[0.65, 1.2], coil_inductance_factor_with_the_card_unchanged=[0.975, 1.025])
rec.input("spread of the stability check", SPREAD, "E: coil Q from the limit of REQ-RFC-005 to a coil without tissue; card 2.5 % off its coil; capacitors +-10 %; transconductance +-30 %")
stability = {}
for k in SEL:
    st = STS[k]
    dp = str(st["depth_mm"])
    bq = base(k, en2=EN_JFE / math.sqrt(2.0), q_lq=150.0)
    cold = fe.design_cold(st, bq, ngc.DAMP_K)
    fr = np.unique(np.concatenate([np.geomspace(1e3, 1e9, 500), st["f0"] * np.linspace(0.75, 1.45, 701)]))
    c0 = fe.build(fe.design(st, **bq, cold=cold))
    loop = Loop(c0)
    for f_test in (1.01 * st["f0"], 5e6):
        rec.validate(f"{dp} mm: 1 + return ratio at {f_test / 1e6:.2f} MHz against the ratio of the network determinants with and without the transconductance (modulus)",
                     abs(1.0 + loop.ratio([f_test])[0]), abs(loop.determinant_ratio(f_test)), 1e-9, "matrix determinant lemma, evaluated from the S04 matrices")
    pm, f_pm, dist, t_max = margins(loop.ratio(fr), fr)
    row = dict(nominal=dict(phase_margin_degree=pm, at_Hz=f_pm, smallest_distance_from_the_critical_point=dist, largest_return_ratio=t_max,
                            all_poles_in_the_left_half_plane=bool(np.all(c0.poles().real < 0))))
    c_passive = fe.build(fe.design(st, **base(k, q_lq=150.0)))
    pm1, f1_, dist1, t1_ = margins(Loop(c_passive).ratio(fr), fr)
    row["build 1, no feedback"] = dict(phase_margin_degree=pm1, at_Hz=f1_, smallest_distance_from_the_critical_point=dist1, largest_return_ratio=t1_)
    worst_row, n_var = None, 0
    for q_f in SPREAD["coil_q_factor"]:
        for l_f in SPREAD["coil_inductance_factor_with_the_card_unchanged"]:
            st_v = dict(st, L=st["L"] * l_f, r_tot=st["r_tot"] * l_f / q_f, q=st["q"] * q_f)
            for m_f in SPREAD["feedback_capacitor_c_m_factor"]:
                for cl_f in SPREAD["load_capacitor_c_l_factor"]:
                    d_v = fe.design(st_v, **dict(bq, r_body=0.0 if q_f > 1.0 else R_BODY[k]), cold=dict(cold, c_m=cold["c_m"] * m_f, c_l=cold["c_l"] * cl_f))
                    c_v = fe.build(d_v)
                    t_v = Loop(c_v).ratio(fr)
                    for g_f in SPREAD["transconductance_factor"]:
                        n_var += 1
                        pm_v, f_v, dist_v, _ = margins(t_v, fr, g_f)
                        if worst_row is None or pm_v < worst_row["phase_margin_degree"]:
                            worst_row = dict(phase_margin_degree=pm_v, at_Hz=f_v, smallest_distance_from_the_critical_point=dist_v, coil_q_factor=q_f, coil_inductance_factor=l_f,
                                             c_m_factor=m_f, c_l_factor=cl_f, transconductance_factor=g_f)
    row["worst of the spread"] = dict(worst_row, variants=n_var)
    row["limit_degree"] = PM_MIN
    stability[dp] = row
    rec.say(f"  {dp} mm: phase margin {pm:.0f} degrees nominal, {worst_row['phase_margin_degree']:.0f} at worst of {n_var} variants (limit {PM_MIN:.0f}); "
            f"distance from -1 {dist:.2f} / {worst_row['smallest_distance_from_the_critical_point']:.2f}")
rec.output("stability_of_the_first_stage", stability)

# ====================================================================================================== decisions and figure
ten = budget["10"]
rec.decision("U2-ELE-05", f"With the inductor that S04 assumed (Q {pt.INVERTER_L['q']:.0f}) the loss is {min(v['front_end_loss_dB'] for v in budget.values()):.3f} to "
             f"{max(v['front_end_loss_dB'] for v in budget.values()):.3f} dB; {ten['share_of_the_inductor']:.0%} of it is the inductor. "
             f"An inductor Q of {max(v['200 ohm'] for v in q_need.values()):.0f} or more at 200 ohm meets {LIMIT_DB} dB at every station computed.")
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    for z0, colr in zip(Z0S, ("tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red")):
        rows = [g for g in maps["10"]["2 devices"] if g["section_impedance_ohm"] == z0]
        axs[0].plot([g["inductor_q"] for g in rows], [g["front_end_loss_dB"] for g in rows], "o-", color=colr, label=f"section {z0:.0f} ohm")
        for n, ls in ((2, "-"), (4, "--")):
            rows = [g for g in maps["10"][f"{n} devices"] if g["section_impedance_ohm"] == z0]
            axs[1].plot([g["inductor_q"] for g in rows], [g["t_rx_K"] for g in rows], ls, color=colr, marker="o", ms=3,
                        label=f"{z0:.0f} ohm, {n} devices" if z0 in (150.0, 200.0, 250.0) else None)
    axs[0].axhline(LIMIT_DB, color="k", lw=0.8)
    axs[0].set_xlabel("Q of the section inductor")
    axs[0].set_ylabel("loss between coil and first transistor (dB)")
    axs[0].set_title("10 mm station, build 1")
    axs[0].legend(fontsize=7)
    axs[1].axhline(b["rx_receiver_noise_temperature_max_K"], color="k", lw=0.8)
    axs[1].set_xlabel("Q of the section inductor")
    axs[1].set_ylabel("receiver noise temperature (K)")
    axs[1].set_title("10 mm station, build 1 (dashed: 4 input devices)")
    axs[1].legend(fontsize=6, ncol=2)
    names = list(inductor["10"])
    x = np.arange(len(names))
    for i, (kind, colr) in enumerate(zip((FREE, CAN, HALVES), ("tab:gray", "tab:brown", "tab:green"))):
        have = [(j, inductor["10"][n][kind]) for j, n in enumerate(names) if kind in inductor["10"][n]]
        axs[2].bar([j + (i - 1) * 0.27 for j, _ in have], [v["q"] for _, v in have], 0.27, color=colr, label=kind.split(",")[0])
        axs[2].plot([j + (i - 1) * 0.27 for j, v in have if "q_with_twice_the_ideal_strand_loss" in v],
                    [v["q_with_twice_the_ideal_strand_loss"] for _, v in have if "q_with_twice_the_ideal_strand_loss" in v], "k_", ms=12)
    axs[2].axhline(max(v["200 ohm"] for v in q_need.values()), color="k", lw=0.8)
    axs[2].set_xticks(x)
    axs[2].set_xticklabels([n.replace(" (the part S04 assumed)", "*").replace(" wire", "").replace("Litz 100 x 0.04 mm", "Litz") for n in names], rotation=20, fontsize=7)
    axs[2].set_ylabel("Q of an 11.8 uH coil at 2.70 MHz (solved)")
    axs[2].set_title("section inductor as a wound part (line: Q needed; dash: strand loss x 2)")
    axs[2].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3)
    cm.save_figure(fig, HERE / "fig_front_end_loss.png")
    rec.figure("fig_front_end_loss.png")
    plt.close(fig)
elif not QUICK:
    rec.d["figures"] = ["fig_front_end_loss.png"]

sys.exit(rec.write())
