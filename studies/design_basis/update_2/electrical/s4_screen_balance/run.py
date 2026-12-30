"""s4 - electrostatic screen, coil balance, body current in a pulse, reference coil, content of T-V16.

Design-basis update 2, part "head electrical", task 4.  The capacitances and rejections come from the
records of the studies S03 and S07 (read, not recomputed); the conductor and screen solvers of S03 are
imported.  With the numbers of the re-issue DB-2026-12-29-R1:

  A  RF current through the body during a pulse for every way of feeding the coil (single-ended, two
     series capacitors on an amplifier with one grounded pole, the same on a balanced source), with no
     screen, with the screen, and with the screen's ground lost
  B  balance in reception: where the electrical zero of the winding has to sit, what the two series
     capacitors must be, what tolerance and what a bench trim hold, how it moves over the slice band
  C  the comb of the screen: finger, slot and copper that keep the coil Q (REQ-RFC-016) and pass 3 %
     of the charge or less (REQ-EMI-002), for the stack of the re-issue
  D  the reference coil with its own resistance solved, tuned and not tuned: noise-equivalent field
  E  T-V16: what an injected tone reads on a sound head and on heads with one measure missing, under
     three pass rules
  F  the way of the ground current: what a lead in front of and behind the RF foil couples into the coil
  G  what the head's own pulses radiate, and which station lies in a band where that is not allowed

Run:   python studies/design_basis/update_2/electrical/s4_screen_balance/run.py            about 10 min, one thread
       python studies/design_basis/update_2/electrical/s4_screen_balance/run.py --quick    under a minute
       python studies/design_basis/update_2/electrical/s4_screen_balance/run.py --check    full run compared with results.json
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as cm  # noqa: E402

SEED = 20261229
rec = cm.Record("U2-ELE-s4", "Screen, coil balance, body current in a pulse, reference coil, content of T-V16", __file__, seed=SEED)
QUICK = rec.quick
b, b_src = cm.reissue_basis()
rec.source("design basis, re-issue", b_src)
d03, s03_src = cm.use_study("S03_rf_coil_fields", ("eslib.py", "rflib.py", "results.json"))
rec.source("study S03 (screen and conductor solvers; record of its screen rows and capacitances)", s03_src)
d07, s07_src = cm.use_study("S07_interference", ("results.json",))
rec.source("study S07 (record: capacitance of every turn, rejections, reference coils, injected tone)", s07_src)
_, s04_src = cm.use_study("S04_txrx_chain", ("frontend.py", "parts.py"))
rec.source("study S04 (stations, section values)", s04_src)
import eslib as es  # noqa: E402
import frontend as fe  # noqa: E402
import parts as pt  # noqa: E402
import rflib as rf  # noqa: E402

R03 = json.loads((d03 / "results.json").read_text(encoding="utf-8"))["outputs"]
R07 = json.loads((d07 / "results.json").read_text(encoding="utf-8"))
O07, I07 = R07["outputs"], R07["inputs"]
STS = fe.stations(b)
DEPTHS = [st["depth_mm"] for st in STS]
mm, um, pF = 1e-3, 1e-6, 1e-12
LIMIT_A = b["safe_body_rf_current_max_A"]
P_MAX = b["rf_peak_power_max_W"]
NF = O07["near_field"]
C_TURN = np.array(NF["coil_to_skin_pF_per_turn"]) * pF                 # inner turn first
SHARE = np.array(NF["turn_voltage_shares"])
X_TURN = np.cumsum(SHARE) - 0.5 * SHARE                                 # potential of the middle of each turn, from the inner end, per tank voltage
C_SUM = float(C_TURN.sum())
X_BAR = float(C_TURN @ X_TURN / C_SUM)
SCREEN07 = NF["screens"]["comb 2 mm pitch, 0.2 mm slots"]
C_TS = np.array(R03["capacitance"]["turn_to_solid_screen_F"])
C_TS = C_TS / C_TS.sum() * SCREEN07["coil_to_screen_pF"] * pF            # turn to screen: total of S07, split between the turns as S03 finds it
C_SB = SCREEN07["screen_to_skin_pF"] * pF
rec.input("capacitance of each turn to the skin, F (inner turn first)", C_TURN, "M: record of S07, near field (31.8 pF in all; S03 finds 29.7 pF with another cover permittivity)")
rec.input("share of the tank voltage on each turn", SHARE, "M: record of S07 (inductance matrix of the five turns over the foil)")
rec.input("capacitance coil to screen and screen to skin, F", [float(C_TS.sum()), C_SB], "M: record of S07, comb of 2 mm pitch with 0.2 mm slots; split per turn as the solid screen of S03")
rec.input("body model of T-V13, ohm", 1000.0, "design basis, T-V13")


# ====================================================================================================== A: the coil in a pulse
def tank(st, power=None):
    """Phasors of the model pulse at one station: tank voltage across the coil, series current, tank impedance (peak values)."""
    w = 2 * math.pi * st["f0"]
    z_coil = st["r_tot"] + 1j * w * st["L"]
    z_t = 1.0 / (1j * w * st["c_par"] + 1.0 / z_coil)
    i_coil = st["i_model"] * (math.sqrt(power / st["p_model"]) if power else 1.0)
    v_t = i_coil * z_coil
    return w, v_t, v_t / z_t, z_t


def turn_potentials(st, feed, split=0.5, power=None):
    """Potential of the middle of every turn against head ground during the pulse (complex peak values), and the angular frequency.

    feed: 'single-ended, outer end hot' / 'single-ended, inner end hot': one series capacitor, the other coil end on ground;
          'two series capacitors, amplifier with one grounded pole': the card of the basis on an ordinary amplifier; the series current
              returns through the capacitor on the grounded side, so the winding rides on the voltage across that capacitor;
          'two series capacitors, balanced source': the same card on a source whose two poles are symmetric about ground.
    split: share of the series reactance that sits on the inner (grounded) side; 0.5 is two equal capacitors."""
    w, v_t, i_ser, z_t = tank(st, power)
    x_ser = 1.0 / (w * st["c_ser"])
    z_in, z_out = -1j * split * x_ser, -1j * (1.0 - split) * x_ser
    if feed == "single-ended, outer end hot":
        return w, X_TURN * v_t
    if feed == "single-ended, inner end hot":
        return w, -(1.0 - X_TURN) * v_t
    if feed == "two series capacitors, amplifier with one grounded pole":
        return w, i_ser * z_in + X_TURN * v_t             # the inner end sits at the voltage across its capacitor, which opposes the tank voltage
    if feed == "two series capacitors, balanced source":
        # poles at +-(half the EMF) behind half the source resistance each: the inner end sits at -(v_t - i (z_in - z_out)) / 2
        return w, -0.5 * (v_t - i_ser * (z_in - z_out)) + X_TURN * v_t
    raise ValueError(feed)


def current(st, feed, split=0.5, power=None, screen=None, r_body=0.0, c_stray=0.0):
    """r.m.s. current through the body during the pulse.  screen: None, ('grounded', leak) or ('ground lost', leak); r_body: body model to ground."""
    w, v_k = turn_potentials(st, feed, split, power)
    c_direct = C_TURN * (screen[1] if screen else 1.0)
    if screen and screen[0] == "ground lost":
        # nodes: the floating screen and the body (to ground through r_body); the coil drives both through its capacitances
        y_ts, y_sb = 1j * w * C_TS, 1j * w * C_SB
        y_b = (1.0 / r_body) if r_body > 0 else 1e12
        a = np.array([[y_ts.sum() + y_sb + 1j * w * c_stray, -y_sb], [-y_sb, y_sb + 1j * w * c_direct.sum() + y_b]])
        v_s, v_b = np.linalg.solve(a, np.array([np.sum(y_ts * v_k), np.sum(1j * w * c_direct * v_k)]))
        return float(abs(v_b * y_b) / math.sqrt(2.0))
    return float(abs(np.sum(1j * w * c_direct * v_k) / (1.0 + 1j * w * c_direct.sum() * r_body)) / math.sqrt(2.0))


# ====================================================================================================== solver checks
rec.say("solver checks")
rec.validate("effective capacitance of the single-ended coil from the turn values (F)", float(C_TURN @ X_TURN), NF["effective_pF_single_ended_inner_end_earthed"] * pF, 1e-6,
             "record of S07 (its nodal solution of the winding)")
rec.validate("electrical zero that nulls the coil (share of the tank voltage)", X_BAR, NF["electrical_zero_that_nulls_the_coil"], 1e-6, "record of S07")
rec.validate("capacitance left by two equal series capacitors (F)", abs(float(C_TURN @ (X_TURN - 0.5))), NF["effective_pF_symmetric_feed"] * pF, 1e-6, "record of S07")
st1 = STS[1]
w1 = 2 * math.pi * st1["f0"]
rec.validate("body current of the single-ended coil at 10 mm from the network against w C_eff V (A r.m.s.)", current(st1, "single-ended, outer end hot"),
             w1 * NF["effective_pF_single_ended_inner_end_earthed"] * pF * abs(tank(st1)[1]) / math.sqrt(2.0), 1e-9, "closed form")
rec.validate("tank voltage of the network at 10 mm against the design basis (V peak)", abs(tank(st1)[1]), st1["v_model"], 2e-3, "rf_tank_voltage_model_V")
rec.validate("body current on a balanced source with two equal capacitors against w C V of the capacitance they leave (A r.m.s.)",
             current(st1, "two series capacitors, balanced source"), w1 * NF["effective_pF_symmetric_feed"] * pF * abs(tank(st1)[1]) / math.sqrt(2.0), 1e-9, "closed form")
_w, _vt, _is, _zt = tank(st1)
rec.validate("two equal series capacitors on an amplifier with one grounded pole at 10 mm against the closed form (A r.m.s.)",
             current(st1, "two series capacitors, amplifier with one grounded pole"),
             _w * C_SUM * abs(_is * (-0.5j / (_w * st1["c_ser"])) + X_BAR * _vt) / math.sqrt(2.0), 1e-9,
             "closed form: every turn rides on the voltage across the capacitor of the grounded side, w C |i Z_in + x v_t|")
rec.validate("the same against the balanced-feed model of the design basis at 10 mm (A r.m.s.)", current(st1, "two series capacitors, balanced source"),
             b["safe_body_rf_current_unscreened_balanced_model_A"][1], 0.10, "safe_body_rf_current_unscreened_balanced_model_A (c1, scaled from the second verification)")
rec.validate("single-ended coil against the model of the design basis at 10 mm (A r.m.s.)", current(st1, "single-ended, outer end hot"),
             b["safe_body_rf_current_unscreened_model_A"][1], 0.12, "safe_body_rf_current_unscreened_model_A (c1, scaled from the second verification)")
# the floating-screen network: with the screen tied to ground by a large stray capacitance it must return to the grounded screen
rec.validate("screen whose ground is lost, tied to ground by 1 mF instead: current falls back to that of the grounded screen (A r.m.s.)",
             current(st1, "single-ended, outer end hot", screen=("ground lost", 0.02), c_stray=1e-3), current(st1, "single-ended, outer end hot", screen=("grounded", 0.02)),
             2e-3, "the same network with the screen grounded")
# screen loss: the constants of the coil field derived from one row of S03 must reproduce its other rows
SIG = 1.0 / rf.RHO_CU
ROWS03 = R03["screen_designs"]
F03 = [s["f_Hz"] for s in R03["stations"]]


def eddy(width, pitch, t_cu, f):
    return es.strip_array_eddy(width, pitch, SIG * t_cu, f)["loss_per_m_per_H0sq"]


ref_row = next(r for r in ROWS03 if r["design"].startswith("9 um copper, pitch 0.20 mm, fingers 0.10"))
K_N = [p["R_normal_field_ohm"] * ref_row["pitch_m"] / (2.0 * eddy(ref_row["finger_m"], ref_row["pitch_m"], ref_row["copper_m"], f)) for p, f in zip(ref_row["per_station"], F03)]
K_T = [p["R_tangential_field_ohm"] * ref_row["pitch_m"] / (4.0 * rf.sheet_odd_resistance(f, SIG, ref_row["copper_m"]) * ref_row["finger_m"])
       for p, f in zip(ref_row["per_station"], F03)]


def screen_loss(width, pitch, t_cu):
    """Resistance the fingers add to the coil at the four stations, and the share of Q lost (method and field constants of S03)."""
    out = []
    for k, f in enumerate(F03):
        r_n = 2.0 * eddy(width, pitch, t_cu, f) * K_N[k] / pitch
        r_t = 4.0 * rf.sheet_odd_resistance(f, SIG, t_cu) * K_T[k] * width / pitch
        out.append(dict(added_ohm=r_n + r_t, q_loss=(r_n + r_t) / (b["coil_resistance_total_ohm"][k] + r_n + r_t)))
    return out


for row in ROWS03:
    if row is ref_row or (QUICK and "18 um copper, pitch 0.30" not in row["design"]):
        continue
    got = screen_loss(row["finger_m"], row["pitch_m"], row["copper_m"])
    rec.validate(f"resistance added by the screen '{row['design'].split(' (')[0]}' at 10 mm, from the field constants of another row (ohm)", got[1]["added_ohm"],
                 row["per_station"][1]["R_normal_field_ohm"] + row["per_station"][1]["R_tangential_field_ohm"], 2e-3, "record of S03, screen_designs")


def leak_of(pitch, width, gap, d_body, n_pair):
    """Share of the wire's charge that passes the comb (finite elements of S03, extrapolated in the cell size as S03 does)."""
    n0, n1 = n_pair
    l0 = es.comb_leak(pitch, width, gap, d_body, n_x=n0, n_z=6 * n0, wire_radius=0.5 * b["coil_wire_diameter_m"], half_span=HALF_SPAN)["leak"]
    l1 = es.comb_leak(pitch, width, gap, d_body, n_x=n1, n_z=6 * n1, wire_radius=0.5 * b["coil_wire_diameter_m"], half_span=HALF_SPAN)["leak"]
    return l1 + (l1 - l0) * n0 / (n1 - n0)


def period_nodes(pitch, layers, n):
    """Mesh lines over one period with a line on every finger edge: about n cells, at least four between two edges,
    closer together at the edges.  (With equal cells a finger width that is no multiple of a cell is rounded: that
    cost a finger of 0.075 mm at a pitch of 0.175 mm a tenth of its width in the first version of this study.)"""
    cuts = [0.0, pitch]
    for width, centre, _ in layers:
        if width > 0.0:
            cuts += [(centre - 0.5 * width) % pitch, (centre + 0.5 * width) % pitch]
    cuts = np.unique(np.round(np.array(cuts) / pitch, 9)) * pitch
    out = [0.0]
    for a, c in zip(cuts[:-1], cuts[1:]):
        m = max(4, int(round(n * (c - a) / pitch)))
        t = np.linspace(0.0, 1.0, m + 1)[1:]
        out.extend(a + (c - a) * (0.35 * t + 0.65 * 0.5 * (1.0 - np.cos(math.pi * t))))
    return np.array(out)


def comb_leak_layers(pitch, layers, d_body, to_wire, n_x, wire_radius, half_span, n_y=40):
    """Share of the wire's charge that passes a comb of one or two copper layers (finite elements, trilinear bricks).

    One finger period in x with periodic ends, so that the fingers of the second layer may sit anywhere against those of
    the first.  y: across the wire, from its axis to half the turn pitch (mirror planes).  z: 0 at the body (grounded),
    first layer at -d_body.  layers: [(finger width, centre in x, distance behind the first layer), ...]; the wire surface
    lies to_wire behind the first layer.  Method of `eslib.comb_leak` of S03, which has one layer and half a period."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    from skfem import Basis, ElementHex1, MeshHex
    from skfem.models.poisson import laplace

    xs = period_nodes(pitch, layers, 4 * n_x)
    y_fine = np.linspace(0.0, 1.2 * wire_radius, n_y // 2 + 1)
    ys = np.concatenate([y_fine, np.geomspace(y_fine[-1], half_span, n_y - n_y // 2 + 1)[1:]])
    zc = -d_body - to_wire - wire_radius

    def toward(a0, a1, m, beta):
        return a0 + (a1 - a0) * np.sinh(beta * np.linspace(0, 1, m + 1)) / math.sinh(beta)

    planes = sorted({0.0} | {float(dz) for _, _, dz in layers})
    zs = [toward(-d_body, 0.0, 2 * n_x, 3.0)]                                # first layer to body, clustered at the layer
    for a_, b_ in zip(planes[:-1], planes[1:]):
        zs.append(np.linspace(-d_body - a_, -d_body - b_, max(4, n_x // 2) + 1))
    zs.append(toward(-d_body - planes[-1], -d_body - to_wire, n_x, 2.0))      # last layer to the wire surface
    rest = 2.6 * wire_radius
    zs.append(-d_body - to_wire - rest * np.sinh(2.2 * np.linspace(0, 1, 3 * n_x + 1)[1:]) / math.sinh(2.2))
    mesh = MeshHex.init_tensor(xs, ys, np.unique(np.round(np.concatenate(zs), 12)))
    basis = Basis(mesh, ElementHex1(), intorder=3)
    k = laplace.assemble(basis).tocsr()
    x, y, z = mesh.p
    tol = 1e-9 * pitch
    # periodic ends: a node at x = pitch is the node at x = 0 with the same y and z
    key = {(round(float(b_), 12), round(float(c_), 12)): i for i, (a_, b_, c_) in enumerate(zip(x, y, z)) if abs(a_) < tol}
    rep = np.arange(len(x))
    for i in np.flatnonzero(np.abs(x - pitch) < tol):
        rep[i] = key[(round(float(y[i]), 12), round(float(z[i]), 12))]
    keep = np.flatnonzero(rep == np.arange(len(x)))
    col = np.full(len(x), -1)
    col[keep] = np.arange(len(keep))
    proj = coo_matrix((np.ones(len(x)), (np.arange(len(x)), col[rep])), shape=(len(x), len(keep))).tocsr()
    kr = (proj.T @ k @ proj).tocsr()
    body = np.abs(z) < 1e-12
    src = y**2 + (z - zc) ** 2 <= wire_radius**2 * (1 + 1e-9)

    def solve(with_fingers):
        fixed = body | src
        if with_fingers:
            for width, centre, dz in layers:
                if width <= 0.0:                                              # a plane of the mesh without copper
                    continue
                dist = np.abs((x - centre + 0.5 * pitch) % pitch - 0.5 * pitch)
                fixed = fixed | ((np.abs(z + d_body + dz) < 1e-12) & (dist <= 0.5 * width + tol))
        u = np.where(src, 1.0, 0.0)
        d_red = np.unique(col[rep[np.flatnonzero(fixed)]])
        free = np.setdiff1d(np.arange(len(keep)), d_red)
        u_red = u[keep]
        rhs = -(kr[free][:, d_red] @ u_red[d_red])
        a_ff = kr[free][:, free]
        sol, info = cg(a_ff, rhs, rtol=1e-10, maxiter=60000, M=diags(1.0 / a_ff.diagonal()))
        if info != 0:
            raise RuntimeError("conjugate gradients did not converge")
        u_red[free] = sol
        return abs(float((k[np.flatnonzero(body)] @ (proj @ u_red)).sum()))  # flux into the body nodes of the whole period

    return solve(True) / solve(False)


def leak_layers(pitch, layers, d_body, to_wire, n_pair):
    """The same, extrapolated in the cell size as `leak_of`."""
    n0, n1 = n_pair
    kw = dict(wire_radius=0.5 * b["coil_wire_diameter_m"], half_span=HALF_SPAN)
    l0, l1 = (comb_leak_layers(pitch, layers, d_body, to_wire, n, **kw) for n in (n0, n1))
    return l1 + (l1 - l0) * n0 / (n1 - n0)


HALF_SPAN = 0.5 * (b["coil_radius_outer_m"] - b["coil_radius_inner_m"]) / (b["coil_turns_count"] - 1)
LEAK_MESH = (6, 9) if QUICK else (10, 15)
rec.validate("charge passed by the comb of S03 (9 um, 0.10 mm fingers at 0.20 mm) in its own geometry", leak_of(0.20 * mm, 0.10 * mm, 0.08 * mm, 0.62 * mm, LEAK_MESH),
             ref_row["charge_leak_fraction"], 0.02, "record of S03 (finer mesh)")
LAYER_MESH = (6, 8) if QUICK else (8, 12)
rec.validate("the comb solver of this study (whole period, periodic ends) with one layer against the solver of S03, fingers 0.10 mm at 0.20 mm",
             leak_layers(0.20 * mm, [(0.10 * mm, 0.0, 0.0)], 0.62 * mm, 0.08 * mm, LAYER_MESH), leak_of(0.20 * mm, 0.10 * mm, 0.08 * mm, 0.62 * mm, LEAK_MESH), 0.03,
             "eslib.comb_leak of S03 in the same geometry (half period with mirror planes, cells clustered at the finger edge)")
rec.validate("the same solver: a second plane of the mesh without copper changes nothing",
             comb_leak_layers(0.20 * mm, [(0.10 * mm, 0.0, 0.0), (0.0, 0.1 * mm, 0.037 * mm)], 0.62 * mm, 0.08 * mm, LAYER_MESH[0], wire_radius=0.5 * b["coil_wire_diameter_m"],
                              half_span=HALF_SPAN) / comb_leak_layers(0.20 * mm, [(0.10 * mm, 0.0, 0.0)], 0.62 * mm, 0.08 * mm, LAYER_MESH[0],
                                                                      wire_radius=0.5 * b["coil_wire_diameter_m"], half_span=HALF_SPAN), 1.0, 2e-2,
             "the same mesh family without the second plane")
x_grating = es.grating_leak(0.3 * mm, 0.15 * mm, 1.0 * mm, 1.0 * mm)
rec.validate("Maxwell's grating formula as S03 codes it, against its closed form", x_grating,
             (0.3 * mm / (2 * math.pi) * math.log(1.0 / math.sin(math.pi * 0.25))) / (0.3 * mm / (2 * math.pi) * math.log(1.0 / math.sin(math.pi * 0.25)) + 0.5 * mm), 1e-9,
             "alpha / (alpha + d1 d2 / (d1 + d2)), alpha = p / (2 pi) ln(1 / sin(pi w / 2 p))")

# ====================================================================================================== A: body current
rec.say("A body current in a pulse")
FEEDS = ["single-ended, outer end hot", "single-ended, inner end hot", "two series capacitors, amplifier with one grounded pole", "two series capacitors, balanced source"]
LEAKS = {"screen with 3 % leak (limit of REQ-EMI-002)": 0.03, "screen of S03 (6.5 % leak)": 0.065}
tableA = {}
for st in STS:
    dp = str(st["depth_mm"])
    rows = {}
    for feed in FEEDS:
        for split, slabel in (((0.5, "equal"), (X_BAR, "set for the receive null")) if feed.startswith("two") else ((0.5, ""),)):
            name = feed + (f", {slabel}" if slabel else "")
            row = dict(no_screen_A=current(st, feed, split=split), no_screen_at_the_power_bound_A=current(st, feed, split=split, power=P_MAX),
                       no_screen_through_1_kohm_A=current(st, feed, split=split, r_body=1000.0))
            for lname, leak in LEAKS.items():
                row[lname + ", A"] = current(st, feed, split=split, screen=("grounded", leak))
            row["screen ground lost, A"] = current(st, feed, split=split, screen=("ground lost", 0.03))
            row["screen ground lost, at the power bound, A"] = current(st, feed, split=split, screen=("ground lost", 0.03), power=P_MAX)
            row["screen ground lost, through 1 kohm, A"] = current(st, feed, split=split, screen=("ground lost", 0.03), r_body=1000.0)
            rows[name] = row
    w, v_t, i_ser, z_t = tank(st)
    tableA[dp] = dict(feeds=rows, tank_voltage_peak_V=abs(v_t), series_current_peak_A=abs(i_ser), voltage_at_the_switch_node_peak_V=abs(i_ser * (z_t - 1j / (w * st["c_ser"]))),
                      potential_of_the_electrical_centre_with_two_equal_capacitors_peak_V=abs(i_ser * (-0.5j / (w * st["c_ser"])) + X_BAR * v_t))
    r_ = rows["two series capacitors, amplifier with one grounded pole, equal"]
    rec.say(f"  {dp} mm: single-ended {rows['single-ended, outer end hot']['no_screen_A'] * 1e3:.0f} / {rows['single-ended, inner end hot']['no_screen_A'] * 1e3:.0f} mA; "
            f"two capacitors on a grounded amplifier {r_['no_screen_A'] * 1e3:.1f} mA; on a balanced source "
            f"{rows['two series capacitors, balanced source, equal']['no_screen_A'] * 1e3:.1f} mA; with a 3 % screen {r_['screen with 3 % leak (limit of REQ-EMI-002), A'] * 1e3:.2f} mA; "
            f"screen ground lost {r_['screen ground lost, A'] * 1e3:.0f} mA")
rec.output("stations_mm", DEPTHS)
rec.output("body_current_in_a_pulse", tableA)
worst = lambda key, feed: max(tableA[str(d_)]["feeds"][feed][key] for d_ in DEPTHS)  # noqa: E731
F_GA = "two series capacitors, amplifier with one grounded pole, equal"
rec.output("worst_station", {feed: {key: worst(key, feed) for key in tableA["10"]["feeds"][feed]} for feed in tableA["10"]["feeds"]})
rec.output("leak_that_keeps_the_limit_single_ended_at_the_power_bound", LIMIT_A / max(current(st, "single-ended, outer end hot", power=P_MAX) for st in STS))

# what the grounded screen adds across the tank: the coil is measured, and the card cut, with the screen in place
C_BAL = float(np.sum(C_TS * (X_TURN - X_BAR) ** 2))
C_SE = float(np.sum(C_TS * X_TURN**2))
rec.output("capacitance_of_the_screen_across_the_tank", dict(
    balanced_F=C_BAL, single_ended_F=C_SE, shift_of_the_resonance_Hz={str(st["depth_mm"]): -0.5 * C_BAL / (st["c_par"] + st["c_ser"]) * st["f0"] for st in STS},
    note="sum of the turn-to-screen capacitances weighted with the square of the turn potential about the electrical zero; it shifts the tank and is taken up by the card"))

# ====================================================================================================== B: balance in reception
rec.say("B balance in reception")
Q_C, Q_L, Z0Q = pt.C0G["q_used"], pt.INVERTER_L["q"], pt.INVERTER_L["z0_ohm"]


def node_a_impedance(f, f0):
    """What the receive path presents at the switch node (section at its quarter-wave values, gate open), closed form."""
    w, w0 = 2 * np.pi * f, 2 * math.pi * f0
    l_q, c_q = Z0Q / w0, 1.0 / (w0 * Z0Q)
    zc = 1.0 / (1j * w * c_q) + 1.0 / (w * c_q * Q_C)
    return 1.0 / (1.0 / zc + 1.0 / (1j * w * l_q + w * l_q / Q_L + zc))


def balance(st, c_in, c_out, f, x_bar=X_BAR):
    """|C_eff| / C of the winding in reception: series capacitor c_in on the inner end (to ground), c_out on the outer end (to the switch node)."""
    w = 2 * np.pi * f
    z_in, z_out = 1.0 / (1j * w * c_in), 1.0 / (1j * w * c_out) + node_a_impedance(f, st["f0"])
    return np.abs(x_bar - z_in / (z_in + z_out))


rec.validate("balance with two equal capacitors and a perfect ground at the switch node", float(abs(X_BAR - 0.5)), NF["balance_symmetric_feed"], 1e-6, "record of S07")
rec.validate("impedance of the receive path at the switch node at the station frequency (ohm, real part)", float(node_a_impedance(st1["f0"], st1["f0"]).real),
             Z0Q / Q_L + Z0Q / Q_C, 0.02, "closed form: the series branch of the section is resonant, its losses remain")
bal = {}
rng = np.random.default_rng(SEED)
N = 2000 if QUICK else 20000
XBAR_SPREAD = 0.03
rec.input("uncertainty of the electrical zero before it is measured", XBAR_SPREAD, "E: S07 finds 0.528, S03 0.576 for another cover permittivity; uniform +-0.03 about the S07 value")
for st in STS:
    dp = str(st["depth_mm"])
    f0, bw = st["f0"], st["slice_bw"]
    band = f0 + np.array([-0.5, 0.0, 0.5]) * bw
    c_eq = 2.0 * st["c_ser"]
    c_in0, c_out0 = st["c_ser"] / X_BAR, st["c_ser"] / (1.0 - X_BAR)
    row = dict(two_equal_capacitors=[float(v) for v in balance(st, c_eq, c_eq, band)], capacitors_set_for_the_zero=[float(v) for v in balance(st, c_in0, c_out0, band)],
               inner_capacitor_F=c_in0, outer_capacitor_F=c_out0, equal_capacitor_F=c_eq, impedance_at_the_switch_node_ohm=[complex(z).real for z in node_a_impedance(band, f0)],
               reactance_at_the_switch_node_ohm=[complex(z).imag for z in node_a_impedance(band, f0)])
    xb = X_BAR + rng.uniform(-XBAR_SPREAD, XBAR_SPREAD, N)
    mc = {}
    for label, tol in (("1 % parts", 0.01), ("2 % parts", 0.02), ("5 % parts", 0.05)):
        ci, co = c_in0 * (1 + rng.uniform(-tol, tol, N)), c_out0 * (1 + rng.uniform(-tol, tol, N))
        v = balance(st, ci, co, f0, xb)
        mc[label + ", zero taken from the model"] = dict(p95=float(np.percentile(v, 95)), within_2_percent=float((v <= b["emi_coil_balance_max_fraction"]).mean()))
        v = balance(st, ci, co, f0, X_BAR)
        mc[label + ", zero known"] = dict(p95=float(np.percentile(v, 95)), within_2_percent=float((v <= b["emi_coil_balance_max_fraction"]).mean()))
    # bench trim: injected tone nulled by a pad on the inner capacitor (10 pF steps, reading 0.3 % of the tank voltage)
    ci, co = c_in0 * 0.85 * (1 + rng.uniform(-0.01, 0.01, N)), c_out0 * (1 + rng.uniform(-0.01, 0.01, N))    # inner capacitor populated 15 % low, then padded
    x_zero_wanted = xb + rng.uniform(-0.003, 0.003, N)
    ci_wanted = co * (1.0 - x_zero_wanted) / x_zero_wanted
    pad = np.round(np.maximum(ci_wanted - ci, 0.0) / 10e-12) * 10e-12
    v0, ve = balance(st, ci + pad, co, f0, xb), np.maximum(balance(st, ci + pad, co, f0 - 0.5 * bw, xb), balance(st, ci + pad, co, f0 + 0.5 * bw, xb))
    mc["trimmed on the bench with the injected tone, pads of 10 pF"] = dict(p95=float(np.percentile(v0, 95)), within_2_percent=float((v0 <= b["emi_coil_balance_max_fraction"]).mean()),
                                                                           p95_at_the_edges_of_the_slice_band=float(np.percentile(ve, 95)), largest_pad_F=float(pad.max()))
    row["monte_carlo"] = mc
    bal[dp] = row
    rec.say(f"  {dp} mm: equal capacitors {row['two_equal_capacitors'][1]:.3f}; set for the zero {row['capacitors_set_for_the_zero'][1]:.4f} at the centre, "
            f"{max(row['capacitors_set_for_the_zero']):.4f} at the band edge; trimmed p95 {mc['trimmed on the bench with the injected tone, pads of 10 pF']['p95']:.4f}")
rec.output("balance_in_reception", bal)
rec.output("rejection_by_balance_dB", {f"{x:g}": 20 * math.log10(X_BAR / x) for x in (0.05, 0.035, 0.028, 0.02, 0.01, 0.005)})

# ====================================================================================================== C: the comb
rec.say("C comb of the screen")
GAP = b["head_screen_stack_m"] - 0.035e-3                                # film, bond and enamel between the copper of the comb and the copper of the wire
D_BODY = b["head_cover_thickness_m"]
rec.input("distance comb to skin and comb to wire copper in the stack of the re-issue, m", [D_BODY, GAP], "head_cover_thickness_m; head_screen_stack_m less the 35 um it allows for copper")
GEOS = [(0.10, 0.10), (0.14, 0.06), (0.10, 0.05), (0.075, 0.05), (0.10, 0.075), (0.125, 0.05), (0.15, 0.05), (0.075, 0.075)]
if QUICK:
    GEOS = GEOS[:1] + GEOS[2:3]
comb = []
i_se = [current(st, "single-ended, outer end hot", power=P_MAX) for st in STS]
for finger, slot in GEOS:
    pitch = finger + slot
    lk = leak_of(pitch * mm, finger * mm, GAP, D_BODY, LEAK_MESH)
    row = dict(finger_m=finger * mm, slot_m=slot * mm, pitch_m=pitch * mm, charge_passed=float(lk), rejection_by_the_screen_alone_dB=-20 * math.log10(lk),
               body_current_single_ended_at_the_power_bound_A=max(i_se) * lk)
    for t_cu in (9, 12, 18):
        ql = screen_loss(finger * mm, pitch * mm, t_cu * um)
        row[f"q_loss_fingers_{t_cu}_um"] = [r["q_loss"] for r in ql]
    row["meets_both_with_9_um"] = bool(lk <= b["emi_shield_leakage_max_fraction"] and max(row["q_loss_fingers_9_um"]) <= b["rf_screen_q_loss_max_fraction"])
    comb.append(row)
    rec.say(f"  fingers {finger:.3f} mm, slots {slot:.3f} mm: passes {lk:.2%}; Q loss {max(row['q_loss_fingers_9_um']):.1%} (9 um), {max(row['q_loss_fingers_18_um']):.1%} (18 um)")
rec.output("comb_geometries", comb)
rec.output("comb_as_the_re_issue_words_it", dict(slot_m=b["rf_screen_slot_max_m"], pitch_m=b["rf_screen_pitch_max_m"],
                                                q_loss_fingers_35_um=[r["q_loss"] for r in screen_loss(b["rf_screen_pitch_max_m"] - b["rf_screen_slot_max_m"], b["rf_screen_pitch_max_m"], 35 * um)],
                                                note="order of magnitude, as S03 says of its own coarse comb: a finger 1.8 mm wide is not thin for the RF flux"))

# A comb on both sides of one flex film.  A shop's regular rule for 12 um copper is 0.076 mm of line and of space (0.051 mm is its
# stated absolute limit), and it offers 12 um copper on double-sided flex only (capability page of a prototype flex maker, opened
# 2026-12-29: evidence class L).  Two layers at the regular rule: the fingers of the second layer behind the slots of the first, as
# far as the registration of the two sides allows, which is why every offset between the two is computed.
T_CU2, FILM2 = 12 * um, 25 * um
TO_WIRE2 = b["head_screen_stack_m"] - T_CU2                               # first copper face to the wire copper: the room of the re-issue less the first copper layer
BEHIND2 = T_CU2 + FILM2                                                   # face of the second copper layer behind the face of the first
rec.input("double-sided comb: copper, film between the layers, first copper face to the wire copper, m", [T_CU2, FILM2, TO_WIRE2],
          "copper and core film of a double-sided flex as a prototype maker lists them (L, capability page opened 2026-12-29); room of head_screen_stack_m")
two = {}
for finger, slot in ([(0.075, 0.075)] if QUICK else [(0.075, 0.075), (0.075, 0.10), (0.10, 0.10), (0.10, 0.075)]):
    pitch = (finger + slot) * mm
    shifts = [0.0, 0.5] if QUICK else [0.0, 0.125, 0.25, 0.375, 0.5]
    single = leak_layers(pitch, [(finger * mm, 0.0, 0.0)], D_BODY, TO_WIRE2, LAYER_MESH)
    by_shift = {f"{sh:g}": float(leak_layers(pitch, [(finger * mm, 0.0, 0.0), (finger * mm, sh * pitch, BEHIND2)], D_BODY, TO_WIRE2, LAYER_MESH)) for sh in shifts}
    vals = list(by_shift.values())
    mean = float((0.5 * vals[0] + sum(vals[1:-1]) + 0.5 * vals[-1]) / (len(vals) - 1))           # offsets from aligned to half a pitch, trapezoid
    ql = screen_loss(finger * mm, pitch, T_CU2)
    q2 = [2 * r["added_ohm"] / (b["coil_resistance_total_ohm"][k] + 2 * r["added_ohm"]) for k, r in enumerate(ql)]
    two[f"{finger:g} / {slot:g} mm"] = dict(finger_m=finger * mm, slot_m=slot * mm, one_layer_charge_passed=float(single), charge_passed_by_offset_in_pitches=by_shift,
                                            charge_passed_fingers_aligned=vals[0], charge_passed_fingers_over_slots=vals[-1], charge_passed_mean_over_offsets=mean,
                                            q_loss_two_layers_12_um=q2, body_current_single_ended_at_the_power_bound_worst_offset_A=max(i_se) * max(vals),
                                            meets_both_at_every_offset=bool(max(vals) <= b["emi_shield_leakage_max_fraction"] and max(q2) <= b["rf_screen_q_loss_max_fraction"]))
    rec.say(f"  two layers, fingers {finger:.3f} mm, slots {slot:.3f} mm: one layer passes {single:.2%}; two pass {vals[0]:.2%} aligned, {vals[-1]:.2%} over the slots, "
            f"{mean:.2%} in the mean; Q loss {max(q2):.1%}")
rec.output("comb_on_both_sides_of_the_film", two)
# etching: the maker holds a trace width within 20 % at a fixed pitch (same capability page), so a finger drawn 0.075 mm comes out between 0.060 and 0.090 mm
etched = {}
for finger, slot, factor in ([(0.075, 0.10, 1.2)] if QUICK else [(0.075, 0.075, 0.8), (0.075, 0.075, 1.2), (0.075, 0.10, 0.8), (0.075, 0.10, 1.2)]):
    w_ = finger * factor
    pitch = (finger + slot) * mm
    worst_ = float(leak_layers(pitch, [(w_ * mm, 0.0, 0.0), (w_ * mm, 0.0, BEHIND2)], D_BODY, TO_WIRE2, LAYER_MESH))         # aligned fingers are the least favourable offset
    ql = screen_loss(w_ * mm, pitch, T_CU2)
    row = dict(finger_m=w_ * mm, slot_m=pitch - w_ * mm, charge_passed_fingers_aligned=worst_,
               q_loss_two_layers_12_um=[2 * r["added_ohm"] / (b["coil_resistance_total_ohm"][k] + 2 * r["added_ohm"]) for k, r in enumerate(ql)])
    row["meets_both"] = bool(worst_ <= b["emi_shield_leakage_max_fraction"] and max(row["q_loss_two_layers_12_um"]) <= b["rf_screen_q_loss_max_fraction"])
    etched[f"drawn {finger:g} / {slot:g} mm, fingers x {factor:g} at the same pitch"] = row
    rec.say(f"  two layers, {finger:g} / {slot:g} mm drawn, fingers x {factor:g}: passes {worst_:.2%} aligned; Q loss {max(row['q_loss_two_layers_12_um']):.1%}")
rec.output("comb_on_both_sides_with_the_etching_tolerance", etched)
rec.input("tolerance of an etched trace width", 0.2, "L: flex capability page of a prototype maker (JLCPCB, opened 2026-12-29): +-20 %")
# the same combs in the stack that the other part of update 2 chose: thinner cover, winding nearer to the skin, more room for the screen
COVER_ENV, ROOM_ENV = 0.50 * mm, 0.17 * mm
rec.input("cover and room of the screen (cover to wire copper) in the stack of the other part of update 2, m", [COVER_ENV, ROOM_ENV],
          "studies/design_basis/update_2/envelope/changes.yaml, U2-ENV-02 (head_cover_thickness_m, head_screen_stack_m)")
env = {}
_f, _s = 0.075, 0.10
_p = (_f + _s) * mm
env["both sides, fingers 0.075 mm, slots 0.10 mm, charge passed by offset in pitches"] = {
    f"{sh:g}": float(leak_layers(_p, [(_f * mm, 0.0, 0.0), (_f * mm, sh * _p, BEHIND2)], COVER_ENV, ROOM_ENV - T_CU2, LAYER_MESH)) for sh in ([0.0] if QUICK else [0.0, 0.25, 0.5])}
if not QUICK:
    env["one side, fingers 0.10 mm, slots 0.05 mm, charge passed"] = float(leak_of(0.15 * mm, 0.10 * mm, ROOM_ENV - 9 * um, COVER_ENV, LEAK_MESH))
rec.output("comb_in_the_stack_of_the_other_part", env)
rec.say("  stack of the other part: two layers 0.075 / 0.10 mm pass " + ", ".join(f"{v:.2%} at offset {k_}" for k_, v in
                                                                              env["both sides, fingers 0.075 mm, slots 0.10 mm, charge passed by offset in pitches"].items()))

# ====================================================================================================== D: reference coil
rec.say("D reference coil")
KB = 1.380649e-23
T_REF = I07[next(k for k in I07 if k.startswith("reference channels"))]["value"][1]
COILS07 = I07[next(k for k in I07 if k.startswith("reference channels"))]["value"][2]
F_REF = STS[1]["f0"]
MESH = dict(h0=0.5, growth=1.5, aspect=2.2, depth=5.0)
NEF_SIGNAL = O07["virtual_receiver"]["signal_coil_noise_equivalent_uniform_field_fT_per_rtHz"] * 1e-15
NEF_NEED = [x * 1e-15 for x in O07["virtual_receiver"]["noise_equivalent_field_a_reference_coil_needs_for_the_limit_and_for_the_goal_fT_per_rtHz"]]


def nef(turns, radius, r_series, l_series, f, preamp, tuned=True):
    """Uniform field that equals the noise of the coil and its amplifier in 1 Hz: tuning multiplies signal and coil noise by Q alike (S07)."""
    w = 2 * math.pi * f
    gain = w * l_series / r_series if tuned else 1.0
    return math.hypot(preamp, gain * math.sqrt(4 * KB * T_REF * r_series)) / (gain * w * turns * math.pi * radius**2)


def solved_coil(turns, radius, wire_radius, pitch, f, shield=None):
    """Resistance and inductance of a single-layer coil with the current in every wire solved (ring solver of S03)."""
    zs = (np.arange(turns) - 0.5 * (turns - 1)) * pitch
    parts = [rf.wire_cells(f"t{k}", radius, float(z), wire_radius, rf.skin_depth(f), k, **MESH) for k, z in enumerate(zs)]
    if shield:                                             # a copper plane behind the coil (lining or foil), as an annular sheet
        zsurf = lambda ff: (1 + 1j) * rf.RHO_CU / rf.skin_depth(ff)  # noqa: E731
        parts.append(rf.sheet_cells("plane", zs.min() - shield, rf.graded_edges(2.0 * radius, 6.0 * radius, radius / 12.0), zsurf))
    s = rf.RingSystem(parts).solve(f)
    return s["R"], s["L"]


c20 = COILS07["10 turns, 20 mm, Q 30"]
_l = sum(rf.loop_self_inductance(c20["radius"], c20["wire_radius"], 0.0) - rf.MU0 * c20["radius"] / 4.0 if i == j
         else float(rf.ring_mutual(c20["radius"], i * c20["pitch"], c20["radius"], j * c20["pitch"])) for i in range(10) for j in range(10))
rec.validate("noise-equivalent field of the tuned 20 mm reference coil of S07 from this study's formula (T/rtHz)",
             nef(10, c20["radius"], 2 * math.pi * F_REF * _l / c20["q"], _l, F_REF, c20["preamp"]),
             O07["virtual_receiver"]["reference_coils"]["10 turns, 20 mm, Q 30, tuned"]["noise_equivalent_field_fT_per_rtHz"] * 1e-15, 5e-3, "record of S07")
r1, l1 = solved_coil(1, 40e-3, 0.2e-3, 1e-3, F_REF)
rec.validate("ring solver on one turn of 0.4 mm wire against the Bessel solution (ohm)", r1, 2 * math.pi * 40e-3 * rf.wire_z_per_m(0.4e-3, F_REF).real, 0.03, "closed form")
refs = {}
CANDS = [("10 mm, 10 turns of 0.2 mm wire at 0.25 mm (the coil of S07)", 10, 5e-3, 0.1e-3, 0.25e-3), ("20 mm, 10 turns of 0.4 mm wire at 0.5 mm (S07)", 10, 10e-3, 0.2e-3, 0.5e-3),
         ("20 mm, 10 turns of 0.4 mm wire at 0.8 mm", 10, 10e-3, 0.2e-3, 0.8e-3), ("20 mm, 6 turns of 0.6 mm wire at 1.2 mm", 6, 10e-3, 0.3e-3, 1.2e-3),
         ("30 mm, 6 turns of 0.6 mm wire at 1.2 mm", 6, 15e-3, 0.3e-3, 1.2e-3)]
if QUICK:
    CANDS = CANDS[1:2]
for name, n, a, rw, pitch in CANDS:
    r_, l_ = solved_coil(n, a, rw, pitch, F_REF)
    row = dict(turns=n, radius_m=a, wire_radius_m=rw, pitch_m=pitch, inductance_H=l_, resistance_ohm=r_, q=2 * math.pi * F_REF * l_ / r_,
               nef_tuned_T_per_rtHz=nef(n, a, r_, l_, F_REF, 1e-9), nef_not_tuned_T_per_rtHz=nef(n, a, r_, l_, F_REF, 1e-9, tuned=False),
               tuning_capacitor_F=1.0 / ((2 * math.pi * F_REF) ** 2 * l_))
    row["sensitivity_over_the_signal_coil"] = NEF_SIGNAL / row["nef_tuned_T_per_rtHz"]
    # loaded down to a Q of 30 by a resistance at the same temperature, for a bandwidth that covers the slice band (the Q that S07 assumed)
    row["nef_tuned_and_loaded_to_q_30_T_per_rtHz"] = nef(n, a, 2 * math.pi * F_REF * l_ / 30.0, l_, F_REF, 1e-9)
    row["bandwidth_with_its_own_q_Hz"] = F_REF / row["q"]
    if not QUICK and n == 6 and a == 10e-3:
        r2, l2 = solved_coil(n, a, rw, pitch, F_REF, shield=5e-3)
        # a plane behind the coil returns part of the flux: the pick-up of a uniform field falls with the inductance
        row["with_a_copper_plane_5_mm_behind"] = dict(inductance_H=l2, resistance_ohm=r2, q=2 * math.pi * F_REF * l2 / r2,
                                                     nef_tuned_T_per_rtHz=nef(n, a, r2, l2, F_REF, 1e-9) * (l_ / l2))
    refs[name] = row
    rec.say(f"  {name}: Q {row['q']:.0f}, {row['nef_tuned_T_per_rtHz'] * 1e15:.2f} fT/rtHz tuned, {row['nef_not_tuned_T_per_rtHz'] * 1e15:.0f} not tuned")
rec.output("reference_coils_with_solved_resistance", refs)
rec.output("reference_coil_needs", dict(signal_coil_T_per_rtHz=NEF_SIGNAL, for_the_limit_T_per_rtHz=NEF_NEED[0], for_the_goal_T_per_rtHz=NEF_NEED[1], source="record of S07"))

# ====================================================================================================== E: T-V16
rec.say("E T-V16")
C07 = O07["circuit"]
CONTACT = {k: v for k, v in C07["rejection_dB_by_ground_contact_alone"].items()}
REJ_LEAK3 = C07["rejection_dB_by_screen_alone"]["leakage 0.03 as required"]
REJ_BAL2 = C07["rejection_dB_by_balance_alone"]["balance 0.02 as required"]


GRID = C07["rejection_dB_grid"]
PLAIN_LEAK3 = -20 * math.log10(0.03)
# the ground contact with a screen in place (the screen adds capacitance between skin and head ground): from the three grid rows at the limits
CONTACT_WITH_SCREEN = {z: GRID[f"contact {z}, leakage 0.03, balance 0.02"] - PLAIN_LEAK3 - REJ_BAL2 for z in ("open", "300 ohm", "50 ohm")}


def reading(contact="50 ohm", leak=0.03, bal=0.02):
    """Rejection of the capacitive path for a head with the given state of the three measures (None: the measure is absent).

    The three measures multiply (S07 checks this on its circuit): the divider of the ground contact, the share of the charge the screen passes,
    the share of the capacitance the balance leaves."""
    if leak is None:
        total = CONTACT[contact] if contact else 0.0
    else:
        total = CONTACT_WITH_SCREEN[contact or "open"] - 20 * math.log10(leak)
    if bal is not None:
        total += REJ_BAL2 + 20 * math.log10(0.02 / bal)
    return total


# the factor model against every stored combination of S07 (three rows of the grid define the contact factor; the other fifteen test the model)
for name, stored in GRID.items():
    z, lk, bl = [t.strip() for t in name.replace("contact ", "").replace("leakage ", "").replace("balance ", "").split(",")]
    if (lk, bl) == ("0.03", "0.02") or (QUICK and z != "50 ohm"):
        continue
    rec.validate(f"rejection as the product of the three factors against the circuit of S07: {name} (dB)", reading(None if z == "open" else z, float(lk), float(bl)), stored, 0.02,
                 "record of S07, rejection_dB_grid", relative=False)
for name, args in (("ground contact and screen, single-ended coil", dict(bal=None)), ("ground contact and balance, no screen", dict(leak=None)),
                   ("screen and balance, ground contact open", dict(contact=None))):
    rec.validate(f"the same for '{name}' (dB)", reading(**args), C07["rejection_dB_combined"][name], 0.02, "record of S07, rejection_dB_combined", relative=False)
rec.validate("screen alone at 3 % leak (dB)", reading(None, 0.03, None), REJ_LEAK3, 0.02, "record of S07", relative=False)
HEADS = {"sound head, every measure at its limit": dict(contact="50 ohm", leak=0.03, bal=0.02),
         "sound head as designed here (comb of 1.9 % leak, balance trimmed to 1 %)": dict(contact="50 ohm", leak=0.019, bal=0.01),
         "ground contact open": dict(contact=None, leak=0.03, bal=0.02), "ground contact of 300 ohm": dict(contact="300 ohm", leak=0.03, bal=0.02),
         "screen absent or its ground lost": dict(contact="50 ohm", leak=None, bal=0.02), "screen with 0.5 mm slots (7.9 % leak)": dict(contact="50 ohm", leak=0.079, bal=0.02),
         "coil single-ended (one series capacitor bridged)": dict(contact="50 ohm", leak=0.03, bal=None), "two equal capacitors (balance 2.8 %)": dict(contact="50 ohm", leak=0.03, bal=0.028),
         "only the screen works": dict(contact=None, leak=0.03, bal=None)}
LD = C07["lead_dress"]
M_FLOOR = {f"ground lead in the coil plane beside the winding ({LD['lead in the coil plane, straight, 25 mm beside the axis (outside the winding)']['mutual_inductance_nH']:.1f} nH)":
           LD["lead in the coil plane, straight, 25 mm beside the axis (outside the winding)"]["rejection_dB_if_this_lead_carries_the_current_of"]["electrode"],
           f"ground lead on the foil, 25 mm beside the axis ({LD['lead lying on the foil, 25 mm beside the axis']['mutual_inductance_nH']:.2f} nH)":
           LD["lead lying on the foil, 25 mm beside the axis"]["rejection_dB_if_this_lead_carries_the_current_of"]["electrode"],
           f"ground lead across the coil on the foil ({LD['lead across the coil lying on the foil, 1 mm beside the axis']['mutual_inductance_nH']:.2f} nH)":
           LD["lead across the coil lying on the foil, 1 mm beside the axis"]["rejection_dB_if_this_lead_carries_the_current_of"]["electrode"],
           "return coaxial with the coil (72 pH or less)": 60.0, "capacitive path only": None}
rec.input("what the magnetic coupling of the ground current alone would read, dB", M_FLOOR, "record of S07, lead_dress (examples; the basis gives no lead dress) and its 72 pH for 60 dB")
ALONE_MIN = dict(contact=CONTACT["50 ohm"] - 2.0, screen=REJ_LEAK3 - 2.0, balance=REJ_BAL2 - 2.0)
rec.input("pass values of the three single-measure readings, dB", ALONE_MIN, "this study: the value of S07 at the limit of each measure, less 2 dB for the reading")


def with_floor(db, floor):
    """A reading when the magnetic coupling of the ground current alone would read `floor` (amplitudes added in quadrature: the two paths differ in phase)."""
    if floor is None:
        return db
    return -10 * math.log10(10 ** (-db / 10.0) + 10 ** (-floor / 10.0))


tv16 = {}
for fname, floor in M_FLOOR.items():
    rows = {}
    for hname, h in HEADS.items():
        full = with_floor(reading(**h), floor)                              # the electrode carries the ground current only when it is in place
        alone = dict(contact=with_floor(reading(h["contact"], None, None), floor if h["contact"] else None), screen=reading(None, h["leak"], None), balance=reading(None, None, h["bal"]))
        removed = dict(contact=reading(None, h["leak"], h["bal"]), screen=with_floor(reading(h["contact"], None, h["bal"]), floor if h["contact"] else None),
                       balance=with_floor(reading(h["contact"], h["leak"], None), floor if h["contact"] else None))
        rule_a = True                                                        # as written: ambient noise after cancellation; S07 shows every head here passes it
        rule_b = bool(full >= b["emi_hardware_rejection_min_dB"] and all(full - removed[m] >= 3.0 for m in removed))
        rule_c = bool(full >= b["emi_hardware_rejection_min_dB"] and all(alone[m] >= ALONE_MIN[m] for m in alone))
        rows[hname] = dict(all_measures_dB=full, each_alone_dB=alone, each_removed_dB=removed, passes_as_written=rule_a,
                           passes_40_dB_and_each_removal_costs_3_dB=rule_b, passes_40_dB_and_each_measure_alone=rule_c)
    tv16[fname] = rows
    rec.say(f"  {fname}: " + "; ".join(f"{h.split(' (')[0][:28]}: {r['all_measures_dB']:.0f} dB, {'pass' if r['passes_40_dB_and_each_measure_alone'] else 'FAIL'}" for h, r in rows.items()))
rec.output("t_v16_injected_tone", tv16)
rec.output("t_v16_injection", dict(tone_V_rms=O07["acceptance_test_T_V16"]["injection"]["tone_V_rms"], current_through_the_subject_A=O07["acceptance_test_T_V16"]["injection"]["current_through_the_subject_mA"] * 1e-3,
                                   line_on_a_head_without_mitigation_V=O07["acceptance_test_T_V16"]["injection"]["line_on_a_head_without_mitigation_uV"] * 1e-6, source="record of S07"))
sound = [h for h in HEADS if h.startswith("sound")]
faulty = [h for h in HEADS if not h.startswith("sound")]
rec.output("t_v16_discrimination", {fname: dict(sound_heads_passed=sum(rows[h]["passes_40_dB_and_each_measure_alone"] for h in sound), sound_heads=len(sound),
                                                faulty_heads_failed=sum(not rows[h]["passes_40_dB_and_each_measure_alone"] for h in faulty), faulty_heads=len(faulty),
                                                faulty_heads_failed_by_the_removal_rule=sum(not rows[h]["passes_40_dB_and_each_removal_costs_3_dB"] for h in faulty),
                                                sound_heads_passed_by_the_removal_rule=sum(rows[h]["passes_40_dB_and_each_removal_costs_3_dB"] for h in sound),
                                                faulty_heads_failed_as_written=0) for fname, rows in tv16.items()})

# ====================================================================================================== F: the way of the ground current
rec.say("F ground current in front of and behind the RF foil")
D_FOIL = b["rf_shield_behind_coil_m"]
RADII = np.linspace(b["coil_radius_inner_m"], b["coil_radius_outer_m"], b["coil_turns_count"])


def wire_and_turns(offset, height, n=20001):
    """Mutual inductance of a long straight lead, parallel to the coil plane at `height` above it and `offset` beside its axis, with the turns (H).

    Flux of mu0 I / (2 pi rho) through the disc of each turn, by quadrature across the lead (method of S07)."""
    total = 0.0
    for r in RADII:
        x = (np.arange(n) + 0.5) / n * 2 * r - r
        f_ = 2 * np.sqrt(r**2 - x**2) * (x - offset) / ((x - offset) ** 2 + height**2)
        total += 2e-7 * f_.sum() * 2 * r / n
    return total


rec.validate("mutual inductance of a lead in the coil plane 25 mm beside the axis with the turns, no foil, against the closed form (H)", abs(wire_and_turns(0.025, 1e-6)),
             4e-7 * math.pi * float(np.sum(0.025 - np.sqrt(0.025**2 - RADII**2))), 1e-3, "closed form mu0 (d - sqrt(d^2 - a^2)) for each turn")
rec.validate("the same with the image of the lead in the foil, against the record of S07 (nH)", 1e9 * abs(wire_and_turns(0.025, 1e-6) - wire_and_turns(0.025, 2 * D_FOIL)),
             LD["lead in the coil plane, straight, 25 mm beside the axis (outside the winding)"]["mutual_inductance_nH"], 5e-3, "record of S07, lead_dress")
M_40 = C07["mutual_inductance_pH_between_the_ground_current_and_the_coil_that"][next(k for k in C07["mutual_inductance_pH_between_the_ground_current_and_the_coil_that"] if k.startswith("alone gives the 40"))] * 1e-12
FOIL_PASSES = R03["rf_field_at_gradient_board_with_foil_over_without"]
rec.input("share of the coil's field that passes the RF foil (at the gradient board)", FOIL_PASSES, "record of S03, rf_field_at_gradient_board_with_foil_over_without")
OFFS = np.linspace(0.0, 0.045, 10 if QUICK else 46)
behind = {}
for label, h in (("lying on the back of the foil (0.5 mm behind it)", -(D_FOIL + 0.5e-3)), ("behind the magnet (25 mm behind the coil plane)", -25e-3)):
    m_ = max(abs(wire_and_turns(float(o), h)) for o in OFFS) * FOIL_PASSES           # by reciprocity: the lead links what the coil's field leaves behind the foil
    behind[label] = dict(largest_mutual_inductance_H=float(m_), rejection_if_it_carries_the_ground_current_dB=40.0 + 20 * math.log10(M_40 / m_))
front = {label: dict(mutual_inductance_H=v["mutual_inductance_nH"] * 1e-9, rejection_if_it_carries_the_ground_current_dB=40.0 + 20 * math.log10(M_40 / (v["mutual_inductance_nH"] * 1e-9)))
         for label, v in LD.items()}
rec.output("way_of_the_ground_current", dict(mutual_inductance_that_leaves_40_dB_H=M_40, in_front_of_the_foil=front, behind_the_foil_at_the_least_favourable_offset=behind,
                                             note="the magnet, the lining and the housing behind the foil are left out: they lower the coupling further"))
rec.say("  behind the foil: " + "; ".join(f"{k_}: {v['largest_mutual_inductance_H'] * 1e9:.2f} nH, {v['rejection_if_it_carries_the_ground_current_dB']:.0f} dB" for k_, v in behind.items()))

# ====================================================================================================== G: own emission and the bands
rec.say("G own emission and the bands of the stations")
RHO_MAGNET = 1.4e-6
rec.input("resistivity of the magnet for its eddy currents, ohm m; the plate as one disc of equal area", RHO_MAGNET, "S03 (E); without joints the disc shields more than the real plate")
R_FOIL_EQ = 0.0765 / math.sqrt(math.pi)                                  # square foil of 76.5 mm (U2-ENV-17) as a disc of equal area
R_PLATE_EQ = math.sqrt(b["plate_outline_m"][0] * b["plate_outline_m"][1] / math.pi)
T_FOIL = b["rf_shield_copper_thickness_min_m"]


def dipole_per_ampere(f, foil, magnet):
    """Magnetic dipole moment of the coil with the currents it induces in foil and magnet, per ampere of coil current (ring solver of S03)."""
    parts = [rf.wire_cells(f"t{k}", float(r), 0.0, 0.5 * b["coil_wire_diameter_m"], rf.skin_depth(f), k, **MESH) for k, r in enumerate(RADII)]
    if foil:
        parts.append(rf.sheet_cells("foil", -D_FOIL - 0.5 * T_FOIL, rf.graded_edges(min(26e-3, R_FOIL_EQ), R_FOIL_EQ, 0.5e-3), lambda ff: rf.sheet_impedance_thin(ff, SIG, T_FOIL),
                                    lambda ff: rf.sheet_odd_resistance(ff, SIG, T_FOIL)))
    if magnet:
        parts.append(rf.sheet_cells("magnet", -(b["plate_face_to_skin_m"] - b["coil_wire_centre_to_skin_m"]), rf.graded_edges(26e-3, R_PLATE_EQ, 1.0e-3),
                                    lambda ff: rf.surface_impedance_layers(ff, [(1.0 / RHO_MAGNET, 1.05, 1.0)])))
    system = rf.RingSystem(parts)
    return abs(complex(np.sum(system.solve(f)["I"] * math.pi * system.r**2)))


def field_at(m, f, r):
    """Largest magnetic field of a magnetic dipole m (peak) at the distance r, free space, as the electric field of a plane wave with it (V/m, r.m.s.)."""
    kr = 2 * math.pi * f / 299792458.0 * r
    h = m / (4 * math.pi * r**3) * max(2.0 * math.sqrt(1.0 + kr**2), math.sqrt((1.0 - kr**2) ** 2 + kr**2))
    return 376.730 * h / math.sqrt(2.0)


rec.validate("dipole moment of the coil alone per ampere against the area of its turns (m2)", dipole_per_ampere(STS[1]["f0"], False, False), float(np.sum(math.pi * RADII**2)), 0.03,
             "closed form sum of pi a^2; the solved current sits on the inner side of the wire")
_kr = 1e-3
rec.validate("dipole field close to the source against the static axial field of a dipole, 2 m / (4 pi r^3) (V/m as a plane wave)", field_at(1.0, _kr * 299792458.0 / (2 * math.pi), 1.0),
             376.730 * 2.0 / (4 * math.pi) / math.sqrt(2.0), 1e-5, "closed form")
LIMIT_30M = 30e-6
BAND_ISM = [2170e3, 2194e3]
rec.input("field-strength limit for 1.705 to 30 MHz at 30 m, V/m (quasi-peak); band in which ISM equipment must not be operated, Hz", [LIMIT_30M, BAND_ISM],
          "L: 47 CFR 15.209 and 47 CFR 18.303 (law.cornell.edu/cfr, opened 2026-12-29); 47 CFR 18.121 leaves section 18.303 in force for magnetic resonance equipment")
emission = {}
for k, st in enumerate(STS):
    m_all, m_foil = dipole_per_ampere(st["f0"], True, True) * st["i_model"], dipole_per_ampere(st["f0"], True, False) * st["i_model"]
    inside = BAND_ISM[0] - 0.5 * st["slice_bw"] <= st["f0"] <= BAND_ISM[1] + 0.5 * st["slice_bw"]
    slope = abs(b["plate_gradient_T_per_m"][k]) * b["plate_larmor_Hz"][k] / b["plate_b0_on_axis_T"][k]
    emission[str(st["depth_mm"])] = dict(dipole_with_foil_and_magnet_A_m2=m_all, dipole_with_foil_only_A_m2=m_foil, field_at_30_m_V_per_m=field_at(m_all, st["f0"], 30.0),
                                         field_at_30_m_with_foil_only_V_per_m=field_at(m_foil, st["f0"], 30.0), frequency_Hz=st["f0"], slice_in_the_band_or_across_its_edge=bool(inside),
                                         frequency_per_depth_Hz_per_m=slope)
rec.output("own_emission_during_a_pulse", dict(stations=emission, limit_at_30_m_V_per_m=LIMIT_30M, note="r.m.s. of the carrier while a pulse lasts, free space, coil current only; the duty of 1 to 3 % lowers "
                                               "a quasi-peak reading, currents on tether and body are not in it"))
st4 = STS[3]
KEEP = [BAND_ISM[0] - 0.5 * st4["slice_bw"], BAND_ISM[1] + 0.5 * st4["slice_bw"]]
slope4 = emission[str(st4["depth_mm"])]["frequency_per_depth_Hz_per_m"]
rec.output("frequency_keep_out_of_the_deepest_station", dict(
    band_Hz=BAND_ISM, slice_bandwidth_Hz=st4["slice_bw"], card_frequencies_not_allowed_Hz=KEEP,
    nearest_depth_above_the_band_m=st4["depth_mm"] * 1e-3 - (KEEP[1] - st4["f0"]) / slope4, nearest_depth_below_the_band_m=st4["depth_mm"] * 1e-3 + (st4["f0"] - KEEP[0]) / slope4,
    frequency_at_19p5_mm_Hz=st4["f0"] + 0.5e-3 * slope4, frequency_per_depth_Hz_per_m=slope4))
rec.say("  field at 30 m while a pulse lasts: " + " / ".join(f"{v['field_at_30_m_V_per_m'] * 1e6:.0f}" for v in emission.values()) + f" uV/m (limit {LIMIT_30M * 1e6:.0f}); inside the closed band: "
        + ", ".join(f"{d_} mm" for d_, v in emission.items() if v["slice_in_the_band_or_across_its_edge"])
        + f"; card allowed from {KEEP[1] / 1e3:.0f} kHz up (depth {(st4['depth_mm'] * 1e-3 - (KEEP[1] - st4['f0']) / slope4) * 1e3:.2f} mm) or up to {KEEP[0] / 1e3:.0f} kHz")

# ====================================================================================================== figure
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
    x = np.arange(4)
    show = [("single-ended, outer end hot", "no_screen_A", "tab:red", "single-ended, no screen"), (F_GA, "no_screen_A", "tab:orange", "two capacitors, grounded amplifier, no screen"),
            ("two series capacitors, balanced source, equal", "no_screen_A", "tab:olive", "two capacitors, balanced source, no screen"),
            (F_GA, "screen ground lost, A", "tab:purple", "two capacitors, screen ground lost"), (F_GA, "screen with 3 % leak (limit of REQ-EMI-002), A", "tab:green", "two capacitors, screen (3 % leak)")]
    for i, (feed, key, colr, lab) in enumerate(show):
        axs[0].bar(x + (i - 2) * 0.16, [tableA[str(d_)]["feeds"][feed][key] * 1e3 for d_ in DEPTHS], 0.16, color=colr, label=lab)
    axs[0].axhline(LIMIT_A * 1e3, color="k", lw=0.8)
    axs[0].set_yscale("log")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([f"{d_} mm" for d_ in DEPTHS])
    axs[0].set_ylabel("current through the body in a pulse (mA r.m.s.)")
    axs[0].legend(fontsize=6)
    for row in comb:
        axs[1].plot(row["charge_passed"] * 100, max(row["q_loss_fingers_9_um"]) * 100, "o", color="tab:green")
        axs[1].plot(row["charge_passed"] * 100, max(row["q_loss_fingers_18_um"]) * 100, "s", color="tab:orange")
        axs[1].annotate(f"{row['finger_m'] * 1e3:g}/{row['slot_m'] * 1e3:g}", (row["charge_passed"] * 100, max(row["q_loss_fingers_9_um"]) * 100), fontsize=6, xytext=(3, 3), textcoords="offset points")
    axs[1].axvline(b["emi_shield_leakage_max_fraction"] * 100, color="k", lw=0.8)
    axs[1].axhline(b["rf_screen_q_loss_max_fraction"] * 100, color="k", lw=0.8)
    axs[1].set_xlabel("charge passed by the comb (%)")
    axs[1].set_ylabel("coil Q lost to the fingers (%): green 9 um, orange 18 um copper")
    axs[1].set_title("comb: finger / slot (mm)")
    names = list(HEADS)
    y = np.arange(len(names))
    rows = tv16[next(k for k in tv16 if k.startswith("ground lead across the coil on the foil"))]
    axs[2].barh(y, [rows[h]["all_measures_dB"] for h in names], 0.25, color="tab:blue", label="all measures in place")
    for m, colr, off in (("contact", "tab:gray", 0.25), ("screen", "tab:green", 0.5), ("balance", "tab:orange", 0.75)):
        axs[2].barh(y + off - 0.12, [rows[h]["each_alone_dB"][m] for h in names], 0.22, color=colr, label=f"{m} alone")
    axs[2].axvline(b["emi_hardware_rejection_min_dB"], color="k", lw=0.8)
    axs[2].set_yticks(y + 0.3)
    axs[2].set_yticklabels([h.split(" (")[0][:34] for h in names], fontsize=6)
    axs[2].invert_yaxis()
    axs[2].set_xlabel("injected tone: rejection read (dB), ground lead across the coil on the foil")
    axs[2].legend(fontsize=6)
    for ax in axs:
        ax.grid(alpha=0.3)
    cm.save_figure(fig, HERE / "fig_screen_balance.png")
    rec.figure("fig_screen_balance.png")
    plt.close(fig)
elif not QUICK:
    rec.d["figures"] = ["fig_screen_balance.png"]

sys.exit(rec.write())
