"""Cross-check of the circuit simulator against ngspice, and the netlists handed to the board designers.

As a job on the Colab machine (installs ngspice with apt-get if it is missing):

    python tools/cloud/nvcloud.py run --out studies/validation/S04_txrx_chain -- \
        python studies/validation/S04_txrx_chain/ngspice_check.py

It exports the complete front-end of the 10 mm station as a netlist (passive build, 50 ohm source; and
build 2 with feedback damping, PIN damper and an amplifier that opens after the pulse), runs the
transient in ngspice and writes ngspice_check.json: the "signature" of the ngspice run (envelopes of
the coil current, of the gate voltage and of the drain voltage, peaks of the line current through the
series diodes), next to the comparison with circuit.py as it was on that day.

run.py does not trust that stored comparison: on every run it simulates both reference circuits again
with circuit.py as it is now and compares their signatures with the stored ngspice signatures
(`signature`, `compare_signatures`).  The file carries the hash of each netlist, so a changed circuit
makes the stored ngspice run invalid and the solver check fails until this job has run again.

The same module writes front_end.cir and front_end_build2.cir (called from run.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import circuit as ck  # noqa: E402
import frontend as fe  # noqa: E402
import parts as pt  # noqa: E402

K_REF = 1                               # the 10 mm station
DAMP_K = 6.0
HOLD_MARGIN = 1.1                       # reverse hold of the PIN damper over the tank voltage of the basis (the margin of study S11)
N_PIN = 2                               # PIN diodes in series in the damper: each stays below 0.8 of its voltage rating
DECIMATE = 32                           # the stored signatures keep every 32nd sample of an envelope (a quarter of a carrier cycle)


def switch_values(st: dict) -> dict:
    """The PIN damper of build 2 for one station (the values run.py uses)."""
    r_p = st["q"] * 2 * math.pi * st["f0"] * st["L"]
    pin = pt.MA4P7470F
    return dict(c_d=1.0e-9, r_d=r_p / 5.0, n_pin=N_PIN, v_hold=round(HOLD_MARGIN * st["v_model"], -1), v_fwd=6.0,
                v_rev=N_PIN * pin["rp_bias_V"],   # reception: each diode at the reverse voltage for which the data sheet gives R_P
                r_p=pin["rp_min_ohm"], c_block=22.0e-12, r_bal=1.0e7, r_hold=1.0e5, r_drv=47.0, r_rx=1.0e6, r_rearm=1.0e3, t_gap=0.3e-6,
                t_on_ramp=2.0e-6, t_damp=10.0e-6, t_off_ramp=2.0e-6, t_sweep=10.0e-6, t_rx_step=0.2e-6, t_rearm_before=30.0e-6, t_rearm_ramp=5.0e-6,
                t_rearm_settle=5.0e-6)


def reference_cases(b: dict) -> dict:
    """The two circuits of the cross-check: design, source EMF, pulse length, run length."""
    st = fe.stations(b)[K_REF]
    v = math.sqrt(8 * st["p_model"] * 50.0)
    base = dict(r_body=0.0)             # tissue resistance lumped into the coil here, so that this file needs no field calculator
    cold = fe.design_cold(st, dict(base, en2=pt.JFE150["en_5mA_V_rtHz"]), DAMP_K)
    return {"passive": dict(d=fe.design(st, **base), v=v, t_p=st["t180"], t_end=230e-6, st=st),
            "build2": dict(d=fe.design(st, cold=cold, switch=switch_values(st), pa_r_blank=5000.0, **base), v=v, t_p=st["t180"], t_end=120e-6, st=st)}


def reference_netlist(b: dict, which: str = "passive"):
    case = reference_cases(b)[which]
    c = fe.build(case["d"], pulse=dict(v_amp=case["v"], t_p=case["t_p"]))
    return c.netlist(), case


def card_table(b: dict, base: list, cold_designs: dict | None = None) -> list:
    """Values of the plug-in card of each station and of the build 2 parts."""
    rows = []
    for st in fe.stations(b):
        k = st["k"]
        cold = (cold_designs or {}).get(k) or fe.design_cold(st, dict(base[k], en2=pt.JFE150["en_5mA_V_rtHz"]), DAMP_K)
        d = fe.design(st, cold=cold, switch=switch_values(st), **base[k])
        d1 = fe.design(st, **base[k])
        fe.build(d)
        fe.build(d1)
        rows.append(dict(depth_mm=st["depth_mm"], larmor_Hz=st["f0"], c_par_F=st["c_par"], c_ser_F=st["c_ser"], l_q_H=d["l_q"], c_q1_F=d["c_q"],
                         c_q2_fitted_build_1_F=d1["c_q2_fitted"], c_q2_fitted_build_2_F=d["c_q2_fitted"], c_q2_total_F=d["c_q"],
                         section_impedance_ohm=d["z0q"],
                         feedback_c_m_F=cold["c_m"], feedback_c_l_F=cold["c_l"], damper_r_d_ohm=d["switch"]["r_d"], damper_hold_V=d["switch"]["v_hold"],
                         damper_c_d_F=d["switch"]["c_d"], damper_diodes_in_series=d["switch"]["n_pin"], damper_receive_bias_V=d["switch"]["v_rev"],
                         damper_receive_supply_V=d["v_rx_supply"], damper_forward_drive_V=d["switch"]["v_fwd"], damper_driver_ohm=d["switch"]["r_drv"]))
    return rows


HEADER_1 = (
    "Head front-end, build 1 (passive ring-down), 10 mm station.  Model of validation study S04; nothing here was built or measured.",
    "PA source: gated sine (edges of 0.1 us) behind Rpa (50 ohm); cab*: 2 m RG400 as four T sections; D1a/D1b: six BAV99 packages in parallel, each wired",
    "as an anti-parallel pair, the group placed in series with the transmit line; Cser, Cpar (+ loss resistors Rcser, Rcpar): tank card, Vishay VJ",
    "non-magnetic C0G 1000 V; Lcoil, Rcoil: the coil; Cq1, Lq, Cq2: lumped quarter-wave section (air-core inductor, Q 100 assumed);",
    "D2a/D2b: five BAV99 packages in parallel as anti-parallel pairs from gate to ground (clamp); J1: two JFE150 in parallel",
    "(cascode above them: their gate-drain capacitance is drawn to ground as Cgd); Rsrc/Csrc: source bias; Rload: drain load; Vemf: 0 V probe of the coil current.",
)
HEADER_2 = (
    "Head front-end, build 2 (damped), 10 mm station.  Model of validation study S04; nothing here was built or measured.",
    "As build 1, plus: Cdl (drain to ground) and Cm (drain to gate): feedback damping by the first stage (no cascode in this build: Cm includes the",
    "gate-drain capacitance of the two JFE150); Cd, Rd, Dpin1 and Dpin2 (two MACOM MA4P7470F-1072T in series; Rpp/Cpp: their off-state loss at the",
    "data-sheet floor of 50 kohm; Rbal: resistors that share the dc voltage), Rdrv/Vdrv: bias driver of the damper with three levels (reverse hold",
    "above the tank voltage during the pulse, forward during damping, 10 V of reverse voltage per diode during reception).  Rpa opens 2 us after the pulse.",
)


def write_netlists(b: dict, base: list) -> dict:
    """front_end.cir (build 1) and front_end_build2.cir (build 2) for the 10 mm station, with the pulse of the basis."""
    st = fe.stations(b)[K_REF]
    v = math.sqrt(8 * st["p_model"] * 50.0)
    d1 = fe.design(st, **base[K_REF])
    c1 = fe.build(d1, pulse=dict(v_amp=v, t_p=st["t180"]))
    (HERE / "front_end.cir").write_text(c1.netlist(header=HEADER_1), encoding="utf-8", newline="\n")
    cold = fe.design_cold(st, dict(base[K_REF], en2=pt.JFE150["en_5mA_V_rtHz"]), DAMP_K)
    d2 = fe.design(st, cold=cold, switch=switch_values(st), pa_r_blank=5000.0, **base[K_REF])
    c2 = fe.build(d2, pulse=dict(v_amp=v, t_p=st["t180"]))
    (HERE / "front_end_build2.cir").write_text(c2.netlist(header=HEADER_2), encoding="utf-8", newline="\n")
    n_el = sum(len(x) for x in (c1.res, c1.cap, c1.ind, c1.vsrc, c1.dio, c1.jfet))
    return dict(build_1="front_end.cir", build_2="front_end_build2.cir", elements_build_1=n_el,
                elements_build_2=sum(len(x) for x in (c2.res, c2.cap, c2.ind, c2.vsrc, c2.dio, c2.jfet)))


# ---------------------------------------------------------------------------------------------- signatures of a run
def _hann_mean(t, v, f0, n_cycles=2.0):
    """Running mean of v over n_cycles carrier periods with a Hann window (the slow part of a waveform)."""
    dt = t[1] - t[0]
    w = max(2, int(round(n_cycles / (f0 * dt))))
    ph = 2 * math.pi * (np.arange(w) + 0.5) / w
    win = 0.5 - 0.5 * np.cos(ph)
    win /= win.sum()
    return 0.5 * (t[: len(v) - w + 1] + t[w - 1:]), np.convolve(v, win, mode="valid")


def signature(t, i_coil, v_gate, v_drain, i_line, f0, t_p) -> dict:
    """What is compared between two simulators of the same circuit, on the uniform time grid t of circuit.py.

    Envelopes at the carrier (coil current with a 2-cycle Hann window, gate voltage with the detector of the dead
    time, drain voltage with a 2-cycle Hann window), the slow part of the drain voltage, and the peak of the
    current through the series diodes before and after the drive is switched off.
    """
    te, ei = ck.envelope(t, i_coil, f0, 2.0)
    tg, eg = ck.envelope(t, v_gate, f0, fe.GATE_CYCLES, window="bh")
    _, ed = ck.envelope(t, v_drain, f0, 2.0)
    tm, dm = _hann_mean(t, v_drain, f0, 2.0)
    k = DECIMATE
    return dict(t_coil_s=te[::k].tolist(), coil_A=np.abs(ei)[::k].tolist(), t_gate_s=tg[::k].tolist(), gate_V=np.abs(eg)[::k].tolist(),
                drain_carrier_V=np.abs(ed)[::k].tolist(), t_drain_s=tm[::k].tolist(), drain_slow_V=dm[::k].tolist(),
                line_peak_during_drive_A=float(np.max(np.abs(i_line[t <= t_p]))), line_peak_after_drive_A=float(np.max(np.abs(i_line[t > t_p]))))


def _tau(sig: dict, hi: float, lo: float, ref: dict | None = None) -> float:
    """Time constant of the gate envelope between two levels; the time window is that of `ref` (default: sig itself)."""
    r = ref or sig
    a = np.array(r["gate_V"])
    tg = np.array(r["t_gate_s"])
    i_hi = np.nonzero(a > hi)[0][-1]
    i_lo = np.nonzero(a > lo)[0][-1]
    return float(fe.fit_tau(np.array(sig["t_gate_s"]), np.array(sig["gate_V"]), tg[i_hi], tg[i_lo]))


def compare_signatures(sim: dict, ng: dict, t_p: float, v_dd: float, floor: float = 1e-4, gate_hi: float = 1e-2, gate_lo: float = 1e-4) -> dict:
    """Differences between the signature of circuit.py (sim) and that of ngspice (ng)."""
    a_m, a_n, te = np.array(sim["coil_A"]), np.array(ng["coil_A"]), np.array(sim["t_coil_s"])
    peak = a_m.max()
    last = np.nonzero(a_m > floor * peak)[0][-1]
    sel = (te > 0.5e-6) & (a_m > floor * peak) & (a_n > floor * peak) & (te <= te[last])
    g_m, g_n, tg = np.array(sim["gate_V"]), np.array(ng["gate_V"]), np.array(sim["t_gate_s"])
    i_hi = np.nonzero(g_m > gate_hi)[0][-1]
    selg = (tg >= tg[i_hi]) & (g_m > gate_lo) & (g_n > gate_lo)
    d_m, d_n, td = np.array(sim["drain_slow_V"]), np.array(ng["drain_slow_V"]), np.array(sim["t_drain_s"])
    seld = (td > 0.5e-6) & (td < t_p + 20e-6)
    c_m, c_n = np.array(sim["drain_carrier_V"]), np.array(ng["drain_carrier_V"])
    selc = (te > 0.5e-6) & (te < t_p)
    return dict(envelope_max_rel_diff=float(np.max(np.abs(a_m[sel] / a_n[sel] - 1.0))), coil_current_peak_A=float(peak), compared_until_s=float(te[last]),
                tau_sim_s=_tau(sim, gate_hi, gate_lo), tau_ngspice_s=_tau(ng, gate_hi, gate_lo, ref=sim),
                gate_envelope_max_rel_diff=float(np.max(np.abs(g_m[selg] / g_n[selg] - 1.0))) if selg.any() else float("nan"),
                drain_slow_max_diff_over_supply=float(np.max(np.abs(d_m[seld] - d_n[seld])) / v_dd),
                drain_carrier_max_diff_over_peak=float(np.max(np.abs(c_m[selc] - c_n[selc])) / np.max(c_n[selc])),
                line_peak_during_drive_rel_diff=float(sim["line_peak_during_drive_A"] / ng["line_peak_during_drive_A"] - 1.0),
                line_peak_after_drive_rel_diff=float(sim["line_peak_after_drive_A"] / ng["line_peak_after_drive_A"] - 1.0))


def simulate_reference(case: dict):
    """The reference circuit in circuit.py: (netlist, signature, run time)."""
    d = case["d"]
    f0 = d["f0"]
    c = fe.build(d, pulse=dict(v_amp=case["v"], t_p=case["t_p"]))
    t0 = time.time()
    sol = c.transient(case["t_end"], 1.0 / (f0 * fe.PTS_PER_CYCLE))
    sig = signature(sol["t"], c.i(sol, "emf"), c.v(sol, "g"), c.v(sol, "dr"), c.i(sol, line_inductor(d)), f0, case["t_p"])
    return c.netlist(), sig, time.time() - t0, sol


def line_inductor(d: dict) -> str:
    """Name of the last inductor of the tether ladder: its current is the current through the series diodes D1."""
    return "cab%d1" % (d["cable_sections"] - 1)


# ---------------------------------------------------------------------------------------------- the ngspice job
def run_ngspice(netlist: str, dt: float, t_end: float, work: Path, name: str, line: str):
    deck = netlist.rstrip().rsplit(".end", 1)[0]
    data = work / f"{name}.txt"
    deck += (".options method=trap reltol=1e-5 abstol=1e-14 vntol=1e-10 chgtol=1e-18 gmin=1e-12 itl4=200\n"
             ".control\nset noaskquit\nset numdgt=12\nset wr_singlescale\n"
             f"tran {dt:.9g} {t_end:.9g} 0 {dt:.9g}\n"
             f"wrdata {data.as_posix()} i(Vemf) v(g) v(dr) i(L{line})\nquit\n.endc\n.end\n")
    (work / f"{name}.cir").write_text(deck, encoding="utf-8", newline="\n")
    t0 = time.time()
    p = subprocess.run(["ngspice", "-b", (work / f"{name}.cir").as_posix()], capture_output=True, text=True, timeout=3000)
    if not data.exists():
        raise RuntimeError("ngspice wrote no data:\n" + p.stdout[-2500:] + p.stderr[-2500:])
    arr = np.loadtxt(data)
    data.unlink()                                       # large text file: do not carry it back
    return arr, time.time() - t0, p.stdout[-1500:]


def compare(case: dict, work: Path, name: str) -> dict:
    d = case["d"]
    f0 = d["f0"]
    dt = 1.0 / (f0 * fe.PTS_PER_CYCLE)
    net, sig_m, t_sim, sol = simulate_reference(case)
    arr, t_ng, tail = run_ngspice(net, dt, case["t_end"], work, name, line_inductor(d))
    t = sol["t"]
    keep = np.concatenate([[True], np.diff(arr[:, 0]) > 0])
    arr = arr[keep]
    on_grid = [np.interp(t, arr[:, 0], arr[:, j]) for j in (1, 2, 3, 4)]
    sig_n = signature(t, *on_grid, f0, case["t_p"])
    res = dict(netlist_sha256=hashlib.sha256(net.encode()).hexdigest(), t_end_s=case["t_end"], points_per_cycle=fe.PTS_PER_CYCLE)
    res.update(compare_signatures(sig_m, sig_n, case["t_p"], d["v_dd"]))
    res.update(runtime_sim_s=round(t_sim, 1), runtime_ngspice_s=round(t_ng, 1), points_ngspice=int(len(arr)), steps_sim=int(len(t) - 1),
               ngspice={k: ([float(f"{x:.6g}") for x in v] if isinstance(v, list) else v) for k, v in sig_n.items()})
    return res


def main():
    sys.path.insert(0, str(HERE.parent))
    from vp import basis

    if shutil.which("ngspice") is None:
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ngspice"], check=True)
    ver = subprocess.run(["ngspice", "--version"], capture_output=True, text=True).stdout
    ver = next((ln.strip() for ln in ver.splitlines() if "ngspice" in ln.lower() and any(ch.isdigit() for ch in ln)), "unknown")
    b = basis()
    work = HERE / "out"
    work.mkdir(exist_ok=True)
    cases = reference_cases(b)
    if "--debug" in sys.argv:                          # show what ngspice says about both decks, then stop
        for name, case in cases.items():
            c = fe.build(case["d"], pulse=dict(v_amp=case["v"], t_p=case["t_p"]))
            try:
                r = run_ngspice(c.netlist(), 1.0 / (case["d"]["f0"] * fe.PTS_PER_CYCLE), 2e-6, work, name + "_debug", line_inductor(case["d"]))
                print(name, "ngspice ran:", len(r[0]), "points;", r[2][-600:])
            except Exception as e:
                print(name, "FAILED:", str(e)[-2500:])
        return
    res = compare(cases["passive"], work, "passive")
    res["ngspice_version"] = ver
    try:
        res["build2"] = compare(cases["build2"], work, "build2")
    except Exception as e:  # the passive build is the acceptance case; report why the second one did not run
        res["build2"] = dict(error=str(e)[-800:])
    (HERE / "ngspice_check.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({k: v for k, v in res.items() if k not in ("ngspice", "build2")})
    print("build 2:", {k: v for k, v in res["build2"].items() if k != "ngspice"})


if __name__ == "__main__":
    main()
