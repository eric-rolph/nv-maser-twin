"""Cross-check of the circuit simulator against ngspice, and the netlists handed to the board designers.

As a job on the Colab machine (installs ngspice with apt-get if it is missing):

    python tools/cloud/nvcloud.py run --out studies/validation/S04_txrx_chain -- \
        python studies/validation/S04_txrx_chain/ngspice_check.py

It exports the complete front-end of the 10 mm station as a netlist (passive build, 50 ohm source; and
build 2 with feedback damping, PIN damper and an amplifier that opens after the pulse), runs the same
transient in ngspice and in circuit.py, and writes ngspice_check.json: largest relative difference of
the coil-current envelope from the start of the pulse down to 1e-4 of its peak, and the ring-down time
constant of both.  run.py reads that file; it carries the hash of the netlist, so a changed circuit
makes the stored comparison invalid.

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


def switch_values(st: dict) -> dict:
    """The PIN damper of build 2 for one station (the values run.py uses)."""
    r_p = st["q"] * 2 * math.pi * st["f0"] * st["L"]
    return dict(c_d=1.0e-9, r_d=r_p / 5.0, v_hold=round(HOLD_MARGIN * st["v_model"], -1), v_fwd=5.0, v_rev=1.0, r_hold=1.0e5, r_drv=47.0, r_rx=1.0e6, t_gap=0.3e-6,
                t_on_ramp=2.0e-6, t_damp=10.0e-6, t_off_ramp=2.0e-6, t_sweep=10.0e-6)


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
                         feedback_c_m_F=cold["c_m"], feedback_c_l_F=cold["c_l"], damper_r_d_ohm=d["switch"]["r_d"], damper_hold_V=d["switch"]["v_hold"]))
    return rows


HEADER_1 = (
    "Head front-end, build 1 (passive ring-down), 10 mm station.  Model of validation study S04; nothing here was built or measured.",
    "PA source: gated sine behind Rpa (50 ohm); cab*: 2 m RG400 as four T sections; D1a/D1b: six BAV99 packages, each wired as an anti-parallel pair, in series",
    "with the transmit line; Cser, Cpar (+ loss resistors Rcser, Rcpar): tank card, Vishay VJ non-magnetic C0G 1000 V; Lcoil, Rcoil: the coil;",
    "Cq1, Lq, Cq2: lumped quarter-wave section (air-core inductor, Q 100 assumed); D2a/D2b: five BAV99 pairs, gate clamp; J1: two JFE150 in parallel",
    "(cascode above them: their gate-drain capacitance is drawn to ground as Cgd); Rsrc/Csrc: source bias; Rload: drain load; Vemf: 0 V probe of the coil current.",
)
HEADER_2 = (
    "Head front-end, build 2 (damped), 10 mm station.  Model of validation study S04; nothing here was built or measured.",
    "As build 1, plus: Cdl (drain to ground) and Cm (drain to gate): feedback damping by the first stage (no cascode in this build: Cm includes the",
    "gate-drain capacitance of the two JFE150); Cd, Rd, Dpin (MACOM MA4P7470F-1072T), Rdrv/Vdrv: PIN damper with its three-level bias",
    "(reverse hold above the tank voltage during the pulse, forward during damping, small reverse during reception).  Rpa opens 2 us after the pulse.",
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


# ---------------------------------------------------------------------------------------------- the comparison itself
def run_ngspice(netlist: str, dt: float, t_end: float, work: Path, name: str):
    deck = netlist.rstrip().rsplit(".end", 1)[0]
    data = work / f"{name}.txt"
    deck += (".options method=trap reltol=1e-5 abstol=1e-14 vntol=1e-10 chgtol=1e-18 gmin=1e-12 itl4=200\n"
             ".control\nset noaskquit\nset numdgt=12\nset wr_singlescale\n"
             f"tran {dt:.9g} {t_end:.9g} 0 {dt:.9g}\n"
             f"wrdata {data.as_posix()} i(Vemf) v(g) v(t)\nquit\n.endc\n.end\n")
    (work / f"{name}.cir").write_text(deck, encoding="utf-8", newline="\n")
    t0 = time.time()
    p = subprocess.run(["ngspice", "-b", (work / f"{name}.cir").as_posix()], capture_output=True, text=True, timeout=3000)
    if not data.exists():
        raise RuntimeError("ngspice wrote no data:\n" + p.stdout[-2500:] + p.stderr[-2500:])
    arr = np.loadtxt(data)
    data.unlink()                                       # large text file: do not carry it back
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], time.time() - t0, p.stdout[-1500:]


def compare(case: dict, work: Path, name: str) -> dict:
    d = case["d"]
    f0 = d["f0"]
    dt = 1.0 / (f0 * fe.PTS_PER_CYCLE)
    c = fe.build(d, pulse=dict(v_amp=case["v"], t_p=case["t_p"]))
    net = c.netlist()
    t0 = time.time()
    sol = c.transient(case["t_end"], dt)
    t_sim = time.time() - t0
    tn, i_n, vg_n, vt_n, t_ng, tail = run_ngspice(net, dt, case["t_end"], work, name)
    t = sol["t"]
    keep = np.concatenate([[True], np.diff(tn) > 0])
    tn, i_n, vg_n = tn[keep], i_n[keep], vg_n[keep]
    i_m = c.i(sol, "emf")
    i_ng = np.interp(t, tn, i_n)
    vg_ng = np.interp(t, tn, vg_n)
    te, e_m = ck.envelope(t, i_m, f0, 2.0)
    _, e_n = ck.envelope(t, i_ng, f0, 2.0)
    a_m, a_n = np.abs(e_m), np.abs(e_n)
    peak = a_m.max()
    sel = (te > 0.5e-6) & (a_m > 1e-4 * peak) & (a_n > 1e-4 * peak)
    last = np.nonzero(a_m > 1e-4 * peak)[0][-1]
    sel &= te <= te[last]
    rel = float(np.max(np.abs(a_m[sel] / a_n[sel] - 1.0)))
    tg, g_m = ck.envelope(t, c.v(sol, "g"), f0, fe.GATE_CYCLES, window="bh")
    _, g_n = ck.envelope(t, vg_ng, f0, fe.GATE_CYCLES, window="bh")
    # ring-down time constant where the gate envelope falls from 1e-2 V to 1e-4 V (small-signal part)
    gm_a, gn_a = np.abs(g_m), np.abs(g_n)
    i_hi = np.nonzero(gm_a > 1e-2)[0][-1]
    i_lo = np.nonzero(gm_a > 1e-4)[0][-1]
    tau_m = fe.fit_tau(tg, g_m, tg[i_hi], tg[i_lo])
    tau_n = fe.fit_tau(tg, g_n, tg[i_hi], tg[i_lo])
    step = max(1, len(te) // 400)
    return dict(netlist_sha256=hashlib.sha256(net.encode()).hexdigest(), envelope_max_rel_diff=rel, coil_current_peak_A=float(peak),
                compared_until_s=float(te[last]), tau_sim_s=float(tau_m), tau_ngspice_s=float(tau_n), runtime_sim_s=round(t_sim, 1),
                runtime_ngspice_s=round(t_ng, 1), points_ngspice=int(len(tn)), steps_sim=int(len(t) - 1),
                gate_envelope_rel_diff_at_1mV=float(abs(np.interp(tg[np.nonzero(gm_a > 1e-3)[0][-1]], tg, gn_a) / 1e-3 - 1.0)),
                plot=dict(t_s=te[::step].tolist(), sim_A=a_m[::step].tolist(), ngspice_A=a_n[::step].tolist()))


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
                r = run_ngspice(c.netlist(), 1.0 / (case["d"]["f0"] * fe.PTS_PER_CYCLE), 2e-6, work, name + "_debug")
                print(name, "ngspice ran:", len(r[0]), "points;", r[5][-600:])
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
    print({k: v for k, v in res.items() if k not in ("plot", "build2")})
    print("build 2:", {k: v for k, v in res["build2"].items() if k != "plot"})


if __name__ == "__main__":
    main()
