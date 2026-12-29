"""Figures of study S04 (called from run.py with its output dictionary)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SHORT = {"passive, amplifier stays matched": "passive,\namplifier matched",
         "passive, amplifier output open 2 us after the pulse": "passive,\namplifier open",
         "feedback damping, amplifier stays matched": "feedback,\namplifier matched",
         "feedback damping, amplifier output open": "feedback,\namplifier open",
         "PIN damper alone, amplifier output open": "PIN damper,\namplifier open",
         "feedback damping and PIN damper, amplifier output open": "feedback + PIN,\namplifier open"}


def make(out: dict, b: dict, sts: list, folder, plot: dict | None = None) -> list:
    names = []
    depths = [str(d) for d in out["stations_run_mm"]]
    index = {str(st["depth_mm"]): st["k"] for st in sts}
    col = {str(st["depth_mm"]): f"C{st['k']}" for st in sts}

    # 1 pulse and ring-down per station
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dp in depths:
        p = out["transmit"][dp]["ideal 50 ohm"]["1.00"]["plot"]
        ax[0].plot(np.array(p["t_s"]) * 1e6, p["coil_current_envelope_A"], color=col[dp], label=f"{dp} mm")
        for cname, ls, lab in (("passive, amplifier stays matched", "-", "passive"), ("feedback damping, amplifier stays matched", "--", "feedback"),
                               ("feedback damping and PIN damper, amplifier output open", ":", "feedback + PIN")):
            q = out["dead_time"][dp][cname]["plot"]
            ax[1].semilogy(np.array(q["t_s"]) * 1e6, np.maximum(q["gate_envelope_V"], 1e-10), ls, color=col[dp], lw=1.2, label=f"{dp} mm, {lab}")
        ax[1].axhline(out["dead_time"][dp]["passive, amplifier stays matched"]["threshold_V"], color=col[dp], lw=0.5, ls="-.")
    ax[0].set(xlabel="time from the start of the drive (us)", ylabel="coil current, envelope (A)", title="180 degree pulse, matched 50 ohm source", xlim=(0, 60))
    ax[1].set(xlabel="time from the start of the drive (us)", ylabel="in-band voltage at the gate (V)", title="ring-down at the preamplifier input",
              ylim=(1e-8, 3), xlim=(0, 260))
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=6, ncol=3)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "fig_pulse_ringdown.png", dpi=110)
    plt.close(fig)
    names.append("fig_pulse_ringdown.png")

    # 2 noise temperature against frequency
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for row in out["receive"]:
        dp = str(row["depth_mm"])
        f = (np.array(row["band_f_Hz"]) - sts[index[dp]]["f0"]) / 1e3
        ax.plot(f, np.array(row["band_t_sys_two_K"]) - row["t_source_K"], color=col[dp], label=f"{dp} mm, two devices")
        ax.plot(f, np.array(row["band_t_sys_one_K"]) - row["t_source_K"], color=col[dp], ls="--", lw=0.9)
    ax.axhline(b["rx_receiver_noise_temperature_max_K"], color="k", lw=0.8, ls=":")
    ax.axhline(300.0 * (10 ** 0.1 - 1), color="0.5", lw=0.8, ls=":")
    ax.set(xlabel="offset from the Larmor frequency (kHz)", ylabel="receiver noise temperature at the coil (K)", xlim=(-120, 120), ylim=(0, 150),
           title="receiver noise across the band (dashed: one device)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "fig_noise_temperature.png", dpi=110)
    plt.close(fig)
    names.append("fig_noise_temperature.png")

    # 3 dead time for each damping option
    fig, ax = plt.subplots(figsize=(9.5, 4))
    cases = [c for c in SHORT if all(c in out["dead_time"][dp] for dp in depths)]
    w = 0.8 / len(depths)
    for i, dp in enumerate(depths):
        ax.bar(np.arange(len(cases)) + (i - (len(depths) - 1) / 2) * w, [out["dead_time"][dp][c]["dead_time_s"] * 1e6 for c in cases], w, color=col[dp],
               label=f"{dp} mm")
        ax.plot([-0.5, 1.5], [b["rf_dead_time_passive_s"][index[dp]] * 1e6] * 2, color=col[dp], lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(cases)))
    ax.set_xticklabels([SHORT[c] for c in cases], fontsize=8)
    ax.set(ylabel="dead time (us)", title="dead time after a 180 degree pulse (dotted: limit of REQ-RFC-012 for passive ring-down)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(folder / "fig_dead_time.png", dpi=110)
    plt.close(fig)
    names.append("fig_dead_time.png")

    # 4 yield
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for j, sname in enumerate(("capacitors within their trim range, not selected", "card matched to the measured coil")):
        keys = sorted({k for dp in depths for k in out["tolerances"]["stations"][dp][sname]["yield_fraction"]})
        w = 0.8 / len(depths)
        for i, dp in enumerate(depths):
            y = out["tolerances"]["stations"][dp][sname]["yield_fraction"]
            ax[j].bar(np.arange(len(keys)) + (i - (len(depths) - 1) / 2) * w, [100 * y.get(k, np.nan) for k in keys], w, color=col[dp], label=f"{dp} mm")
        ax[j].set_xticks(np.arange(len(keys)))
        ax[j].set_xticklabels([k.replace("REQ-", "") for k in keys], fontsize=7, rotation=30)
        ax[j].set_title(sname, fontsize=9)
        ax[j].grid(alpha=0.3, axis="y")
    ax[0].set_ylabel("yield over the tolerances (%)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "fig_yield.png", dpi=110)
    plt.close(fig)
    names.append("fig_yield.png")

    # 5 amplifier output resistance: loaded Q and tank-shape factor
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for dp in depths:
        tx = out["transmit"][dp]
        pts = sorted((float(c.split(" ")[0]) if c[0].isdigit() else 50.0, v["1.00"]) for c, v in tx.items())
        if len(pts) > 1:
            r = [p[0] for p in pts]
            ax[0].semilogx(r, [p[1]["loaded_q_over_q_pole"] for p in pts], "o-", color=col[dp], label=f"{dp} mm")
            ax[1].semilogx(r, [p[1]["tank_factor"] for p in pts], "o-", color=col[dp], label=f"{dp} mm")
    ax[0].axhline(b["rf_transmit_loaded_q_over_q_max"], color="k", lw=0.8, ls=":")
    ax[0].set(xlabel="output resistance of the amplifier during the pulse (ohm)", ylabel="loaded Q / Q during the pulse", title="REQ-RFC-018 (dotted: limit)")
    ax[1].set(xlabel="output resistance of the amplifier during the pulse (ohm)", ylabel="SNR with the simulated pulse / rectangular pulse",
              title="tank-shape factor")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "fig_amplifier.png", dpi=110)
    plt.close(fig)
    names.append("fig_amplifier.png")

    # 6 section impedance
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for dp, sw in out["section_impedance_sweep"].items():
        ax.plot(sw["z0q_ohm"], sw["t_rx_K"], "o-", color=col[dp], label=f"{dp} mm, receiver")
        ax.plot(sw["z0q_ohm"], sw["t_front_end_K"], "s--", color=col[dp], lw=0.9, label=f"{dp} mm, loss ahead of the transistor")
    ax.axhline(b["rx_receiver_noise_temperature_max_K"], color="k", lw=0.8, ls=":")
    ax.axhline(300.0 * (10 ** (b["rx_front_end_loss_max_dB"] / 10) - 1), color="0.5", lw=0.8, ls=":")
    ax.set(xlabel="impedance of the quarter-wave section (ohm)", ylabel="noise temperature at the coil (K)", title="choice of the quarter-wave section (inductor Q 100)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "fig_section_impedance.png", dpi=110)
    plt.close(fig)
    names.append("fig_section_impedance.png")

    # 7 comparison with ngspice: the reference circuits simulated in this run against the stored ngspice signatures
    if plot and "passive" in plot:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for name, colr, lab in (("passive", "C0", "build 1"), ("build2", "C1", "build 2")):
            if name not in plot:
                continue
            p_sim, p_ng = plot[name]["sim"], plot[name]["ngspice"]
            ax[0].semilogy(np.array(p_sim["t_coil_s"]) * 1e6, p_sim["coil_A"], color=colr, label=f"{lab}, this simulator")
            ax[0].semilogy(np.array(p_ng["t_coil_s"]) * 1e6, p_ng["coil_A"], "k--", lw=0.7, label=f"{lab}, ngspice")
            ax[1].semilogy(np.array(p_sim["t_gate_s"]) * 1e6, p_sim["gate_V"], color=colr, label=f"{lab}, this simulator")
            ax[1].semilogy(np.array(p_ng["t_gate_s"]) * 1e6, p_ng["gate_V"], "k--", lw=0.7, label=f"{lab}, ngspice")
        ax[0].set(xlabel="time (us)", ylabel="coil current, envelope (A)", title="complete front-end, 10 mm station", ylim=(1e-7, 100))
        ax[1].set(xlabel="time (us)", ylabel="in-band voltage at the gate (V)", title="detector of the dead time", ylim=(1e-9, 3))
        for a in ax:
            a.legend(fontsize=7)
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(folder / "fig_ngspice.png", dpi=110)
        plt.close(fig)
        names.append("fig_ngspice.png")
    return names
