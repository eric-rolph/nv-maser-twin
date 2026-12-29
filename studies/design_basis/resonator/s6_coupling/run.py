"""Study 6 - external Q of a coupling loop on the recommended resonator (XF), from the field map.

A small loop of area A and self-inductance L at the end of a Z0 = 50 ohm line links the flux
Phi = mu0 int H.n dA of the mode. To first order in the coupling (the loop does not distort the
mode) the power drawn is P = (omega Phi)^2 Z0 / (2 (Z0^2 + (omega L)^2)) and the stored energy is
W = (mu0 / 2) int |H|^2 dV, so
    Q_e = omega W / P = (Z0^2 + (omega L)^2) int|H|^2 dV / (omega mu0 Z0 (int H.n dA)^2).
The reactance of the loop also pulls the resonance by  df/f = (1 / 2 Q_e) (omega L / Z0).
Two practical arrangements are evaluated on the axisymmetric field:
  side loop  semi-rigid coax through the side wall at mid height, loop in the horizontal plane
             (normal along the cavity axis) linking the return flux H_z between ring and wall
  end loop   coax through an end plate parallel to the axis at radius r_c, loop plane tangential
             (normal radial) linking H_r above the ring face
The loop metal itself is not in the field solve: values are good to a few tens of per cent and
must be confirmed in 3-D (method in the memo). Seconds on one thread.
Writes results.json and fig_coupling.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem import analytic as an  # noqa: E402
from resfem.designs import tune_ring, xf_baseline  # noqa: E402
from resfem.solver import MU0, Block, Cavity, Problem  # noqa: E402

t_start = time.time()
FX, Z0 = 9.800, 50.0
res: dict = {"script": "studies/design_basis/resonator/s6_coupling/run.py"}


def loop_inductance_nh(a_mm: float, b_mm: float, wire_radius_mm: float) -> float:
    """Self-inductance of a rectangular loop a x b of round wire (Grover), nH."""
    a, b, rho = a_mm * 1e-3, b_mm * 1e-3, wire_radius_mm * 1e-3
    d = math.hypot(a, b)
    val = (-2 * (a + b) + 2 * d - a * math.log((a + d) / b) - b * math.log((b + d) / a)
           + a * math.log(2 * a / rho) + b * math.log(2 * b / rho))
    return MU0 / math.pi * val * 1e9


def q_external(mode, flux_per_width, width_mm: float, l_nh: float) -> tuple[float, float]:
    """(Q_e, fractional frequency pull). flux_per_width = int H.n dl along the loop's other side, in the
    solver's field units x mm; all field-unit factors cancel against int|H|^2 dV."""
    w = 2 * math.pi * mode.f * 1e9
    x = w * l_nh * 1e-9
    energy = 2 * math.pi * mode.h2                       # int |h|^2 dV, mm^3 x field^2
    phi2 = (flux_per_width * width_mm) ** 2              # mm^4 x field^2
    qe = (Z0**2 + x**2) / (w * MU0 * Z0) * energy / phi2 * 1e3      # 1e3: mm^3 / mm^4 -> 1/m
    return qe, x / Z0 / (2 * qe)


# ------------------------------------------------------------------ check of the formula on an empty TE011 cavity
b, H = 20.0, 40.0
ref = an.empty_te0np(b, H)
m0 = Problem(Cavity(b, 0, H, [Block("air", 0, b, 0, H, 1.0, fine=True)]), 0.5).solve(1)[0]
# loop on the side wall at mid height, radial depth 2 mm, width 2 mm: H_z(b) = J0(x01) at z = H/2 (unit axis field)
rr = np.linspace(b - 2.0, b - 1e-6, 400)
hz = m0.h_at(rr, np.full_like(rr, H / 2))[0] / m0.hz_axis(H / 2)
flux_num = np.trapezoid(hz, rr)
from scipy.special import j0  # noqa: E402
flux_exact = np.trapezoid(j0(ref["kc"] * rr), rr)
energy_exact = ref["vm_axis_mm3"]
energy_num = 2 * math.pi * m0.h2 / m0.hz_axis(H / 2) ** 2
qe_exact = (Z0**2) / (2 * math.pi * ref["f_ghz"] * 1e9 * MU0 * Z0) * energy_exact / (flux_exact * 2.0) ** 2 * 1e3
qe_num = q_external(m0, flux_num * m0.hz_axis(H / 2), 2.0, 0.0)[0]
res["check_empty_TE011"] = {"flux_integral_err_pct": (flux_num / flux_exact - 1) * 100, "energy_err_pct": (energy_num / energy_exact - 1) * 100,
                            "q_e_numeric": qe_num, "q_e_closed_form": qe_exact, "err_pct": (qe_num / qe_exact - 1) * 100}
print("check", res["check_empty_TE011"], flush=True)

# ------------------------------------------------------------------ XF field
d = tune_ring(xf_baseline(), FX, 0.08)
prob = Problem(d.cavity(), 0.07, hmax=0.3)
mode = prob.solve(1)[0]
q0 = prob.solve_lossy(mode)["q0"]
h_centre = abs(mode.hz_axis(0.0))
res["XF"] = {"ring_od_mm": 2 * d.ro, "f_ghz": mode.f, "q0_copper": q0}

# field along the two candidate loop positions (relative to the field at the centre of the diamond)
r_line = np.linspace(d.ro + 0.2, d.b - 0.05, 120)
hz_mid, hr_mid = mode.h_at(r_line, np.zeros_like(r_line))
z_line = np.linspace(d.L / 2 + 0.1, d.H / 2 - 0.05, 120)
prof = {"side_r_mm": r_line.tolist(), "side_hz_over_centre": (hz_mid / h_centre).tolist(), "end": {}}
for rc in (3.6, 4.5, 5.5, 6.5):
    hz_e, hr_e = mode.h_at(np.full_like(z_line, rc), z_line)
    prof["end"][f"r_c {rc}"] = {"z_mm": z_line.tolist(), "hr_over_centre": (hr_e / h_centre).tolist()}
res["field_profiles"] = prof

WIRE = 0.1          # wire radius, mm (centre conductor of 0.86 mm semi-rigid cable is 0.2 mm in diameter)
side, end = [], []
for (ar, aphi) in [(1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (3.0, 2.0)]:
    l_nh = loop_inductance_nh(ar, aphi, WIRE)
    for r_in in np.arange(d.ro + 0.3, d.b - ar + 1e-9, 0.25):
        rr = np.linspace(r_in, r_in + ar, 60)
        flux = np.trapezoid(mode.h_at(rr, np.zeros_like(rr))[0], rr)
        qe, pull = q_external(mode, flux, aphi, l_nh)
        side.append({"loop_radial_mm": ar, "loop_width_mm": aphi, "L_nH": l_nh, "inner_edge_r_mm": float(r_in),
                     "gap_to_ring_mm": float(r_in - d.ro), "q_e": qe, "beta": q0 / qe, "f_pull_mhz": pull * mode.f * 1e3})
for (az, aphi) in [(1.0, 1.0), (1.5, 1.5), (2.0, 2.0)]:
    l_nh = loop_inductance_nh(az, aphi, WIRE)
    for rc in (3.6, 4.5, 5.5, 6.5):
        for z_tip in np.arange(d.L / 2 + 0.2, d.H / 2 - az + 1e-9, 0.25):
            zz = np.linspace(z_tip, z_tip + az, 60)
            flux = np.trapezoid(mode.h_at(np.full_like(zz, rc), zz)[1], zz)
            qe, pull = q_external(mode, flux, aphi, l_nh)
            end.append({"loop_axial_mm": az, "loop_width_mm": aphi, "L_nH": l_nh, "r_c_mm": rc, "tip_above_ring_mm": float(z_tip - d.L / 2),
                        "q_e": qe, "beta": q0 / qe, "f_pull_mhz": pull * mode.f * 1e3})
res["side_loop"] = side
res["end_loop"] = end


def span(rows, **sel):
    r = [x for x in rows if all(abs(x[k] - v) < 1e-9 for k, v in sel.items())]
    best = min(r, key=lambda x: x["q_e"])
    x_loop = 2 * math.pi * FX * best["L_nH"]                       # ohm
    return {"q_e_min": best["q_e"], "q_e_max": max(x["q_e"] for x in r), "travel_mm": 0.25 * (len(r) - 1),
            "max_f_pull_mhz": max(abs(x["f_pull_mhz"]) for x in r), "loop_reactance_ohm": x_loop,
            "q_e_min_if_reactance_tuned_out": best["q_e"] * Z0**2 / (Z0**2 + x_loop**2),
            "series_capacitance_to_tune_out_fF": 1e6 / (2 * math.pi * FX * x_loop)}


res["summary"] = {
    "side loop 1.5 x 1.5 mm": span(side, loop_radial_mm=1.5, loop_width_mm=1.5),
    "side loop 2 x 2 mm": span(side, loop_radial_mm=2.0, loop_width_mm=2.0),
    "side loop 3 x 2 mm": span(side, loop_radial_mm=3.0, loop_width_mm=2.0),
    "end loop 1.5 x 1.5 mm at r_c 4.5": span(end, loop_axial_mm=1.5, loop_width_mm=1.5, r_c_mm=4.5),
    "end loop 2 x 2 mm at r_c 4.5": span(end, loop_axial_mm=2.0, loop_width_mm=2.0, r_c_mm=4.5),
    "end loop 2 x 2 mm at r_c 3.6": span(end, loop_axial_mm=2.0, loop_width_mm=2.0, r_c_mm=3.6),
    "required": {"GM-12_q_e": [700, 9000], "critical_coupling_q_e": q0, "weak_coupling_q_e": 5 * q0,
                 "q_e_for_20dB_gain_at_C0": {str(c0): q0 / (1.2222 * (c0 - 1)) for c0 in (2, 3.5, 7, 14, 28)},
                 "q_e_for_10dB_gain_at_C0": {str(c0): q0 / (1.9245 * (c0 - 1)) for c0 in (2, 3.5, 7, 14, 28)}},
    "weaker_coupling": "turning the cable about its own axis scales the linked flux by cos(angle): Q_e rises as 1/cos^2 "
                       "from the minimum listed to infinity at 90 degrees, at fixed insertion"}
print(json.dumps(res["summary"], indent=1, default=float), flush=True)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(r_line, hz_mid / h_centre, label="H_z at mid height (side loop)")
for k, v in prof["end"].items():
    ax[0].plot(d.L / 2 + np.array(v["z_mm"]) - d.L / 2, v["hr_over_centre"], "--", label=f"H_r above the ring, {k} mm (vs z)")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set(xlabel="r (solid) or z (dashed), mm", ylabel="field / field at the diamond centre", title="mode field at the loop positions")
ax[0].legend(fontsize=6.5)
ax[0].grid(alpha=0.3)
for (ar, aphi), c in zip([(1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (3.0, 2.0)], "C0 C1 C2 C3".split()):
    r = [x for x in side if x["loop_radial_mm"] == ar and x["loop_width_mm"] == aphi]
    ax[1].semilogy([x["gap_to_ring_mm"] for x in r], [x["q_e"] for x in r], c, label=f"{ar} x {aphi} mm")
for (az, aphi), c in zip([(1.0, 1.0), (1.5, 1.5), (2.0, 2.0)], "C0 C1 C2".split()):
    r = [x for x in end if x["loop_axial_mm"] == az and x["loop_width_mm"] == aphi and x["r_c_mm"] == 4.5]
    ax[2].semilogy([x["tip_above_ring_mm"] for x in r], [x["q_e"] for x in r], c, label=f"{az} x {aphi} mm, r_c 4.5 mm")
for a, ttl, xl in ((ax[1], "side loop (links H_z)", "gap between loop and ring (mm)"), (ax[2], "end loop (links H_r)", "loop tip above the ring face (mm)")):
    a.axhspan(700, 9000, color="g", alpha=0.12)
    a.axhline(q0, color="k", ls="--", lw=1)
    a.text(a.get_xlim()[0] + 0.05, q0 * 1.15, "critical coupling", fontsize=7)
    a.set(xlabel=xl, ylabel="external Q", title=ttl)
    a.legend(fontsize=7)
    a.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig_coupling.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
