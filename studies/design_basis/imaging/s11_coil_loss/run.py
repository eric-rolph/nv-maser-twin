"""s11 - what does a coil that is lossier than the model cost, and when does better copper pay?

The loss model of sslib covers the winding (skin and first-order proximity), the shield, the tissue and
an estimate for capacitors and joints.  Built coils are lossier: the one published Litz coil checked in
s01 measured 2.5 times the modelled winding resistance.  This study multiplies every 300 K loss of the
recommended coil by 1 to 3 and repeats the protocol optimisation for the recommended plate magnet,
with the ring-down left passive (dead time 20 time constants of the full Q) and with the Q switched
down four-fold after each pulse.  It also compares 1 mm solid wire with thinner wire and with fine Litz.

Expectation to test: while the echo spacing is set by ring-down (proportional to Q), a lossier coil is
noisier but allows proportionally more echoes, so the SNR per unit time hardly moves; with the ring-down
removed, the coil resistance enters as 1/sqrt(R).

Run:  python run.py      (about 3 minutes on two threads)
Writes results.json and coil_loss.png next to this file.
"""
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
sys.path.insert(0, ROOT)
import sslib as ss       # noqa: E402
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402
import design as dsg     # noqa: E402

mm = 1e-3
DEPTHS = (5, 10, 15, 20)


@dataclass
class ScaledCoil(ss.Coil):
    """A coil whose 300 K losses are loss_factor times the model (the tissue loss is left alone)."""
    loss_factor: float = 1.0

    def resistances(self, f, sigma_body=0.55, z_skin=0.0, q_cap=2000.0, r_lead=0.010):
        r = super().resistances(f, sigma_body, z_skin, q_cap, r_lead)
        extra = (self.loss_factor - 1.0) * (r["R_total"] - r["R_body"])
        r["R_circ"] += extra
        r["R_total"] += extra
        w = 2 * np.pi * f
        r["Q"] = w * r["L"] / r["R_total"]
        r["Q_unloaded"] = w * r["L"] / (r["R_total"] - r["R_body"])
        return r


def make_coil(wire=None, loss_factor=1.0):
    base = st.spiral(st.UNIVERSAL_R_OUT, wire=wire)
    return ScaledCoil(base.turns, base.wire, base.shield_z, base.name, loss_factor=loss_factor)


col, mass, info, kind = dsg.stock_flat_x(nx=6, ny=8, nz=1, cube=12.7 * mm)
f_b0 = mg.b0_of(col)
cases = {"model (1 mm solid wire)": dict(),
         "losses x1.5": dict(loss_factor=1.5),
         "losses x2": dict(loss_factor=2.0),
         "losses x3": dict(loss_factor=3.0),
         "0.5 mm solid wire": dict(wire=("solid", 0.5 * mm)),
         "Litz 330 x 32 um, 1.0 mm": dict(wire=("litz", 330, 32e-6, 1.0 * mm))}
res = {"magnet": info, "mass_kg": mass, "cases": {}}
t0 = time.time()
for cname, kw in cases.items():
    probe = ss.Probe(f_b0, make_coil(**kw), cname)
    row = {}
    for damp in (1.0, 4.0):
        for scen, nmax in (("single", 1), ("agile", 8)):
            out = [ss.sequence_optimum(probe, d * mm, "muscle", ss.Limits(n_slices_max=nmax, eta_diff=1.3, k_damp=damp)) for d in DEPTHS]
            row[f"{scen}_damp{damp:.0f}"] = dict(snr_rt_s=[o["snr_rt_s"] for o in out], Q=[o["Q"] for o in out],
                                                 R_total_mohm=[o["R_total"] * 1e3 for o in out], te_us=[o["te"] * 1e6 for o in out])
    res["cases"][cname] = row
    print(f"{cname:28s} Q {np.round(row['single_damp1']['Q'])}  passive agile {np.round(row['agile_damp1']['snr_rt_s'], 1)}  "
          f"damped x4 agile {np.round(row['agile_damp4']['snr_rt_s'], 1)}  t={time.time() - t0:.0f}s", flush=True)
ref = res["cases"]["model (1 mm solid wire)"]
res["relative_to_model"] = {c: {k: (np.array(v["snr_rt_s"]) / np.array(ref[k]["snr_rt_s"])).tolist() for k, v in row.items()}
                            for c, row in res["cases"].items()}

# coil size on this magnet: one 18 mm spiral for all depths against other outer radii (passive ring-down)
scan = {}
for r_out in (12, 15, 18, 21, 25):
    base = st.spiral(r_out * mm)
    probe = ss.Probe(f_b0, base, f"r{r_out}")
    scan[r_out] = {scen: [ss.sequence_optimum(probe, d * mm, "muscle", ss.Limits(n_slices_max=nmax, eta_diff=1.3))["snr_rt_s"] for d in DEPTHS]
                   for scen, nmax in (("single", 1), ("agile", 8))}
    print(f"spiral r_out {r_out:2d} mm  agile {np.round(scan[r_out]['agile'], 1)}  single {np.round(scan[r_out]['single'], 1)}  t={time.time() - t0:.0f}s", flush=True)
res["coil_outer_radius_scan_mm"] = scan
res["runtime_s"] = time.time() - t0
ss.dump_json(os.path.join(OUT, "results.json"), res)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
for ax, key, title in zip(axs, ("agile_damp1", "agile_damp4"), ("passive ring-down", "Q switched down x4 after each pulse")):
    for cname in cases:
        ax.plot(DEPTHS, res["relative_to_model"][cname][key], "o-", label=cname)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("depth below skin [mm]")
axs[0].set_ylabel("SNR per root second relative to the model coil")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "coil_loss.png"), dpi=130)
print("runtime", round(time.time() - t0, 1))
