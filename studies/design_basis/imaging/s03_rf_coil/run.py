"""s03 - RF coil geometry: size, shield spacing, spiral versus figure-8, solid wire versus Litz.

Reference magnet: one 1.0 kg N52 block polarised parallel to the skin (60 x 60 x 37 mm).  The magnet
top face follows the coil stack: skin - 0.7 mm cover - coil (wire centre 1.2 mm below skin) -
spacing h - copper shield - 0.3 mm - magnet.  Figure of merit: SNR per root second from a
15 mm diameter, 2 mm thick muscle window (sslib.sequence_optimum).

Run:  python run.py [--quick]     (about 2 minutes on two threads; --quick about 45 s)
Writes results.json and coil_scan.png next to this file.
"""
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402
import magnets as mg    # noqa: E402

mm = 1e-3
quick = "--quick" in sys.argv
COVER = 1.2 * mm          # skin to wire centre
GLUE = 0.3 * mm           # shield plane to magnet face


def std_spiral(r_out, z0, shield_z, n=5, fill=0.5, wire="solid"):
    r_in = fill * r_out
    pitch = (r_out - r_in) / (n - 1)
    d_w = min(1.0 * mm, pitch / 2.0)
    w = ("solid", d_w) if wire == "solid" else wire
    return ss.spiral_coil(r_in, r_out, n, z0, w, shield_z)


def std_fig8(r_out, z0, shield_z, n=5, fill=0.4):
    r_in = fill * r_out
    pitch = (r_out - r_in) / (n - 1)
    return ss.figure8_coil(r_in, r_out, n, z0, gap=1.0 * mm, wire=("solid", min(1.0 * mm, pitch / 2.0)), shield_z=shield_z)


def ref_magnet(standoff):
    return mg.block_x(60 * mm, 60 * mm, 1.0 / (mg.RHO * 60 * mm * 60 * mm), standoff)


res = {"conventions": "depth from skin; standoff = 1.2 mm + h + 0.3 mm; window 15 mm dia x 2 mm, muscle; limits = sslib.Limits()"}
lim = ss.Limits()
depths = [5, 10, 15, 20]
radii = [8, 12, 17, 24] if quick else [7, 9, 11, 13, 16, 20, 25]
spacings = [2.0, 4.0] if quick else [1.5, 3.0, 4.5, 6.0]
t0 = time.time()

# ---------------------------------------------------------------- A: coil radius x shield spacing
scan = []
for h in spacings:
    standoff = COVER + h * mm + GLUE
    col, mass, _ = ref_magnet(standoff)
    b0f = mg.b0_of(col)
    for ro in radii:
        coil = std_spiral(ro * mm, -COVER, -COVER - h * mm)
        for d in depths:
            r = ss.sequence_optimum(ss.Probe(b0f, coil), d * mm, "muscle", lim)
            scan.append(dict(h_mm=h, r_out_mm=ro, depth_mm=d, snr_rt_s=r["snr_rt_s"], b0_mT=r["b0"] * 1e3,
                             b1_uT_per_A=r["b1p_per_a"] * 1e6, R_mohm=r["R_total"] * 1e3, Q=r["Q"],
                             sens_uT_per_A_rtOhm=r["b1p_per_a"] * 1e6 / np.sqrt(r["R_total"])))
        print(f"h={h} ro={ro} done  t={time.time() - t0:.0f}s", flush=True)
res["A_scan"] = scan
best = {}
for d in depths:
    rows = [x for x in scan if x["depth_mm"] == d]
    b = max(rows, key=lambda x: x["snr_rt_s"])
    best[d] = b
res["A_best_per_depth"] = best
# best radius at fixed spacing 3 mm (or nearest) and cost of spacing
h_ref = min(spacings, key=lambda v: abs(v - 3.0))
res["A_best_radius_at_h_ref"] = {d: max([x for x in scan if x["depth_mm"] == d and x["h_mm"] == h_ref],
                                         key=lambda x: x["snr_rt_s"]) for d in depths}
res["A_h_ref_mm"] = h_ref

fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
for ax, d in zip(axs, depths):
    for h in spacings:
        rows = [x for x in scan if x["depth_mm"] == d and x["h_mm"] == h]
        ax.plot([x["r_out_mm"] for x in rows], [x["snr_rt_s"] for x in rows], "o-", label=f"shield spacing {h} mm")
    ax.set_title(f"depth {d} mm")
    ax.set_xlabel("spiral outer radius [mm]")
    ax.set_ylabel("SNR / sqrt(s), 15 mm x 2 mm muscle window")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "coil_scan.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- C: solid wire versus Litz (winding loss only)
ro, h = 13.0, h_ref
wires = {"solid 1.0 mm": ("solid", 1.0 * mm),
         "litz 60 x AWG44 (50 um), 0.6 mm": ("litz", 60, 50e-6, 0.6 * mm),
         "litz 175 x AWG46 (40 um), 0.8 mm": ("litz", 175, 40e-6, 0.8 * mm),
         "litz 330 x AWG48 (32 um), 1.0 mm": ("litz", 330, 32e-6, 1.0 * mm),
         "litz 195 x AWG42 (63 um), 1.0 mm (MR Cap wire)": ("litz", 195, 63.3e-6, 1.0 * mm)}
wire_tab = {}
for name, w in wires.items():
    c = ss.spiral_coil(0.5 * ro * mm, ro * mm, 5, -COVER, w, -COVER - h * mm)
    wire_tab[name] = {f"{f / 1e6:.2f} MHz": dict(zip(("R_skin_mohm", "R_prox_mohm"), (1e3 * v for v in c.r_conductor(f))))
                      for f in (1.0e6, 2.13e6, 4.26e6, 6.8e6, 8.5e6)}
res["C_wire_vs_litz_5turn_13mm_spiral"] = wire_tab

# ---------------------------------------------------------------- D: spiral versus figure-8 at equal footprint
fig8 = {}
f_ref = 6.8e6
for ro in ([12, 17] if quick else [9, 12, 15, 18, 22]):
    sp = std_spiral(ro * mm, -COVER, -COVER - h * mm)
    f8 = std_fig8(ro * mm / 2 - 0.25 * mm, -COVER, -COVER - h * mm)      # two lobes inside the same circle
    rs, r8 = sp.resistances(f_ref), f8.resistances(f_ref)
    row = {}
    for d in depths:
        p = np.array([[0.0, 0.0, d * mm]])
        bs = abs(sp.b1(p)[0, 2])
        b8 = abs(f8.b1(p)[0, 0])
        row[d] = dict(spiral_uT_per_A_rtOhm=bs * 1e6 / np.sqrt(rs["R_total"]), fig8_uT_per_A_rtOhm=b8 * 1e6 / np.sqrt(r8["R_total"]),
                      ratio_fig8_over_spiral=(b8 / np.sqrt(r8["R_total"])) / (bs / np.sqrt(rs["R_total"])))
    fig8[f"footprint_radius_{ro}mm"] = row
res["D_spiral_vs_figure8_on_axis"] = fig8
res["runtime_s"] = time.time() - t0
ss.dump_json(os.path.join(OUT, "results.json"), res)
print("best per depth:", {d: (b["r_out_mm"], b["h_mm"], round(b["snr_rt_s"], 2)) for d, b in best.items()})
print("best radius at h_ref:", {d: (b["r_out_mm"], round(b["snr_rt_s"], 2)) for d, b in res["A_best_radius_at_h_ref"].items()})
print("fig8/spiral:", {k: {d: round(v[d]["ratio_fig8_over_spiral"], 3) for d in depths} for k, v in fig8.items()})
print("runtime", round(res["runtime_s"], 1))
