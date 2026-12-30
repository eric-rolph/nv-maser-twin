"""s05 - what the recommended probes can measure: fields, RF, protocols, SNR, contrast, SAR, sensitivities.

Designs (design.py): the present hardware magnet (H), the recommended stock-cube plate (T: 48 half-inch
N52 cubes, 6 along B0 x 8 across x 1 deep, 2.1-2.4 T/m), the high-gradient slab (P: eight one-inch cubes,
2 along B0 x 4 across x 1 deep, 5-9 T/m), two other slabs, the multi-depth optima of s08 (M) and the
10 mm "spot" barrel of s02 (B10).  All with the standard stack (6.0 mm skin to magnet)
and one universal coil per field direction.  Numbers carry eta_diff = 1.3 (s06a) and are quoted
both as computed and with an implementation derating of 0.7 (coil Q, T/R switch, matching, EMI).

Run:  python run.py [--quick]      (about 2 minutes on two threads)
Writes results.json, fields.png, snr_depth.png, contrast.png next to this file.
"""
import math
import os
import sys
import time

import numpy as np
from scipy import optimize
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "s02b_purity"))
import sslib as ss       # noqa: E402
import magnets as mg     # noqa: E402
import stack as st       # noqa: E402
import design as dsg     # noqa: E402
from run import slice_origin as _so   # noqa: E402  (s02b_purity/run.py)
slice_origin = _so

mm = 1e-3
quick = "--quick" in sys.argv
DEPTHS = (5, 10, 15, 20)
DERATE = 0.7
V_WIN = math.pi * 7.5**2 * 2.0            # mm3, the 15 mm x 2 mm window
LIM = dict(eta_diff=1.3)
t0 = time.time()

designs = {}
designs["H_hardware_marble_947g"] = dsg.hardware_marble()
designs["P_slab_2x4_one_inch_N52_x"] = dsg.stock_flat_x(nx=2, ny=4)          # high-gradient alternative
designs["T_plate_6x8x1_half_inch_N52_x"] = dsg.stock_flat_x(nx=6, ny=8, nz=1, cube=12.7 * mm)   # recommended baseline
designs["S_slab_3x3_one_inch_N52_x"] = dsg.stock_flat_x(nx=3, ny=3)
designs["L_slab_4x2_one_inch_N52_x_long"] = dsg.stock_flat_x(nx=4, ny=2)
try:
    designs["B10_barrel_spot_10mm"] = dsg.from_s02("barrel", 10, "single")
except Exception as e:      # results not present
    print("s02 results missing:", e)
if os.path.exists(os.path.join(ROOT, "s08_multidepth", "results.json")):
    import json
    for r in json.load(open(os.path.join(ROOT, "s08_multidepth", "results.json")))["results"]:
        if r["scenario"] == "agile" and r["family"] in ("u_halbach", "barrel", "three_block"):
            designs[f"M_{r['family']}_multidepth"] = dsg.from_s08(r["family"], "agile")
if quick:
    designs = {k: designs[k] for k in list(designs)[:2]}

res = {"conventions": dict(depth="from the skin; magnet face 6.0 mm behind the skin", window_mm3=V_WIN, derate=DERATE,
                           limits={**ss.Limits().__dict__, **LIM}), "designs": {}}


def l_match(res_coil, f, z0=50.0):
    """Two-capacitor match: Cp across the coil, Cs in series to z0."""
    w = 2 * np.pi * f
    r_, l_ = res_coil["R_total"], res_coil["L"]
    g = r_ / (r_**2 + (w * l_) ** 2)
    b = w * l_ / (r_**2 + (w * l_) ** 2)
    x = -math.sqrt(max(g / z0 - g * g, 0.0))
    cp = (b + x) / w
    cs = g / (-x * z0 * w) if x != 0 else float("inf")
    return cp, cs


def crlb_t2(snr_echo_shot, te, r2, n_e, n_shots=1.0):
    """Relative Cramer-Rao bound on R2 (= on T2) of a mono-exponential train, amplitude and rate unknown."""
    k = np.arange(1, n_e + 1)
    e = np.exp(-k * te * r2)
    ja, jr = e, -k * te * e                    # d/dA (A = 1), d/dR2
    f = np.array([[np.sum(ja * ja), np.sum(ja * jr)], [np.sum(ja * jr), np.sum(jr * jr)]]) * snr_echo_shot**2 * n_shots
    cov = np.linalg.inv(f)
    return math.sqrt(cov[1, 1]) / r2


def stray_radius(col, level=0.5e-3):
    """Largest distance from the magnet centre at which |B| = level, along x, y and z."""
    f = mg.b0_of(col)
    out = {}
    for name, d in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z_patient_side", (0, 0, 1)), ("z_back", (0, 0, -1))):
        d = np.array(d, float)
        c = np.array([0, 0, -st.STANDOFF - 0.02])
        g = lambda r: np.linalg.norm(f((c + r * d)[None, :])) - level
        rr = np.geomspace(0.08, 3.0, 60)
        vals = [g(r) for r in rr]
        idx = [i for i in range(len(rr) - 1) if vals[i] > 0 >= vals[i + 1]]
        out[name] = float(optimize.brentq(g, rr[idx[-1]], rr[idx[-1] + 1])) if idx else float("nan")
    return out


TISSUES = ("muscle", "fat", "skin", "blood", "marrow")
for name, (col, mass, info, kind) in designs.items():
    coil = dsg.coil_for(kind)
    f_b0 = mg.b0_of(col)
    probe = ss.Probe(f_b0, coil, name)
    d_out = dict(mass_kg=mass, geometry=info, coil=dict(kind=kind, turns=len(coil.turns), wire=coil.wire, L_uH=coil.inductance() * 1e6),
                 dipole_moment_Am2=float(np.linalg.norm(mg.dipole_moment(col))), stray_0p5mT_radius_m=stray_radius(col), depths={})
    zz = np.arange(1, 31) * mm
    baxis = np.linalg.norm(f_b0(np.stack([0 * zz, 0 * zz, zz], 1)), axis=1)
    d_out["axis_profile"] = dict(z_mm=(zz / mm).tolist(), b0_mT=(baxis * 1e3).tolist(), grad_T_per_m=np.gradient(baxis, zz).tolist())
    for d in DEPTHS:
        row = {}
        for scen, nmax in (("single", 1), ("agile", 8)):
            lim = ss.Limits(n_slices_max=nmax, **LIM)
            r = ss.sequence_optimum(probe, d * mm, "muscle", lim)
            if not r["feasible"]:
                row[scen] = dict(feasible=False)
                continue
            f0, w0 = r["f0"], 2 * np.pi * r["f0"]
            rc = coil.resistances(f0)
            cp, cs = l_match(rc, f0)
            a2_10g, a2_pk = coil.sar_10g_factor()
            duty = r["n_slices"] * r["n_echo"] * r["t180"] / r["tr"]
            sar10 = 0.55 * w0**2 * a2_10g * r["i_peak"] ** 2 * duty / (2 * 1050.0)
            sarpk = 0.55 * w0**2 * a2_pk * r["i_peak"] ** 2 * duty / (2 * 1050.0)
            keep = ("b0", "f0", "grad", "b1p_per_a", "R_total", "R_skin", "R_prox", "R_shield", "R_circ", "R_body", "Q", "t1", "t2",
                    "t_dead", "snr_rt_s", "t180", "t_acq", "te", "n_echo", "tr", "n_slices", "snr_echo", "snr_train", "p_peak",
                    "i_peak", "p_avg", "r2eff", "slice_fwhm", "nz2", "noise_v_rthz")
            e = {k: r[k] for k in keep}
            e.update(C_parallel_nF=cp * 1e9, C_series_pF=cs * 1e12, tank_voltage_V=r["i_peak"] * w0 * rc["L"],
                     ring_tau_us=2 * rc["Q"] / w0 * 1e6, coil_bandwidth_kHz=f0 / rc["Q"] / 1e3,
                     rf_duty=duty, sar_10g_W_per_kg=sar10, sar_point_W_per_kg=sarpk, body_power_W=0.5 * r["i_peak"] ** 2 * rc["R_body"] * duty,
                     snr_rt_s_derated=r["snr_rt_s"] * DERATE)
            # time to reach SNR 20 on the window amplitude, and T2 to 10 % (CRLB) for the window
            e["t_snr20_s"] = (20.0 / (r["snr_rt_s"] * DERATE)) ** 2
            shots_per_s = r["n_slices"] / r["tr"]
            rel = crlb_t2(r["snr_echo"] * DERATE * (1 - math.exp(-(r["tr"] - r["n_echo"] * r["te"]) / r["t1"])), r["te"], r["r2eff"], r["n_echo"])
            e["t_T2_10pct_s"] = (rel / 0.10) ** 2 / shots_per_s
            # lateral imaging: voxel SNR per root second (two quadrature experiments, encoding loss neglected)
            for vox in (2, 3, 4):
                psi_v = r["snr_rt_s"] * DERATE / V_WIN * (vox * vox * 2.0) / math.sqrt(2.0)
                e[f"t_image_snr10_vox{vox}mm_s"] = (10.0 / psi_v) ** 2
                # cross-section (x-z) mode: one lateral phase-encode axis, 15 mm integrated along y, 2 mm depth bin
                psi_s = r["snr_rt_s"] * DERATE / V_WIN * (vox * 15.0 * 2.0) / math.sqrt(2.0)
                e[f"t_xz_snr10_vox{vox}mm_s"] = (10.0 / psi_s) ** 2
            if scen == "single" or r["n_slices"] > 1:
                o = slice_origin(probe, d * mm, r["t180"], lim)
                e.update(purity_2mm=o["purity_2mm"], z10_mm=o["z10_mm"], z90_mm=o["z90_mm"], r80_mm=o["r80_mm"], twins=o["twin_depths_mm"])
            row[scen] = e
        # lateral flatness
        for rho in (5, 10):
            for ax, p in (("x", [rho * mm, 0, d * mm]), ("y", [0, rho * mm, d * mm])):
                row[f"dB_{ax}{rho}mm_kHz"] = float(ss.GAMMA_BAR * (np.linalg.norm(f_b0(np.array([p]))) - row["single"]["b0"]) / 1e3)
        # other tissues (agile protocol re-optimised per tissue)
        row["tissues_agile_snr_rt_s"] = {}
        for tis in TISSUES:
            rt = ss.sequence_optimum(probe, d * mm, tis, ss.Limits(n_slices_max=8, **LIM))
            row["tissues_agile_snr_rt_s"][tis] = dict(snr_rt_s=rt.get("snr_rt_s", 0.0), t1=rt["t1"], t2=rt["t2"], r2eff=rt.get("r2eff"),
                                                      te=rt.get("te"))
        d_out["depths"][d] = row
        print(f"{name:32s} d={d:2d} B0={row['single']['b0'] * 1e3:6.1f} mT G={row['single']['grad']:6.2f} "
              f"single {row['single']['snr_rt_s']:6.1f} agile {row['agile']['snr_rt_s']:6.1f} purity {row['single'].get('purity_2mm', float('nan')):.2f} "
              f"SAR10g {row['agile']['sar_10g_W_per_kg']:.2f} W/kg  t={time.time() - t0:.0f}s", flush=True)
    res["designs"][name] = d_out

# ---------------------------------------------------------------- contrast in the static gradient
# effective echo-train decay rate of each tissue (and free fluid) versus gradient and echo spacing
con = {}
fluid = dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)
for g in (0.5, 1.5, 4.0, 8.0, 16.0):
    for te in (100e-6, 150e-6, 300e-6, 500e-6):
        row = {}
        for tis in TISSUES + ("free_fluid",):
            p = fluid if tis == "free_fluid" else ss.TISSUES[tis]
            t1 = fluid["t1"] if tis == "free_fluid" else ss.tissue_t1(tis, 0.12)
            r2 = 0.79 / p["t2"] + 0.21 / t1 + 1.3 * (ss.GAMMA * g * te) ** 2 * p["d"] / 12
            row[tis] = 1e3 / r2
        con[f"G={g}T/m_TE={te * 1e6:.0f}us"] = row
res["contrast_T2eff_ms"] = con

# ---------------------------------------------------------------- sensitivities for the two stock-cube candidates
sens_all = {}
for key in ("P_slab_2x4_one_inch_N52_x", "T_plate_6x8x1_half_inch_N52_x"):
    if key not in designs:
        continue
    sens = {}
    col, mass, info, kind = designs[key]
    probe = ss.Probe(mg.b0_of(col), dsg.coil_for(kind), key)
    base = dict(n_slices_max=8, **LIM)
    cases = {"base": {}, "p_avg_1W": dict(p_avg=1.0), "p_avg_10W": dict(p_avg=10.0), "p_peak_30W": dict(p_peak=30.0),
             "p_peak_300W": dict(p_peak=300.0), "damping_x4": dict(k_damp=4.0), "damping_x8": dict(k_damp=8.0),
             "one_slice": dict(n_slices_max=1), "two_slices": dict(n_slices_max=2), "four_slices": dict(n_slices_max=4),
             "one_slice_damping_x4": dict(n_slices_max=1, k_damp=4.0),
             "preamp_0K": dict(t_pre=0.0), "preamp_35K": dict(t_pre=35.0), "preamp_170K": dict(t_pre=170.0),
             "preamp_290K": dict(t_pre=290.0), "eta_1.0": dict(eta_diff=1.0)}
    te_info = {}
    for cname, kw in cases.items():
        lim = ss.Limits(**{**base, **kw})
        rr = {d: ss.sequence_optimum(probe, d * mm, "muscle", lim) for d in ((10,) if quick else (5, 10, 15, 20))}
        sens[cname] = {d: v["snr_rt_s"] for d, v in rr.items()}
        te_info[cname] = {d: v["te"] * 1e6 for d, v in rr.items()}
    sens["echo_spacing_us"] = {k: te_info[k] for k in ("base", "damping_x4", "damping_x8")}
    for wname, win in (("window_15mm_x_1mm", (0.5 * mm, 7.5 * mm)), ("window_15mm_x_4mm", (2.0 * mm, 7.5 * mm)),
                       ("window_25mm_x_2mm", (1.0 * mm, 12.5 * mm)), ("window_8mm_x_2mm", (1.0 * mm, 4.0 * mm))):
        sens[wname] = {d: ss.sequence_optimum(probe, d * mm, "muscle", ss.Limits(**base), window=win)["snr_rt_s"] for d in ((10,) if quick else (5, 10, 15, 20))}
    sens_all[key] = sens
res["sensitivity"] = sens_all


def train_decay_ms(tis, g, te, b0):
    """Echo-train decay time of a tissue at gradient g, echo spacing te and field b0 (same formula as above)."""
    p = fluid if tis == "free_fluid" else ss.TISSUES[tis]
    t1 = fluid["t1"] if tis == "free_fluid" else ss.tissue_t1(tis, b0)
    return 1e3 / (0.79 / p["t2"] + 0.21 / t1 + 1.3 * (ss.GAMMA * g * te) ** 2 * p["d"] / 12)


# contrast of the two stock-cube magnets at their own gradients and echo spacings (agile protocol, muscle optimum)
con_design = {}
for key, sens in sens_all.items():
    con_design[key] = {}
    for cname in ("base", "damping_x4"):
        for d, te_us in sens["echo_spacing_us"][cname].items():
            e = res["designs"][key]["depths"][d]["agile"]
            g = abs(e["grad"])
            con_design[key][f"{cname}_depth{d}mm"] = dict(
                G_T_per_m=g, TE_us=te_us, G_TE_mT_s_per_m=g * te_us * 1e-3,
                **{t: train_decay_ms(t, g, te_us * 1e-6, e["b0"]) for t in TISSUES + ("free_fluid",)})
res["contrast_by_design_T2eff_ms"] = con_design
res["runtime_s"] = time.time() - t0
ss.dump_json(os.path.join(OUT, "results.json"), res)

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for name, d in res["designs"].items():
    axs[0].plot(d["axis_profile"]["z_mm"], d["axis_profile"]["b0_mT"], label=f"{name} ({d['mass_kg']:.2f} kg)")
    axs[1].plot(d["axis_profile"]["z_mm"], np.abs(d["axis_profile"]["grad_T_per_m"]))
axs[0].set_xlabel("depth below skin [mm]")
axs[0].set_ylabel("|B0| on axis [mT]")
axs[0].legend(fontsize=6)
axs[1].set_xlabel("depth below skin [mm]")
axs[1].set_ylabel("|dB0/dz| [T/m]")
axs[1].set_yscale("log")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fields.png"), dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, scen in zip(axs, ("single", "agile")):
    for name, d in res["designs"].items():
        ax.semilogy(DEPTHS, [d["depths"][z][scen].get("snr_rt_s_derated", np.nan) for z in DEPTHS], "o-", label=name)
    ax.set_title(f"{scen}: 15 mm x 2 mm muscle window, derated x{DERATE}", fontsize=9)
    ax.set_xlabel("depth below skin [mm]")
axs[0].set_ylabel("SNR / sqrt(s)")
axs[0].legend(fontsize=6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "snr_depth.png"), dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
gs = np.geomspace(0.3, 20, 40)
for tis, sty in (("muscle", "-"), ("fat", "-"), ("blood", "-"), ("free_fluid", "--")):
    p = fluid if tis == "free_fluid" else ss.TISSUES[tis]
    t1 = fluid["t1"] if tis == "free_fluid" else ss.tissue_t1(tis, 0.12)
    for te, lw in ((150e-6, 1.6), (300e-6, 0.8)):
        ax.loglog(gs, [1e3 / (0.79 / p["t2"] + 0.21 / t1 + 1.3 * (ss.GAMMA * g * te) ** 2 * p["d"] / 12) for g in gs], sty, lw=lw,
                  label=f"{tis}, TE {te * 1e6:.0f} us")
ax.set_xlabel("static gradient [T/m]")
ax.set_ylabel("echo-train decay time T2eff [ms]")
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "contrast.png"), dpi=130)
print("runtime", round(time.time() - t0, 1))
