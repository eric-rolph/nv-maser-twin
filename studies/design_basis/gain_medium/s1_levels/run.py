"""Study 1 - NV- level structure and operating-point geometry.

Where is the optically pumped level above its partner, what are the transition
frequency and microwave matrix element, how do they move with misalignment,
what do the other three orientation classes and the hyperfine structure do.
Runs in a few seconds on one thread.  Writes results.json and four PNG figures.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nvgm import constants as c  # noqa: E402
from nvgm import levels as lv  # noqa: E402

res: dict = {"script": "studies/design_basis/gain_medium/s1_levels/run.py",
             "inputs": {"D_MHz": c.D_GS_MHZ, "gamma_MHz_per_mT": c.GAMMA_E_MHZ_PER_MT,
                        "D_es_MHz": c.D_ES_MHZ}}

# ------------------------------------------------------------------ validation
val = {}
errs = [abs(abs(lv.pair_at_angle(b, 0.0).f_mhz) - abs(c.D_GS_MHZ - c.GAMMA_E_MHZ_PER_MT * b))
        for b in np.linspace(1, 500, 200)]
val["aligned_vs_analytic_max_abs_err_MHz"] = float(max(errs))
# perpendicular field: eigenvalues of D Sz^2 + b Sx are {D, D/2 +- sqrt(D^2/4 + b^2)}
b = c.GAMMA_E_MHZ_PER_MT * 80.0
num = np.linalg.eigvalsh(lv.hamiltonian(0.0, 80.0)) + 2 * c.D_GS_MHZ / 3
ana = np.sort([c.D_GS_MHZ, c.D_GS_MHZ / 2 + math.hypot(c.D_GS_MHZ / 2, b),
               c.D_GS_MHZ / 2 - math.hypot(c.D_GS_MHZ / 2, b)])
val["perpendicular_field_max_abs_err_MHz"] = float(np.abs(num - ana).max())
# small-angle coefficient: exact diagonalisation against second-order perturbation theory
val["shift_coeff"] = {}
for bb in (50.0, 154.86, 452.1):
    k_ana = lv.second_order_shift_coeff(bb) * (math.pi / 180) ** 2
    k_num = lv.misalignment_shift_mhz(bb, 0.2) / 0.04
    val["shift_coeff"][f"{bb} mT"] = {"analytic_MHz_per_deg2": k_ana, "numeric_MHz_per_deg2": k_num,
                                      "rel_err": abs(k_num / k_ana - 1)}
# audit reproduction (read_hw-mech finding 3): 49.986 mT at 0, 19.47, 35.26, 54.74 deg
audit = {0.0: 1469.1, 19.47: 1706.9, 35.26: 2129.3, 54.74: 2720.2}
val["audit_angles_max_abs_err_MHz"] = float(max(
    abs(abs(lv.pair_at_angle(49.986, th).f_mhz) - f) for th, f in audit.items()))
# hyperfine: Breeze 2018 saw three lines 0.075 mT apart at 430 mT (2.1 MHz)
hl = lv.hyperfine_lines(430.0, 0.0, "14N")
strong = sorted([x for x in hl if x[1] > 0.4])
val["hyperfine_14N_spacing_at_430mT_MHz"] = [strong[1][0] - strong[0][0], strong[2][0] - strong[1][0]]
val["hyperfine_14N_spacing_expected_MHz"] = abs(c.A14_PAR_MHZ)
res["validation"] = val

# ------------------------------------------------------------- crossings, fields
res["B_GSLAC_mT"] = c.B_GSLAC_MT
res["B_ESLAC_mT"] = c.B_ESLAC_MT
targets = {}
for f in (1470.0, 2870.0, 5000.0, 9220.0, 9800.0):
    b_inv = lv.field_for_frequency(f)
    row = {"B_inverted_mT": b_inv, "df_dB_MHz_per_mT": c.GAMMA_E_MHZ_PER_MT}
    if f < c.D_GS_MHZ:
        row["B_absorbing_mT"] = lv.field_for_frequency(f, inverted=False)
    for t2s in (0.5, 1.0):                       # us
        fwhm = 1.0 / (math.pi * t2s)
        db_ut = fwhm / c.GAMMA_E_MHZ_PER_MT * 1e3
        row[f"T2star_{t2s}us"] = {"fwhm_MHz": fwhm, "dB_fwhm_uT": db_ut,
                                  "dB_fwhm_ppm": db_ut * 1e-3 / b_inv * 1e6}
    # sensitivity to an error in g: g = 2.0029 (Felton) instead of the twin value
    row["B_inverted_mT_with_g_2.0029_D_2872.2"] = lv.field_for_frequency(
        f, d=2872.2, gamma=2.0029 * c.MU_B_OVER_H * 1e-9)
    targets[f"{f:.0f} MHz"] = row
res["operating_fields"] = targets

# level ordering table
order = {}
for bb in (50.0, 100.0, 102.0, 103.0, 110.0, 154.86, 452.1):
    p = lv.pair_at_angle(bb, 0.0)
    order[f"{bb} mT"] = {"f_signed_MHz": p.f_mhz, "pumped_level_is": "UPPER (gain)" if p.f_mhz > 0 else "LOWER (absorber)",
                         "M2_perp": p.m2_perp_y}
res["level_order_aligned"] = order

# ------------------------------------------------------------- misalignment
mis = {}
thetas = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
for bb, label in ((49.955, "50 mT absorber 1.47 GHz"), (154.862, "154.86 mT 1.47 GHz"),
                  (452.096, "452.1 mT 9.8 GHz")):
    k = lv.second_order_shift_coeff(bb) * (math.pi / 180) ** 2
    rows = {}
    for th in thetas:
        p = lv.pair_at_angle(bb, th)
        rows[str(th)] = {"shift_MHz": abs(p.f_mhz) - abs(lv.pair_at_angle(bb, 0).f_mhz),
                         "zero_weight": p.zero_weight, "M2_B1_perp_to_both": p.m2_perp_y,
                         "M2_B1_along_Bperp": p.m2_perp_x}
    tol = {}
    for fwhm in (0.318, 0.637):                  # T2* = 1 us and 0.5 us
        tol[f"static_tilt_for_shift_0.1xFWHM_{fwhm}MHz_deg"] = math.sqrt(0.1 * fwhm / k)
        # spread d_theta around a mean tilt theta0: df = 2 k theta0 d_theta
        tol[f"tilt_x_spread_for_0.1xFWHM_{fwhm}MHz_deg2"] = 0.1 * fwhm / (2 * k)
    mis[label] = {"k_MHz_per_deg2": k, "by_theta_deg": rows, "tolerances": tol}
res["misalignment"] = mis

# coupling versus the angle alpha between the cavity B1 and the NV axis (B0 along NV)
geo = {}
for name, alpha in (("B1 perpendicular to <111> (rod or {110} plate, B0 transverse)", 90.0),
                    ("{100} plate flat in cavity, B0 tilted 54.74 deg from the cavity axis", 54.7356),
                    ("{111} plate flat in cavity, B0 along cavity axis (B1 parallel to NV)", 0.0)):
    geo[name] = {"alpha_deg": alpha, "M2": 0.5 * math.sin(math.radians(alpha)) ** 2,
                 "gain_relative": math.sin(math.radians(alpha)) ** 2}
res["coupling_geometry"] = geo

# ------------------------------------------------------------- other classes
classes = {}
for bb in (154.862, 452.096):
    bvec = bb * lv.NV_AXES[0]
    ang = lv.class_angles_deg(bvec)
    f_on = abs(lv.pair_at_angle(bb, 0).f_mhz)
    rows = []
    for k, ax in enumerate(lv.NV_AXES):
        bp, bt = lv.field_in_nv_frame(bvec, ax)
        tr = lv.all_transitions(bp, bt)
        rows.append({"class": k, "angle_deg": float(ang[k]),
                     "transitions_MHz": [round(t[0], 2) for t in tr],
                     "nearest_to_maser_MHz": float(min(abs(t[0] - f_on) for t in tr)) if k else 0.0})
    classes[f"{bb:.2f} mT"] = {"f_on_axis_MHz": f_on, "classes": rows}
# does any off-axis transition cross the on-axis maser line above the GSLAC?
bs = np.linspace(103.0, 600.0, 4971)
diff = []
for bb in bs:
    f_on = lv.pair_at_angle(bb, 0).f_mhz
    bp, bt = lv.field_in_nv_frame(bb * lv.NV_AXES[0], lv.NV_AXES[1])
    diff.append([t[0] - f_on for t in lv.all_transitions(bp, bt)])
diff = np.array(diff)
cross = []
for j in range(3):
    s = np.sign(diff[:, j])
    for i in np.where(s[:-1] * s[1:] < 0)[0]:
        cross.append({"B_mT": float(bs[i]), "f_MHz": float(lv.pair_at_angle(bs[i], 0).f_mhz)})
classes["on_axis_vs_off_axis_crossings_103_to_600_mT"] = cross
classes["min_separation_MHz_at_154.86"] = float(np.abs(diff[np.argmin(np.abs(bs - 154.862))]).min())
classes["min_separation_MHz_at_452.1"] = float(np.abs(diff[np.argmin(np.abs(bs - 452.096))]).min())
res["orientation_classes"] = classes

# ------------------------------------------------------------- hyperfine
hf = {}
for nuc in ("14N", "15N"):
    for bb in (154.862, 452.096):
        f0 = lv.pair_at_angle(bb, 0).f_mhz
        lines = [(round(f - f0, 4), round(s, 5), mu, ml) for f, s, mu, ml in lv.hyperfine_lines(bb, 0.0, nuc)]
        hf[f"{nuc} at {bb:.2f} mT"] = {"lines_offset_MHz_strength_mIupper_mIlower": lines}
# how far above the crossing before the multiplet is clean (three lines of strength 0.5 +- 1 %)
clean = {}
for th in (0.0, 0.2, 1.0):
    b_ok = None
    for bb in np.arange(102.6, 160.0, 0.1):
        tr = math.radians(th)
        ls = lv.hyperfine_lines(bb * math.cos(tr), bb * math.sin(tr), "14N")
        strong = [x for x in ls if x[1] > 0.3]
        weak = sum(x[1] for x in ls if x[1] <= 0.3)
        if len(strong) == 3 and all(abs(x[1] - 0.5) < 0.005 for x in strong) and weak < 0.005:
            b_ok = float(bb)
            break
    clean[f"theta_{th}_deg"] = b_ok
hf["field_above_which_14N_triplet_is_clean_mT"] = clean
res["hyperfine"] = hf

# anticrossing gaps (minimum of |f| near the GSLAC) versus tilt
gap = {}
for th in (0.1, 0.5, 1.0):
    bb = np.linspace(100.0, 105.0, 5001)
    f = np.array([abs(lv.pair_at_angle(x, th).f_mhz) for x in bb])
    gap[str(th)] = {"min_gap_MHz": float(f.min()), "analytic_sqrt2_gamma_B_sin_MHz":
                    math.sqrt(2) * c.D_GS_MHZ * math.sin(math.radians(th))}
res["gslac_gap_vs_tilt"] = gap
# excited-state gap at the candidate fields (distance from the ESLAC)
res["excited_state_0_minus1_gap_MHz"] = {
    f"{bb} mT": abs(c.D_ES_MHZ - c.GAMMA_E_MHZ_PER_MT * bb) for bb in (50.0, 154.862, 452.096)}

# ------------------------------------------------------------------- figures
bgrid = np.linspace(0, 200, 801)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for s, lab in ((1, "ms=+1"), (0, "ms=0 (pumped)"), (-1, "ms=-1")):
    ax[0].plot(bgrid, (c.D_GS_MHZ * s * s + c.GAMMA_E_MHZ_PER_MT * bgrid * s) / 1e3, label=lab)
ax[0].axvline(c.B_GSLAC_MT, color="k", ls=":", lw=0.8)
ax[0].axvline(c.B_ESLAC_MT, color="grey", ls=":", lw=0.8)
ax[0].set_xlabel("B along <111> (mT)"); ax[0].set_ylabel("ground-state energy / h (GHz)")
ax[0].set_title("Level order: pumped ms=0 is the upper maser level only above 102.4 mT")
ax[0].legend(fontsize=8)
for th in (0.0, 0.5, 2.0):
    ax[1].plot(bgrid[1:], [lv.pair_at_angle(x, th).f_mhz / 1e3 for x in bgrid[1:]], label=f"tilt {th} deg")
ax[1].axhline(0, color="k", lw=0.6); ax[1].axhline(1.47, color="r", ls="--", lw=0.8)
ax[1].axhline(-1.47, color="r", ls="--", lw=0.8)
ax[1].set_xlabel("|B| (mT)"); ax[1].set_ylabel("E(0-like) - E(-1-like)  (GHz)")
ax[1].set_title("f > 0: gain;  f < 0: absorber"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_levels.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.2))
th = np.linspace(0, 3, 121)
for bb, lab in ((49.955, "50.0 mT (absorber)"), (154.862, "154.86 mT, 1.47 GHz"), (452.096, "452.1 mT, 9.8 GHz")):
    ax.plot(th, [lv.misalignment_shift_mhz(bb, t) for t in th], label=lab)
ax.axhline(0.0637, color="k", ls=":", lw=0.8)
ax.set_xlabel("tilt of B from <111> (deg)"); ax.set_ylabel("line shift (MHz)")
ax.set_title("Misalignment shift at fixed |B| (dotted: 0.1 x 0.64 MHz)"); ax.legend(fontsize=8)
ax.set_ylim(0, 8)
fig.tight_layout(); fig.savefig(HERE / "fig_misalignment.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
bs2 = np.linspace(103, 500, 400)
ax.plot(bs2, [lv.pair_at_angle(x, 0).f_mhz / 1e3 for x in bs2], "k", lw=2, label="aligned class (maser line)")
off = np.array([[t[0] for t in lv.all_transitions(*lv.field_in_nv_frame(x * lv.NV_AXES[0], lv.NV_AXES[1]))] for x in bs2])
for j in range(3):
    ax.plot(bs2, off[:, j] / 1e3, lw=1, label="109.47 deg classes" if j == 0 else None, color="C1")
ax.set_xlabel("|B| along one <111> (mT)"); ax.set_ylabel("transition frequency (GHz)")
ax.set_title("Other three orientation classes never cross the maser line above 103 mT"
             if not cross else "Crossings of the off-axis classes with the maser line")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_classes.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
nu = np.linspace(-5, 5, 2001)
for nuc, col in (("14N", "C0"), ("15N", "C3")):
    f0 = lv.pair_at_angle(154.862, 0).f_mhz
    g = np.zeros_like(nu)
    for f, s, _, _ in lv.hyperfine_lines(154.862, 0.0, nuc):
        g += s * (0.159 / math.pi) / ((nu - (f - f0)) ** 2 + 0.159 ** 2)
    ax.plot(nu, g / g.max(), col, label=f"{nuc}, T2* = 1 us")
ax.set_xlabel("offset from line centre (MHz)"); ax.set_ylabel("relative absorption/emission")
ax.set_title("Hyperfine multiplet at 154.86 mT"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_hyperfine.png", dpi=130); plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


(HERE / "results.json").write_text(json.dumps(_clean(res), indent=1), encoding="utf-8", newline="\n")
print(json.dumps(_clean({k: res[k] for k in ("validation", "B_GSLAC_mT", "operating_fields")}), indent=1)[:3000])
print("classes:", json.dumps(_clean(res["orientation_classes"]), indent=1)[:2500])
print("hyperfine:", json.dumps(_clean(res["hyperfine"]), indent=1)[:2500])
print("misalignment tol:", json.dumps(_clean({k: (v["k_MHz_per_deg2"], v["tolerances"]) for k, v in res["misalignment"].items()}), indent=1))
print("gap:", res["gslac_gap_vs_tilt"], res["excited_state_0_minus1_gap_MHz"])
