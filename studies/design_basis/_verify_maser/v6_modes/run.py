"""Verifier study 6 - unwanted modes of every azimuthal order, with the verifier's Yee-type solver
(vfd.BOR; validated in v4 against empty-can and uniaxial closed forms).

  A. XF (full model, both end plates, sapphire rods uniaxial 9.394 / 11.58): all modes of m = 0..3 between
     5 and 14 GHz.  Memo: nearest neighbours of the 9.800 GHz TE01-delta mode are a TM0 mode at 6.49 GHz
     and a hybrid m = 1 mode at 11.34 GHz.
  B. Long 2025 SrTiO3 annulus (height 14.52 mm, can 40 x 35): memo says a hybrid m = 1 mode lies 13.5 MHz
     above the working mode.
  C. squat SrTiO3 annulus (height 8.0 mm, can 24 x 20): memo says about +260 MHz (by interpolation).

Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v6_modes/run.py [--quick]   (about 3 min, 1-2 threads)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vfd  # noqa: E402

QUICK = "--quick" in sys.argv
t0 = time.time()
res: dict = {"script": "studies/design_basis/_verify_maser/v6_modes/run.py", "quick": QUICK}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def xf_full(ro=3.1449, half_l=2.0, eps_ring=24.0, sap_par=11.58, closed=False, rod_eps=9.394, b=9.0, half_h=6.0):
    """Full XF.  Default: as drawn (c-axis sapphire rods, eps 9.394 / 11.58, seated 2 mm deep in counterbores,
    3 mm holes with closed far ends).  closed=True and sap_par=9.394 is the simplified model of the memo's study 8."""
    rs = math.sqrt(1.5 * 2.1 / math.pi)
    sap = dict(eps=rod_eps, eps_par=sap_par)
    bl = [vfd.Block("ring", 1.5, ro, -half_l, half_l, eps_ring)]
    for sg in (+1, -1):
        def zz(a, b_):
            return (a, b_) if sg > 0 else (-b_, -a)
        bl += [vfd.Block("spacer", 2.5, 3.0, *zz(half_l, half_h), 3.8),
               vfd.Block("rod", 0.0, 1.4, *zz(1.05, half_l + 0.5), **sap),
               vfd.Block("rod", 0.0, 2.4, *zz(half_l + 0.5, half_h if closed else half_h + 2.0), **sap)]
        if not closed:
            bl += [vfd.Block("plate", 1.5, b, *zz(half_h, half_h + 4.0), metal=True),
                   vfd.Block("cbore", 0.0, 2.5, *zz(half_h, half_h + 2.0), 1.0),
                   vfd.Block("rod", 0.0, 2.4, *zz(half_h, half_h + 2.0), **sap)]
    bl.append(vfd.Block("diamond", 0.0, rs, -1.05, 1.05, 5.7))
    z_hi = half_h if closed else half_h + 4.0
    return b, -z_hi, z_hi, bl


def retune_eps(h, **kw):
    """ring permittivity that puts the TE01-delta mode of the variant at 9.800 GHz (TE0 solver)."""
    from scipy.optimize import brentq

    def err(e):
        bb, zl, zh, bl = xf_full(eps_ring=e, **kw)
        return vfd.TE0(vfd.Grid(bb, zl, zh, bl, h)).solve(9.8)[0][0] - 9.8
    return brentq(err, 20.0, 28.0, xtol=1e-4)


def scan(b, z_lo, z_hi, blocks, h, ms, f_lo, n):
    g = vfd.Grid(b, z_lo, z_hi, blocks, h)
    out = {}
    for m in ms:
        modes = vfd.BOR(g, m).solve(f_lo, n=n)
        out[m] = [{"f_GHz": f, "share_Ephi": a, "share_Er": br, "share_Ez": c} for f, a, br, c in modes]
        log("  m", m, "h", h, [round(x["f_GHz"], 4) for x in out[m]])
    return out


# ------------------------------------------------------------------ A. XF
hs = (0.1,) if QUICK else (0.1, 0.05)
A = {}
for h in hs:
    A[str(h)] = scan(*xf_full(), h, (0, 1, 2, 3), 5.0, 10)
fin = A[str(hs[-1])]
te = min(fin[0], key=lambda x: abs(x["f_GHz"] - 9.8))
others = sorted([(x["f_GHz"], m, x) for m in fin for x in fin[m] if x is not te], key=lambda t: t[0])
below = [t for t in others if t[0] < te["f_GHz"]]
above = [t for t in others if t[0] > te["f_GHz"]]
summ = {"TE01delta_GHz": te["f_GHz"], "TE01delta_share_Ephi": te["share_Ephi"],
        "nearest_below": {"f_GHz": below[-1][0], "m": below[-1][1], "shares": [below[-1][2][k] for k in ("share_Ephi", "share_Er", "share_Ez")]},
        "nearest_above": {"f_GHz": above[0][0], "m": above[0][1], "shares": [above[0][2][k] for k in ("share_Ephi", "share_Er", "share_Ez")]},
        "all_modes_5_to_14_GHz": [{"m": m, "f_GHz": round(f, 4)} for f, m, _ in others if f < 14.0],
        "memo": {"below_GHz": 6.49, "above_GHz": 11.34}}
if len(hs) == 2:
    # mesh sensitivity of the two neighbours
    def near(f, m):
        return min(A[str(hs[0])][m], key=lambda x: abs(x["f_GHz"] - f))["f_GHz"]
    summ["mesh_change_pct"] = {"TE01delta": (te["f_GHz"] / near(te["f_GHz"], 0) - 1) * 100,
                               "below": (below[-1][0] / near(below[-1][0], below[-1][1]) - 1) * 100,
                               "above": (above[0][0] / near(above[0][0], above[0][1]) - 1) * 100}
res["A_XF"] = {"summary": summ, "modes": {h: {str(m): v for m, v in A[h].items()} for h in A}}
log("A summary", json.dumps({k: v for k, v in summ.items() if k != "all_modes_5_to_14_GHz"}))

# variants: which features move the neighbours (h = 0.07 mm)
hv = 0.1 if QUICK else 0.07
V = {}
cases = {"as drawn (uniaxial rods, counterbores, holes)": {},
         "memo study-8 model (isotropic rods, closed plates)": dict(sap_par=9.394, closed=True),
         "isotropic rods, counterbores and holes": dict(sap_par=9.394),
         "uniaxial rods, closed plates": dict(closed=True),
         "polycrystalline diamond rods (5.7), as drawn": dict(rod_eps=5.7, sap_par=5.7)}
for lab, kw in cases.items():
    V[lab] = {str(m): [round(x["f_GHz"], 4) for x in v if x["f_GHz"] < 13.5] for m, v in scan(*xf_full(**kw), hv, (0, 1, 2), 5.0, 5).items()}
# ring height after lapping (3.84 and 4.17 mm), permittivity of the lot chosen so that the working mode stays at 9.800 GHz
for hl_ in (1.92, 2.085):
    e = retune_eps(0.1, half_l=hl_)
    V[f"ring height {2 * hl_:.2f} mm, eps {e:.2f} (retuned to 9.8 GHz)"] = {
        str(m): [round(x["f_GHz"], 4) for x in v if x["f_GHz"] < 13.5] for m, v in scan(*xf_full(half_l=hl_, eps_ring=e), hv, (0, 1, 2), 5.0, 5).items()}
res["A_XF_variants"] = V

# ------------------------------------------------------------------ B. Long 2025 annulus
hl = (0.4,) if QUICK else (0.25, 0.125)
blk = [vfd.Block("ptfe", 0.0, 5.06, 0.0, 2.0, 2.05), vfd.Block("ring", 1.525, 5.06, 2.0, 16.52, 318.0)]
B = {}
for h in hl:
    B[str(h)] = scan(20.0, 0.0, 35.0, blk, h, (0, 1, 2), 1.0, 8)
fin = B[str(hl[-1])]
te = max((x for x in fin[0] if 1.40 < x["f_GHz"] < 1.52), key=lambda x: x["share_Ephi"])
oth = sorted([(x["f_GHz"], m) for m in fin for x in fin[m] if x is not te])
res["B_Long2025_tall_annulus"] = {"TE01delta_GHz": te["f_GHz"],
                                  "nearest_other_modes": [{"f_GHz": f, "m": m, "offset_MHz": (f - te["f_GHz"]) * 1e3}
                                                          for f, m in sorted(oth, key=lambda t: abs(t[0] - te["f_GHz"]))[:4]],
                                  "memo": "hybrid m = 1 at +13.5 MHz", "modes": {h: {str(m): v for m, v in B[h].items()} for h in B}}
log("B", res["B_Long2025_tall_annulus"]["TE01delta_GHz"], res["B_Long2025_tall_annulus"]["nearest_other_modes"])

# ------------------------------------------------------------------ C. squat annulus 11.49 x 3.05 x 8.0 in 24 x 20
blk = [vfd.Block("ring", 1.525, 11.49 / 2, -4.0, 4.0, 316.3)]
Cc = {}
for h in hl:
    Cc[str(h)] = scan(12.0, -10.0, 10.0, blk, h / 1.25, (0, 1, 2), 1.0, 8)
fin = Cc[str(hl[-1])]
te = max((x for x in fin[0] if 1.40 < x["f_GHz"] < 1.55), key=lambda x: x["share_Ephi"])
oth = sorted([(x["f_GHz"], m) for m in fin for x in fin[m] if x is not te])
res["C_squat_annulus"] = {"TE01delta_GHz": te["f_GHz"],
                          "nearest_other_modes": [{"f_GHz": f, "m": m, "offset_MHz": (f - te["f_GHz"]) * 1e3}
                                                  for f, m in sorted(oth, key=lambda t: abs(t[0] - te["f_GHz"]))[:4]],
                          "memo": "nearest mode about +260 MHz", "modes": {h: {str(m): v for m, v in Cc[h].items()} for h in Cc}}
log("C", res["C_squat_annulus"]["TE01delta_GHz"], res["C_squat_annulus"]["nearest_other_modes"])

# ------------------------------------------------------------------ figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(8.5, 3.8))
labs = list(V)
for i, lab in enumerate(labs):
    for m, mk in (("0", "s"), ("1", "o"), ("2", "^")):
        fs_ = V[lab].get(m, [])
        ax.plot(fs_, [i] * len(fs_), mk, color=f"C{m}", ms=7)
ax.axvline(9.8, color="k", lw=1.0)
ax.axvspan(8.8, 10.8, color="0.9", zorder=0)
ax.set_yticks(range(len(labs)))
ax.set_yticklabels(labs, fontsize=7)
ax.invert_yaxis()
for m, mk in (("0", "s"), ("1", "o"), ("2", "^")):
    ax.plot([], [], mk, color=f"C{m}", label=f"m = {m}")
ax.set_xlabel("frequency (GHz); grey band: 9.8 GHz +- 1.0 GHz (RES-20)")
ax.set_title("Modes of XF below 13.5 GHz for model variants (verifier's solver)", fontsize=9)
ax.legend(fontsize=7, loc="lower right")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(HERE / "fig_modes_variants.png", dpi=130)
plt.close(fig)

res["runtime_s"] = time.time() - t0
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done", res["runtime_s"])
