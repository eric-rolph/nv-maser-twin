"""s5 - echo-train decay of muscle and free fluid in the static gradient: contrast claims of the basis.

Claims checked (DESIGN_BASIS 2.1, 8.1, 8.2, REQ-SEQ-003, REQ-SEQ-008):
  train decay time muscle / free fluid 41 / 169, 40 / 138, 39 / 123, 39 / 109 ms at 5 / 10 / 15 / 20 mm, ratio
  4.1 / 3.5 / 3.1 / 2.8 (8 cubes along B0); 2.8 / 2.4 / 2.2 / 2.0 (7 along); 1.9 / 1.7 / 1.6 / 1.6 (6 along);
  "fluid against muscle is separable while gradient x echo spacing is below 0.76 mT s/m".
The basis uses one formula:  rate = (1 - w) / T2 + w / T1 + 1.3 (gamma G TE)^2 D / 12.

Method (own code): Monte Carlo Bloch-Torrey simulation of the CPMG train of the basis.  Walkers are the spins of the
15 mm x 2 mm window in the 3D fields (offset and B1 scale per walker); between pulses each walker diffuses freely along
the local gradient (end point and phase integral of every interval drawn from their exact joint Gaussian law); pulses
are finite (rectangular, or rounded by the matched tank) and act at the walker's current offset; T1 and T2 act all the
time.  The echo amplitude is the projection of each echo on the asymptotic echo shape inside the acquisition window.
"Train decay time" = weighted least-squares slope of ln(amplitude) over the train of the basis (echo 4 to last).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s5_contrast/run.py   (about 4 min, 2 threads)
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
import sv
import stations as S

t0 = time.time()
FS = 2e6
res = {"script": "studies/design_basis/_verify_basis_signal/s5_contrast/run.py",
       "tissues": sv.TISSUE, "note": "tissue constants are those of the imaging memo (E there); they are inputs, not verified here"}


def fit_rate(amp, te, first=3):
    """Weighted least-squares decay rate (1/s) of amplitudes amp[k] at times (k + 1) te, from echo index `first`."""
    k = np.arange(len(amp))[first:]
    a = np.maximum(amp[first:], 1e-12)
    t = (k + 1) * te
    w = a * a
    sw, st_, sy = w.sum(), (w * t).sum(), (w * np.log(a)).sum()
    return float(-((w * t * np.log(a)).sum() - st_ * sy / sw) / ((w * t * t).sum() - st_ * st_ / sw))


def run_station(cassette, i, tank=True, rect=True, long_fluid=True, n_log2=15, te_override=None, n_override=None):
    c = S.C1[cassette]
    st = S.Station(cassette, i, n_log2=n_log2)
    f0, q = c["f0"][i], c["Q"][i]
    t180, tacq = c["t180"][i], c["t_acq"][i]
    te = te_override or c["te"][i]
    n_e = n_override or c["n_echo"][i]
    tau_l = q / (2 * math.pi * f0)
    out = dict(cassette=cassette, depth_mm=sv.DEPTHS_MM[i], te_us=te * 1e6, n_echo=n_e, grad_axis_T_per_m=abs(st.grad),
               g_te_mT_s_per_m=abs(st.grad) * te * 1e3, grad_window_min_max=[float(st.g_local.min()), float(st.g_local.max())])
    kinds = []
    if rect:
        kinds.append(("rect", st.pulses(t180), (-0.5 * tacq, 0.5 * tacq)))
    if tank:
        kinds.append(("tank", st.pulses(t180, tau_l, n_burst=40, n_tail=40), (-0.5 * tacq, 0.5 * tacq + 2 * tau_l)))
    for kind, (p90, p180), win in kinds:
        tt = np.arange(int(round(win[0] * FS)), int(round(win[1] * FS)) + 1) / FS
        tpl = S.template(st, p90, p180, te, tt)
        nrm = float(np.sum(np.abs(tpl) ** 2))
        o = {}
        for tissue in ("muscle", "fluid"):
            t1 = sv.tissue_t1(tissue, f0)
            t2, dd = sv.TISSUE[tissue]["t2"], sv.TISSUE[tissue]["d"]
            n_run = n_e * (2 if (tissue == "fluid" and long_fluid) else 1)
            common = dict(t1=t1, t2=t2, **st.bins())
            sig_r = sv.cpmg_train(st.dw, st.s, st.w, p90, p180, te, n_run, tt, **common)
            a_r = np.real(sig_r @ np.conj(tpl)) / nrm
            rng = np.random.default_rng(1000 + 10 * i + (0 if tissue == "muscle" else 1))
            sig_d = sv.cpmg_train(st.dw, st.s, st.w, p90, p180, te, n_run, tt, d_freq=st.dfreq(dd), rng=rng, **common)
            a_d = np.real(sig_d @ np.conj(tpl)) / nrm
            r_rel = fit_rate(a_r[:n_e], te)
            r_tot = fit_rate(a_d[:n_e], te)
            direct = (sv.GAMMA * abs(st.grad) * te) ** 2 * dd / 12.0
            ratio_d = a_d / np.maximum(a_r, 1e-12)                      # attenuation by diffusion alone
            early = fit_rate(ratio_d[:max(8, n_e // 6)], te, first=1) / direct
            late = fit_rate(ratio_d[:n_e], te, first=n_e // 2) / direct
            w_mix = (1 / t2 - r_rel) / (1 / t2 - 1 / t1)
            o[tissue] = dict(t1_s=t1, t2_s=t2, d_m2_s=dd, rate_relaxation_only_per_s=r_rel, rate_total_per_s=r_tot,
                             decay_time_ms=1e3 / r_tot, relaxation_mixing_w=w_mix, direct_echo_diffusion_rate_per_s=direct,
                             eta_whole_train=(r_tot - r_rel) / direct, eta_first_sixth=early, eta_second_half=late,
                             first_echo=float(a_d[0]), second_echo=float(a_d[1]), third_echo=float(a_d[2]),
                             sum_a2_over_train=float(np.sum(a_d[:n_e] ** 2)),
                             sum_a2_formula_of_the_basis=None, amplitudes_every_8th=a_d[:n_e:8].round(5).tolist())
            if n_run > n_e:
                o[tissue]["decay_time_long_train_ms"] = 1e3 / fit_rate(a_d, te)
                o[tissue]["eta_long_train"] = (fit_rate(a_d, te) - fit_rate(a_r, te)) / direct
        o["fluid_over_muscle"] = o["fluid"]["decay_time_ms"] / o["muscle"]["decay_time_ms"]
        long_ms = o["fluid"].get("decay_time_long_train_ms")            # only where the train of twice the length was run
        o["fluid_long_train_over_muscle"] = None if long_ms is None else long_ms / o["muscle"]["decay_time_ms"]
        out[kind] = o
    if te_override is None:
        out["basis"] = dict(decay_muscle_ms=c["t_decay_muscle_ms"][i], decay_fluid_ms=c["t_decay_fluid_ms"][i], fluid_over_muscle=c["fluid_over_muscle"][i])
    return out


rows = []
for cassette, kw in (("8x8x1", dict(tank=True, rect=True)), ("7x8x1", dict(tank=True, rect=True, long_fluid=False)), ("6x8x1", dict(tank=True, rect=True, long_fluid=False))):
    for i in range(4):
        r = run_station(cassette, i, **kw)
        rows.append(r)
        msg = [cassette, r["depth_mm"], "G.TE %.3f" % r["g_te_mT_s_per_m"]]
        for kind in ("rect", "tank"):
            if kind in r:
                o = r[kind]
                msg.append("%s: muscle %.1f ms (w %.3f, eta %.2f)  fluid %.1f ms (eta %.2f; long %.1f)  ratio %.2f" % (
                    kind, o["muscle"]["decay_time_ms"], o["muscle"]["relaxation_mixing_w"], o["muscle"]["eta_whole_train"], o["fluid"]["decay_time_ms"],
                    o["fluid"]["eta_whole_train"], o["fluid"].get("decay_time_long_train_ms", float("nan")), o["fluid_over_muscle"]))
        msg.append("basis %.1f / %.1f ratio %.2f" % (r["basis"]["decay_muscle_ms"], r["basis"]["decay_fluid_ms"], r["basis"]["fluid_over_muscle"]))
        print(*msg, "t=%.0fs" % (time.time() - t0), flush=True)
res["stations"] = rows

# ---------------------------------------------------------------- where does the ratio fall to 2?  (10 mm station, 8 along)
scan = []
c = S.C1["8x8x1"]
for gte in (0.60, 0.70, 0.76, 0.84, 0.92, 1.00, 1.10):
    te = gte * 1e-3 / abs(c["grad"][1])
    n_e = int(round(0.060 / te))
    r = run_station("8x8x1", 1, tank=True, rect=True, long_fluid=False, te_override=te, n_override=n_e)
    t1m, t1f = sv.tissue_t1("muscle", c["f0"][1]), sv.tissue_t1("fluid", c["f0"][1])
    w = 0.17
    form = lambda t1, t2, dd: (1 - w) / t2 + w / t1 + S.ETA_BASIS * (sv.GAMMA * c["grad"][1] * te) ** 2 * dd / 12
    scan.append(dict(g_te_mT_s_per_m=gte, te_us=te * 1e6, ratio_rect=r["rect"]["fluid_over_muscle"], ratio_tank=r["tank"]["fluid_over_muscle"],
                     ratio_formula_of_the_basis=form(t1m, 0.039, 1.5e-9) / form(t1f, 0.5, 2.7e-9),
                     muscle_ms_tank=r["tank"]["muscle"]["decay_time_ms"], fluid_ms_tank=r["tank"]["fluid"]["decay_time_ms"]))
    print("SCAN", {k: round(v, 3) for k, v in scan[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
g = np.array([s_["g_te_mT_s_per_m"] for s_ in scan])
for key in ("ratio_rect", "ratio_tank", "ratio_formula_of_the_basis"):
    y = np.array([s_[key] for s_ in scan])
    res[f"g_te_where_{key}_is_2_mT_s_per_m"] = float(np.interp(2.0, y[::-1], g[::-1])) if y.min() < 2 < y.max() else None
res["ratio_against_g_te_10mm"] = scan
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
print({k: v for k, v in res.items() if k.startswith("g_te_where")})
print("done %.0f s" % res["runtime_s"])
