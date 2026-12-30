"""s4b - recovery between repetitions: is "1 - exp(-(TR - train) / T1), starting from zero" right?

The SNR calculator of the basis (and s4_snr) multiplies the signal of one train by 1 - exp(-(TR - n TE) / T1), i.e.
it assumes that the echo train leaves no longitudinal magnetisation in the slice.  Here four repetitions of the
train of the basis are simulated one after the other for the window of the basis (own Bloch Monte Carlo, pulses
rounded by the matched tank, T1, T2, diffusion): the longitudinal magnetisation of every walker at the end of a train
recovers with T1 during the wait and is the starting value of the next train; transverse magnetisation is gone after
the wait (T2 39 ms against 380 to 430 ms).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s4b_recovery/run.py   (about 40 s, 2 threads)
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
C = S.C1["8x8x1"]
rows = []
for i, d in enumerate(sv.DEPTHS_MM):
    st = S.Station("8x8x1", i, n_log2=15)
    f0, q, t180, te, n_e, tr = C["f0"][i], C["Q"][i], C["t180"][i], C["te"][i], C["n_echo"][i], C["tr"][i]
    case = S.Case(st, t180, q, f0)
    h = 0.5 * C["t_acq"][i]
    sel = case.select("tank", h, "extended")
    tpl = case.template("tank", te)[sel]
    nrm = float(np.sum(np.abs(tpl) ** 2))
    t1 = sv.tissue_t1("muscle", f0)
    t2, dd = sv.TISSUE["muscle"]["t2"], sv.TISSUE["muscle"]["d"]
    wait = tr - n_e * te
    mz = np.ones(st.n)
    amps, mz_end_weighted = [], []
    for rep in range(4):
        fin = {}
        sig = sv.cpmg_train(st.dw, st.s, st.w, *case.pulses("tank"), te, n_e, case.tt[sel], t1=t1, t2=t2, d_freq=st.dfreq(dd),
                            rng=np.random.default_rng(100 + rep), mz0=mz, final=fin, **st.bins())
        a = np.real(sig @ np.conj(tpl)) / nrm
        amps.append(a)
        if rep == 0:
            # weight of a walker in the echo signal: its locked in-phase magnetisation without relaxation
            _, kept = sv.cpmg_train(st.dw, st.s, st.w, *case.pulses("tank"), te, 20, [0.0], keep=set(range(10, 20)))
            wgt = np.clip(-(sum(kept.values()) / 10).imag, 0.0, None) * st.w
        mz_end_weighted.append(float(np.sum(wgt * fin["m"][:, 2]) / np.sum(wgt)))
        mz = 1.0 + (fin["m"][:, 2] - 1.0) * math.exp(-wait / t1)
    ref = float(np.sum(amps[0] ** 2))
    rec_sim = [float(np.sum(a * amps[0]) / ref) for a in amps]
    rec_formula = 1 - math.exp(-wait / t1)
    rows.append(dict(depth_mm=d, wait_ms=wait * 1e3, t1_ms=t1 * 1e3, recovery_assumed=rec_formula, recovery_simulated_repetitions_2_to_4=rec_sim[1:],
                     simulated_over_assumed=rec_sim[3] / rec_formula, signal_weighted_mz_at_end_of_train=mz_end_weighted))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
sv.dump(os.path.join(HERE, "results.json"), {"script": "studies/design_basis/_verify_basis_signal/s4b_recovery/run.py", "stations": rows,
                                             "runtime_s": time.time() - t0})
