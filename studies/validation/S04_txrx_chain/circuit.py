"""Small circuit simulator for the front-end of the imaging head (validation studies S04 and S11).

What it does
  * transient analysis by modified nodal analysis with the trapezoidal rule (the default method of
    SPICE), Newton iteration on the non-linear devices only: the linear part of the network is
    factored once per time step size, the non-linear devices appear as "ports" (controlling voltages
    in, currents and charges out), so each Newton step solves a system as small as the number of
    controlling voltages;
  * devices: R (also switched in time), C, L, independent voltage sources (dc, gated sine burst,
    piecewise linear), junction diodes with the SPICE equations (Shockley current, series
    resistance, depletion charge, transit-time charge, GMIN), n-channel JFETs with the SPICE level 1
    (Shichman-Hodges) equations and two gate junctions, current-controlled current sources, and
    voltage-controlled voltage sources with a tanh limit;
  * once every non-linear device is inside its linear range and all sources are constant, the rest of
    the run is propagated with the linearised step matrix (same time step, same rule), which is exact
    for the linearised network and many times faster;
  * small-signal analysis at the dc operating point: ac transfer, noise by the adjoint method with
    thermal, shot, channel and induced-gate sources, poles of the linearised network;
  * export of the same circuit as an ngspice netlist (same device equations and parameters).

Sign conventions: a branch current of L, V and E/B elements flows from node a through the element to
node b (the SPICE convention for voltage sources).  Node "0" is ground.

The solver is checked in run.py against closed forms (ring-down 2L/R, matched network, Shockley
clipper, storage time of a diode, 4kT Re Z) and against ngspice (ngspice_check.py).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg, signal

KB = 1.380649e-23
QE = 1.602176634e-19
TNOM = 300.15                       # K, the default nominal temperature of SPICE (27 C)
VT = KB * TNOM / QE
GMIN = 1.0e-12                      # S across every junction, as in SPICE


class Circuit:
    def __init__(self, title: str = "circuit"):
        self.title = title
        self.nodes: dict[str, int] = {"0": -1}
        self.res, self.cap, self.ind, self.vsrc, self.dio, self.jfet, self.cccs, self.vcvs = [], [], [], [], [], [], [], []
        self.models: dict[str, dict] = {}
        self._compiled = None

    # ------------------------------------------------------------------ building
    def n(self, name) -> int:
        name = str(name)
        if name not in self.nodes:
            self.nodes[name] = len(self.nodes) - 1
        return self.nodes[name]

    def R(self, name, a, b, value, temp=300.0, group="other", sched=None):
        """Resistor.  temp: noise temperature in K (None: noiseless).  sched: [(time, value), ...] steps."""
        self.res.append(dict(name=name, a=self.n(a), b=self.n(b), na=str(a), nb=str(b), value=float(value), temp=temp, group=group,
                             sched=[(float(t), float(v)) for t, v in (sched or [])]))

    def C(self, name, a, b, value):
        self.cap.append(dict(name=name, a=self.n(a), b=self.n(b), na=str(a), nb=str(b), value=float(value)))

    def L(self, name, a, b, value):
        self.ind.append(dict(name=name, a=self.n(a), b=self.n(b), na=str(a), nb=str(b), value=float(value)))

    def V(self, name, a, b, dc=0.0, burst=None, pwl=None):
        """Voltage source.  burst: dict(amp, freq, phase, t_on, t_off[, edge]) or a list of them; pwl: [(t, v), ...].

        edge (s, default 0): the amplitude of the burst rises linearly from t_on to t_on + edge and falls
        linearly from t_off to t_off + edge, so the area of the envelope is that of the rectangle.
        """
        if isinstance(burst, dict):
            burst = [burst]
        self.vsrc.append(dict(name=name, a=self.n(a), b=self.n(b), na=str(a), nb=str(b), dc=float(dc), burst=burst, pwl=pwl))

    def model(self, name, kind, **par):
        self.models[name] = dict(kind=kind, **par)

    def D(self, name, a, k, model, area=1.0, group="diode"):
        self.dio.append(dict(name=name, a=self.n(a), k=self.n(k), na=str(a), nk=str(k), model=model, area=float(area), group=group))

    def J(self, name, d, g, s, model, area=1.0, group="jfet"):
        self.jfet.append(dict(name=name, d=self.n(d), g=self.n(g), s=self.n(s), nd=str(d), ng=str(g), ns=str(s), model=model, area=float(area),
                              group=group))

    def F(self, name, a, b, vname, gain):
        """Current-controlled current source: gain x (current of the voltage source vname) flows from a to b."""
        self.cccs.append(dict(name=name, a=self.n(a), b=self.n(b), na=str(a), nb=str(b), vname=vname, gain=float(gain)))

    def E(self, name, p, m, cp, cm, gain, vsat=None, en=0.0, group="amplifier"):
        """Voltage-controlled voltage source v(p, m) = vsat tanh(gain v(cp, cm) / vsat); vsat None: linear.

        en: input voltage noise density (V/rtHz) of the amplifier it stands for (used by the noise analysis).
        """
        self.vcvs.append(dict(name=name, p=self.n(p), m=self.n(m), cp=self.n(cp), cm=self.n(cm), np=str(p), nm=str(m), ncp=str(cp), ncm=str(cm),
                              gain=float(gain), vsat=vsat, en=float(en), group=group))

    # ------------------------------------------------------------------ compiling
    def compile(self):
        nn = len(self.nodes) - 1
        # internal nodes for the series resistance of the diodes
        extra = []
        for d in self.dio:
            mdl = self.models[d["model"]]
            if mdl.get("RS", 0.0) > 0:
                d["ai"] = nn + len(extra)
                extra.append(d)
            else:
                d["ai"] = d["a"]
        nn += len(extra)
        nb = len(self.ind) + len(self.vsrc) + len(self.vcvs)
        n = nn + nb
        G = np.zeros((n, n))
        Cm = np.zeros((n, n))
        row = nn
        for e in self.ind:
            e["row"] = row
            row += 1
        for e in self.vsrc:
            e["row"] = row
            row += 1
        for e in self.vcvs:
            e["row"] = row
            row += 1

        def stamp_g(a, b, g):
            if a >= 0:
                G[a, a] += g
            if b >= 0:
                G[b, b] += g
            if a >= 0 and b >= 0:
                G[a, b] -= g
                G[b, a] -= g

        def stamp_branch(a, b, r):
            if a >= 0:
                G[a, r] += 1.0
                G[r, a] += 1.0
            if b >= 0:
                G[b, r] -= 1.0
                G[r, b] -= 1.0

        for e in self.res:
            stamp_g(e["a"], e["b"], 1.0 / e["value"])
        for d in extra:
            mdl = self.models[d["model"]]
            stamp_g(d["a"], d["ai"], d["area"] / mdl["RS"])
        for e in self.cap:
            a, b, c = e["a"], e["b"], e["value"]
            if a >= 0:
                Cm[a, a] += c
            if b >= 0:
                Cm[b, b] += c
            if a >= 0 and b >= 0:
                Cm[a, b] -= c
                Cm[b, a] -= c
        for e in self.ind:
            stamp_branch(e["a"], e["b"], e["row"])
            Cm[e["row"], e["row"]] = -e["value"]
        for e in self.vsrc:
            stamp_branch(e["a"], e["b"], e["row"])
        vrow = {e["name"]: e["row"] for e in self.vsrc}
        for e in self.cccs:
            r = vrow[e["vname"]]
            if e["a"] >= 0:
                G[e["a"], r] += e["gain"]
            if e["b"] >= 0:
                G[e["b"], r] -= e["gain"]
        for e in self.vcvs:
            stamp_branch(e["p"], e["m"], e["row"])
            if e["vsat"] is None:                          # linear: v_p - v_m - gain (v_cp - v_cm) = 0
                if e["cp"] >= 0:
                    G[e["row"], e["cp"]] -= e["gain"]
                if e["cm"] >= 0:
                    G[e["row"], e["cm"]] += e["gain"]

        # non-linear ports: junctions first, then JFET channels (two inputs, one output), then tanh sources
        def vec(a, b):
            v = np.zeros(n)
            if a >= 0:
                v[a] += 1.0
            if b >= 0:
                v[b] -= 1.0
            return v

        junc = []
        for d in self.dio:
            mdl = self.models[d["model"]]
            ar = d["area"]
            junc.append(dict(a=d["ai"], k=d["k"], IS=mdl["IS"] * ar, nvt=mdl.get("N", 1.0) * VT, TT=mdl.get("TT", 0.0),
                             CJ0=mdl.get("CJO", 0.0) * ar, VJ=mdl.get("VJ", 1.0), M=mdl.get("M", 0.5), FC=mdl.get("FC", 0.5), name=d["name"],
                             group=d["group"]))
        for j in self.jfet:
            mdl = self.models[j["model"]]
            for other, tag in ((j["s"], "gs"), (j["d"], "gd")):
                junc.append(dict(a=j["g"], k=other, IS=mdl.get("IS", 1e-14) * j["area"], nvt=VT, TT=0.0, CJ0=0.0, VJ=1.0, M=0.5, FC=0.5,
                                 name=f"{j['name']}.{tag}", group=j["group"]))
        nj = len(junc)
        nt = [e for e in self.vcvs if e["vsat"] is not None]
        k_in = nj + 2 * len(self.jfet) + len(nt)
        k_out = nj + len(self.jfet) + len(nt)
        N_in = np.zeros((n, k_in))
        N_out = np.zeros((n, k_out))
        for i, q in enumerate(junc):
            N_in[:, i] = vec(q["a"], q["k"])
            N_out[:, i] = vec(q["a"], q["k"])
        for i, j in enumerate(self.jfet):
            N_in[:, nj + 2 * i] = vec(j["g"], j["s"])
            N_in[:, nj + 2 * i + 1] = vec(j["d"], j["s"])
            N_out[:, nj + i] = vec(j["d"], j["s"])
        for i, e in enumerate(nt):
            N_in[:, nj + 2 * len(self.jfet) + i] = vec(e["cp"], e["cm"])
            N_out[e["row"], nj + len(self.jfet) + i] = -1.0
        ja = dict(IS=np.array([q["IS"] for q in junc]), nvt=np.array([q["nvt"] for q in junc]), TT=np.array([q["TT"] for q in junc]),
                  CJ0=np.array([q["CJ0"] for q in junc]), VJ=np.array([q["VJ"] for q in junc]), M=np.array([q["M"] for q in junc]),
                  FC=np.array([q["FC"] for q in junc]))
        if nj:
            ja["vcrit"] = ja["nvt"] * np.log(ja["nvt"] / (math.sqrt(2.0) * ja["IS"]))
            ja["F1"] = ja["VJ"] / (1 - ja["M"]) * (1 - (1 - ja["FC"]) ** (1 - ja["M"]))
            ja["F2"] = (1 - ja["FC"]) ** (1 + ja["M"])
            ja["F3"] = 1 - ja["FC"] * (1 + ja["M"])
            ja["has_q"] = bool(np.any(ja["TT"] > 0) or np.any(ja["CJ0"] > 0))
        jl = [tuple(float(ja[key][i]) for key in ("IS", "nvt", "TT", "CJ0", "VJ", "M")) + (float(ja["FC"][i] * ja["VJ"][i]), float(ja["F1"][i]),
                                                                                          float(ja["F2"][i]), float(ja["F3"][i])) for i in range(nj)]
        jlim = [(float(ja["nvt"][i]), float(ja["vcrit"][i])) for i in range(nj)]
        jf = [dict(beta=self.models[j["model"]]["BETA"] * j["area"], vto=self.models[j["model"]]["VTO"],
                   lam=self.models[j["model"]].get("LAMBDA", 0.0)) for j in self.jfet]
        tn = [dict(gain=e["gain"], vsat=e["vsat"]) for e in nt]
        self._compiled = dict(n=n, nn=nn, G=G, C=Cm, N_in=N_in, N_out=N_out, junc=junc, ja=ja, nj=nj, jf=jf, tn=tn, k_in=k_in, k_out=k_out,
                              vrow=vrow, jl=jl if nj else [], jlim=jlim if nj else [])
        return self._compiled

    # ------------------------------------------------------------------ device equations
    def _phi(self, u, want_q=True):
        """Currents i, charges q and their derivatives (k_out x k_in) for the controlling voltages u."""
        c = self._compiled
        nj, jf, tn = c["nj"], c["jf"], c["tn"]
        i = np.zeros(c["k_out"])
        q = np.zeros(c["k_out"])
        di = np.zeros((c["k_out"], c["k_in"]))
        dq = np.zeros((c["k_out"], c["k_in"]))
        if nj:
            ja = c["ja"]
            uj = u[:nj]
            ex = np.exp(np.minimum(uj / ja["nvt"], 200.0))
            idio = ja["IS"] * (ex - 1.0)
            gd = ja["IS"] * ex / ja["nvt"]
            i[:nj] = idio + GMIN * uj
            idx = np.arange(nj)
            di[idx, idx] = gd + GMIN
            if want_q and ja["has_q"]:
                fcv = ja["FC"] * ja["VJ"]
                below = uj < fcv
                arg = np.where(below, 1.0 - uj / ja["VJ"], 1.0)
                sarg = arg ** (-ja["M"])
                qj_b = ja["CJ0"] * ja["VJ"] * (1.0 - arg * sarg) / (1.0 - ja["M"])
                cj_b = ja["CJ0"] * sarg
                qj_a = ja["CJ0"] * (ja["F1"] + (ja["F3"] * (uj - fcv) + ja["M"] / (2.0 * ja["VJ"]) * (uj * uj - fcv * fcv)) / ja["F2"])
                cj_a = ja["CJ0"] * (ja["F3"] + ja["M"] * uj / ja["VJ"]) / ja["F2"]
                q[:nj] = ja["TT"] * idio + np.where(below, qj_b, qj_a)
                dq[idx, idx] = ja["TT"] * gd + np.where(below, cj_b, cj_a)
        for k, p in enumerate(jf):
            vgs, vds = u[nj + 2 * k], u[nj + 2 * k + 1]
            ids, gm, gds = jfet_ids(vgs, vds, p["beta"], p["vto"], p["lam"])
            i[nj + k] = ids
            di[nj + k, nj + 2 * k] = gm
            di[nj + k, nj + 2 * k + 1] = gds
        o_in = nj + 2 * len(jf)
        o_out = nj + len(jf)
        for k, p in enumerate(tn):
            x = p["gain"] * u[o_in + k] / p["vsat"]
            th = math.tanh(x)
            i[o_out + k] = p["vsat"] * th
            di[o_out + k, o_in + k] = p["gain"] * (1.0 - th * th)
        return i, q, di, dq

    def _w(self, u, fac, S=None):
        """Currents i(u), charges q(u) and, if S is given, the matrix S d(fac q + i)/du (k_in x k_in).

        Written with plain floats: for the handful of devices of this network that is several times faster
        than array arithmetic.
        """
        c = self._compiled
        nj, jf, tn = c["nj"], c["jf"], c["tn"]
        i = [0.0] * c["k_out"]
        q = [0.0] * c["k_out"]
        jac = S is not None
        dj = [0.0] * nj
        exp = math.exp
        for k, (is_, nvt, tt, cj0, vj, m, fcv, f1, f2, f3) in enumerate(c["jl"]):
            v = u[k]
            ex = exp(v / nvt if v < 200.0 * nvt else 200.0)
            idio = is_ * (ex - 1.0)
            i[k] = idio + GMIN * v
            g = is_ * ex / nvt + GMIN
            if tt > 0.0 or cj0 > 0.0:
                if v < fcv:
                    arg = 1.0 - v / vj
                    sarg = arg ** (-m)
                    q[k] = tt * idio + cj0 * vj * (1.0 - arg * sarg) / (1.0 - m)
                    g += fac * (tt * (g - GMIN) + cj0 * sarg)
                else:
                    q[k] = tt * idio + cj0 * (f1 + (f3 * (v - fcv) + m / (2.0 * vj) * (v * v - fcv * fcv)) / f2)
                    g += fac * (tt * (g - GMIN) + cj0 * (f3 + m * v / vj) / f2)
            dj[k] = g
        SJ = None
        if jac:
            SJ = np.zeros((c["k_in"], c["k_in"]))
            if nj:
                SJ[:, :nj] = S[:, :nj] * dj
        for k, p in enumerate(jf):
            ids, gm, gds = jfet_ids(u[nj + 2 * k], u[nj + 2 * k + 1], p["beta"], p["vto"], p["lam"])
            i[nj + k] = ids
            if jac:
                SJ[:, nj + 2 * k] += S[:, nj + k] * gm
                SJ[:, nj + 2 * k + 1] += S[:, nj + k] * gds
        o_in = nj + 2 * len(jf)
        o_out = nj + len(jf)
        for k, p in enumerate(tn):
            th = math.tanh(p["gain"] * u[o_in + k] / p["vsat"])
            i[o_out + k] = p["vsat"] * th
            if jac:
                SJ[:, o_in + k] += S[:, o_out + k] * (p["gain"] * (1.0 - th * th))
        return np.array(i), np.array(q), SJ

    def _limit(self, u_new, u_old):
        """Junction-voltage limiting of SPICE (pnjlim), so that the exponentials never run away."""
        c = self._compiled
        limited = False
        out = None
        log = math.log
        for k, (vt, vcrit) in enumerate(c["jlim"]):
            vn = u_new[k]
            if vn > vcrit:
                vo = u_old[k]
                if abs(vn - vo) > 2.0 * vt:
                    if out is None:
                        out = u_new.copy()
                    if vo > 0:
                        arg = 1.0 + (vn - vo) / vt
                        out[k] = vo + vt * log(arg) if arg > 0 else vcrit
                    else:
                        out[k] = vt * log(vn / vt)
                    limited = True
        return (out if limited else u_new), limited

    # ------------------------------------------------------------------ sources and schedules
    def _b(self, t):
        c = self._compiled
        b = np.zeros(c["n"])
        for e in self.vsrc:
            b[e["row"]] = source_value(e, t)
        return b

    def _g_at(self, t):
        """Conductance matrix with the scheduled resistors at their value for time t."""
        c = self._compiled
        G = c["G"].copy()
        for e in self.res:
            if e["sched"]:
                val = e["value"]
                for ts, v in e["sched"]:
                    if t >= ts - 1e-18:
                        val = v
                dg = 1.0 / val - 1.0 / e["value"]
                a, b = e["a"], e["b"]
                if a >= 0:
                    G[a, a] += dg
                if b >= 0:
                    G[b, b] += dg
                if a >= 0 and b >= 0:
                    G[a, b] -= dg
                    G[b, a] -= dg
        return G

    def _events(self):
        ev = set()
        for e in self.res:
            for ts, _ in e["sched"]:
                ev.add(ts)
        return sorted(ev)

    def _t_sources_constant(self):
        t = 0.0
        for e in self.vsrc:
            for bst in e["burst"] or []:
                t = max(t, bst["t_off"] + bst.get("edge", 0.0))
            if e["pwl"]:
                t = max(t, e["pwl"][-1][0])
        for ts in self._events():
            t = max(t, ts)
        return t

    # ------------------------------------------------------------------ dc operating point
    def dc(self, t=0.0, x0=None):
        c = self._compiled or self.compile()
        G = self._g_at(t)
        b = self._b(t)
        x = np.zeros(c["n"]) if x0 is None else x0.copy()
        if c["k_in"] == 0:
            return linalg.solve(G, b)
        us = c["N_in"].T @ x                                  # voltages at which the devices are linearised (as in SPICE)
        for it in range(500):
            i, _, di, _ = self._phi(us, want_q=False)
            # G x + N_out [i(us) + di (N_in^T x - us)] = b
            x_new = linalg.solve(G + c["N_out"] @ di @ c["N_in"].T, b - c["N_out"] @ (i - di @ us))
            u_new, limited = self._limit(c["N_in"].T @ x_new, us)
            err = np.max(np.abs(u_new - us))
            x, us = x_new, u_new
            if not limited and err < 1e-12 * (1.0 + np.max(np.abs(us))):
                return x
        raise RuntimeError("dc operating point did not converge")

    # ------------------------------------------------------------------ transient
    def transient(self, t_end, dt, lin_after=True, v_lin=0.1, v_lin_jfet=0.1, x_lin=0.02, check_handover=0, check_node=None):
        """Trapezoidal transient from the dc operating point at t = 0.

        Returns dict(t, x, info).  With lin_after the run switches to the linearised step matrix once all
        sources are constant and every non-linear device has stayed within v_lin (junction voltages),
        v_lin_jfet (gate-source voltage of the JFETs) or x_lin (argument of the tanh sources) of the final
        operating point for 1.5 periods of the last burst.  check_handover = number of steps for which the
        non-linear run is continued next to the linear one to measure their difference (reported in info),
        on all unknowns or on the node check_node.
        """
        c = self._compiled or self.compile()
        n, N_in, N_out, Cm = c["n"], c["N_in"], c["N_out"], c["C"]
        k_in = c["k_in"]
        nsteps = int(round(t_end / dt))
        x = self.dc(0.0)
        events = self._events()
        t_const = self._t_sources_constant()
        f_last = max([bst["freq"] for e in self.vsrc for bst in (e["burst"] or [])] or [0.0])
        n_quiet_need = int(math.ceil(1.5 / (f_last * dt))) if f_last > 0 else 50
        xs = np.empty((nsteps + 1, n))
        xs[0] = x
        vrows = [e["row"] for e in self.vsrc]
        two_dt = 2.0 / dt

        def factor(Gm, G_old, be=False):
            """Step matrices: y = A x0 + B w0 + D (source values); u_lin = N_in^T y; x1 = y - P_out w1."""
            Minv = linalg.inv((Cm / dt if be else 2.0 * Cm / dt) + Gm)
            P_out = Minv @ N_out
            A = Minv @ (Cm / dt) if be else Minv @ (2.0 * Cm / dt - G_old)
            return dict(A=A, P_out=P_out, S=N_in.T @ P_out, D=Minv[:, vrows], NA=N_in.T @ A, ND=N_in.T @ Minv[:, vrows], Minv=Minv)

        G = self._g_at(0.0)
        F = factor(G, G)
        bv0 = np.array([source_value(e, 0.0) for e in self.vsrc])
        u0 = N_in.T @ x
        if k_in:
            i0, q0, _ = self._w(u0, two_dt)
        else:
            i0 = q0 = np.zeros(0)
        u_dc = x_dc = None                                   # operating point of the final network, found when the sources are constant
        nj, njf = c["nj"], len(c["jf"])
        lin_tol = np.full(k_in, v_lin)
        for k in range(njf):
            lin_tol[nj - 2 * njf + 2 * k: nj - 2 * njf + 2 * k + 2] = np.inf    # gate junctions: covered by the gate-source test below
            lin_tol[nj + 2 * k] = v_lin_jfet
            lin_tol[nj + 2 * k + 1] = np.inf                 # drain-source voltage
        for k, p in enumerate(c["tn"]):
            lin_tol[nj + 2 * njf + k] = x_lin * p["vsat"] / abs(p["gain"])
        eye = np.eye(k_in)
        u_prev = u0.copy()
        quiet = 0
        info = dict(newton_iterations=0, steps_nonlinear=0, steps_linear=0, t_handover=None, handover_max_rel_dev=None)
        ev_i = 0
        step = 0

        def advance(x, u0, u_prev, i0, q0, bv0, bv1, Fm, fac, be, predict=True):
            w0 = q0 * fac if be else fac * q0 - i0
            bs = bv1 if be else bv0 + bv1
            y = Fm["A"] @ x + Fm["D"] @ bs
            if not k_in:
                return y, u0, i0, q0, 0
            y += Fm["P_out"] @ w0
            Sm = Fm["S"]
            u_lin = Fm["NA"] @ x + Fm["ND"] @ bs + Sm @ w0
            u = 2.0 * u0 - u_prev if predict else u0.copy()  # predictor: linear extrapolation
            u, _ = self._limit(u, u0)
            for it in range(300):
                i1, q1, SJ = self._w(u, fac, Sm)
                du = np.linalg.solve(eye + SJ, u_lin - u - Sm @ (fac * q1 + i1))
                u_new, limited = self._limit(u + du, u)
                done = (not limited) and np.max(np.abs(du)) < 1e-6 * np.max(np.abs(u_new)) + 1e-9
                u = u_new
                if done:
                    break
            else:
                raise RuntimeError("Newton did not converge")
            i1, q1, _ = self._w(u, fac)
            return y - Fm["P_out"] @ (fac * q1 + i1), u, i1, q1, it + 1

        while step < nsteps:
            t1 = (step + 1) * dt
            bv1 = np.array([source_value(e, t1) for e in self.vsrc])
            if ev_i < len(events) and t1 >= events[ev_i] - 1e-15:
                while ev_i < len(events) and t1 >= events[ev_i] - 1e-15:
                    ev_i += 1
                G_new = self._g_at(t1)
                Fb = factor(G_new, G, be=True)               # one backward-Euler step across a switching event
                x, u1, i0, q0, nit = advance(x, u0, u_prev, i0, q0, bv0, bv1, Fb, 1.0 / dt, True, predict=False)
                G = G_new
                F = factor(G, G)
            else:
                x, u1, i0, q0, nit = advance(x, u0, u_prev, i0, q0, bv0, bv1, F, two_dt, False, predict=step > 0)
            u_prev, u0 = u0, u1
            info["newton_iterations"] += nit
            bv0 = bv1
            step += 1
            info["steps_nonlinear"] += 1
            xs[step] = x
            if lin_after and k_in and t1 > t_const and ev_i >= len(events):
                if u_dc is None:
                    x_dc = self.dc(t_end)
                    u_dc = N_in.T @ x_dc
                quiet = quiet + 1 if np.all(np.abs(u0 - u_dc) < lin_tol) else 0
                if quiet >= n_quiet_need:
                    break
        if step < nsteps:
            # linearised continuation: (2C'/dt + G') dx1 = (2C'/dt - G') dx0 around the operating point of the final network
            Gs, Cs = self.small_signal(x_dc, t=t_end)
            P = linalg.solve(2.0 * Cs / dt + Gs, 2.0 * Cs / dt - Gs)
            info["t_handover"] = step * dt
            dx = x - x_dc
            if check_handover:
                xa, ua, up, ia, qa, dxa = x.copy(), u0.copy(), u_prev.copy(), i0.copy(), q0.copy(), dx.copy()
                sel = slice(None) if check_node is None else self.nodes[check_node]
                dev = ref = 0.0
                for _ in range(int(check_handover)):
                    xa, un, ia, qa, _ = advance(xa, ua, up, ia, qa, bv0, bv0, F, two_dt, False)
                    up, ua = ua, un
                    dxa = P @ dxa
                    dev = max(dev, float(np.max(np.abs(((xa - x_dc) - dxa)[sel]))))
                    ref = max(ref, float(np.max(np.abs(dxa[sel]))))
                info["handover_max_rel_dev"] = dev / ref if ref > 0 else 0.0
            while step < nsteps:
                dx = P @ dx
                step += 1
                info["steps_linear"] += 1
                xs[step] = x_dc + dx
        return dict(t=np.arange(nsteps + 1) * dt, x=xs, info=info)

    # ------------------------------------------------------------------ small signal
    def small_signal(self, x_dc=None, t=0.0):
        """Conductance and capacitance matrices of the network linearised at the operating point."""
        c = self._compiled or self.compile()
        if x_dc is None:
            x_dc = self.dc(t)
        G = self._g_at(t)
        Cm = c["C"].copy()
        if c["k_in"]:
            _, _, di, dq = self._phi(c["N_in"].T @ x_dc)
            G = G + c["N_out"] @ di @ c["N_in"].T
            Cm = Cm + c["N_out"] @ dq @ c["N_in"].T
        return G, Cm

    def ac(self, freqs, source, x_dc=None, t=0.0):
        """Response of all unknowns to a unit amplitude on the voltage source `source` (complex, per frequency)."""
        c = self._compiled or self.compile()
        G, Cm = self.small_signal(x_dc, t)
        rhs = np.zeros(c["n"], complex)
        rhs[c["vrow"][source]] = 1.0
        return np.array([linalg.solve(G + 2j * math.pi * f * Cm, rhs) for f in np.atleast_1d(freqs)])

    def poles(self, x_dc=None, t=0.0):
        """Natural frequencies s (rad/s) of the linearised network."""
        G, Cm = self.small_signal(x_dc, t)
        w = linalg.eigvals(-G, Cm)
        return w[np.isfinite(w)]

    def noise_sources(self, x_dc, freq, t=0.0, jfet_noise=None):
        """List of (a, b, S_i [A^2/Hz], name, group): current-noise sources between nodes a and b at the operating point.

        jfet_noise: dict model -> dict(en=V/rtHz per device at the bias, or gamma; induced=True) for the channel noise.
        """
        src = []
        for e in self.res:
            if e["temp"] is None:
                continue
            val = e["value"]
            for ts, v in e["sched"]:
                if t >= ts - 1e-18:
                    val = v
            src.append((e["a"], e["b"], 4 * KB * e["temp"] / val, e["name"], e["group"]))
        for d in self.dio:
            mdl = self.models[d["model"]]
            if mdl.get("RS", 0.0) > 0:
                src.append((d["a"], d["ai"], 4 * KB * TNOM * d["area"] / mdl["RS"], d["name"] + ".rs", d["group"]))
            v = (x_dc[d["ai"]] if d["ai"] >= 0 else 0.0) - (x_dc[d["k"]] if d["k"] >= 0 else 0.0)
            is_, nvt = mdl["IS"] * d["area"], mdl.get("N", 1.0) * VT
            idc = is_ * (math.exp(min(v / nvt, 200.0)) - 1.0)
            # shot noise of forward and reverse currents; at zero bias this is 4kT x (zero-bias conductance) x n
            src.append((d["ai"], d["k"], 2 * QE * (abs(idc) + 2 * is_), d["name"], d["group"]))
        for j in self.jfet:
            mdl = self.models[j["model"]]
            vg = x_dc[j["g"]] if j["g"] >= 0 else 0.0
            vs = x_dc[j["s"]] if j["s"] >= 0 else 0.0
            vd = x_dc[j["d"]] if j["d"] >= 0 else 0.0
            ids, gm, gds = jfet_ids(vg - vs, vd - vs, mdl["BETA"] * j["area"], mdl["VTO"], mdl.get("LAMBDA", 0.0))
            jn = (jfet_noise or {}).get(j["model"], {})
            if "en" in jn:                                   # data-sheet voltage noise of one device at this bias
                gamma = jn["en"] ** 2 * (gm / j["area"]) / (4 * KB * TNOM)
            else:
                gamma = jn.get("gamma", 2.0 / 3.0)
            src.append((j["d"], j["s"], 4 * KB * TNOM * gamma * gm, j["name"] + ".channel", j["group"]))
            cgs = jn.get("cgs", 0.0) * j["area"]
            if jn.get("induced", False) and gm > 0 and cgs > 0:
                src.append((j["g"], j["s"], 4 * KB * TNOM * (4.0 / 3.0) * (2 * math.pi * freq * cgs) ** 2 / (5.0 * gm), j["name"] + ".induced_gate",
                            j["group"]))
            ig = mdl.get("IS", 1e-14) * j["area"]
            src.append((j["g"], j["s"], 2 * QE * 2 * ig, j["name"] + ".gate_leak", j["group"]))
        return src

    def noise(self, freqs, out, x_dc=None, t=0.0, jfet_noise=None):
        """Noise voltage density at node `out` and its split by source.

        Returns dict(S=total V^2/Hz per frequency, by_name={name: array}, by_group={group: array}).
        """
        c = self._compiled or self.compile()
        if x_dc is None:
            x_dc = self.dc(t)
        G, Cm = self.small_signal(x_dc, t)
        freqs = np.atleast_1d(freqs)
        e_out = np.zeros(c["n"], complex)
        e_out[self.nodes[out]] = 1.0
        by_name: dict[str, np.ndarray] = {}
        by_group: dict[str, np.ndarray] = {}
        tot = np.zeros(len(freqs))
        for k, f in enumerate(freqs):
            y = linalg.solve((G + 2j * math.pi * f * Cm).T, e_out)      # adjoint: transfer impedance from every node pair to `out`
            for a, b, s, name, group in self.noise_sources(x_dc, f, t, jfet_noise):
                z = (y[a] if a >= 0 else 0.0) - (y[b] if b >= 0 else 0.0)
                val = abs(z) ** 2 * s
                by_name.setdefault(name, np.zeros(len(freqs)))[k] += val
                by_group.setdefault(group, np.zeros(len(freqs)))[k] += val
                tot[k] += val
            for e in self.vcvs:                                           # input voltage noise of the amplifiers
                if e["en"] > 0:
                    yr = y[e["row"]]
                    gain = e["gain"]
                    val = abs(yr * gain) ** 2 * e["en"] ** 2
                    by_name.setdefault(e["name"], np.zeros(len(freqs)))[k] += val
                    by_group.setdefault(e["group"], np.zeros(len(freqs)))[k] += val
                    tot[k] += val
        return dict(S=tot, by_name=by_name, by_group=by_group)

    # ------------------------------------------------------------------ read-out helpers
    def v(self, sol, node):
        i = self.nodes[str(node)]
        return sol["x"][:, i] if i >= 0 else np.zeros(len(sol["t"]))

    def i(self, sol, name):
        for e in self.ind + self.vsrc + self.vcvs:
            if e["name"] == name:
                return sol["x"][:, e["row"]]
        raise KeyError(name)

    # ------------------------------------------------------------------ ngspice netlist
    def netlist(self, header=()) -> str:
        """The circuit as an ngspice netlist.

        Devices with an area factor get their own model card with the scaled parameters (IS, CJO, BETA times
        the area, RS divided by it), so that no instance line carries an area number.
        """
        out = [f"* {self.title}"] + [f"* {h}" for h in header]
        scale = {"IS": 1, "CJO": 1, "BETA": 1, "IBV": 1, "RS": -1, "RD": -1, "CGS": 1, "CGD": 1}
        used = sorted({(e["model"], e["area"]) for e in self.dio + self.jfet})

        def mname(model, area):
            return model if area == 1.0 else f"{model}_x{area:g}".replace(".", "p")
        for model, area in used:
            m = self.models[model]
            par = " ".join(f"{k}={v * area ** scale.get(k, 0):.6g}" for k, v in m.items() if k != "kind" and not k.startswith("_"))
            out.append(f".model {mname(model, area)} {m['kind']}({par})")
        for e in self.res:
            if e["sched"]:
                expr, prev = f"{e['value']:.9g}", e["value"]
                for ts, v in e["sched"]:
                    expr += f" + ({v - prev:.9g})*u(time-{ts:.9g})"
                    prev = v
                out.append(f"R{e['name']} {e['na']} {e['nb']} R = '{expr}'")
            else:
                out.append(f"R{e['name']} {e['na']} {e['nb']} {e['value']:.9g}")
        for e in self.cap:
            out.append(f"C{e['name']} {e['na']} {e['nb']} {e['value']:.9g}")
        for e in self.ind:
            out.append(f"L{e['name']} {e['na']} {e['nb']} {e['value']:.9g}")
        for e in self.vsrc:
            if e["burst"]:
                terms = []
                for b in e["burst"]:
                    sine = f"{b['amp']:.9g}*sin(6.283185307179586*{b['freq']:.9g}*time+({b['phase']:.9g}))"
                    if b.get("edge", 0.0) > 0:               # linear edges written with the unit ramp
                        ed = f"{b['edge']:.9g}"
                        terms.append(f"{sine}*(uramp((time-{b['t_on']:.9g})/{ed})-uramp((time-{b['t_on']:.9g})/{ed}-1)"
                                     f"-uramp((time-{b['t_off']:.9g})/{ed})+uramp((time-{b['t_off']:.9g})/{ed}-1))")
                    else:
                        terms.append(f"{sine}*u(time-{b['t_on']:.9g})*u({b['t_off']:.9g}-time)")
                out.append(f"B{e['name']} {e['na']} {e['nb']} V = {e['dc']:.9g} + " + " + ".join(terms))
            elif e["pwl"]:
                pts = " ".join(f"{t:.9g} {v:.9g}" for t, v in e["pwl"])
                out.append(f"V{e['name']} {e['na']} {e['nb']} PWL({pts})")
            else:
                out.append(f"V{e['name']} {e['na']} {e['nb']} DC {e['dc']:.9g}")
        for e in self.dio:
            out.append(f"D{e['name']} {e['na']} {e['nk']} {mname(e['model'], e['area'])}")
        for e in self.jfet:
            out.append(f"J{e['name']} {e['nd']} {e['ng']} {e['ns']} {mname(e['model'], e['area'])}")
        for e in self.cccs:
            out.append(f"F{e['name']} {e['na']} {e['nb']} V{e['vname']} {e['gain']:.9g}")
        for e in self.vcvs:
            if e["vsat"] is None:
                out.append(f"E{e['name']} {e['np']} {e['nm']} {e['ncp']} {e['ncm']} {e['gain']:.9g}")
            else:
                out.append(f"B{e['name']} {e['np']} {e['nm']} V = {e['vsat']:.9g}*tanh({e['gain']:.9g}*(v({e['ncp']})-v({e['ncm']}))/{e['vsat']:.9g})")
        out.append(".end")
        return "\n".join(out) + "\n"


def source_value(e, t):
    v = e["dc"]
    for b in e["burst"] or []:
        edge = b.get("edge", 0.0)
        if edge > 0:
            if b["t_on"] < t < b["t_off"] + edge:
                gate = min((t - b["t_on"]) / edge, 1.0) - min(max((t - b["t_off"]) / edge, 0.0), 1.0)
                v += gate * b["amp"] * math.sin(2 * math.pi * b["freq"] * t + b["phase"])
        elif b["t_on"] <= t < b["t_off"]:
            v += b["amp"] * math.sin(2 * math.pi * b["freq"] * t + b["phase"])
    if e["pwl"]:
        pts = e["pwl"]
        if t <= pts[0][0]:
            v += pts[0][1]
        elif t >= pts[-1][0]:
            v += pts[-1][1]
        else:
            for (ta, va), (tb, vb) in zip(pts[:-1], pts[1:]):
                if ta <= t <= tb:
                    v += va + (vb - va) * (t - ta) / (tb - ta)
                    break
    return v


def jfet_ids(vgs, vds, beta, vto, lam):
    """Drain current and its derivatives (gm, gds) of the SPICE level 1 n-channel JFET (Shichman-Hodges)."""
    if vds >= 0:
        vgst = vgs - vto
        if vgst <= 0:
            return 0.0, 0.0, 0.0
        bp = beta * (1.0 + lam * vds)
        if vgst >= vds:                                      # linear region
            ids = bp * vds * (2 * vgst - vds)
            return ids, 2 * bp * vds, 2 * bp * (vgst - vds) + beta * lam * vds * (2 * vgst - vds)
        return bp * vgst * vgst, 2 * bp * vgst, beta * lam * vgst * vgst
    vgd = vgs - vds                                          # inverse mode: drain and source change roles
    vgdt = vgd - vto
    if vgdt <= 0:
        return 0.0, 0.0, 0.0
    vsd = -vds
    bp = beta * (1.0 + lam * vsd)
    if vgdt >= vsd:
        f = bp * vsd * (2 * vgdt - vsd)
        f1 = 2 * bp * vsd
        f2 = 2 * bp * (vgdt - vsd) + beta * lam * vsd * (2 * vgdt - vsd)
    else:
        f = bp * vgdt * vgdt
        f1 = 2 * bp * vgdt
        f2 = beta * lam * vgdt * vgdt
    return -f, -f1, f1 + f2


def envelope(t, v, f0, n_cycles=4.0, t_out=None, window="hann"):
    """Complex envelope of v(t) at f0: v(t) = Re[a(t) exp(2 pi i f0 t)], weighted average over n_cycles periods.

    t must be uniform.  A Hann or Blackman-Harris ("bh") window rejects slow offsets and the second
    harmonic far better than a boxcar.  Returns (t_out, a) with the envelope centred on t_out.
    """
    dt = t[1] - t[0]
    w = max(2, int(round(n_cycles / (f0 * dt))))
    z = 2.0 * v * np.exp(-2j * math.pi * f0 * t)
    if window in ("hann", "bh"):
        ph = 2 * math.pi * (np.arange(w) + 0.5) / w
        if window == "hann":
            win = 0.5 - 0.5 * np.cos(ph)
        else:                                                # 4-term Blackman-Harris: side lobes 92 dB down
            win = 0.35875 - 0.48829 * np.cos(ph) + 0.14128 * np.cos(2 * ph) - 0.01168 * np.cos(3 * ph)
        win /= win.sum()
        a = signal.fftconvolve(z, win, mode="valid")
    else:
        cs = np.concatenate([[0.0], np.cumsum(z)])
        a = (cs[w:] - cs[:-w]) / w
    tc = 0.5 * (t[: len(a)] + t[w - 1: w - 1 + len(a)])
    if t_out is None:
        return tc, a
    return t_out, np.interp(t_out, tc, a.real) + 1j * np.interp(t_out, tc, a.imag)


def add_line(ckt: Circuit, name, a, b, z0, velocity, length, loss_db_per_m=0.0, sections=4, group="cable", temp=300.0):
    """Lossy transmission line as a ladder of T sections (series L/2 and R/2, shunt C, series L/2 and R/2)."""
    l_tot, c_tot = z0 * length / velocity, length / (z0 * velocity)
    r_tot = 2.0 * z0 * loss_db_per_m * length / 8.685889638
    prev = a
    for k in range(sections):
        mid = f"{name}_m{k}"
        nxt = b if k == sections - 1 else f"{name}_n{k}"
        for half, (p, q) in enumerate(((prev, mid), (mid, nxt))):
            if r_tot > 0:
                x = f"{name}_r{k}{half}"
                ckt.R(f"{name}{k}{half}", p, x, r_tot / (2 * sections), temp=temp, group=group)
                ckt.L(f"{name}{k}{half}", x, q, l_tot / (2 * sections))
            else:
                ckt.L(f"{name}{k}{half}", p, q, l_tot / (2 * sections))
        ckt.C(f"{name}{k}", mid, "0", c_tot / sections)
        prev = nxt


def line_abcd(f, z0, velocity, length, loss_db_per_m=0.0):
    """Exact chain matrix of a line with a small series loss (closed form), for the check of the ladder."""
    w = 2 * math.pi * f
    lp, cp = z0 / velocity, 1.0 / (z0 * velocity)
    rp = 2.0 * z0 * loss_db_per_m / 8.685889638
    zs, yp = rp + 1j * w * lp, 1j * w * cp
    gam, zc = np.sqrt(zs * yp), np.sqrt(zs / yp)
    return np.array([[np.cosh(gam * length), zc * np.sinh(gam * length)], [np.sinh(gam * length) / zc, np.cosh(gam * length)]])
