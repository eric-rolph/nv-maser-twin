"""Optical pumping of NV-: steady-state populations of the maser levels.

Three models of increasing fidelity, all with rates in 1/us (= MHz):

1. `three_level`      analytic reduction valid for pump rate << optical rates
                      and B along the NV axis.
2. `rate_model`       classical seven-level model with field-mixed eigenstates
                      (Tetienne et al. 2012) plus ground-state spin-lattice
                      relaxation.
3. `lindblad_steady`  density-matrix model (ground triplet, excited triplet,
                      singlet) with exact spin Hamiltonians, optionally with the
                      14N or 15N nuclear spin as a coherent spectator.  Optical
                      transitions act as identity on the nuclear spin, so
                      nuclear polarisation arises only from hyperfine mixing.

Level order (electron): ground +1, 0, -1 | excited +1, 0, -1 | singlet.
Spin-lattice relaxation: `omega` is the rate between ms=0 and EACH of ms=+-1,
`gamma_dq` the rate between ms=+1 and ms=-1.  For the usual all-optical
definition 1/T1 = 3*omega.  Zollitsch & Breeze (2025) instead use
omega = gamma_dq = 1/(2 T1); `t1_rates` returns either convention.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg

from . import constants as c
from . import levels as lv

TWO_PI = 2.0 * math.pi


def t1_rates(t1_s: float, convention: str = "physical"):
    """(omega, gamma_dq) in 1/us.

    'physical': 1/T1 = 3 omega, gamma_dq = 2 omega (room-temperature ratio
                reported by Cambria et al.; UNVERIFIED here, only moves the
                +1 <-> -1 balance, which the inversion does not depend on).
    'zb2025'  : omega = gamma_dq = 1/(2 T1), as in PRA 111, 053714 Appendix."""
    r = 1e-6 / t1_s
    if convention == "physical":
        return r / 3.0, 2.0 * r / 3.0
    if convention == "zb2025":
        return r / 2.0, r / 2.0
    raise ValueError(convention)


# ------------------------------------------------------------ 1. analytic
def branching(rates: dict):
    """Per-absorbed-photon probabilities: eps_plus (ms=+-1 -> 0) and eps_minus
    (ms=0 -> one given ms=+-1 state)."""
    y1 = rates["k1"] / (rates["kr"] + rates["k1"])
    y0 = rates["k0"] / (rates["kr"] + rates["k0"])
    stot = rates["s0"] + 2.0 * rates["s1"]
    return y1 * rates["s0"] / stot, y0 * rates["s1"] / stot


def three_level(rates: dict, w: float, omega: float):
    """Inversion p(0) - p(-1) per NV at optical excitation rate w (1/us).

    delta = (e+ - e-) w / ((e+ + 2 e-) w + 3 omega)."""
    ep, em = branching(rates)
    return (ep - em) * w / ((ep + 2.0 * em) * w + 3.0 * omega)


def two_level_map(rates: dict, convention: str = "zb2025"):
    """(lambda, eta) of sigma_z = lambda / (1 + gamma/(eta w)), gamma = 1/T1.

    Reproduces Zollitsch & Breeze 2025: eta = 0.124 (k0 = 0) and
    eta = 0.166, lambda = 0.623 (k0 = 7.9 /us)."""
    ep, em = branching(rates)
    lam = (ep - em) / (ep + 2.0 * em)
    three_omega_over_gamma = 1.5 if convention == "zb2025" else 1.0
    return lam, (ep + 2.0 * em) / three_omega_over_gamma


# ------------------------------------------------- 2. classical rate model
def _zero_field_rates(rates, w, omega, gamma_dq):
    k = np.zeros((7, 7))                      # k[i, j] = rate i -> j
    for s in range(3):
        k[s, 3 + s] = w                       # optical excitation, spin conserving
        k[3 + s, s] = rates["kr"]             # radiative decay
    k[3, 6] = k[5, 6] = rates["k1"]
    k[4, 6] = rates["k0"]
    k[6, 1] = rates["s0"]
    k[6, 0] = k[6, 2] = rates["s1"]
    k[1, 0] = k[1, 2] = k[0, 1] = k[2, 1] = omega
    k[0, 2] = k[2, 0] = gamma_dq
    return k


def rate_model(b_par: float, b_perp: float, rates: dict, w: float, omega: float,
               gamma_dq: float | None = None, **ham_kw):
    """Tetienne-style seven-level steady state with field-mixed eigenstates.

    Returns dict with eigen-populations, the inversion between the 0-like and
    (-1)-like ground eigenstates, and the photoluminescence rate per NV."""
    gamma_dq = omega if gamma_dq is None else gamma_dq
    hg = lv.hamiltonian(b_par, b_perp, **ham_kw)
    he = lv.hamiltonian(b_par, b_perp, excited=True, **{k: v for k, v in ham_kw.items() if k != "d"})
    eg, vg = np.linalg.eigh(hg)
    ee, ve = np.linalg.eigh(he)
    a = np.zeros((7, 7))                      # a[eig, basis] = |alpha|^2
    a[:3, :3] = (np.abs(vg) ** 2).T
    a[3:6, 3:6] = (np.abs(ve) ** 2).T
    a[6, 6] = 1.0
    k = a @ _zero_field_rates(rates, w, omega, gamma_dq) @ a.T
    np.fill_diagonal(k, 0.0)
    m = k.T - np.diag(k.sum(axis=1))
    m[0, :] = 1.0
    rhs = np.zeros(7)
    rhs[0] = 1.0
    p = np.linalg.solve(m, rhs)
    ip, iz, im = lv._assign(vg)
    # radiative rate out of each excited eigenstate = kr (spin conserving, all states)
    pl = rates["kr"] * p[3:6].sum()
    return dict(p=p, inversion=float(p[iz] - p[im]), p_zero=float(p[iz]), p_minus=float(p[im]),
                p_plus=float(p[ip]), pl=float(pl), ground_fraction=float(p[:3].sum()))


# ----------------------------------------------------- 3. Lindblad model
def _proj(n_tot, i, j):
    m = np.zeros((n_tot, n_tot), complex)
    m[i, j] = 1.0
    return m


def lindblad_steady(b_par: float, b_perp: float, rates: dict, w: float, omega: float,
                    gamma_dq: float | None = None, *, nucleus: str | None = None,
                    t2star_us: float = 1.0, t2_es_us: float = 0.010,
                    t1n_s: float | None = None, e_strain: float = 0.0,
                    d: float = c.D_GS_MHZ, gamma: float = c.GAMMA_E_MHZ_PER_MT,
                    coherent_optical: bool = True):
    """Steady state of the 7n-level NV model (n = nuclear dimension).

    Rates in 1/us, fields in mT.  t2star_us adds secular (eigenbasis-diagonal)
    electron dephasing in the ground state, t2_es_us white Sz dephasing in the
    excited state; t1n_s adds an isotropic nuclear relaxation between adjacent
    mI in all manifolds.
    Returns populations of the ground eigenstates classified by (ms, mI),
    inversion per hyperfine line, nuclear populations and PL."""
    gamma_dq = omega if gamma_dq is None else gamma_dq
    nuc = lv.NUCLEI[nucleus]
    n = 1 if nuc is None else nuc["dim"]
    idn = np.eye(n, dtype=complex)
    dim = 7 * n
    hg = lv.hamiltonian(b_par, b_perp, d=d, e=e_strain, gamma=gamma, nucleus=nucleus)
    he = lv.hamiltonian(b_par, b_perp, d=c.D_ES_MHZ, gamma=gamma, nucleus=nucleus, excited=True)
    h = np.zeros((dim, dim), complex)
    h[:3 * n, :3 * n] = hg
    h[3 * n:6 * n, 3 * n:6 * n] = he
    if nuc is not None:
        ix, iy, iz = lv.spin_ops(n)
        si = (n - 1) / 2.0
        h[6 * n:, 6 * n:] = (nuc["p"] * (iz @ iz - si * (si + 1) / 3.0 * idn)
                             - nuc["gamma_n"] * (b_par * iz + b_perp * ix))
    h *= TWO_PI                                   # rad/us

    def emb(e_op):                                # electron-orbital operator (7x7) (x) 1_n
        return np.kron(e_op, idn)

    cops = []
    if coherent_optical:
        cops.append(math.sqrt(w) * emb(sum(_proj(7, 3 + s, s) for s in range(3))))
        cops.append(math.sqrt(rates["kr"]) * emb(sum(_proj(7, s, 3 + s) for s in range(3))))
    else:
        for s in range(3):
            cops.append(math.sqrt(w) * emb(_proj(7, 3 + s, s)))
            cops.append(math.sqrt(rates["kr"]) * emb(_proj(7, s, 3 + s)))
    for s, key in ((0, "k1"), (1, "k0"), (2, "k1")):
        cops.append(math.sqrt(rates[key]) * emb(_proj(7, 6, 3 + s)))
    for s, key in ((0, "s1"), (1, "s0"), (2, "s1")):
        cops.append(math.sqrt(rates[key]) * emb(_proj(7, s, 6)))
    for a, b, r in ((1, 0, omega), (0, 1, omega), (1, 2, omega), (2, 1, omega),
                    (0, 2, gamma_dq), (2, 0, gamma_dq)):
        if r > 0:
            cops.append(math.sqrt(r) * emb(_proj(7, a, b)))
    sz7_g = np.zeros((7, 7), complex)
    sz7_g[0, 0], sz7_g[2, 2] = 1.0, -1.0
    sz7_e = np.zeros((7, 7), complex)
    sz7_e[3, 3], sz7_e[5, 5] = 1.0, -1.0
    if t2star_us and t2star_us > 0:
        # Ground-state T2* is quasi-static (spin-bath) noise with no spectral weight
        # at the GHz transition frequencies, so only its SECULAR part is kept: the
        # operator is Sz projected on the diagonal of the ground eigenbasis.  A bare
        # (white-noise) Sz operator would drive 0 <-> -1 transitions in a tilted
        # field at about 2.7e3 /s per deg^2 and wrongly destroy the inversion.
        _, vg0 = np.linalg.eigh(hg)
        sz_g = np.kron(lv.SZ, idn)
        diag = np.real(np.einsum("ik,ij,jk->k", vg0.conj(), sz_g, vg0))
        op = np.zeros((dim, dim), complex)
        op[:3 * n, :3 * n] = (vg0 * diag) @ vg0.conj().T
        cops.append(math.sqrt(2.0 / t2star_us) * op)   # coherence 0 <-> -1 decays at 1/T2*
    if t2_es_us and t2_es_us > 0:
        # Excited-state spin dephasing comes from picosecond orbital averaging and is
        # treated as white (Markovian) Sz noise, as in Busaite et al. 2020.
        cops.append(math.sqrt(2.0 / t2_es_us) * emb(sz7_e))
    if nuc is not None and t1n_s:
        rn = 1e-6 / t1n_s
        ix, iy, iz = lv.spin_ops(n)
        ip = ix + 1j * iy
        ip = ip / np.abs(ip).max()                # unit-magnitude ladder operators
        for op in (ip, ip.conj().T):
            cops.append(math.sqrt(rn) * np.kron(np.eye(7), op))

    eye = np.eye(dim)
    liou = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for cop in cops:
        cdc = cop.conj().T @ cop
        liou += np.kron(cop, cop.conj()) - 0.5 * np.kron(cdc, eye) - 0.5 * np.kron(eye, cdc.T)
    a = liou.copy()
    a[0, :] = np.eye(dim).reshape(-1)             # trace condition replaces one row
    rhs = np.zeros(dim * dim, complex)
    rhs[0] = 1.0
    rho = linalg.solve(a, rhs).reshape(dim, dim)
    resid = float(np.abs(liou @ rho.reshape(-1)).max())

    # ground-state populations in the eigenbasis of the ground Hamiltonian
    eg, vg = np.linalg.eigh(hg)
    pg = np.real(np.einsum("ik,ij,jk->k", vg.conj(), rho[:3 * n, :3 * n], vg))
    wgt = np.abs(vg) ** 2
    ms_w = np.array([wgt[s * n:(s + 1) * n, :].sum(axis=0) for s in range(3)])   # [ms, eig]
    ms_of = ms_w.argmax(axis=0)                   # 0:+1, 1:0, 2:-1
    out = dict(resid=resid, energies=eg, p_ground=pg, ms_of=ms_of,
               ground_fraction=float(np.real(np.trace(rho[:3 * n, :3 * n]))),
               pl=float(rates["kr"] * np.real(np.trace(rho[3 * n:6 * n, 3 * n:6 * n]))))
    p_zero = float(pg[ms_of == 1].sum())
    p_minus = float(pg[ms_of == 2].sum())
    out.update(p_zero=p_zero, p_minus=p_minus, p_plus=float(pg[ms_of == 0].sum()),
               inversion=p_zero - p_minus)
    if nuc is not None:
        # nuclear populations summed over all manifolds, in the mI basis
        rho_n = sum(rho[s * n:(s + 1) * n, s * n:(s + 1) * n] for s in range(7))
        out["p_nuc"] = np.real(np.diag(rho_n))
        # inversion per hyperfine line: pair 0-like and (-1)-like eigenstates by mI character
        mi_of = np.array([wgt[[s * n + m for s in range(3)], k].sum() for k in range(3 * n)
                          for m in range(n)]).reshape(3 * n, n).argmax(axis=1)
        inv = []
        for m in range(n):
            pz = pg[(ms_of == 1) & (mi_of == m)].sum()
            pm = pg[(ms_of == 2) & (mi_of == m)].sum()
            inv.append(float(pz - pm))
        out["inversion_by_mi"] = np.array(inv)
        out["mi_of"] = mi_of
    return out
