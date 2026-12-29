"""mechlib - structural and acoustic models of the head stack, for S05.

  * plate_modes: bending modes of a thin plate (Kirchhoff theory, Morley finite elements).
  * modal_response: response of the modes to a force history.
  * LayerStack: plane waves through the layers of the head along its axis (transfer of impedance),
    for the ultrasonic ringing that RF currents excite in the static field.

SI units.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import eigsh


# --------------------------------------------------------------------------- plate bending
def plate_modes(lx, ly, thickness, young, poisson, density, n_modes=12, support="free", n=20, foundation=0.0):
    """Bending modes of a rectangular plate lx x ly centred on the origin.

    support: 'free' (all edges free; the three rigid-body modes are dropped) or 'simple' (edges held,
    free to rotate).  foundation: stiffness of an elastic bed under the plate, N/m3 (a bond layer).
    Returns frequencies (Hz), an evaluator shapes(points (m, 2)) -> (m, n_modes) of mass-normalised
    mode shapes (phi' M phi = 1), and the mass per area."""
    from skfem import Basis, BilinearForm, ElementTriMorley, MeshTri
    from skfem.helpers import dd, ddot, eye, trace

    d = young * thickness**3 / (12 * (1 - poisson**2))
    mesh = MeshTri.init_tensor(np.linspace(-lx / 2, lx / 2, n + 1), np.linspace(-ly / 2, ly / 2, n + 1))
    basis = Basis(mesh, ElementTriMorley())

    @BilinearForm
    def stiff(u, v, _):
        h = dd(u)
        return ddot(d * ((1 - poisson) * h + poisson * eye(trace(h), 2)), dd(v))

    @BilinearForm
    def mass(u, v, _):
        return u * v

    k = stiff.assemble(basis)
    m0 = mass.assemble(basis)
    k = (k + foundation * m0).tocsc()
    m = (density * thickness * m0).tocsc()
    free_dofs = np.arange(basis.N)
    if support == "simple":
        free_dofs = np.setdiff1d(free_dofs, basis.get_dofs().nodal["u"])
    kf, mf = k[free_dofs][:, free_dofs], m[free_dofs][:, free_dofs]
    extra = 3 if (support == "free" and foundation == 0.0) else 0
    # a uniform bed adds foundation / (density * thickness) to every eigenvalue and leaves the shapes alone: shift by it,
    # or the Lanczos run has to separate modes that differ by parts in a million
    shift = foundation / (density * thickness) - ((2 * np.pi * 50.0) ** 2 if support == "free" else 0.0)
    v0 = np.cos(np.arange(kf.shape[0]) * 0.7) + 1.5          # fixed start vector: the Lanczos run is then repeatable
    vals, vecs = eigsh(kf, k=n_modes + extra, M=mf, sigma=shift, which="LM", v0=v0)
    order = np.argsort(vals)[extra:]
    vals, vecs = vals[order], vecs[:, order]
    full = np.zeros((basis.N, len(vals)))
    full[free_dofs] = vecs

    def shapes(points):
        pr = basis.probes(np.asarray(points, float).T)
        return np.asarray(pr @ full)

    return np.sqrt(np.maximum(vals, 0.0)) / (2 * np.pi), shapes, density * thickness


def simply_supported_frequency(lx, ly, thickness, young, poisson, density, m=1, n=1):
    d = young * thickness**3 / (12 * (1 - poisson**2))
    return np.pi / 2 * ((m / lx) ** 2 + (n / ly) ** 2) * np.sqrt(d / (density * thickness))


def modal_response(freqs, zeta, drive, t):
    """Modal coordinates q_k(t) of mass-normalised modes, q'' + 2 zeta w q' + w^2 q = drive(t), for the
    same drive history on every mode: (len(t), n_modes).  Exact for a drive that is linear between the
    (equally spaced) samples: each mode is advanced by its own state-transition matrix."""
    dt = t[1] - t[0]
    n = len(freqs)
    ad, b0, b1 = np.zeros((n, 2, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        aug = np.zeros((4, 4))
        aug[:2, :2] = np.array([[0.0, 1.0], [-w * w, -2 * zeta * w]]) * dt
        aug[1, 2] = dt
        aug[2, 3] = 1.0
        e = linalg.expm(aug)
        ad[k], b1[k] = e[:2, :2], e[:2, 3]
        b0[k] = e[:2, 2] - e[:2, 3]
    x = np.zeros((n, 2))
    q = np.zeros((len(t), n))
    for i in range(1, len(t)):
        x = np.einsum("kij,kj->ki", ad, x) + b0 * drive[i - 1] + b1 * drive[i]
        q[i] = x[:, 0]
    return q


# --------------------------------------------------------------------------- plane waves through the layers
class LayerStack:
    """Layers along the axis, listed from the tissue side to the back: (name, thickness, density,
    speed, quality factor).  Each end is closed by a half space of impedance z_end (0 for air)."""

    def __init__(self, layers, z_front=1.5e6, z_back=0.0):
        self.layers, self.z_front, self.z_back = layers, z_front, z_back

    @staticmethod
    def _into(z_load, rho, c, q, d, w):
        cc = c * (1 + 0.5j / q)                              # complex speed: loss factor 1 / Q
        zc, k = rho * cc, w / cc
        t = np.tan(k * d)
        return zc * (z_load + 1j * zc * t) / (zc + 1j * z_load * t)

    def admittance(self, interface: int, w):
        """Velocity per unit traction applied at the interface in front of layer `interface` (0 = at the
        front face, len(layers) = at the back face); w: angular frequencies (array)."""
        w = np.asarray(w, float)
        z_left = np.full(w.shape, self.z_front, complex)
        for name, d, rho, c, q in self.layers[:interface]:
            z_left = self._into(z_left, rho, c, q, d, w)
        z_right = np.full(w.shape, self.z_back, complex)
        for name, d, rho, c, q in reversed(self.layers[interface:]):
            z_right = self._into(z_right, rho, c, q, d, w)
        return 1.0 / (z_left + z_right)


def ring_voltage(z_m_fun, f0, i_peak, t_pulse, tau_rise, tau_fall, span=1.0e6, df=250.0):
    """Envelope of the voltage that a motional impedance z_m_fun(f) puts in series with the coil, for a
    pulse of carrier f0: current envelope rising with tau_rise for t_pulse, then decaying with
    tau_fall.  Returns times (s, zero at the end of the pulse) and |v| (V)."""
    n = int(2 ** np.ceil(np.log2(2 * span / df)))
    dt = 1.0 / (2 * span)
    t = np.arange(n) * dt
    t_on = 20e-6
    env = np.where(t < t_on, 0.0, np.where(t < t_on + t_pulse, 1 - np.exp(-(t - t_on) / tau_rise), 0.0))
    top = 1 - np.exp(-t_pulse / tau_rise)
    env = np.where(t >= t_on + t_pulse, top * np.exp(-(t - t_on - t_pulse) / tau_fall), env) * i_peak
    fb = np.fft.fftfreq(n, dt)
    v = np.fft.ifft(np.fft.fft(env) * z_m_fun(f0 + fb))
    keep = t >= t_on + t_pulse
    return t[keep] - t_on - t_pulse, np.abs(v[keep]), np.abs(env[keep])
