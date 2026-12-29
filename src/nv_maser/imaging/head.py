"""The imaging head of the design basis as one object.

:meth:`Head.from_basis` builds the plate, the RF coil, the gradient board and
the limits from the keys of the design basis; ``Head.from_basis(7)`` and
``(6)`` are the cassettes of the same frame, in the same stack.
:meth:`Head.operating_points` is the one SNR path of the twin: 3D fields of
magnet and coil, vector reciprocity, CPMG response, dead time, protocol
search, and the pulse length chosen on the product of the calculator's SNR and
the tank-shape factor. :meth:`Head.table` returns the operating-point table of
section 8.1 of the design basis.

Every number is from a model; nothing was built or measured. The method is
that of the chief check c1 of the basis in force (:func:`method_in_force`),
which the tests reproduce within the tolerance REQ-TWN-005 asks for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from nv_maser import basis

from . import _inputs, coil_network
from ._const import GAMMA_BAR
from .calculator import Limits, Probe, Window
from .coil import Coil, spiral_coil
from .gradients import GradientBoard
from .plate import Plate
from .protocol import sequence_optimum
from .tank_shape import tank_factor
from .tissue import train_decay_s

#: Pulse lengths searched: 53 from 6 to 600 us (ratio 1.09). The imaging
#: panel searched 14 (ratio 1.43), which moved its results in steps of 19 %.
T180_FINE = np.geomspace(6e-6, 600e-6, 53)
T180_PANEL = np.geomspace(6e-6, 600e-6, 14)
#: Pulses longer than this many times the rectangular-pulse optimum are not
#: tried on the product with the tank-shape factor; shorter ones lose on both.
TANK_SEARCH_SPAN = 3.0
#: Source impedance of the two-capacitor match, ohm.
MATCH_IMPEDANCE_OHM = 50.0
#: SNR for which the time is reported.
TARGET_SNR = 20.0


@dataclass(frozen=True)
class Method:
    """How the chief check of an issue of the basis computes the head."""

    name: str
    coil: str
    """``"first_order"``: the panel's loss formulas over a perfect image;
    ``"network"``: calibrated on the eddy-current network of the second verification."""
    train_decay: tuple[float, float, float] | None
    """Diffusion factor of muscle, of free fluid, and the weight of 1/T1 in the
    reported decay of the echo train; None: the protocol's own weight and factor."""


#: The chief check of DB-2026-12-29.
FIRST_ISSUE = Method("first issue", coil="first_order", train_decay=None)
#: The chief check of the re-issue: coil calibrated on the network, decay of
#: the train reported with the factors of the explicit trains of the second
#: verification (its section 4.6).
REISSUE = Method(
    "re-issue",
    coil="network",
    train_decay=(
        _inputs.TRAIN_DIFFUSION_FACTOR_MUSCLE,
        _inputs.TRAIN_DIFFUSION_FACTOR_FLUID,
        _inputs.TRAIN_MIXING_WEIGHT,
    ),
)
#: Issues of the basis whose chief check used the first-order coil.
FIRST_ORDER_COIL_ISSUES = ("DB-2026-12-29",)


def method_in_force() -> Method:
    """The method of the chief check of the design basis in force."""
    return FIRST_ISSUE if basis.basis_id() in FIRST_ORDER_COIL_ISSUES else REISSUE


def rf_coil(method: Method | None = None) -> Coil:
    """The RF coil of the design basis in its stack: a flat spiral over the copper foil."""
    method = method or method_in_force()
    turns = int(_inputs.number("coil_turns_count"))
    r_in, r_out = _inputs.number("coil_radius_inner_m"), _inputs.number("coil_radius_outer_m")
    wire_d = _inputs.number("coil_wire_diameter_m")
    wire_centre = _inputs.number("coil_wire_centre_to_skin_m")
    foil_behind_wire = _inputs.number("rf_shield_behind_coil_m")
    wire = ("solid", wire_d)
    if method.coil == "first_order":
        return spiral_coil(
            r_in, r_out, turns, -wire_centre, wire, -wire_centre - foil_behind_wire,
            name=f"spiral{r_out * 1e3:.0f}",
        )
    if method.coil != "network":
        raise ValueError(f"unknown coil model {method.coil!r}")
    if not coil_network.applies_to(turns, r_in, r_out, wire_d, foil_behind_wire):
        raise ValueError(
            "the eddy-current network was solved for another coil than the design basis "
            "describes: solve it again (validation item S03) before using its factors"
        )
    radii = np.linspace(r_in, r_out, turns)
    return coil_network.CalibratedCoil(
        [(0.0, 0.0, -wire_centre, float(r), 1.0) for r in radii], wire,
        -wire_centre - foil_behind_wire, "spiral calibrated on the eddy-current network",
    )


def match_capacitors(r_total: float, w0: float, inductance: float) -> tuple[float, float]:
    """Capacitor across the coil and capacitor in series for a match to 50 ohm, F.

    The capacitor across the coil brings the conductance of the tank to
    1/50 S; the series capacitor cancels what is left of the reactance. A
    coil whose parallel resistance ``(w0 L)^2 / R`` is 50 ohm or less cannot
    be matched this way: both values are NaN.
    """
    g = r_total / (r_total**2 + (w0 * inductance) ** 2)
    b = w0 * inductance / (r_total**2 + (w0 * inductance) ** 2)
    x = -math.sqrt(max(g / MATCH_IMPEDANCE_OHM - g * g, 0.0))
    if x == 0.0:
        return math.nan, math.nan
    return (b + x) / w0, g / (-x * MATCH_IMPEDANCE_OHM * w0)


#: Quantities of an operating point that exist only when a protocol was found.
_PROTOCOL_QUANTITIES = (
    "pulse_180_s", "acquisition_s", "echo_spacing_s", "echo_count", "repetition_time_s",
    "slice_fwhm_m", "slice_fwhm_rectangular_pulses_m", "slice_bandwidth_Hz", "peak_power_W",
    "peak_current_A", "tank_voltage_V", "average_power_W", "gradient_times_echo_spacing_T_s_per_m",
    "tank_shape_factor", "pulse_180_rectangular_optimum_s", "train_decay_muscle_s",
    "train_decay_fluid_s", "fluid_over_muscle",
)


def _no_protocol(r: dict[str, Any], depth_m: float) -> dict[str, Any]:
    """The operating point of a probe for which the search found no protocol: SNR exactly 0."""
    w0 = 2 * math.pi * r["f0"]
    c_parallel, c_series = match_capacitors(r["R_total"], w0, r["L"])
    point: dict[str, Any] = dict(
        depth_m=depth_m,
        feasible=False,
        zero_signal=bool(r["zero_signal"]),
        b0_T=r["b0"],
        gradient_T_per_m=abs(r["grad"]),
        larmor_Hz=r["f0"],
        c_parallel_F=c_parallel,
        c_series_F=c_series,
        b1_perp_T_per_A=r["b1p_per_a"],
        resistance_total_ohm=r["R_total"],
        q=r["Q"],
        inductance_H=r["L"],
        coil_bandwidth_Hz=r["f0"] / r["Q"],
        dead_time_s=r["t_dead"],
        snr_per_root_second_rectangular_pulses=0.0,
        snr_per_root_second_rectangular_optimum=0.0,
        snr_per_root_second=0.0,
        snr_per_root_second_derated=0.0,
        time_to_snr20_s=math.inf,
    )
    point.update(dict.fromkeys(_PROTOCOL_QUANTITIES))
    return point


def operating_point(
    probe: Probe,
    depth_m: float,
    limits: Limits,
    *,
    window: Window | None,
    method: Method,
    fine: bool = True,
    tank: bool = True,
    tissue: str = "muscle",
) -> dict[str, Any]:
    """One-frequency protocol optimum of a probe at one depth, in SI units.

    tank=True: the pulse length maximises (calculator SNR) x (tank-shape
    factor) and the result is derated by the fraction of the design basis for
    interference and front-end loss; tank=False: the calculator alone
    (rectangular pulses, white noise), derated as the imaging memo did.

    A probe without a protocol (no pulse inside the power limits, or a coil
    field parallel to B0) has ``feasible = False`` and an SNR of exactly 0;
    the quantities of the protocol are None.
    """
    r = sequence_optimum(
        probe, depth_m, tissue, limits, window=window,
        t180_list=T180_FINE if fine else T180_PANEL, full_output=tank,
    )
    rows = r.pop("rows", [])
    if not r["feasible"]:
        return _no_protocol(r, depth_m)
    k, wrel, snr_rect_opt, t180_rect_opt = 1.0, 1.0, r["snr_rt_s"], r["t180"]
    if tank:
        per_t: dict[float, dict[str, Any]] = {}
        for row in rows:
            if row["t180"] not in per_t or row["snr_rt_s"] > per_t[row["t180"]]["snr_rt_s"]:
                per_t[row["t180"]] = row
        best: tuple[float, dict[str, Any], float, float] | None = None
        for t, row in per_t.items():
            # shorter pulses lose on both factors
            if t < 0.999 * t180_rect_opt or t > TANK_SEARCH_SPAN * t180_rect_opt:
                continue
            kk, ww = tank_factor(r["f0"], r["Q"], t, limits.t_pre)
            if best is None or row["snr_rt_s"] * kk > best[0]:
                best = (row["snr_rt_s"] * kk, row, kk, ww)
        assert best is not None
        r.update(best[1])
        k, wrel = best[2], best[3]
    w0 = 2 * math.pi * r["f0"]
    rc = probe.coil.resistances(r["f0"])
    if method.train_decay is None:
        tm = train_decay_s("muscle", r["grad"], r["te"], r["b0"], r["nz2"])
        tf = train_decay_s("free_fluid", r["grad"], r["te"], r["b0"], r["nz2"])
    else:
        eta_muscle, eta_fluid, weight = method.train_decay
        tm = train_decay_s("muscle", r["grad"], r["te"], r["b0"], weight, eta_muscle)
        tf = train_decay_s("free_fluid", r["grad"], r["te"], r["b0"], weight, eta_fluid)
    c_parallel, c_series = match_capacitors(rc["R_total"], w0, rc["L"])
    snr = r["snr_rt_s"] * k
    derating = _inputs.number("perf_derating_fraction") if tank else _inputs.PANEL_DERATING
    return dict(
        depth_m=depth_m,
        feasible=True,
        zero_signal=False,
        b0_T=r["b0"],
        gradient_T_per_m=abs(r["grad"]),
        larmor_Hz=r["f0"],
        c_parallel_F=c_parallel,
        c_series_F=c_series,
        b1_perp_T_per_A=r["b1p_per_a"],
        resistance_total_ohm=r["R_total"],
        q=r["Q"],
        inductance_H=rc["L"],
        coil_bandwidth_Hz=r["f0"] / r["Q"],
        pulse_180_s=r["t180"],
        acquisition_s=r["t_acq"],
        echo_spacing_s=r["te"],
        dead_time_s=r["t_dead"],
        echo_count=r["n_echo"],
        repetition_time_s=r["tr"],
        slice_fwhm_m=r["slice_fwhm"] * wrel,
        slice_fwhm_rectangular_pulses_m=r["slice_fwhm"],
        slice_bandwidth_Hz=GAMMA_BAR * abs(r["grad"]) * r["slice_fwhm"] * wrel,
        peak_power_W=r["p_peak"],
        peak_current_A=r["i_peak"],
        tank_voltage_V=r["i_peak"] * w0 * rc["L"],
        average_power_W=r["p_avg"],
        gradient_times_echo_spacing_T_s_per_m=abs(r["grad"]) * r["te"],
        tank_shape_factor=k if tank else None,
        snr_per_root_second_rectangular_pulses=r["snr_rt_s"],
        pulse_180_rectangular_optimum_s=t180_rect_opt,
        snr_per_root_second_rectangular_optimum=snr_rect_opt,
        snr_per_root_second=snr,
        snr_per_root_second_derated=snr * derating,
        time_to_snr20_s=(TARGET_SNR / (snr * derating)) ** 2,
        train_decay_muscle_s=tm,
        train_decay_fluid_s=tf,
        fluid_over_muscle=tf / tm,
    )


@dataclass
class Head:
    """Plate, RF coil, gradient board and limits of one head."""

    plate: Plate
    coil: Coil
    gradients: GradientBoard
    limits: Limits
    window: Window
    """Window of the SNR figures: (half thickness, radius) of a disc on the axis, m."""
    depths_m: tuple[float, ...]
    method: Method

    @classmethod
    def from_basis(
        cls, cubes_along_b0: int | None = None, method: Method | None = None, **limits: Any
    ) -> Head:
        """The head of the design basis in force; *limits* replace fields of :class:`Limits`."""
        method = method or method_in_force()
        return cls(
            plate=Plate.from_basis(cubes_along_b0),
            coil=rf_coil(method),
            gradients=GradientBoard.from_basis(),
            limits=Limits(**limits),
            window=(
                0.5 * _inputs.number("perf_window_thickness_m"),
                0.5 * _inputs.number("perf_window_diameter_m"),
            ),
            depths_m=_inputs.numbers("plate_depth_m"),
            method=method,
        )

    def probe(self) -> Probe:
        return Probe(self.plate.b0, self.coil, self.plate.name)

    def operating_points(
        self, fine: bool = True, tank: bool = True, **limits: Any
    ) -> list[dict[str, Any]]:
        """The protocol optimum at every depth station; *limits* replace fields of the head's limits."""
        lim = replace(self.limits, **limits)
        probe = self.probe()
        return [
            operating_point(
                probe, depth, lim, window=self.window, method=self.method, fine=fine, tank=tank
            )
            for depth in self.depths_m
        ]

    def variants(self) -> dict[str, dict[str, Any]]:
        """The other rows of section 8.1: name -> arguments of :meth:`operating_points`."""
        bring_up = _inputs.number("rf_peak_power_bring_up_W") * 10 ** (
            -_inputs.BRING_UP_LOSS_TO_COIL_DB / 10.0
        )
        damping = _inputs.number("rf_q_damping_factor_min")
        transient = _inputs.number("rf_q_damping_transient_max_s")
        return {
            "receiver_22K": dict(t_pre=_inputs.TABLE_RECEIVER_K),
            "peak_power_60W": dict(p_peak=_inputs.TABLE_PEAK_POWER_W),
            "bring_up_amplifier": dict(p_peak=bring_up),
            "damping_10us": dict(k_damp=damping, t_fix=transient),
            "damping_30us": dict(k_damp=damping, t_fix=3 * transient),
            "half_damping_10us": dict(k_damp=damping / 2, t_fix=transient),
            "rectangular_pulses": dict(tank=False),
            "panel_method": dict(fine=False, tank=False),
        }

    def table(self, variants: bool = False) -> dict[str, Any]:
        """The operating-point table of section 8.1 of the design basis.

        ``"stations"`` holds one row per depth station with every quantity of
        the table in SI units; with ``variants=True`` the rows "before
        derating, with ..." of the table are added (each is a protocol search
        of its own and takes as long as the stations).
        """
        out: dict[str, Any] = dict(
            basis_id=basis.basis_id(),
            method=self.method.name,
            cassette=self.plate.name,
            magnet_mass_kg=self.plate.mass_kg,
            stations=self.operating_points(),
        )
        if variants:
            out["variants"] = {
                name: self.operating_points(**arguments)
                for name, arguments in self.variants().items()
            }
        return out


def cassettes(method: Method | None = None) -> dict[int, Head]:
    """The cassettes that fit the frame of the design basis, by their cubes along B0."""
    counts = (
        int(_inputs.number("plate_cubes_along_b0_count")),
        *(int(n) for n in _inputs.numbers("plate_alternative_cubes_along_b0_count")),
    )
    return {count: Head.from_basis(count, method) for count in counts}
