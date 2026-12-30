"""Published single-sided sensors, computed with the calculator.

The calculator has no measurement of its own to stand on: nothing of this
design was built. What it can be held against are instruments that others
built and described. Each function models one of them from the numbers its
paper reports and returns what the calculator predicts next to what the paper
measured. The tests pin both.

Greer, Chen and Mandal 2019 (J. Magn. Reson. 308, 106591)
    **open**: the verdict depends on what the reported pulses mean. Read as a
    true 180 degree pulse, the 18 us refocusing pulse implies the B1 per
    ampere of the model within 0.3 %, and the image SNR per scan is 8.5
    against a reported "about 10". The paper lists a 13 us excitation pulse
    beside it and says that the two came from a sweep for the best signal;
    in this model the best pair is a true 90 degree pulse and one of 1.5
    times its length, so that reading (13 us = 90 degrees) is the likelier
    one. It implies 114 uT/A, which puts the model 44 % high, and an SNR of
    5.1. The paper's own field simulation (0.45 G/A at 6 mm) fits neither.
McDaniel et al. 2019 (the "MR Cap", Magn. Reson. Med. 82, 1946)
    the inductance agrees (3.35 against 3.5 uH); the winding resistance does
    **not** (0.33 against a measured 0.85 ohm). It is recorded as a
    disagreement: the geometry is only approximately known and the
    first-order proximity model is low for a Litz bundle.
Sherman et al. 2024 (Nat. Commun. 15, 440)
    a plausibility bound only: 69 predicted for the 160 averages the paper
    reports, against a reported "more than 150". The model is low by a factor
    of 2.2 or more, with a receive window the paper does not give.

None of the three is an absolute check of the SNR path.

The reported numbers are literature (L); the predictions are model (M).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._const import GAMMA, GAMMA_BAR, KB, MM, MU0
from .calculator import Limits, Probe, make_grid, noise_density
from .coil import Coil
from .cpmg import cpmg_asymptote
from .tissue import m0_per_tesla

#: Noise temperature assumed for the preamplifier of a published instrument (noise figure 1 dB), K.
ASSUMED_PREAMPLIFIER_K = 75.0


def _uniform_gradient(b0_centre: float, gradient: float) -> Any:
    """B0 along x with a uniform gradient along depth; z = 0 is the selected slice."""

    def field(points: Any) -> Any:
        out = np.zeros((len(points), 3))
        out[:, 0] = b0_centre + gradient * np.asarray(points)[:, 2]
        return out

    return field


def _slab(probe: Probe, half_xy: float, half_z: float, n_axis: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Grid and fields of a slab centred on the slice plane z = 0 of a local frame."""
    grid = make_grid(0.0, half_xy=half_xy, dxy=0.25 * MM, zspan=half_z, dz=0.02 * MM, quadrant=False)
    grid["z"] = np.arange(-half_z, half_z + 1e-9, 0.02 * MM)
    fld = probe.fields(0.0, grid)
    fld["axis_z"] = np.linspace(-half_z, half_z, n_axis)
    line = np.stack([0 * fld["axis_z"], 0 * fld["axis_z"], fld["axis_z"]], 1)
    fld["axis_b0"] = np.linalg.norm(probe.b0_func(line), axis=1)
    fld["axis_b1p"] = np.abs(probe.coil.b1(line)[:, 2])
    return grid, fld


def _echo_energy(echo: dict[str, Any], scale: float, half_window_s: float) -> float:
    """Energy of the echo inside the acquisition window, V^2 s."""
    t, signal = echo["t"], echo["s"] * scale
    dt = t[1] - t[0]
    mid = len(t) // 2
    half = int(round(half_window_s / dt))
    return float(np.sum(np.abs(signal[mid - half : mid + half + 1]) ** 2) * dt)


#: What the two pulses of Greer 2019 may mean: t90 / t180 as run, and the angle
#: the 18 us refocusing pulse turns on resonance over 180 degrees.
GREER_READINGS: dict[str, tuple[float, float]] = {
    "refocusing_is_180_excitation_half": (0.5, 1.0),
    "refocusing_is_180_excitation_13us": (13.0 / 18.0, 1.0),
    "excitation_13us_is_90": (13.0 / 18.0, 18.0 / 26.0),
}


def greer_2019() -> dict[str, Any]:
    """Greer, Chen and Mandal 2019: a 7.93 MHz single-sided imager with pure phase encoding.

    Reported (L): 7.93 MHz at 6 mm, static gradient 2.2 T/m, coil of 2 layers
    x 3 turns, inside diameter 9 mm, outside 13.1 mm, 2 ohm, 534 nH; its
    tables 4 and 5: 63.1 W for both pulses, excitation 13 us, refocusing
    18 us, echo spacing 200 us, 200 echoes; doped water with T2 = 60 ms, slice
    about 0.7 mm, 41 x 41 phase encodes, image SNR per scan about 10. The
    pulse lengths came from a sweep for the best signal, and the text says
    that the refocusing pulse is deliberately shorter than twice the
    excitation (best ratio 1.4 to 1.6). Its own field simulation gives about
    0.45 G/A (45 uT/A) at the centre at 6 mm.

    The B1 per ampere the instrument had follows from its pulses only with an
    assumption on the angles they turn, so three readings are returned
    (``"readings"``, names in :data:`GREER_READINGS`):

    * the refocusing pulse is a true 180 degree pulse and the excitation half
      as long (9 us, not what the paper lists): the reading of the imaging
      memo; B1 agrees within 0.3 % and the SNR per scan is 8.5;
    * the same with the listed 13 us excitation: SNR per scan 7.1;
    * the excitation is a true 90 degree pulse, so that 18 us turns 125
      degrees and B1 per ampere, on transmit and on receive, is 18 / 26 of
      the first reading: the model is 44 % high, SNR per scan 5.1.

    :func:`best_pulse_angles` says which of them a sweep for the best signal
    would have found: the third.

    Assumed here: uniform lateral B0 (their map shows about 1 mT of
    structure), all of the 63.1 W in the 2 ohm of the coil, a 1 dB
    preamplifier, an acquisition window of two pulse lengths, one scan = one
    complex k-space, noise as the true per-component sigma. The paper does not
    say which of two fields of view the SNR belongs to; both are returned.
    """
    f0, gradient, resistance, power = 7.93e6, -2.2, 2.0, 63.1
    t_excitation, t180 = 13e-6, 18e-6
    current = math.sqrt(2 * power / resistance)
    radii = np.linspace(4.5 * MM + 0.34 * MM, 6.55 * MM - 0.34 * MM, 3)
    z_coil = -6.0 * MM  # the slice is 6 mm above the coil plane
    shield = z_coil - 3.175 * MM  # copper one 3.175 mm board below the coil
    turns = [(0.0, 0.0, z_coil, float(r), 1.0) for r in radii] * 2
    coil = Coil(turns, ("solid", 0.3e-3), shield_z=shield, name="greer")
    centre = np.array([[0.0, 0.0, 0.0]])
    b1_model = float(coil.b1(centre)[0, 2])
    b1_free = float(Coil(turns, ("solid", 0.3e-3)).b1(centre)[0, 2])
    b0 = f0 / GAMMA_BAR
    probe = Probe(_uniform_gradient(b0, gradient), coil, "greer2019")
    grid, fld = _slab(probe, 10 * MM, 1.5 * MM, 601)
    emf_scale = 2 * np.pi * f0 * m0_per_tesla(295.15) * b0
    noise = 4 * KB * (295.0 * resistance + ASSUMED_PREAMPLIFIER_K * resistance)
    echo_spacing, echoes, t2 = 200e-6, 200, 0.060
    rate = 1 / t2 + (GAMMA * gradient * echo_spacing) ** 2 * 2.1e-9 / 12
    k = np.arange(1, echoes + 1)
    sum_gain = float(np.sum(np.exp(-k * echo_spacing * rate)) / math.sqrt(echoes))
    encodes = 41.0
    readings = {}
    for name, (ratio90, turn) in GREER_READINGS.items():
        limits = Limits(t_pre=ASSUMED_PREAMPLIFIER_K, ratio90=ratio90)
        # fields in units of the B1 for which 18 us is a 180 degree pulse
        seen = dict(fld, b1p=fld["b1p"] * turn, axis_b1p=fld["axis_b1p"] * turn)
        found = {}
        for label, radius in (("central_1mm2", 0.5642 * MM), ("tube_9mm", 4.5 * MM)):
            echo = probe.echo(seen, grid, 0.0, t180, limits, window=(1.5 * MM, radius))
            found[label] = math.sqrt(_echo_energy(echo, emf_scale, 1.0 * t180) / noise)
        per_mm2 = found["central_1mm2"] * sum_gain
        implied = turn * 2 * np.pi / (GAMMA * t180 * current)
        readings[name] = dict(
            excitation_s=ratio90 * t180,
            refocusing_angle_deg=180.0 * turn,
            b1_per_ampere_implied_T_per_A=implied,
            b1_model_over_implied=b1_model / implied,
            slice_thickness_model_m=echo["fwhm"],
            snr_single_echo_9mm_tube=found["tube_9mm"],
            # pixel SNR = density x pixel area x sqrt(number of encodes), 41 x 41 encodes
            image_snr_per_scan_fov_25mm=per_mm2 * 25.0**2 / encodes,
            image_snr_per_scan_fov_13p5mm=per_mm2 * 13.5**2 / encodes,
        )
    return dict(
        excitation_reported_s=t_excitation,
        refocusing_reported_s=t180,
        b1_per_ampere_model_T_per_A=b1_model,
        b1_per_ampere_model_free_space_T_per_A=b1_free,
        b1_per_ampere_simulated_by_the_paper_T_per_A=45e-6,
        slice_thickness_reported_m=0.7e-3,
        echo_sum_gain=sum_gain,
        image_snr_per_scan_reported=10.0,
        readings=readings,
        verdict="open: agrees if 18 us is a true 180 degree pulse, not if 13 us is a true 90 degree pulse",
    )


def best_pulse_angles() -> dict[str, float]:
    """The pulse pair of a CPMG train that gives the most signal at a fixed B1, by the model.

    A sample thicker than the slice in a uniform gradient; excitation and
    refocusing lengths are varied independently, as in a pulse-length sweep on
    an instrument, and the energy of the echo inside a window of two
    refocusing pulses is compared. Angles are those on resonance.
    """
    delta = np.linspace(-14.0, 14.0, 1401)  # offset over the nutation frequency of the fixed B1
    times = np.linspace(-1.5, 1.5, 151)  # in units of a true 180 degree pulse
    phases = np.exp(1j * np.pi * np.outer(times, delta))
    energy = {}
    for t90 in np.arange(0.30, 0.86, 0.05):
        for t180 in np.arange(0.50, 1.16, 0.05):
            # the response is tabulated in units of the B1 that makes t180 a 180 degree pulse
            echo, _ = cpmg_asymptote(delta * t180, np.full_like(delta, t180), ratio90=t90 / t180)
            inside = np.abs(times) <= t180 + 1e-9
            energy[t90, t180] = float(np.sum(np.abs(phases @ echo)[inside] ** 2))
    t90, t180 = max(energy, key=lambda pair: energy[pair])
    best = energy[t90, t180]

    def relative_snr(pair: tuple[float, float]) -> float:
        nearest = min(energy, key=lambda p: abs(p[0] - pair[0]) + abs(p[1] - pair[1]))
        return math.sqrt(energy[nearest] / best)

    return dict(
        excitation_deg=180.0 * float(t90),
        refocusing_deg=180.0 * float(t180),
        refocusing_over_excitation=float(t180 / t90),
        **{name: relative_snr((ratio * turn, turn)) for name, (ratio, turn) in GREER_READINGS.items()},
    )


def mcdaniel_2019() -> dict[str, Any]:
    """McDaniel et al. 2019 (MR Cap): a 4-turn Litz coil, measured 3.5 uH and 0.85 ohm at 2.67 MHz.

    Reported (L): 4 turns of Litz 195 x AWG 42 (63.3 um strands) in a 1 mm
    bundle, coil about 0.1 m across. Assumed here: a flat spiral of mean
    diameter 0.1 m at 2 mm pitch; the geometry is only approximately known.

    The inductance agrees within 5 %. The winding resistance is a recorded
    disagreement: the model gives 0.39 of the measured value.
    """
    radii = (0.047, 0.049, 0.051, 0.053)
    litz = Coil([(0.0, 0.0, 0.0, r, 1.0) for r in radii], ("litz", 195, 63.3e-6, 1.0e-3))
    r_strand, r_proximity = litz.r_conductor(2.67e6)
    solid = Coil([(0.0, 0.0, 0.0, r, 1.0) for r in radii], ("solid", 1.0e-3))
    measured_l, measured_r = 3.5e-6, 0.85
    model_r = r_strand + r_proximity
    return dict(
        inductance_model_H=litz.inductance(),
        inductance_measured_H=measured_l,
        resistance_model_ohm=model_r,
        resistance_strand_part_ohm=r_strand,
        resistance_proximity_part_ohm=r_proximity,
        resistance_measured_ohm=measured_r,
        resistance_model_over_measured=model_r / measured_r,
        resistance_same_coil_solid_wire_ohm=sum(solid.r_conductor(2.67e6)),
        resistance_verdict="disagreement",
    )


def sherman_2024() -> dict[str, Any]:
    """Sherman et al. 2024: in-vivo calf muscle at 0.196 T, SNR above 150 in 10 minutes.

    Reported (L): 0.196 T at 8 mm above the magnet, gradient about 1 T/m, a
    homogeneous region of 67.5 mm3 with a 1.5 mm slice, coil of 8 turns, 16 mm
    diameter, AWG 32 on 0.5 mm of AlN on the array; CPMG with 8192 echoes at
    65 us, 12 us pulses and 16 points per echo; scans of 16 averages that take
    about one minute, ten of them per subject: 160 averages in the 10 minutes.

    Assumed here: a uniform 1 T/m gradient over a region of 3.8 mm radius, the
    coil as 8 close-wound loops 0.6 mm above a conducting plane (the
    first-order proximity model is low for touching turns) and a 16 us window,
    which the paper does not report. A plausibility bound, not a validation:
    the prediction is 0.46 of the reported lower bound. The imaging memo has
    0.73 because it assumed a repetition of 1.5 s, 400 averages, where the
    paper reports the averages.
    """
    b0 = 0.196
    f0 = b0 * GAMMA_BAR
    turns = [(0.0, 0.0, -8 * MM + 0.5 * MM + 0.12 * MM + i * 0.25 * MM, 8 * MM, 1.0) for i in range(8)]
    coil = Coil(turns, ("solid", 0.202e-3), shield_z=-8 * MM, name="sherman")
    resistances = coil.resistances(f0, 0.55)
    probe = Probe(_uniform_gradient(b0, -1.0), coil, "sherman2024")
    limits = Limits(t_pre=ASSUMED_PREAMPLIFIER_K)
    grid, fld = _slab(probe, 6 * MM, 3 * MM, 1201)
    # lateral extent of their homogeneous region: 67.5 mm3 / 1.5 mm = 45 mm2, radius 3.8 mm
    echo = probe.echo(fld, grid, 0.0, 12e-6, limits, window=(3 * MM, 3.8 * MM))
    emf_scale = 2 * np.pi * f0 * m0_per_tesla(310.15) * b0 * 0.8
    snr_echo = math.sqrt(_echo_energy(echo, emf_scale, 8e-6) / noise_density(resistances, limits))
    averages = 10 * 16
    predicted = snr_echo * math.sqrt(averages)
    reported_lower_bound = 150.0
    return dict(
        coil_resistance_ohm=resistances["R_total"],
        coil_inductance_H=resistances["L"],
        coil_q=resistances["Q"],
        b1_per_ampere_T_per_A=fld["b1p_c"],
        snr_single_echo_muscle=snr_echo,
        slice_fwhm_m=echo["fwhm"],
        averages_in_10min_reported=averages,
        snr_10min_predicted=predicted,
        snr_10min_reported_lower_bound=reported_lower_bound,
        predicted_over_reported_lower_bound=predicted / reported_lower_bound,
        verdict="bound",
    )


def draft_corrections() -> dict[str, Any]:
    """Three numbers of the old architecture draft (its section 8), as they should have been.

    The draft computed a 2 mm voxel 20 mm under a 5-turn loop of 15 mm radius
    at 50 mT. Its equilibrium magnetisation was low by a factor of 9,130, its
    B1 per ampere by a factor of 10 and its signal voltage by a factor of
    115,000.
    """
    b0, radius, turns, depth, voxel = 0.05, 15 * MM, 5, 20 * MM, 8e-9
    m0 = m0_per_tesla(310.15) * b0
    b1 = MU0 * turns * radius**2 / (2 * (radius**2 + depth**2) ** 1.5)
    emf = 2 * np.pi * GAMMA_BAR * b0 * m0 * voxel * b1
    draft = dict(m0_A_per_m=1.69e-8, b1_T_per_A=4.52e-6, emf_V=6.5e-15)
    return dict(
        m0_A_per_m=m0,
        b1_T_per_A=b1,
        emf_V=emf,
        draft=draft,
        factor=dict(
            m0=m0 / draft["m0_A_per_m"], b1=b1 / draft["b1_T_per_A"], emf=emf / draft["emf_V"]
        ),
        # a 2 mm slab in the draft's own 2 to 5 T/m (3 T/m taken) spans this bandwidth, not 10 kHz
        bandwidth_of_2mm_slab_at_3T_per_m_Hz=GAMMA_BAR * 3.0 * 2e-3,
    )
