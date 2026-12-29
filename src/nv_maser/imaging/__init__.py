"""The imaging head: one calculator for field, coil, sequence and SNR.

This package is the single SNR path of the twin (REQ-TWN-005 of the design
basis). It was ported from the calculator of the imaging panel
(``studies/design_basis/imaging``) and reproduces the chief check c1 of the
basis in force; every number it gives is from a model, nothing was built or
measured.

``head``
    :class:`~nv_maser.imaging.head.Head`: plate, RF coil, gradient board and
    limits built from the keys of the design basis; operating points at the
    depth stations; the three cassettes of one frame.
``plate``, ``magnets``
    the plate of stock cubes; the magnet families the panel compared, with the
    three-block magnet as an optional second head.
``coil``, ``coil_network``
    turns, fields, inductance and losses of the RF coil; the same coil
    calibrated on the solved eddy-current network of the second verification.
``cpmg``, ``calculator``, ``protocol``, ``tissue``, ``tank_shape``
    CPMG response in inhomogeneous B0 and B1; 3D fields with vector
    reciprocity and the echo; the protocol search; tissue table and
    magnetisation; pulses rounded by the tuned coil.
``gradients``
    wire paths of the two layers of the gradient board and their efficiency.
``acceptance``
    the requirements that depend on the signal; a head without signal fails
    all of them.
``relaxometry``, ``published``, ``export``
    curve fits for T1 and T2; published sensors computed with the calculator;
    the exports for the hardware repository.

Conventions: SI units; z is depth, z = 0 the skin, z > 0 tissue, the head at
z < 0; x is along B0. SNR is peak signal over rms noise.
"""
