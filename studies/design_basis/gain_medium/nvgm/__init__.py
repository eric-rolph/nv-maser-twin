"""nvgm: small reusable models of the NV-diamond maser gain medium.

Modules
-------
constants  physical constants and NV parameters, each with its source
levels     exact ground/excited-state spin Hamiltonians, four orientations,
           transition frequencies, microwave matrix elements, tolerances
pump       optical pumping: analytic three-level reduction, classical
           seven-level rate model and a Lindblad model with 14N/15N
maser      cavity QED of the gain medium: g0, cooperativity, magnetic Q,
           threshold, output power, exact reflection-amplifier gain,
           bandwidth and noise temperature
linewidth  T2* and line shape versus nitrogen, NV and 13C content

Units: frequencies in MHz inside levels/pump unless a name says otherwise,
SI in maser.  Written for the 2026-12-28 design-basis panel (key gain_medium).
"""
