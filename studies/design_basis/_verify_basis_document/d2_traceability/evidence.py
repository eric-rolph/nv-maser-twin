"""Hand-made part of the traceability audit d2: for each requirement the passage of the cited evidence that was
opened, and the verdict.  run.py checks that every quoted passage exists in the named file.

Verdicts
  confirmed        the requirement value is what the cited evidence says
  confirmed*       the value is what the evidence says, with a remark (conditions, an unnamed change, a citation slip)
  changed, stated  the basis changed the evidence value and says so in the requirement, in section 5 or in 10.2
  differs          the value differs from the cited evidence and the document does not say so
  unsupported      the cited evidence does not contain the value, or does not exist
"""
R = "docs/design-basis/research/"
GM, RX, RES, MM, IMG, SYS = R + "gain_medium.md", R + "receive_architecture.md", R + "resonator.md", R + "maser_magnet.md", R + "imaging.md", R + "system.md"
VM, VI, VMS = R + "_verify_maser.md", R + "_verify_imaging.md", R + "_verify_magnet_system.md"
AUD = "docs/audit/2026-12-28/raw/read_cross-repo.json"


def E(verdict, note, *quotes):
    return dict(verdict=verdict, note=note, quotes=list(quotes))


# ------------------------------------------------------------------------------------------- the random sample (60)
SAMPLE = {
    "REQ-SYS-005": E("confirmed", "identical to SYS-20", (SYS, "| SYS-20 | Tether | 2.0 m; 3 × RG400; 2 × AWG 18 pair; 10 × AWG 26; ±5 V; ≤ 0.30 kg/m; no ferrite within 0.3 m of the head |")),
    "REQ-SYS-010": E("confirmed", "the eight conditions of section 10.3 are those of SYS 4.13, with 0.36 m updated to 0.40 m and V1 to V15 to T-V1 to T-V18",
                     (SYS, "What must be true before the head touches a person:"), (SYS, "Every person within 0.36 m has been screened")),
    "REQ-PLT-008": E("confirmed*", "0.31 mm is the 95th percentile of builds, for the 6-along plate; the requirement prints it as 'rms at 10 mm' without the percentile",
                     (SYS, "distorted in depth over the 15 mm window by 0.74 / 0.31 / 0.16 / 0.10 mm rms (95th percentile of builds)"),
                     (SYS, "sorted (±0.5 %, ±0.5°, ±0.05 mm) for 10 mm")),
    "REQ-RFC-001": E("confirmed", "IMG-011; inductance 0.497 uH by the verifier; the two-layer Litz coil is refuted by VI 22",
                     (IMG, "| IMG-011 | RF coil | flat spiral, 5 turns, radii 9 to 18 mm, 1.0 mm solid Cu, L ≈ 0.50 µH |"), (VI, "**refuted** for the probe head")),
    "REQ-RFC-003": E("confirmed", "VI-005 and decision V7 (continuous foil; radial slots only if any)",
                     (VI, "| VI-005 | RF shield | continuous copper, ≥ 35 µm, 4.5 mm behind the coil |"), (VI, "If slots are kept they must be radial.")),
    "REQ-RFC-015": E("confirmed", "SYS-04; 45.7 and 41.7 C are in the table of SYS 4.3",
                     (SYS, "| SYS-04 | Thermal conductivity of the coil former (44 mm × 5 mm under the coil) | ≥ 2; goal ≥ 20 | W/m/K |"),
                     (SYS, "| coil 1.0 W, former of 0.5 / 1 / 2 / 3 / 5 / 10 W/m/K | 43.5 / 42.4 / 41.7 / 41.4 / 41.2 / 41.0 |")),
    "REQ-RFC-016": E("confirmed*", "65 to 89 mA belongs to the tank voltages and frequencies of the 6-along plate; the same estimate with the c1 values of the "
                                   "8-along cassette gives 29 to 57 mA r.m.s. (computed in run.py).  The limit and the 5 % Q loss are as in the memo",
                     (SYS, "65 mA (248 V, 3.68 MHz) to 89 mA (392 V, 3.19 MHz) r.m.s. during pulses"), (SYS, "coil Q with and without the screen: loss ≤ 5 %")),
    "REQ-RCV-003": E("confirmed", "RX-003; the SNR cost of larger losses is the verifier's (claim 17)",
                     (RX, "| RX-003 | Loss between coil terminals and first transistor (T/R switch, protection, leads) | ≤ 0.15 | dB |"),
                     (VI, "0.3 / 0.5 / 1.0 dB give 98.3 / 96.1 / 90.7 % of the baseline SNR")),
    "REQ-RCV-008": E("confirmed", "RX-011", (RX, "2 channels, 16 bit, direct sampling at f")),
    "REQ-RCV-009": E("confirmed", "RX D1 and D7", (RX, "Red Pitaya SDRlab 122-16 direct sampling under MaRCoS"), (RX, "Use the second SDRlab input for the interference reference.")),
    "REQ-EMI-001": E("confirmed*", "limit and goal as RX-012, band as VI-009 recomputed for the real stack.  The verifier's caveat that the 85 -> 1.25 figure "
                                   "is relative to the 50 ohm noise floor, not to coil thermal noise, is not carried: the requirement is in units of thermal noise",
                     (RX, "| RX-012 | Noise with subject in place, unshielded room, after all mitigation | ≤ 1.25 (goal 1.10) | × thermal |"),
                     (VI, "The 85 → 1.25 figure is relative to \"the 50-ohm noise floor\", not to coil thermal noise"), (RX, "| Lena et al. 2026 | 47 mT; 85 → 1.25 times; 55 → 25 → 1.2 times | arXiv abstract |")),
    "REQ-EMI-002": E("confirmed", "RX-013", (RX, "| RX-013 | Hardware rejection of body-coupled interference | ≥ 40 | dB |")),
    "REQ-EMI-004": E("confirmed", "RX-015", (RX, "a 5 % coupling change with stale weights leaves 4.4× thermal")),
    "REQ-EMI-005": E("confirmed", "RX-016", (RX, "| RX-016 | Switching converters in the probe head | none; elsewhere no harmonic inside")),
    "REQ-SEQ-007": E("confirmed", "VI-004; the 5 % loss is for the 0.6 mm slice of the 6-along plate, the 8-along slices are thicker",
                     (VI, "| VI-004 | Velocity of tissue relative to the magnet along depth during an echo train | ≤ 2 | mm/s |"),
                     (VI, "| 10 mm, one frequency | 0.61 | 0.984 | 0.976 | 0.952 | 0.856 | 0.692 |")),
    "REQ-SEQ-009": E("confirmed*", "value as IMG-026 and SYS conclusion 5; VI 12 confirms the imaging memo's SAR.  The second confirmation cited, 'VMS', does not exist: "
                                   "the magnet-and-system verification has no SAR check (the word does not occur in that report)",
                     (IMG, "| IMG-026 | Local 10 g SAR, any protocol | ≤ 1 (model ≤ 0.50) | W/kg |"), (SYS, "Local 10 g SAR at 1 W is 0.38 W/kg"),
                     (VI, "| 12 | imaging | Local 10 g SAR ≤ 0.50 W/kg, point maximum 4.5 W/kg | **confirmed** |")),
    "REQ-SAF-002": E("confirmed", "SYS-06", (SYS, "| SYS-06 | Face-temperature trip, sensor on the former under the coil | 41 ± 0.5, acts without software | °C |")),
    "REQ-GMD-001": E("confirmed", "GM-01, VM 1", (GM, "| GM-01 | transition used | ms = 0 (upper) to ms = -1 (lower), B0 along one <111> |"), (VM, "102.409, 154.862, 452.096 mT")),
    "REQ-GMD-002": E("confirmed", "GM-02, VM 452.096", (GM, "452.10 for 9.800 GHz (D = 2870 MHz, gamma = 28.025 MHz/mT); 452.04 with Felton's constants")),
    "REQ-GMD-004": E("confirmed*", "0.5 degree as GM-05 and MM-04.  GM-05a (tilt x spread of field direction at most 0.021 degree^2, confirmed by the maser verifier) is not carried",
                     (GM, "| GM-05 | tilt of B0 from <111> | at most 0.5 (L band: 0.3) | degree |"), (GM, "| GM-05a | tilt x spread of field direction over the diamond | at most 0.021 (L band: 0.011) | degree^2 |")),
    "REQ-GMD-005": E("confirmed", "GM-06, MM-05", (GM, "| GM-06 | field drift during a measurement | at most 2.3, i.e. 5 ppm (L band: 15 ppm); requires a lock | uT |"),
                     (MM, "| MM-05 | field drift at the diamond with the lock closed | at most 2.3 (64.5 kHz) | uT |")),
    "REQ-GMD-007": E("confirmed", "RES D2, geometry confirmed by VM 21.  The ellipse fits the 3.0 x 3.0 mm plate with its axes on the diagonals (half-extent 1.40 mm)",
                     (RES, "two standard {100} plates tilted by 35.26 degrees (mount C)"), (RES, "give 6.05 mm3, a pump path of 1.10 mm (0.55 per face), pump ratio 1.74"),
                     (VM, "axis.[111] = 7e-17; refraction 24.98 degrees; 1.103 mm; 1.736; 4.513")),
    "REQ-GMD-008": E("confirmed", "GM-11, RES-01", (GM, "| GM-11 | angle between B1 and B0 | 90 +- 10 (cos^2 loss 3 %) | degree |")),
    "REQ-GMD-011": E("confirmed", "VM-03", (VM, "unpumped absorption of the aligned line resolved to 2e-8 in 1/Q; expected 1.1e-6 at the nominal NV- density, 2.8e-7 if only a quarter of the spins take part")),
    "REQ-RES-002": E("confirmed", "RES-02, VM 15 and 16", (RES, "| RES-02 | resonance with diamond, rods, spacers and coupling in place, after lapping | 9.800 +- 0.010 | GHz |"),
                     (VM, "9.79995 to 9.80001 GHz")),
    "REQ-RES-003": E("confirmed", "RES-03 with the planning range of VM 18",
                     (RES, "at least 20,000 (model 27,900; 24,700 with a surface-resistance factor 1.5; 21,800 with the second-source ceramic)"),
                     (VM, "Planning value until a ring is measured: Q0 21,800 to 23,800, Q0 x eta 1,800 to 1,970")),
    "REQ-RES-005": E("confirmed*", "RES-06 asked for Q of at least 35,000; the basis asks for a guaranteed 25,000 after VM 18.  Neither maker's page read by the verifier "
                                   "guarantees 25,000 for tau_f codes 0 to 2: the catalogue guarantees a fixture Q of 22,000 (code 0) to 25,500 (code 4), the second source "
                                   "states a typical 25,000.  The value stands or falls with the quotation of owner item 3",
                     (RES, "eps_r 24.0 +- 0.5; Q at least 35,000 at 10 GHz (Q x f 350,000 GHz); tau_f code 0 to +2 ppm/K; thermal conductivity at least 4 W/m/K"),
                     (VM, "unloaded Q minimum 22,000 (code 0) to 25,500 (code 4)"), (VM, "typical Q 25,000 at 10 GHz")),
    "REQ-RES-006": E("confirmed", "RES-07, sensitivities confirmed by VM 16",
                     (RES, "outer diameter 6.290 for eps 24.0 (33 um smaller per per cent of permittivity above 24.0), +-0.02; bore 3.00 +0.05/-0; height 4.20 as ordered"),
                     (VM, "-13.15; +5.78; -4.48; -43.97; -10.6 kHz/K")),
    "REQ-RES-008": E("confirmed", "RES-10 with the dimension table of the memo; VM-06 asks to bound the assumed loss tangents",
                     (RES, "| spacer tubes, 2 | fused silica | outside 6.0, inside 5.0, length 4.00, between ring face and end plate |"),
                     (VM, "fused silica 1e-4, illuminated NV diamond 2e-5, sapphire 8.5e-6")),
    "REQ-RES-009": E("confirmed", "RES D6, VM V-D7", (RES, "a 2 x 2 mm loop on 0.047-inch semi-rigid cable through one end plate, parallel to the axis at 3.6 mm radius"),
                     (VM, "keep RES-15 (Q_e 850 to 23,000) and build both cables from the start")),
    "REQ-RES-013": E("differs", "RES-16 gives 21.4 mm for the +-4 degree tilt and 23.4 mm for 1.7 mm of air; the requirement (and IF-07) attach '1.7 mm of air' to 21.4 mm, which leaves 0.7 mm",
                     (RES, "free cylinder needed at least 21.4 diameter (tilt +-4 degrees), 23.4 for 1.7 mm of air")),
    "REQ-RES-014": E("confirmed", "RES-21, VM 24 (0.346 ms)", (RES, "| RES-21 | eddy time constant of the can for the lock field | at most 0.4 | ms | M s5: 0.35 |"),
                     (VM, "58.57 GHz; 10.51; 9.15; 3.32; 0.346 ms")),
    "REQ-MAG-001": E("confirmed", "MM-07, -09, -10, -11; rebuilt by VMS 3", (MM, "60 pieces 7.00 x 7.00 x 36.00, faces ground to +-0.05, magnetised across 7 mm"),
                     (MM, "18.162 (12 bars), 29.658 (18 bars); outer radius re-cut for the lot, -11.6 mT per mm, 0.95 mm available"),
                     (VMS, "Rebuilt from the text: 452.105 mT, 0.88 uT (0.82 uT over the mount-C slab), 26.88 / 69.18 / 72.48 mm, 0.8785 kg")),
    "REQ-MAG-003": E("confirmed", "MM-08", (MM, "| MM-08 | bar acceptance | moment within +-1 %, direction within +-1 degree, each bar measured on three axes |")),
    "REQ-MAG-004": E("confirmed", "MM-01, MM-09", (MM, "| MM-01 | field at the diamond | 452.10 (L band: 154.86) | mT |")),
    "REQ-MAG-005": E("confirmed", "MM-12; verifier 26.88 / 69.18 / 72.48 mm, 0.8785 kg", (MM, "clear bore at least 26.8, outside diameter 69.2, length 72.5; 0.88 kg")),
    "REQ-MAG-006": E("confirmed*", "251 N, 28.7 N, 0.27 N m, 1.25 J as VMS-05.  The 284 N of the approved alternate XC (same row of VMS-05) is not in the requirement, "
                                   "although DB-19 allows XC to be substituted at procurement",
                     (VMS, "251 (XA), 284 (XC); 204 / 150 / 80 / 40 N at 1 / 2 / 5 / 10 mm (XA); closing work 1.25 J"), (VMS, "Bar: 28.7 N, 0.268 N m")),
    "REQ-MAG-010": E("confirmed", "VMS-11", (VMS, "-169 (aluminium jig), -192 (PEEK jig)")),
    "REQ-SHM-001": E("confirmed", "MM-14 with VMS-09",
                     (MM, "60 sites (12 azimuths x 5 rows at z = 0, +-4, +-8 mm) on 12.2 mm radius; up to 4 NdFeB cubes of 1 mm per site, either polarity, HcJ at least 1,353 kA/m"),
                     (VMS, "moment known within 10 % (weighed or measured), or three map passes")),
    "REQ-SHM-004": E("confirmed", "MM-17", (MM, "ODMR or EPR line width that resolves a 5 % width change (2 uT rms); 48 spectra per shim cycle")),
    "REQ-SHM-005": E("confirmed", "3 uT is the allocation of MM-02; medians 2.0 to 2.1 (memo) and 1.5 to 1.9 (verifier, on the slab); 90th percentile 2.9 (specified bars) and 3.0 (catalogue bars): "
                                  "about one build in ten of catalogue bars ends above the limit",
                     (MM, "| after the ODMR coil shim | 2.0 uT, 2.9 uT, 100 % / 99 % | 2.1 uT, 3.0 uT, 100 % / 99.5 % |"),
                     (VMS, "| tray + coils set for the slab, scored on the slab | 1.5 (100 % / 98 %) | 1.6 (100 % / 99 %) | 1.9 (100 % / 97 %) | - |")),
    "REQ-SHM-007": E("confirmed", "MM D6, VMS 9", (MM, "Keep one or two Hall parts only for polarity and gross-strength checks during assembly"),
                     (VMS, "Data sheet revision 012 of 18 Nov 2025: saturation onset 50 mT")),
    "REQ-LCK-001": E("confirmed", "MM-18, VMS 8", (MM, "at least +-1.0 mT at no more than 1 W; 1.75 mT/A; L/R at most 2 ms; non-uniformity at most 200 ppm of the trim"),
                     (VMS, "1.749 mT/A, 84.8 m, 2.90 ohm, 0.948 W (hand formulas)")),
    "REQ-LCK-002": E("confirmed", "MM-19, VMS 8 (rotation -1.563 mT at 10 degrees and -3.513 mT at 15 degrees)",
                     (MM, "at least +1.5 / -2 mT by rotation of the outer layer (0 to 15 degrees), settable to 0.1 degree")),
    "REQ-LCK-003": E("confirmed*", "loop numbers as MM-20.  The basis says 'VMS 13: 0.3 to 0.9 uT rms holds at 3 m without a can': the verifier states this for the distance criterion "
                                   "(2.94 and 2.70 m), not for the lock residual, and has no lock run at 3 m.  By 1/d^3 the disturbance at 3.2 m (0.92 uT) equals the case "
                                   "'1 m behind a factor 34' that both reproduce (0.92 / 0.30 uT rms), so the statement holds as an estimate (E), not as a cited result",
                     (MM, "unity gain 3 to 10 Hz; discriminator noise at most 0.4 uT/rtHz (0.1 if unshielded at 1 m, then 30 Hz); capture range +-11 uT"),
                     (VMS, "\"3 m without a can\" is unaffected (2.94 and 2.70 m)"), (VMS, "| 34 (memo's case) | 0.92 / 0.30 | 1.73 / 0.42 | 3.44 / 0.78 |")),
    "REQ-PMP-001": E("confirmed", "GM-18 and SYS 4.5", (GM, "| GM-18 | pump wavelength | 520 to 532 | nm |"), (SYS, "with a feature 3.8(4) nm wide at 521 nm"),
                     (SYS, "so the diode should be selected or temperature-tuned to 525 nm or longer (E)")),
    "REQ-PMP-002": E("confirmed", "SYS-31, VMS 16", (SYS, "1.41 nominal (1,000 /s at the least-pumped NV); 2.33 available"),
                     (VMS, "1.407 W, 1.265 W, 1.809 W; 1.730 and 9.87; 2.81 W; 1,659 /s and 2.097 W")),
    "REQ-PMP-003": E("confirmed", "SYS-32, GM-22", (SYS, "linear, within ±15° of perpendicular to B0 (loss 7 %); ratio ≥ 20:1")),
    "REQ-PMP-004": E("confirmed", "SYS-33, RES-17", (SYS, "2.5 mm, flat within ±20 %, each end within ±10 % of half the power"),
                     (RES, "along the axis from both ends; clear aperture 3.0; beam 2.5, polarised perpendicular to B0")),
    "REQ-PMP-005": E("confirmed", "GM-21, RES-18, VM 21", (RES, "at most 1.26 for pumping from both ends (ratio 2); mount C: 1.10")),
    "REQ-PMP-007": E("confirmed", "SYS-42; 0.15 W of red per tube out of 0.92 W in all directions", (SYS, "dichroic or tilted absorber rated for 0.15 W of red and 0.12 W of green"),
                     (SYS, "up to 0.92 W of red fluorescence in all directions at full power, 0.15 W of it along each beam tube")),
    "REQ-THM-005": E("confirmed", "RES-14: +-5 K x 10 kHz/K = 50 kHz", (RES, "| RES-14 | can temperature during a measurement | stable to +-5 | K | 50 kHz, 7 % of a 0.70 MHz loaded line (E) |")),
    "REQ-THM-006": E("confirmed", "SYS D8 and 4.6", (SYS, "Provision for Peltier clamps (set no lower than 18 °C)"),
                     (SYS, "They may be used only with the conducting jig, and not below about 18 °C because of condensation")),
    "REQ-LAS-001": E("confirmed*", "as SYS-40.  0.39 mW is the rounded-up form of the computed limit 0.385 mW (10 W/m2 through 7 mm)",
                     (SYS, "optical density ≥ 4 at 510 to 535 nm on every path; joints overlapped ≥ 10 mm; leak ≤ 0.39 mW through a 7 mm aperture"),
                     (VMS, "0.385 mW, 0.98 mW for 0.25 s, 3.591, 3.892 for two beams")),
    "REQ-MSR-008": E("confirmed", "VI-012", (VI, "input level reduced by ≥ 10 dB below the echo of the imaging protocol, or volume reduced")),
    "REQ-ELE-006": E("confirmed", "SYS D4 and 4.10", (SYS, "None of these trips may depend on the processor.")),
    "REQ-TWN-001": E("confirmed", "the audit file exists and states the finding", (AUD, "still describes the pre-ADR-033 placeholder device")),
    "REQ-TWN-002": E("confirmed", "GM D9 and its validation table", (GM, "g0 with 1/sqrt 2, Q_m without 1/2, line-shape factor"), (GM, "| C from g0 against Q_L/Q_m | 2e-16 relative | s3 |")),
    "REQ-TWN-007": E("confirmed", "RX D9", (RX, "add a conventional-preamplifier row to every SNR table")),
    "REQ-TWN-008": E("confirmed", "the audit file exists; the requirement is a statement of intent with no number to trace",
                     ("docs/audit/2026-12-28/raw/read_twin-quality.json", "twin")),
}

# ------------------------------------------------------------------------------------------- outside the sample
# Every other requirement that does not cite the chief was also read against its evidence; only those with a remark are listed.
OTHER = {
    "REQ-RCV-001": E("confirmed*", "325 K as RX-001.  The limits it is built from add to 300.5 + 25 = 325.5 K, and the memo's own value for a solid 5-turn coil is 325.4 K",
                     (RX, "| RX-001 | System noise temperature at the coil terminals, band centre, room-temperature coil, no interference | ≤ 325 | K | M s2: 312.6 K (Litz), 325.4 K (solid 5-turn) |")),
    "REQ-RFC-011": E("confirmed", "SYS-05.  1.0 W is a rating for sessions under about an hour with the minimum former: the steady state at 2 W/m/K is 41.7 C (memo) to 41.9 C (verifier) "
                                  "and the continuous allowance 0.78 to 0.83 W; the 41 C trip covers the difference",
                     (SYS, "| SYS-05 | Average RF power into coil and tank, hardware limit | ≤ 1.0; ≤ 0.75 with a cast former and sessions over 60 min | W |"),
                     (SYS, "cast filled epoxy of 2 W/m/K allows 0.78 W continuously and 1 W for 73 minutes")),
    "REQ-RFC-014": E("differs", "'added resistance 20 mohm max; Q 65 min' is SYS-21, written for the 6-along coil at 2.73 MHz (Q 81).  With the c1 coil of the 8-along cassette "
                                "the allowed 20 mohm gives Q 59 at 20 mm and 63 at 15 mm (computed in run.py): the two halves of the requirement cannot both be met",
                     (SYS, "equal branches, added resistance ≤ 20 mΩ, Q ≥ 65 at 2.73 MHz; reverse bias ≥ tank voltage; tank voltage ≤ 364 V per 800 V diode")),
    "REQ-GRD-005": E("confirmed", "IMG-033; the -0.03 % is in the eddy table of IMG 4.6 for the 35 um sheet at 10 mm, 500 us",
                     (IMG, "| Copper sheet 35 µm | −1.6 / −0.4 / −0.03 % | −7.0 / −1.7 / −0.1 % |")),
    "REQ-GMD-006": E("confirmed*", "GM-14.  The limit 0.40 equals the model value of the catalogue part, whose T2* is UNVERIFIED: no margin",
                     (GM, "| GM-14 | diamond: NV- density x T2*_eff | M at least 0.40 (DNV-B14 class: 2.3 ppm, 0.5 us) | ppm us | M, s5 |")),
    "REQ-GMD-010": E("changed, stated", "GM-23 asks 320 K at full pump; the basis asks 320 K at nominal heat and accepts 330 K at full power, citing VM-04",
                     (GM, "| GM-23 | diamond temperature at full pump | at most 320 (T1 at least 4.3 ms) | K |"), (VM, "state the real sink temperature of the probe and accept up to 330 K, or use diamond rods")),
    "REQ-THM-002": E("confirmed*", "13 K/W is RES-11 and the pass value of SYS step M5; SYS-36 asks 10.5.  Section 5 states the choice.  At 13 K/W the 320 K of REQ-GMD-010 "
                                   "holds only up to a room temperature of about 27 C, not 31 C (computed in run.py)",
                     (RES, "| RES-11 | thermal resistance diamond to can | at most 13; goal 10 | K/W |"),
                     (SYS, "| SYS-36 | Thermal resistance diamond to can; can to room | ≤ 10.5; ≤ 1.2 | K/W | M `s3_maser_thermal`: 10.0 and 0.97; RES-11, GM-24 |")),
    "REQ-THM-004": E("confirmed*", "RES-12.  '314 K thin, 345 K dry' compares two heat loads: 314.0 K is case S22 at 1.26 W, 344.8 K is case S29 at 1.72 W; at 1.26 W a dry bond gives about 333 K (E, scaled)",
                     (SYS, "| S29 dry-pressed bond | 344.8 | 301.9 | 0.52 |"), (SYS, "| **S22 recommended: 1.26 W, bond 3 µm, aluminium jig** | **314.0** | 301.4 | 0.01 |"),
                     (SYS, "| S0 panel value 1.72 W, 10 µm bond, PEEK jig, sinks 1.5 K/W | 322.4 | 301.9 | 0.52 |")),
    "REQ-LCK-004": E("confirmed*", "SYS-39.  'line +1.65 MHz within seconds' belongs to 1.72 W absorbed (-58 uT); at the nominal 1.26 W of this basis the same coefficient gives +1.20 MHz, at 2.10 W +2.0 MHz",
                     (SYS, "apply a feed-forward field of −34 µT per watt absorbed (−58 µT at 1.72 W)")),
    "REQ-MSR-002": E("changed, stated", "SYS step M8 asks an external Q inside 700 to 9,000; the basis uses the range 850 to 23,000 of RES-15 after VM V-D7",
                     (SYS, "gain ≥ 10 dB at an external Q inside 700 to 9,000, within ±3 dB of the twin"), (GM, "First-article target: gain 10 to 20 dB, bandwidth at least 100 kHz at 20 dB, noise temperature 100 to 300 K.")),
    "REQ-MAG-008": E("changed, stated", "0.05 K of SYS-38 replaces the 0.5 K of MM-21; section 5 says so", (SYS, "thermally conducting and slotted; temperature difference across the magnet ≤ 0.05")),
    "REQ-EMI-003": E("confirmed", "RX-014 and conclusion 11", (RX, "brings 100 times thermal to 1.00–1.07 times when there are at least as many references as strong interferers")),
    "REQ-SAF-006": E("confirmed", "SYS-17: 2 x (sqrt 2 x 600 + 1,500) = 4.7 kV", (SYS, "two means of patient protection at 600 V peak: test 4.7 kV r.m.s., 1 min")),
    "REQ-SHM-003": E("confirmed", "MM-16 with the map region of VMS-10", (VMS, "cover the real diamond: +-1.55 mm along B0, +-1.3 mm in the other two directions for mount C")),
    "REQ-MAG-007": E("confirmed", "VMS-06, VMS-07", (VMS, "| VMS-06 | registration of the half-stacks as assembled | tilt at most 0.3 mrad; lateral offset at most 0.05 mm |")),
    "REQ-MAG-009": E("confirmed", "VMS-08", (VMS, "| VMS-08 | nominal spread of XA with permeable bars (note to MM-02) | 1.9 (mu_r 1.05) to 3.0 (1.05 / 1.15) | uT |")),
    "REQ-RES-012": E("confirmed", "RES-20 as corrected by VM 19 and VM-01", (VM, "none within 1.0 GHz of 9.80 GHz; model for XF as drawn: 6.53 GHz (m = 0) and 10.87 GHz (m = 1)")),
    "REQ-RES-004": E("confirmed", "RES-04 as restated by the maser verifier", (VM, "at least 1,800; design value 1,800 to 2,000; upside 2,309 (tilted plates), 2,512 (strips)")),
    "REQ-TWN-004": E("confirmed", "RES conclusion 16 (3.2 and 19.7 %), VM 15", (RES, "is 3.2 % high for the TiO2 preset and 19.7 % high for the SrTiO3 preset")),
    "REQ-SYS-008": E("confirmed", "SYS-43; 74 W / (1.2 kg/m3 x 1005 J/kg/K x 5 K) = 44 m3/h", (SYS, "| SYS-43 | Air through the maser module | ≥ 45 for a 5 K rise at 74 W | m³/h |")),
    "REQ-MSR-005": E("confirmed*", "RX-017; the prediction 0.97 to 1.00 and -95 dBm were computed for the 1.47 GHz chain, not for the X-band module of this basis",
                     (RX, "SNR(B)/SNR(A) ≥ 1.05, input compression ≥ −70 dBm, gain bandwidth ≥ RX-008")),
}
