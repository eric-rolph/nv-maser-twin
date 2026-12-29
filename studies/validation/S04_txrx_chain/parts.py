"""Parts of the head front-end and where each number comes from.

Evidence classes: L = read in the maker's document named here (opened for this study), S = taken from
a search-engine summary of the maker's file because the file itself refused a direct download
(to be re-read by the builder), E = engineering estimate with the reasoning given.  Nothing here was
measured.  A value that could not be opened is marked UNVERIFIED and set to the conservative side.
"""
from __future__ import annotations

C0 = 299792458.0

# --- first transistor: Texas Instruments JFE150 (data sheet SLPS732C, revised November 2026) ---------------
JFE150 = dict(
    part="Texas Instruments JFE150 (SOT-23-5 or SC70-5)",
    source="L: TI data sheet SLPS732C (rev. C), tables 5.1 and 5.5",
    en_5mA_V_rtHz=0.8e-9,        # L: 0.8 nV/rtHz at 1 kHz, IDS = 5 mA, VDS = 5 V (typical)
    en_2mA_V_rtHz=0.9e-9,        # L: 0.9 nV/rtHz at 1 kHz, IDS = 2 mA
    in_A_rtHz=1.8e-15,           # L: 1.8 fA/rtHz at 1 kHz
    idss_A=(0.024, 0.035, 0.046),  # L: min / typ / max at VDS = 10 V, VGS = 0
    vgs_cutoff_V=(-1.5, -1.2, -0.9),   # L: at IDS = 0.1 uA
    gfs_S=(0.055, 0.068, 0.080),  # L: full-conduction transconductance at VGS = 0
    gm_2mA_S=0.018,              # L: typical at IDS = 2 mA (read from a table whose columns the text extraction scrambled)
    ciss_F=24e-12,               # L: at VDS = 5 V (30 pF at VDS = 0)
    crss_F=7e-12,                # L
    ids_abs_max_A=0.050,         # L: absolute maximum drain-to-source current
    igate_abs_max_A=0.020,       # L: absolute maximum gate current
    vgs_abs_max_V=(-40.0, 0.9),  # L
    clamp_diode_pulse_A=0.200,   # L: internal clamp diodes, 50 ms pulse at 1 % duty (20 mA dc); not used here
)
# SPICE level 1 model fitted to the data-sheet typical values: IDSS = BETA VTO^2 = 35 mA and GFS = 2 BETA |VTO| = 68 mS.
# It gives gm = 16.2 mS at 2 mA (data sheet 18 mS) and 25.7 mS at 5 mA.  E: fit; the maker's own model file was not opened.
JFE150_MODEL = dict(BETA=0.0330, VTO=-1.03, LAMBDA=0.0, IS=1.0e-14)
JFE150_BIAS_A = 5.0e-3           # per device: the bias of the 0.8 nV/rtHz figure

# --- switching diode of the T/R switch and the clamps ------------------------------------------------------
BAV99 = dict(
    part="BAV99 (dual series switching diode, SOT-23), one package wired as one anti-parallel pair",
    source="L: onsemi data sheet BAV99LT1/D rev. 14 (ratings); S: SPICE card of the same die family (Nexperia 1N4148 model file)",
    ifrm_A=0.450,                # L: repetitive peak forward current
    ifsm_1us_A=2.0,              # L: non-repetitive peak, 1 us
    if_dc_A=0.215,               # L
    cd_max_F=1.5e-12,            # L: at VR = 0, 1 MHz (maximum)
    trr_max_s=6.0e-9,            # L: IF = IR = 10 mA
    vf_10mA_max_V=0.855,         # L
    vr_V=100.0,                  # L
)
# S: the Nexperia model file answered HTTP 403 to a direct download; the card was read in a search summary of that file and in
# one secondary copy.  It agrees with the opened data sheet: 0.73 V at 10 mA (maximum 0.855 V), 0.7 pF (maximum 1.5 pF),
# transit time 3.5 ns (recovery time 6 ns maximum).  UNVERIFIED at the maker.
DIODE_MODEL = dict(IS=4.352e-9, N=1.906, RS=0.6458, CJO=7.048e-13, VJ=0.869, M=0.03, FC=0.5, TT=3.48e-9, BV=110.0)

# --- PIN diode of the switched damper and of the capacitor bank (S11) --------------------------------------
MA4P7470F = dict(
    part="MACOM MA4P7470F-1072T (non-magnetic ceramic MELF, sold for MRI coils)",
    source="L: maker's product page",
    vbr_min_V=800.0, rs_ohm=0.80, ct_F=0.70e-12, lifetime_s=6.5e-6, p_cw_W=12.0, theta_K_per_W=13.0,
    note="the bias current of the 0.80 ohm figure and the forward voltage are not on the page (UNVERIFIED)",
)
# SPICE diode card: RS, CJO, TT and BV from the page; IS and N are E (0.9 V at 100 mA, typical of a silicon PIN diode).
# The model keeps the stored charge (TT = carrier lifetime) but not the modulation of the I-region resistance with bias.
PIN_MODEL = dict(IS=4.0e-10, N=1.8, RS=0.80, CJO=0.70e-12, VJ=0.7, M=0.1, FC=0.5, TT=6.5e-6, BV=800.0)

# --- capacitors ----------------------------------------------------------------------------------------------
C0G = dict(
    part="Vishay VJ non-magnetic series, C0G (NP0), 1000 V codes, termination code C (copper barrier)",
    source="L: Vishay document 45227, revision 12-Dec-2025",
    df_max=0.001,                # L: dissipation factor 0.1 % maximum (1 MHz up to 1000 pF, 1 kHz above)
    q_used=2000.0,               # E: the value inside the coil resistance of the design basis (calculator: w L / 2000); the
                                 # data-sheet maximum corresponds to Q 1000, the typical curve lies between 0.00025 and 0.001
    tolerance_codes="F = 1 %, G = 2 %, J = 5 %",
)

# --- tether --------------------------------------------------------------------------------------------------
RG400 = dict(
    part="RG400/U (M17/128), double silver-plated braid, PTFE, stranded silver-plated copper centre conductor",
    source="L: Pasternack data sheet RG400/U-BULK rev. 1.0",
    z0_ohm=50.0, velocity_fraction=0.70, c_pF_per_m=105.0, v_rms_max=1900.0,
    loss_dB_per_100ft_at_400MHz=9.0,
)


def rg400_loss_db_per_m(f_hz: float) -> float:
    """E: conductor loss scales with the root of frequency from the one data-sheet point (9 dB per 100 ft at 400 MHz)."""
    return RG400["loss_dB_per_100ft_at_400MHz"] / 30.48 * (f_hz / 400e6) ** 0.5


# --- power amplifier -----------------------------------------------------------------------------------------
LZY22 = dict(
    part="Mini-Circuits LZY-22+ (30 W, 0.1 to 200 MHz), the bring-up amplifier of the design basis",
    source="S: search summary of the maker's data sheet (2013 revision); the current PDF answered HTTP 403. UNVERIFIED",
    output_vswr_typ=4.0, blanking_dB_0p1_to_50MHz=60.0, noise_figure_dB=8.9, gain_dB=43.0,
)

# --- second stage and digitiser ------------------------------------------------------------------------------
SECOND_STAGE = dict(part="FET-input operational amplifier of the receive memo (TI OPA818)", en_V_rtHz=2.2e-9,
                    source="L in the receive memo (vendor page); not re-opened here")

# --- inverter inductor ---------------------------------------------------------------------------------------
INVERTER_L = dict(part="air-core solenoid, wound, one value per station card; no ferrite (REQ-SYS-004)", z0_ohm=200.0, q=100.0,
                  source="E: no catalogue part opened; Q 100 at 2 to 3 MHz is a target for a 10 mm solenoid of 0.4 mm wire in a "
                         "screened bay and must be measured.  Section impedance 200 ohm: minimum of the receiver noise temperature "
                         "for two devices (sweep in run.py)")
