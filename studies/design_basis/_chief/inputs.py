"""Hand-typed design inputs of the chief checks c1 (head) and c2 (maser module), typed once.

basis_data.py takes the same objects for its parameter list, so that the design basis and the two checks
cannot use different numbers.  c1 and c2 copy what they used into the block "inputs" of their results.json;
c3 fails when a record no longer equals this file (the check has to be run again).

Units: SI throughout.  Evidence tags as in the design basis: (L) literature, (M) model with its script,
(E) engineering estimate.  VBS, VBB, VBM, VBD are the four reports of the second verification
(docs/design-basis/research/_verify_basis_signal.md, _safety.md, _maser.md, _document.md); their study
folders are studies/design_basis/_verify_basis_*/.
"""
import math

mm, um = 1e-3, 1e-6
DEG = math.pi / 180.0

BASIS_ID = "DB-2026-12-29-R1"         # the issue these inputs belong to; c1, c2 and basis_data.py read it here

# --------------------------------------------------------------------------------------------- head: plate
CUBE_EDGE_M = 12.7 * mm                # half-inch N52 cube
CUBE_MASS_KG = 15.37e-3                # vendor value quoted in the system memo (L there)
JOINT_M = 0.05 * mm                    # insulating film between neighbouring cubes, nominal
REMANENCE_T = 1.45                     # N52 typical (L, Arnold data sheet via IMG)
REMANENCE_RANGE_T = (1.42, 1.48)       # (L)
CUBES_ACROSS = 8
CUBES_ALONG = 8                        # first build
CUBES_ALONG_ALTERNATIVES = (7, 6)      # cassettes of the same frame
DEPTHS_M = (5 * mm, 10 * mm, 15 * mm, 20 * mm)
REMANENCE_TEMPERATURE_COEFFICIENT_PER_K = -0.0012      # N52 (L)

# --------------------------------------------------------------------------------------------- head: stack
# From the skin inwards.  (name, thickness).  The layers add up to the distance skin to magnet face.
# Re-issue (VBB K4, section 4.7; VBD 23): the electrostatic screen gets its room in front of the wire, the
# foil keeps its 4.5 mm behind the wire centre, the gradient board is 0.6 mm with one coil on each copper
# layer, and the cassette has a skin of its own.  The magnet face stays 7.0 mm behind the skin.
STACK = (
    ("cover", 0.70 * mm),
    ("electrostatic screen, copper comb", 0.035 * mm),
    ("screen base film and bond", 0.05 * mm),
    ("wire enamel", 0.045 * mm),
    ("wire, radius", 0.50 * mm),                       # -> wire centre
    ("former, wire centre to foil", 4.50 * mm),        # -> front face of the RF foil
    ("RF foil", 0.035 * mm),
    ("bond", 0.05 * mm),
    ("solder mask", 0.025 * mm),
    ("gradient board, copper layer of Gx", 0.07 * mm),
    ("gradient board, core", 0.46 * mm),
    ("gradient board, copper layer of Gy", 0.07 * mm),
    ("solder mask, back", 0.025 * mm),                 # -> back face of the board
    ("clearance and bond", 0.135 * mm),
    ("cassette skin", 0.30 * mm),                      # -> magnet face
)


def stack_position(upto, centre=False):
    """Distance behind the skin of the far face (or the centre) of the layer whose name starts with `upto`."""
    z = 0.0
    for name, t in STACK:
        if name.startswith(upto):
            return round(z + (0.5 * t if centre else t), 9)
        z += t
    raise KeyError(upto)


COVER_M = stack_position("cover")
WIRE_CENTRE_M = stack_position("wire, radius")                       # 1.33 mm
FOIL_FRONT_M = stack_position("former")                              # 5.83 mm
GX_LAYER_M = stack_position("gradient board, copper layer of Gx", centre=True)   # 5.975 mm
GY_LAYER_M = stack_position("gradient board, copper layer of Gy", centre=True)   # 6.505 mm
BOARD_BACK_M = stack_position("solder mask, back")                   # 6.565 mm
FACE_TO_SKIN_M = stack_position("cassette skin")                     # 7.000 mm
BOARD_THICKNESS_M = 0.60 * mm
SCREEN_STACK_M = round(WIRE_CENTRE_M - COVER_M - 0.50 * mm, 9)                 # comb, film, bond and enamel: 0.13 mm
FIRST_ISSUE_WIRE_CENTRE_M = 1.2 * mm                                 # stack of DB-2026-12-29, kept for the comparison
FIRST_ISSUE_FOIL_FRONT_M = 5.7 * mm

# --------------------------------------------------------------------------------------------- head: RF coil
COIL_TURNS = 5
COIL_RADIUS_INNER_M = 9.0 * mm
COIL_RADIUS_OUTER_M = 18.0 * mm
COIL_WIRE_DIAMETER_M = 1.0 * mm
COIL_TO_FOIL_M = 4.5 * mm
FOIL_THICKNESS_M = 35 * um

# --------------------------------------------------------------------------------------------- head: protocol limits of the model
RF_PEAK_POWER_W = 100.0                # at the coil
RF_PEAK_POWER_BRING_UP_W = 30.0        # the one verified amplifier (L via SYS)
RF_BRING_UP_LOSS_TO_COIL_DB = 0.1
RF_AVERAGE_POWER_W = 1.0               # hardware limit
RF_AVERAGE_POWER_LONG_SESSION_W = 0.6  # sessions that may exceed 60 min (VBB K7)
# Share of the power limit in force that a protocol plans.  The energy of the calculator counts the refocusing
# pulses; the excitation pulse adds half a pulse, 1 / (2 x echo count), which 1 % covers for every train of 50
# echoes or more (the trains here have 85 to 159).  The tolerance of the power trip is not in this share: a
# run at 0.95 for the review of the re-issue (REV 15) costs the passive protocols nothing and lowers the
# damping gain of build 2 at 20 mm from 1.51 to 1.495, below its limit, so that step is a change request.
RF_AVERAGE_POWER_PLANNING_FRACTION = 0.99
RF_AVERAGE_POWER_PLANNING_FRACTION_WITH_TRIP_TOLERANCE = 0.95    # E: the alternative that c1 computes for information
PREAMP_NOISE_BUDGET_K = 75.0           # used in every SNR figure (conservative)
DIFFUSION_FACTOR_SNR = 1.3             # multiplier on the direct-echo diffusion rate inside the SNR sum (IMG)
DERATING = 0.80 * 0.98                 # interference left at 1.25 x thermal; 0.15 dB ahead of the first transistor
DERATING_RECTANGULAR_PULSES = 0.7      # imaging memo 4.5.5: 0.88 (rounded pulses) x 0.80 x 0.98; rows of rectangular pulses only
# temperature of coil and front-end losses in the calculator of the imaging panel and in the tank-shape model (E, IMG).
# The requirement REQ-RCV-002 budgets the source at 300.5 K (rx_source_temperature_K); the difference is 0.07 % of SNR.
COIL_NOISE_TEMPERATURE_MODEL_K = 300.0
TISSUE_CONDUCTIVITY_S_PER_M = 0.55     # muscle-like half space of the calculator and of the SAR estimate (IMG, VBB b05)
TISSUE_DENSITY_KG_PER_M3 = 1050.0      # (VBB b05)
# resonance of each capacitor card against its station frequency (VBS S5): the card is cut in the transmit state;
# during reception the T/R switch grounds the series capacitors, which moves the resonance down by the model offset
RF_TANK_RESONANCE_TOLERANCE_HZ = 5.0e3
RF_TANK_RECEIVE_RESONANCE_TOLERANCE_HZ = 11.0e3
RINGDOWN_TIME_CONSTANTS = 20
DEAD_TIME_FIXED_S = 10e-6
# decay of the echo train as reported (not used inside the SNR sum): diffusion factor over the train and
# share of 1/T1 in the relaxation rate, from the explicit trains of VBS (s5; section 4.6)
TRAIN_DIFFUSION_FACTOR_MUSCLE = 1.56
TRAIN_DIFFUSION_FACTOR_FLUID = 1.48
TRAIN_MIXING_WEIGHT = 0.15
ACCEPTANCE_FRACTION_OF_TWIN = 0.90     # E: phantom relaxation times, temperature, repeatability (VBS S3)

# --------------------------------------------------------------------------------------------- head: receiver estimates
PREAMP_VOLTAGE_NOISE_V_PER_RTHZ = 0.8e-9
PREAMP_DEVICES_PARALLEL = 2
FRONT_END_LOSS_DB = 0.15
LATER_STAGES_K = 0.7

# --------------------------------------------------------------------------------------------- head: housing, safety
HOUSING_OUTLINE_M = (126 * mm, 118 * mm, 38 * mm)      # along B0, across, deep (E, SYS s4)
STATIC_FIELD_LIMIT_T = 0.4                             # ICNIRP 2009, public, any part of the body (L via SYS, VBB)
WALL_TOLERANCE_M = 0.1 * mm                            # housing tolerance added to the computed wall (VBB K12)
HOLSTER_DISTANCE_M = 35 * mm
RF_TANK_VOLTAGE_RATING_V = 600.0
RF_COIL_CURRENT_MAX_A = 50.0
BANK_ADDED_RESISTANCE_OHM = 0.010                      # switched bank of build 3 (VBD X02)
# coil-to-skin capacitance (M, VBB b05): effective value at the tank voltage for the wire centre at 1.2 mm,
# and the total capacitance at 1.2 and at 1.33 mm, which scales it
CAPACITANCE_EFFECTIVE_SINGLE_ENDED_F = 16.8e-12
CAPACITANCE_EFFECTIVE_BALANCED_F = 0.9e-12
CAPACITANCE_TOTAL_AT_1P20_MM_F = 31.9e-12
CAPACITANCE_TOTAL_AT_1P33_MM_F = 29.5e-12

# --------------------------------------------------------------------------------------------- head: gradient board
# geometry of the imaging memo (section 4.6): rectangular spiral sections of 8 turns at 0.8 mm pitch,
# tracks 0.6 x 0.07 mm; Gx two sections x = 10..36 mm, y = -30..30 mm; Gy four quadrants x = 1..36 mm, y = 1..30 mm
GRAD_TURNS = 8
GRAD_PITCH_M = 0.8 * mm
GRAD_TRACK_M = (0.6 * mm, 0.07 * mm)
GRAD_GX_SECTION_M = (10 * mm, 36 * mm, -30 * mm, 30 * mm)
GRAD_GY_SECTION_M = (1 * mm, 36 * mm, 1 * mm, 30 * mm)
GRAD_CURRENT_OPERATING_A = 8.0
GRAD_CURRENT_LIMIT_A = 10.0
GRAD_RMS_CURRENT_LIMIT_A = 1.0         # over any 10 s, each channel (VBB K1)
GRAD_RMS_WINDOW_S = 10.0
GRAD_PULSE_S = 300e-6
GRAD_RISE_S = 30e-6
COPPER_RESISTIVITY_OHM_M = 1.72e-8

# --------------------------------------------------------------------------------------------- head: mass list (g)
# VBB b01 (volumes and densities, items E) for the choices of the re-issue: tray with a 2 mm floor and rim and a
# 0.3 mm skin on the board side, 0.6 mm gradient board, cover in one piece with the housing front, solid front
# between cover and foil, tether with its overall braid, conductive lining of the housing.
HEAD_MASS_ITEMS_G = (
    ("tray and lid (2 mm floor and rim, 0.3 mm skin)", 57.5, "M VBB b01, low column"),
    ("joint film and adhesive", 2.5, "M VBB b01"),
    ("RF coil", 3.0, "M VBB b01"),
    ("former, cast", 17.4, "M VBB b01"),
    ("electrostatic screen", 2.1, "M VBB b01"),
    ("RF foil and 0.6 mm gradient board", 14.5, "M VBB b01, low column"),
    ("front-end board with can and one capacitor card", 38.2, "M VBB b01"),
    ("housing", 186.6, "M VBB b01, nominal with ribs and bosses"),
    ("solid front between cover and foil", 49.7, "M VBB b01"),
    ("conductive lining of the housing", 11.0, "E chief: 35 um copper over about 350 cm2"),
    ("fasteners", 20.0, "E VBB b01"),
    ("strain relief, wiring, sensors, reference coil", 50.0, "E SYS s4, VBB b01"),
)
TETHER_MASS_PER_LENGTH_KG_PER_M = 0.375               # conductors as listed, with the overall braid (M VBB b01)
TETHER_CARRIED_M = 0.4
END_SPACER_PER_ROW_G = (7.4, 24.8)                    # ribbed to solid, per missing row of cubes (M VBB b01)

# --------------------------------------------------------------------------------------------- maser module
MASER_FREQUENCY_HZ = 9.800e9
NV_ZERO_FIELD_SPLITTING_HZ = 2.870e9
NV_GAMMA_HZ_PER_T = 2.8025e10
NV_DD_DT_HZ_PER_K = -7.42e4
LOCK_CAPTURE_RANGE_T = 1.1e-5           # REQ-LCK-004 (lock_capture_range_T)
DIAMOND_TEMPERATURE_K = 320.0
DIAMOND_NV_MINUS_PPM = 2.3
DIAMOND_T2STAR_US = 0.5
UTILISATION = 0.25
# loss-weighted bath of the resonator in a 25 C room: can 301.4 K, ring 306 K (M, VBM b2)
MASER_BATH_K = 304.8
FIRST_ISSUE_BATH_K = 295.0
FILLING_FACTOR_MOUNT_C = 0.0824                        # exact plate volume (M, VBM b7)
# (label, Q0, Q0 x eta): Q0 x eta as recomputed by VBM (b7) with the exact plate volume
RESONATORS = (
    ("second-source ceramic (typical Q 25,000)", 21790.0, 1792.0),
    ("class F ceramic at its guaranteed fixture Q", 23770.0, 1952.0),
    ("class F ceramic at its catalogue Q (upside)", 27900.0, 2294.0),
)
FIRST_ISSUE_Q0_ETA = (1804.0, 1966.0, 2309.0)
Q0_MIN = 20000.0
Q0_ETA_MIN = 1640.0                                    # Q0_MIN x filling factor is 1,648
C0_RANGE_TO_ACCEPT = (1.5, 28.0)
EXTERNAL_Q_RANGE = (650.0, 36000.0)
# heat path (M, SYS s3, VMS v08; limits RES-11, SYS-36)
HEAT_NOMINAL_W = 1.26
HEAT_FULL_POWER_W = 2.10
DIAMOND_TO_CAN_DESIGN_K_PER_W = 10.0
DIAMOND_TO_CAN_MAX_K_PER_W = 13.0
CAN_TO_AIR_MAX_K_PER_W = 1.2
CAN_TO_AIR_FIRST_ISSUE_K_PER_W = 0.97                  # finite elements of the system memo, stems 20 / 14 mm
AIR_ABOVE_ROOM_K = 2.0
SINK_K_PER_W = 1.5
STEM_FIRST_ISSUE_M = (20.0 * mm, 14.0 * mm, 34.0 * mm)  # outside diameter, bore, length
STEM_M = (16.4 * mm, 10.0 * mm, 34.0 * mm)              # re-issue (VBM C4): clears the bore at a tilt of 4 degrees
COPPER_CONDUCTIVITY_W_PER_M_K = 390.0
ROOM_REFERENCE_K = 298.15
# envelope (VBM b8): can 20 x 20 mm, stems reach 44 mm from the centre, magnet ends at 36.24 mm
CAN_OUTER_M = (20.0 * mm, 20.0 * mm)                    # diameter, length
STEM_END_FROM_CENTRE_M = 44.0 * mm
MAGNET_HALF_LENGTH_M = 36.24 * mm
INSERT_TILT_RAD = 4.0 * DEG
SHIM_TRAY_RADIUS_M = 12.2 * mm
SHIM_CUBE_EDGE_M = 1.0 * mm
# mechanical trim (M, VBM b4): change of the centre field when the outer layer is rotated against the inner one
TRIM_SET_POINT_RAD = 10.0 * DEG
TRIM_RANGE_RAD = (0.0, 15.0 * DEG)
TRIM_FIELD_CHANGE_T = (-1.563e-3, -3.513e-3)            # at 10 and at 15 degrees
OUTER_RADIUS_SENSITIVITY_T_PER_M = -11.64               # (M, VBM b4; MM s2 gives -11.6)
OUTER_RADIUS_BLOCK_LIST_M = 29.6575 * mm
# laser (L, ICNIRP 2013 via SYS, VMS, VBM)
LASER_EXPOSURE_LIMIT_W_PER_M2 = 10.0
LASER_APERTURE_M = 7.0 * mm
# diamond geometry
DIAMOND_ELLIPSE_AXES_M = (2.50 * mm, 3.062 * mm)
DIAMOND_PLATE_THICKNESS_M = 0.5 * mm
DIAMOND_PLATE_COUNT = 2


def as_record():
    """Every upper-case name of this module as plain data, for results.json."""
    out = {}
    for name, value in sorted(globals().items()):
        if name.isupper() and not name.startswith("_"):
            out[name] = [list(v) if isinstance(v, tuple) else v for v in value] if isinstance(value, tuple) else value
    return out
