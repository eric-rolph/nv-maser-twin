"""Common probe stack and standard coils for the imaging design-basis studies (from s03_rf_coil).

Stack, from the skin inward: 0.7 mm cover, coil wire centre 1.2 mm below the skin, spacing H_CS to a
copper RF shield, 0.3 mm to the magnet face.  Standoff (skin to magnet face) = 1.2 + H_CS + 0.3 mm.
"""
import sslib as ss

mm = 1e-3
COVER = 1.2 * mm
H_CS = 4.5 * mm
GLUE = 0.3 * mm
STANDOFF = COVER + H_CS + GLUE          # 6.0 mm
SPIRAL_R_OUT = {5: 12 * mm, 10: 16 * mm, 15: 20 * mm, 20: 25 * mm}     # best outer radius per depth (s03)
FIG8_FOOTPRINT = {5: 15 * mm, 10: 22 * mm, 15: 25 * mm, 20: 28 * mm}
UNIVERSAL_R_OUT = 18 * mm


def spiral(r_out, n=5, fill=0.5, wire=None, h_cs=H_CS):
    r_in = fill * r_out
    pitch = (r_out - r_in) / (n - 1)
    w = wire or ("solid", min(1.0 * mm, pitch / 2.0))
    return ss.spiral_coil(r_in, r_out, n, -COVER, w, -COVER - h_cs, name=f"spiral{r_out / mm:.0f}")


def fig8(footprint, n=5, fill=0.4, h_cs=H_CS, gap=1.0 * mm):
    r_out = (footprint - gap / 2) / 2
    r_in = fill * r_out
    pitch = (r_out - r_in) / (n - 1)
    return ss.figure8_coil(r_in, r_out, n, -COVER, gap=gap, wire=("solid", min(1.0 * mm, pitch / 2.0)),
                           shield_z=-COVER - h_cs, name=f"fig8_{footprint / mm:.0f}")
