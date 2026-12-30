"""v07: a term neither memo carries - the field that the weakly magnetic parts of the resonator put on the diamond.

The tray is set from a map of the EMPTY bore (MM-16); the resonator, rods, can and diamond go in afterwards.
Each part is magnetised by B0 (polarisation J = chi B0 along x, first order in chi) and adds a non-uniform field
of order chi B0 = 4.5 uT per 10 ppm at 452.1 mT, against a 10 uT limit and a 3 uT allocation.

Model (magpylib primitives; geometry of the system memo's heat model of resonator XF with mount C):
  rod line     sapphire, r 1.4 mm for |z| < 2.5 mm, r 2.4 mm for 2.5 < |z| < 7.9 mm (modelled as: thin core over
               |z| < 7.9 mm plus a sleeve r 1.4 to 2.4 mm over 2.5 < |z| < 7.9 mm)
  diamond      a disc 2.76 mm x 1.0 mm tilted by 35.26 degrees about y, carrying only the CONTRAST chi_diamond -
               chi_sapphire, because it replaces rod material
  ring         ceramic, r 1.5 to 3.145 mm, |z| < 2.0 mm;   spacers: silica tubes r 2.5 to 3.0 mm, 2 < |z| < 6 mm
  can          copper: wall r 9 to 10 mm (|z| < 6), end plates r 1.5 to 10 mm (6 < |z| < 10), stems r 7 to 10 mm (10 < |z| < 44)
Output per part: rms of the field component along B0 over the diamond per ppm of volume susceptibility, the part of
it that a full second-order fit (what tray and coils could remove) leaves, and totals for stated susceptibilities.
Susceptibilities (SI volume, ppm) are handbook-class values quoted from memory of Schenck, Med. Phys. 23, 815 (1996),
NOT re-opened here: UNVERIFIED.  The ceramic's value is unknown; a diamagnetic and a weakly paramagnetic case are run.
Validation: a long transversely magnetised cylinder (inside field J/2) and a sphere-like check of a short cylinder far field.
Run: python v07_susceptibility/run.py   (about 20 s)   -> results.json
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import magpylib as magpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vlib as v

t0 = time.time()
B0 = 0.45210
ALPHA = 35.264
out = {"validation": {}}

# diamond sample points: inside the tilted disc
rng = np.random.default_rng(2)
n_pts = 1500
rr = 1.30e-3 * np.sqrt(rng.uniform(0, 1, n_pts))
ph = rng.uniform(0, 2 * math.pi, n_pts)
loc = np.column_stack([rr * np.cos(ph), rr * np.sin(ph), rng.uniform(-0.47e-3, 0.47e-3, n_pts)])
al = math.radians(ALPHA)
ry = np.array([[math.cos(al), 0, math.sin(al)], [0, 1, 0], [-math.sin(al), 0, math.cos(al)]])
PTS = loc @ ry.T


def seg(r1, r2, z1, z2, j=1.0):
    """Annulus (or cylinder if r1 = 0) between z1 and z2 and its mirror image at -z, polarised along +x."""
    parts = []
    for s in ((1, -1) if z1 > 0 else (1,)):
        zc, h = s * 0.5 * (z1 + z2), z2 - z1
        if r1 == 0:
            parts.append(magpy.magnet.Cylinder(polarization=(j, 0, 0), dimension=(2 * r2, h), position=(0, 0, zc)))
        else:
            parts.append(magpy.magnet.CylinderSegment(polarization=(j, 0, 0), dimension=(r1, r2, h, 0, 360), position=(0, 0, zc)))
    return magpy.Collection(*parts)


# validation: inside a long cylinder magnetised across, B = J / 2
long_cyl = magpy.magnet.Cylinder(polarization=(1.0, 0, 0), dimension=(2e-3, 2.0))
out["validation"]["long_cylinder_inside_B_over_J"] = float(long_cyl.getB((0.3e-3, 0.2e-3, 0.0))[0])
# tilted disc: polarisation along lab x after the rotation
disc = magpy.magnet.Cylinder(polarization=(math.cos(al), 0, math.sin(al)), dimension=(2.76e-3, 1.0e-3))
disc.rotate_from_angax(ALPHA, "y")
far = disc.getB((0.2, 0, 0))
m_disc = 1.0 * math.pi * (1.38e-3) ** 2 * 1.0e-3 / v.MU0
out["validation"]["tilted_disc_far_field_over_axial_dipole"] = float(far[0] / (v.MU0 * 2 * m_disc / (4 * math.pi * 0.2 ** 3)))
out["validation"]["tilted_disc_far_field_transverse_over_axial"] = float(np.hypot(far[1], far[2]) / far[0])

parts = {
    "rod thin core (r 1.4, |z| < 7.9)": seg(0, 1.4e-3, -7.9e-3, 7.9e-3),
    "rod sleeve (r 1.4-2.4, 2.5 < |z| < 7.9)": seg(1.4e-3, 2.4e-3, 2.5e-3, 7.9e-3),
    "diamond disc (contrast)": disc,
    "ceramic ring (r 1.5-3.145, |z| < 2)": seg(1.5e-3, 3.145e-3, -2.0e-3, 2.0e-3),
    "silica spacers (r 2.5-3.0, 2 < |z| < 6)": seg(2.5e-3, 3.0e-3, 2.0e-3, 6.0e-3),
    "copper can wall (r 9-10, |z| < 6)": seg(9e-3, 10e-3, -6e-3, 6e-3),
    "copper end plates (r 1.5-10, 6 < |z| < 10)": seg(1.5e-3, 10e-3, 6e-3, 10e-3),
    "copper stems (r 7-10, 10 < |z| < 44)": seg(7e-3, 10e-3, 10e-3, 44e-3),
}
# second-order basis for "what a shim could take out"
x, y, z = PTS[:, 0], PTS[:, 1], PTS[:, 2]
basis = np.column_stack([np.ones(len(PTS)), x, y, z, x * x, y * y, z * z, x * y, x * z, y * z])
maps = {}
per_ppm = {}
for name, obj in parts.items():
    bx = np.atleast_2d(obj.getB(PTS))[:, 0] * (1e-6 * B0)          # field along B0 per ppm of susceptibility (T)
    maps[name] = bx
    resid = bx - basis @ np.linalg.lstsq(basis, bx, rcond=None)[0]
    lin = bx - basis[:, :4] @ np.linalg.lstsq(basis[:, :4], bx, rcond=None)[0]
    per_ppm[name] = dict(rms_ut_per_ppm=float(bx.std() * 1e6), after_first_order_ut_per_ppm=float(lin.std() * 1e6),
                         after_second_order_ut_per_ppm=float(resid.std() * 1e6), peak_to_peak_ut_per_ppm=float(np.ptp(bx) * 1e6))
    print(f"{name:45s}", {k: round(val, 4) for k, val in per_ppm[name].items()}, flush=True)
out["per_ppm_of_volume_susceptibility"] = per_ppm

CHI = {"sapphire": -18.1, "diamond": -21.8, "silica": -13.9, "copper": -9.63}          # ppm, UNVERIFIED (from memory)
cases = {}
for label, chi_cer in (("ceramic diamagnetic -10 ppm (assumed)", -10.0), ("ceramic paramagnetic +50 ppm (assumed)", 50.0),
                       ("ceramic paramagnetic +300 ppm (assumed, transition-metal or rare-earth doped)", 300.0)):
    tot = (CHI["sapphire"] * (maps["rod thin core (r 1.4, |z| < 7.9)"] + maps["rod sleeve (r 1.4-2.4, 2.5 < |z| < 7.9)"])
           + (CHI["diamond"] - CHI["sapphire"]) * maps["diamond disc (contrast)"]
           + chi_cer * maps["ceramic ring (r 1.5-3.145, |z| < 2)"] + CHI["silica"] * maps["silica spacers (r 2.5-3.0, 2 < |z| < 6)"]
           + CHI["copper"] * (maps["copper can wall (r 9-10, |z| < 6)"] + maps["copper end plates (r 1.5-10, 6 < |z| < 10)"]
                              + maps["copper stems (r 7-10, 10 < |z| < 44)"]))
    resid2 = tot - basis @ np.linalg.lstsq(basis, tot, rcond=None)[0]
    resid1 = tot - basis[:, :4] @ np.linalg.lstsq(basis[:, :4], tot, rcond=None)[0]
    cases[label] = dict(rms_ut=float(tot.std() * 1e6), after_first_order_shim_ut=float(resid1.std() * 1e6),
                        after_second_order_shim_ut=float(resid2.std() * 1e6), mean_shift_ut=float(tot.mean() * 1e6))
    print(label, {k: round(val, 3) for k, val in cases[label].items()}, flush=True)
out["totals"] = cases
out["susceptibilities_ppm_unverified"] = CHI
out["scale_ut_per_ppm"] = B0 * 1e-6 * 1e6
out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("validation", out["validation"], "seconds", round(out["run_seconds"], 1))
