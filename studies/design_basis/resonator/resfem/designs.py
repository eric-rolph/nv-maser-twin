"""Parametric ring-resonator-in-a-can geometry shared by the design studies (lengths in mm).

The resonator is a dielectric ring (bore radius ri, outer radius ro, height L) centred at z = 0 on
the axis of a cylindrical metal can (inner radius b, inner height H). Optional parts:
  sample      on-axis cylinder (diamond) of radius rs and height hs centred at z = 0
  rods        on-axis dielectric rods from the sample faces to both end plates (holder / heat path);
              optionally stepped: wider outside the ring and seated in counterbores of the plates
  spacers     dielectric tubes between the ring faces and the end plates (ring support)
  gap         mid-plane split of the ring (optical slot between two half rings)
  noses       re-entrant metal tubes on the axis from the end plates toward the ring (hollow tuning
              screw around the optical path); top and bottom tips are set independently
  apertures   on-axis holes through the end plates (radius ra, plate thickness ta); the far end of
              each hole is a perfect conductor ('pec') or a magnetic wall ('pmc'): the two bracket an
              open end
  slot        circumferential slot through the side wall at mid height (width ws, wall thickness tw)
  lid         the top end plate can be moved toward the ring (non-contacting plunger): lid_drop
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .materials import MATERIALS, Material
from .solver import Block, Cavity


@dataclass
class RingDesign:
    material: str
    f_ghz: float                 # frequency at which loss tangents are evaluated
    ri: float
    ro: float
    L: float
    b: float
    H: float
    rs: float = 0.0              # sample radius (0 = no sample)
    hs: float = 0.0
    rod: str | None = None       # material name of the axial rods
    rod_r: float = 0.0
    rod_wide_r: float = 0.0      # > 0: stepped rods, this radius outside the ring, seated in a counterbore
    rod_depth: float = 2.0       # depth of the counterbore in each end plate (stepped rods)
    rod_step: float = 0.0        # the wide part of a stepped rod starts this far from the ring face
    spacer: str | None = None    # material name of the spacer tubes
    spacer_r: tuple[float, float] = (0.0, 0.0)
    gap: float = 0.0
    nose_r: tuple[float, float] = (0.0, 0.0)   # inner, outer radius of the re-entrant metal tubes
    nose_tip: float = 0.0        # distance from the top ring face to the top tube tip (0 = no tube)
    nose_tip_bottom: float | None = None   # same for the bottom tube; None = same as the top, 0 = none
    ra: float = 0.0              # aperture radius (0 = closed plates)
    ta: float = 4.0              # end-plate thickness = aperture length
    slot_w: float = 0.0
    slot_t: float = 2.0
    lid_drop: float = 0.0        # top plate lowered by this amount
    eps_scale: float = 1.0       # multiplies the ring permittivity (tolerance / temperature studies)
    z_shift: float = 0.0         # ring displaced along the axis
    extra: list[Block] = field(default_factory=list)

    @property
    def mat(self) -> Material:
        return MATERIALS[self.material]

    def cavity(self) -> Cavity:
        f, m = self.f_ghz, self.mat
        zt, zb = self.H / 2 - self.lid_drop, -self.H / 2
        z1, z2 = self.z_shift - self.L / 2 - self.gap / 2, self.z_shift + self.L / 2 + self.gap / 2
        bl: list[Block] = []
        if self.spacer:
            s = MATERIALS[self.spacer]
            bl += [Block("spacer", self.spacer_r[0], self.spacer_r[1], zb, z1, s.eps, s.tand(f)),
                   Block("spacer", self.spacer_r[0], self.spacer_r[1], z2, zt, s.eps, s.tand(f))]
        if self.ri > 0:
            bl.append(Block("bore", 0.0, self.ri, z1, z2, 1.0, fine=True))
        eps = m.eps * self.eps_scale
        if self.gap > 0:
            bl += [Block("ring", self.ri, self.ro, z1, self.z_shift - self.gap / 2, eps, m.tand(f)),
                   Block("ring", self.ri, self.ro, self.z_shift + self.gap / 2, z2, eps, m.tand(f)),
                   Block("slotair", 0.0, self.ro, self.z_shift - self.gap / 2, self.z_shift + self.gap / 2, 1.0, fine=True)]
        else:
            bl.append(Block("ring", self.ri, self.ro, z1, z2, eps, m.tand(f)))
        if self.rod:
            r = MATERIALS[self.rod]
            bl += [Block("rod", 0.0, self.rod_r, zb, -self.hs / 2, r.eps, r.tand(f)),
                   Block("rod", 0.0, self.rod_r, self.hs / 2, zt, r.eps, r.tand(f))]
        if self.rs > 0:
            d = MATERIALS["diamond"]
            bl.append(Block("sample", 0.0, self.rs, -self.hs / 2, self.hs / 2, d.eps, d.tand(f)))
        tip_bot = self.nose_tip if self.nose_tip_bottom is None else self.nose_tip_bottom
        if self.nose_tip > 0 and z2 + self.nose_tip < zt:
            bl.append(Block("nose", self.nose_r[0], self.nose_r[1], z2 + self.nose_tip, zt, metal=True))
        if tip_bot > 0 and z1 - tip_bot > zb:
            bl.append(Block("nose", self.nose_r[0], self.nose_r[1], zb, z1 - tip_bot, metal=True))
        b_out, z_lo, z_hi = self.b, zb, zt
        if self.ra > 0:
            z_lo, z_hi = zb - self.ta, zt + self.ta
            bl += [Block("plate", self.ra, self.b + (self.slot_t if self.slot_w > 0 else 0.0), zb - self.ta, zb, metal=True),
                   Block("plate", self.ra, self.b + (self.slot_t if self.slot_w > 0 else 0.0), zt, zt + self.ta, metal=True)]
            if self.rod and self.rod_wide_r <= 0:
                r = MATERIALS[self.rod]
                bl += [Block("rod", 0.0, min(self.rod_r, self.ra), z_lo, zb, r.eps, r.tand(f)),
                       Block("rod", 0.0, min(self.rod_r, self.ra), zt, z_hi, r.eps, r.tand(f))]
        if self.rod and self.rod_wide_r > 0:
            r, rw = MATERIALS[self.rod], self.rod_wide_r
            dep = self.rod_depth if self.ra > 0 else 0.0
            bl += [Block("rod", 0.0, rw, z2 + self.rod_step, zt + dep, r.eps, r.tand(f)),
                   Block("rod", 0.0, rw, zb - dep, z1 - self.rod_step, r.eps, r.tand(f))]
            if dep > 0:      # 0.1 mm joint gap between the rod and the counterbore wall (adhesive or solder; air for the field)
                bl += [Block("joint", rw, rw + 0.1, zt, zt + dep, 1.0, fine=True),
                       Block("joint", rw, rw + 0.1, zb - dep, zb, 1.0, fine=True)]
        if self.slot_w > 0:
            b_out = self.b + self.slot_t
            bl += [Block("wall", self.b, b_out, z_lo, -self.slot_w / 2, metal=True),
                   Block("wall", self.b, b_out, self.slot_w / 2, z_hi, metal=True)]
        return Cavity(b_out, z_lo, z_hi, bl + list(self.extra))


def equivalent_radius(wx: float, wy: float) -> float:
    """Radius of the cylinder with the cross-section area of a wx x wy rectangle."""
    return math.sqrt(wx * wy / math.pi)


def xf_baseline(**overrides) -> RingDesign:
    """The recommended X-band assembly "XF" (study 5); the ring outer radius still has to be tuned."""
    kw = dict(material="murata_F", f_ghz=9.8, ri=1.5, ro=3.145, L=4.0, b=9.0, H=12.0, rs=equivalent_radius(1.5, 2.1), hs=2.1,
              rod="sapphire_rod", rod_r=1.4, rod_wide_r=2.4, rod_step=0.5, rod_depth=2.0, spacer="quartz", spacer_r=(2.5, 3.0),
              ra=1.5, ta=4.0)
    kw.update(overrides)
    return RingDesign(**kw)


def tune_ring(d: RingDesign, f_target: float, h: float, hmax: float | None = None) -> RingDesign:
    """Ring outer radius for which the lowest TE0 mode is at f_target (GHz)."""
    from dataclasses import replace

    from scipy.optimize import brentq

    from .solver import Problem

    def err(ro: float) -> float:
        return Problem(replace(d, ro=ro).cavity(), h, hmax=hmax or 5 * h).solve(1)[0].f - f_target
    return replace(d, ro=brentq(err, d.ri + 0.3, d.b - 0.3, xtol=1e-5))
