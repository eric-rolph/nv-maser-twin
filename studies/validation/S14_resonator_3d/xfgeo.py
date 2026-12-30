"""Geometry and mesh of the resonator XF in three dimensions (lengths in mm, resonator axis z, B0 along x).

Parts, each of which can be left out so that the model is built up one part at a time:

  can        cylinder of radius b and height H; with `holes` each end plate gets a counterbore
             (radius r_cb, depth d_cb) and a through hole (radius r_hole, length l_hole).  The far
             end of a hole is the boundary "hole_end": metal, or left free (a magnetic wall).
  ring       dielectric ring ri..ro, height L; it can be moved (ring_dx, ring_dz) and tilted
  spacers    two tubes between the ring faces and the end plates
  rods       two stepped rods: radius r1 in the bore up to `rod_step` beyond the ring face, then
             r2 to the bottom of the counterbore.  The inner ends are flat (at +-rod_gap / 2) or
             wedges parallel to the diamond plates (mount C)
  diamond    "cyl" (cylinder, the axisymmetric stand-in), "box" (mount A: standing strips as one
             block), "plates" (mount C: two elliptical plates, each a right elliptical cylinder
             of thickness t, tilted by `tilt` about y and centred on the axis), or None
  loop       semi-rigid cable through the top plate, parallel to the axis at radius rc, ending
             in a rectangular wire loop that lies in the plane of the cable and the tangent
             (unturned) and returns to the rim of the cable; a short length of the cable's
             dielectric with the port at its far end; optionally a dielectric-filled gap in the
             wire (a series capacitor)

Materials: "ring", "spacer", "rod", "diamond", "coax", "gapdiel"; everything else is "vac".
Boundaries are named from the mesh after it is made: a face with a solid on one side only is
metal ("wall_side", "wall_end", "wall_loop"), a hole end ("hole_end") or the port ("port"); a
face between two solids is "iface".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Loop:
    rc: float = 3.6               # radius of the cable axis
    tip: float = 0.2              # clearance of the lowest wire surface above the ring face
    width: float = 2.0            # between the centre lines of the two legs
    height: float = 2.0           # from the cable face to the centre line of the bottom leg
    turn_deg: float = 0.0         # cable turned about its own axis (the far leg moves outward)
    wire_r: float = 0.1435        # centre conductor
    diel_r: float = 0.47          # dielectric
    outer_r: float = 0.595        # outer conductor
    eps_line: float = 2.05
    stub: float = 3.0             # length of line between the cable face and the port
    gap: float = 0.0              # length of the dielectric-filled gap in the first leg (0 = none)
    gap_eps: float = 1.0
    gap_from_face: float = 0.3


@dataclass(frozen=True)
class XF:
    b: float = 9.0
    H: float = 12.0
    ri: float = 1.5
    ro: float = 3.145
    L: float = 4.0
    ring: bool = True
    ring_dx: float = 0.0
    ring_dz: float = 0.0
    ring_tilt_deg: float = 0.0
    spacers: bool = True
    spacer_r: tuple[float, float] = (2.5, 3.0)
    rods: str | None = "flat"     # None, "flat", "wedge"
    rod_r1: float = 1.4
    rod_r2: float = 2.4
    rod_step: float = 0.5
    rod_gap: float = 2.1          # distance between flat rod ends
    diamond: str | None = "cyl"   # None, "cyl", "box", "plates"
    cyl_r: float = 1.0
    box: tuple[float, float, float] = (1.5, 2.1, 2.1)
    plate_axes: tuple[float, float] = (2.5, 3.06)      # short axis along y, long axis across it
    plate_t: float = 0.5
    tilt: float = math.atan(1 / math.sqrt(2))
    holes: bool = True
    r_cb: float = 2.5
    d_cb: float = 2.0
    r_hole: float = 1.5
    l_hole: float = 2.0
    loop: Loop | None = None
    extra: dict = field(default_factory=dict, compare=False)

    def but(self, **kw) -> "XF":
        return replace(self, **kw)

    @property
    def z_end(self) -> float:
        return self.H / 2 + (self.d_cb + self.l_hole if self.holes else 0.0)


@dataclass(frozen=True)
class MeshSize:
    """Element sizes (mm).  `scale` multiplies all of them, for convergence studies."""
    vac: float = 2.4
    ring: float = 0.9
    rod: float = 0.55             # the rods bound 0.1 mm gaps (bore, spacer tube, counterbore)
    spacer: float = 1.0
    diamond: float = 0.6
    wire: float = 0.25
    coax: float = 0.3
    grading: float = 0.35
    curvature: float = 2.0        # the mesher's curvature safety; 1.0 for the builds with the thin wire
    scale: float = 1.0

    def h(self, name: str) -> float:
        return getattr(self, name) * self.scale


def plate_frame(tilt: float):
    """Unit normal of the plates and the in-plane direction across the tilt axis."""
    return np.array([math.sin(tilt), 0.0, math.cos(tilt)]), np.array([math.cos(tilt), 0.0, -math.sin(tilt)])


def plate_points(xf: XF, n: int = 36):
    """Regular points inside the two plates of mount C: (points (N, 3), volume per point, plate number)."""
    nv, tv = plate_frame(xf.tilt)
    a_y, a_t, t = xf.plate_axes[0] / 2, xf.plate_axes[1] / 2, xf.plate_t
    s = (np.arange(n) + 0.5) / n * 2 * a_t - a_t
    y = (np.arange(n) + 0.5) / n * 2 * a_y - a_y
    nu = max(4, n // 6)
    u = (np.arange(nu) + 0.5) / nu * t - t / 2
    S, Y, U = (a.ravel() for a in np.meshgrid(s, y, u, indexing="ij"))
    keep = (S / a_t) ** 2 + (Y / a_y) ** 2 <= 1.0
    S, Y, U = S[keep], Y[keep], U[keep]
    dv = (2 * a_t / n) * (2 * a_y / n) * (t / nu)
    pts, plate = [], []
    for k in (-1, 1):
        centre = np.array([0.0, 0.0, k * t / 2 / math.cos(xf.tilt)])
        p = centre[:, None] + np.outer(nv, U) + np.outer(tv, S)
        p[1] = Y
        pts.append(p.T)
        plate.append(np.full(S.size, 0 if k < 0 else 1))
    return np.vstack(pts), dv, np.concatenate(plate)


def box_points(xf: XF, n: int = 24):
    g = [(np.arange(n) + 0.5) / n * w - w / 2 for w in xf.box]
    X, Y, Zz = (a.ravel() for a in np.meshgrid(*g, indexing="ij"))
    return np.column_stack([X, Y, Zz]), float(np.prod(xf.box)) / n**3, np.zeros(X.size, dtype=int)


def cyl_points(xf: XF, n: int = 24):
    g = (np.arange(n) + 0.5) / n * 2 * xf.cyl_r - xf.cyl_r
    z = (np.arange(n) + 0.5) / n * xf.rod_gap - xf.rod_gap / 2
    X, Y, Zz = (a.ravel() for a in np.meshgrid(g, g, z, indexing="ij"))
    keep = X**2 + Y**2 <= xf.cyl_r**2
    return np.column_stack([X[keep], Y[keep], Zz[keep]]), (2 * xf.cyl_r / n) ** 2 * xf.rod_gap / n, np.zeros(int(keep.sum()), dtype=int)


def diamond_points(xf: XF, n: int = 36):
    return {"plates": plate_points, "box": box_points, "cyl": cyl_points}[xf.diamond](xf, n)


def build(xf: XF, ms: MeshSize = MeshSize(), curve: int = 3):
    """OCC solids of the parts, glued, meshed and with boundaries named.  Returns (ngsolve.Mesh, info)."""
    import ngsolve as ng
    from netgen.meshing import MeshingParameters
    from netgen.occ import Axis, Box, Cylinder, Glue, HalfSpace, OCCGeometry, Pnt, Sphere, Vec, Z

    def cyl(r, z0, z1, x=0.0, y=0.0):
        return Cylinder(Pnt(x, y, z0), Z, r=r, h=z1 - z0)

    half = xf.H / 2
    cavity = cyl(xf.b, -half, half)
    if xf.holes:
        for sg in (1, -1):
            z0, z1 = sorted((sg * half, sg * (half + xf.d_cb)))
            cavity += cyl(xf.r_cb, z0, z1)
            z0, z1 = sorted((sg * (half + xf.d_cb), sg * xf.z_end))
            cavity += cyl(xf.r_hole, z0, z1)
    parts: dict[str, object] = {}
    metals = []
    nv, tv = plate_frame(xf.tilt)

    def vec(a):
        return Vec(float(a[0]), float(a[1]), float(a[2]))

    def pnt(a):
        return Pnt(float(a[0]), float(a[1]), float(a[2]))

    # ── dielectrics ─────────────────────────────────────────────────────────
    if xf.ring:
        ring = cyl(xf.ro, -xf.L / 2, xf.L / 2) - cyl(xf.ri, -xf.L / 2 - 1, xf.L / 2 + 1)
        if xf.ring_tilt_deg:
            ring = ring.Rotate(Axis(Pnt(0, 0, 0), Vec(0, 1, 0)), xf.ring_tilt_deg)
        if xf.ring_dx or xf.ring_dz:
            ring = ring.Move(Vec(xf.ring_dx, 0, xf.ring_dz))
        parts["ring"] = ring
    if xf.spacers:
        sp = None
        for sg in (1, -1):
            z0, z1 = sorted((sg * xf.L / 2, sg * half))
            tube = cyl(xf.spacer_r[1], z0, z1) - cyl(xf.spacer_r[0], z0 - 1, z1 + 1)
            sp = tube if sp is None else sp + tube
        parts["spacer"] = sp
    stack = 2 * xf.plate_t
    if xf.rods:
        z_step = xf.L / 2 + xf.rod_step
        z_seat = half + (xf.d_cb if xf.holes else 0.0)
        rod = None
        for sg in (1, -1):
            if xf.rods == "wedge":
                z0, z1 = sorted((-sg * 2.0, sg * z_step))
                inner = cyl(xf.rod_r1, z0, z1) - HalfSpace(pnt(sg * stack / 2 * nv), vec(sg * nv))
            else:
                z0, z1 = sorted((sg * xf.rod_gap / 2, sg * z_step))
                inner = cyl(xf.rod_r1, z0, z1)
            z0, z1 = sorted((sg * z_step, sg * z_seat))
            one = inner + cyl(xf.rod_r2, z0, z1)
            rod = one if rod is None else rod + one
        parts["rod"] = rod
    if xf.diamond == "cyl":
        parts["diamond"] = cyl(xf.cyl_r, -xf.rod_gap / 2, xf.rod_gap / 2)
    elif xf.diamond == "box":
        wx, wy, wz = xf.box
        parts["diamond"] = Box(Pnt(-wx / 2, -wy / 2, -wz / 2), Pnt(wx / 2, wy / 2, wz / 2))
    elif xf.diamond == "plates":
        # In the mesh the pair is the part of the cylinder of radius a_y about the axis that lies between
        # the two rod faces: the same faces (ellipses a_y x a_y / cos tilt) and the same volume as the two
        # right elliptical cylinders, but with edges parallel to the axis.  A plate cut square to its faces
        # comes within 6 um of the rim of the rod face, which no mesh of sensible size resolves; the field
        # integrals over the diamond use the true plate shape (plate_points).
        a_y = xf.plate_axes[0] / 2
        parts["diamond"] = (cyl(a_y, -3.0, 3.0) - HalfSpace(pnt(-stack / 2 * nv), vec(nv))) * HalfSpace(pnt(stack / 2 * nv), vec(nv))

    # ── loop and cable ──────────────────────────────────────────────────────
    lp = xf.loop
    z_port = None
    if lp is not None:
        a = lp.wire_r
        z_bot = xf.L / 2 + lp.tip + a
        z_face = z_bot + lp.height
        if z_face > half + 1e-9:
            raise ValueError("the loop is withdrawn into the end plate")
        z_port = z_face + lp.stub
        ang = -math.radians(lp.turn_deg)
        ca, sa = math.cos(ang), math.sin(ang)

        def loc(yl, z):       # a point of the unturned loop plane (x = rc, y = yl) after the turn about the cable axis
            return (lp.rc - yl * sa, yl * ca, z)

        def seg(p0, p1):
            p0, p1 = np.array(p0, float), np.array(p1, float)
            d = p1 - p0
            ln = float(np.linalg.norm(d))
            return Cylinder(pnt(p0), vec(d / ln), r=a, h=ln)

        y_rim = (lp.diel_r + lp.outer_r) / 2
        wire = (seg(loc(0, z_port), loc(0, z_bot)) + seg(loc(0, z_bot), loc(lp.width, z_bot))
                + seg(loc(lp.width, z_bot), loc(lp.width, z_face)) + seg(loc(lp.width, z_face), loc(y_rim, z_face)))
        for corner in (loc(0, z_bot), loc(lp.width, z_bot), loc(lp.width, z_face)):
            wire += Sphere(pnt(corner), a)
        gapsolid = None
        if lp.gap > 0:
            zg1 = z_face - lp.gap_from_face
            gapsolid = cyl(a, zg1 - lp.gap, zg1, lp.rc, 0.0)
            wire = wire - gapsolid
            parts["gapdiel"] = gapsolid
        outer = cyl(lp.outer_r, z_face, max(half, z_face + 1e-3), lp.rc, 0.0)
        wire.faces.maxh = ms.h("wire")
        outer.faces.maxh = ms.h("coax")
        line = cyl(lp.diel_r, z_face, z_port, lp.rc, 0.0)
        cavity = cavity - outer
        parts["coax"] = line - wire
        metals.append(wire)
    for mtl in metals:
        cavity = cavity - mtl
    for name in ("ring", "spacer", "rod", "diamond", "gapdiel"):
        if name in parts:
            parts[name] = parts[name] * cavity
    vac = cavity
    for name, shp in parts.items():
        if name != "coax":
            vac = vac - shp
    if "diamond" in parts and "rod" in parts:
        parts["rod"] = parts["rod"] - parts["diamond"]
    if "ring" in parts:
        for name in ("spacer", "rod"):
            if name in parts and (xf.ring_dx or xf.ring_dz or xf.ring_tilt_deg):
                parts[name] = parts[name] - parts["ring"]
    vac.mat("vac")
    vac.maxh = ms.h("vac")
    solids = [vac]
    for name, shp in parts.items():
        shp.mat(name)
        shp.maxh = ms.h({"gapdiel": "wire"}.get(name, name))
        solids.append(shp)
    geo = OCCGeometry(Glue(solids))
    ngmesh = geo.GenerateMesh(MeshingParameters(maxh=ms.h("vac"), grading=ms.grading, curvaturesafety=ms.curvature))
    if ngmesh.ne == 0:
        raise RuntimeError("the mesher returned no elements")
    counts = name_boundaries(ngmesh, xf, z_port)
    mesh = ng.Mesh(ngmesh)
    mesh.Curve(curve)
    return mesh, dict(elements=int(mesh.ne), vertices=int(mesh.nv), boundaries=counts, z_port=z_port,
                      materials=sorted(set(mesh.GetMaterials())))


def name_boundaries(ngmesh, xf: XF, z_port: float | None) -> dict:
    """Name every face of the mesh from where it lies; returns the number of faces per name."""
    coords = np.asarray(ngmesh.Coordinates())
    els = ngmesh.Elements2D().NumPy()
    nodes = np.asarray(els["nodes"])[:, :3] - 1
    index = np.asarray(els["index"])
    tol = 1e-6
    counts: dict[str, int] = {}
    lp = xf.loop
    for i in range(1, ngmesh.GetNFaceDescriptors() + 1):
        fd = ngmesh.FaceDescriptor(i)
        if fd.domin != 0 and fd.domout != 0:
            name = "iface"
        else:
            p = coords[np.unique(nodes[index == i])]
            if p.size == 0:
                name = "iface"
            else:
                r = np.hypot(p[:, 0], p[:, 1])
                if xf.holes and np.all(np.abs(np.abs(p[:, 2]) - xf.z_end) < tol):
                    name = "hole_end"
                elif z_port is not None and np.all(np.abs(p[:, 2] - z_port) < tol):
                    name = "port"
                elif np.all(np.abs(r - xf.b) < tol):
                    name = "wall_side"
                elif lp is not None and np.all(np.hypot(p[:, 0] - lp.rc, p[:, 1]) < lp.width + lp.outer_r + tol) and \
                        np.all(p[:, 2] > xf.L / 2) and not np.all(np.abs(p[:, 2] - xf.H / 2) < tol):
                    name = "wall_loop"
                else:
                    name = "wall_end"
        fd.bcname = name
        counts[name] = counts.get(name, 0) + 1
    return counts
