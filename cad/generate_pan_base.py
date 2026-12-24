#!/usr/bin/env python3
"""
Generate watertight, support-free Center Pan Motor Base
for MyActuator RMD-X6-P6-7-C-N (V2) mounted directly on top center of McMaster 20x40 rail.

Verified Hardware Ground Truth:
- Official RMD-X6 V2 drawing (X6_zoom.png):
  * Housing OD: Ø76.0 mm, total height 38.0 mm (1.50 hub lip + 24.50 main body + Ø60.0 x 12.0 mm rear cap)
  * Rear housing mounts: 6x M3 ↓ 3.0 mm on PCD Ø68.0 mm
  * D-cutout solder pad window sits halfway between 2x M3 holes -> orient D-cutout straight REAR (-Y, 270 deg)
    so the 6x M3 holes sit symmetrically at {0, 60, 120, 180, 240, 300} deg!
  * Mounting flange thickness: 5.5 mm -> Fgruh M3x8 mm bolts protrude 2.5 mm into 3.0 mm-deep aluminum holes!
- McMaster 20x40 rail + Aidan's real Bambu P2S 0.6 mm PETG-CF shrink calibration (~0.35 mm inward):
  * Rail channel width: 20.60 mm (glides smoothly onto 20.00 mm bar by hand, zero hammering!)
  * Straddle depth: 18.5 mm down from top of 40 mm bar -> 1.5 mm clean gap above 20 mm-tall Tripod Saddle!
  * 6x M5x12 mm clamping bolts (2x top slot @ X=±49 mm + 4x upper side slots @ X=±46 mm, 10 mm below bar top)
    all with 7.2 mm solid clamping flanges (4.8 mm bite into 6.0 mm T-slot) & Ø5.70 mm slip holes!
- Print Orientation: UPSIDE-DOWN (flat Ø84 mm motor-seating top deck lies dead-flat on Z = 0 -> ZERO supports!)
"""

import math
import os
import numpy as np
import trimesh
import manifold3d as m3d


def to_trimesh(man: m3d.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    tm.fix_normals()
    return tm


def box(sx, sy, sz, cx=0.0, cy=0.0, cz=0.0) -> m3d.Manifold:
    return m3d.Manifold.cube([sx, sy, sz], center=True).translate([cx, cy, cz])


def cyl(diameter, height, cx=0.0, cy=0.0, cz=0.0, segs=64) -> m3d.Manifold:
    return m3d.Manifold.cylinder(height, diameter / 2.0, diameter / 2.0, segs, center=True).translate([cx, cy, cz])


def chamfered_box_xy(sx, sy, sz, ch=2.5, cx=0.0, cy=0.0, cz=0.0) -> m3d.Manifold:
    hx, hy = sx / 2.0, sy / 2.0
    pts = [
        (-hx + ch, -hy),
        (hx - ch, -hy),
        (hx, -hy + ch),
        (hx, hy - ch),
        (hx - ch, hy),
        (-hx + ch, hy),
        (-hx, hy - ch),
        (-hx, -hy + ch),
    ]
    return m3d.Manifold.extrude(m3d.CrossSection([pts]), sz).translate([cx, cy, cz - sz / 2.0])


def build_pan_motor_base_v2() -> m3d.Manifold:
    """
    Built directly in print orientation (UPSIDE-DOWN):
      Z = 0.0  ..  5.5 : Flat Ø84.0 mm motor-mounting deck (5.5 mm thick -> M3x8 protrudes 2.5 mm into 3.0 mm motor holes)
      Z = 5.5  .. 21.0 : Pedestal wall around Ø60x12 mm rear driver cap (15.5 mm deep) + 45-deg side gussets out to X=±57 mm
      Z = 21.0 .. 28.2 : 7.2 mm thick rail bridge plate (114.0 mm X x 46.6 mm Y) sitting flat on top of 2040 rail
      Z = 28.2 .. 46.7 : 18.5 mm tall rail straddle walls hugging upper 18.5 mm of 40 mm bar (20.60 mm slip channel)
    """
    DECK_T = 5.5
    PED_Z1 = 21.0      # 15.5 mm deep cap recess (12.0 mm cap + 3.5 mm solder/wire room)
    BRIDGE_T = 7.2     # M5x12 top-slot clamping flange -> 4.8 mm into 6.0 mm top T-slot!
    BRIDGE_Z1 = PED_Z1 + BRIDGE_T  # 28.2 mm (top face of 2040 rail sits here!)
    STRADDLE_H = 18.5  # hugs upper 18.5 mm of 40 mm rail -> 1.5 mm gap above 20 mm-tall tripod saddle!
    Z_TOT = BRIDGE_Z1 + STRADDLE_H  # 46.7 mm

    DECK_OD = 84.0
    CAP_BORE = 61.4    # prints ~Ø61.05 mm -> +1.05 mm clean slip around Ø60.0 mm cap & 1.50 mm meat inside M3 holes!
    BASE_X = 114.0     # X = -57 .. +57 mm
    BASE_Y = 46.6      # Y = -23.3 .. +23.3 mm -> (46.6 - 20.6)/2 = 13.0 mm side walls = 7.2 flange + 5.8 cbore!
    RAIL_CH_W = 20.60  # calibrated for Aidan's P2S 0.6 mm (~0.35 mm shrink -> ~20.25 mm hand slip fit!)

    # 1. Core cylindrical pedestal from Z=0..PED_Z1 (Ø84 mm on motor deck Z=0..5.5, Ø80 mm above Z=5.5)
    part = cyl(DECK_OD, DECK_T, cz=DECK_T / 2.0, segs=96)
    part = part + cyl(80.0, PED_Z1 - DECK_T + 1.0, cz=(DECK_T + PED_Z1) / 2.0 - 0.5, segs=96)

    # 2. 45-degree self-supporting side gusset wings connecting pedestal (X=±36, Z=4.0) out to rail clamp ears (X=±57, Z=21.0)
    # Placed cleanly along FRONT & BACK side rails (|Y| = 10.3 .. 23.3 mm) so center Y = -10.3..+10.3 stays 100% OPEN
    # for the 2x top M5x12 bolt heads & Allen key at X = ±49.0 mm!
    M_xz_to_xyz = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    wing_xz = [
        (-36.0, 4.0),
        (36.0, 4.0),
        (54.2, PED_Z1 + 1.0),
        (-54.2, PED_Z1 + 1.0),
    ]
    wing_cs = m3d.CrossSection([wing_xz])
    rib_thick = (BASE_Y - RAIL_CH_W) / 2.0 - 0.4  # 12.6 mm (inset 0.2 mm inside Y=±23.3 & ±10.3 -> ZERO coplanar sliver!)
    for sy in (-1.0, 1.0):
        y_ctr = sy * (RAIL_CH_W / 2.0 + 0.2 + rib_thick / 2.0)  # ±16.8 mm
        rib = m3d.Manifold.extrude(wing_cs, rib_thick).translate([0.0, 0.0, -rib_thick / 2.0]).transform(M_xz_to_xyz).translate([0.0, y_ctr, 0.0])
        part = part + rib

    # 3. Rail bridge deck + upper straddle walls (Z = PED_Z1 .. Z_TOT)
    upper = chamfered_box_xy(BASE_X, BASE_Y, BRIDGE_T + STRADDLE_H, ch=2.5, cx=0.0, cy=0.0, cz=PED_Z1 + (BRIDGE_T + STRADDLE_H) / 2.0)
    part = part + upper

    # 4. Cut the 20.60 mm wide rail U-channel from Z = BRIDGE_Z1 (28.2 mm) all the way through Z_TOT (46.7 mm)
    rail_ch = box(BASE_X + 6.0, RAIL_CH_W, STRADDLE_H + 4.0, cx=0.0, cy=0.0, cz=BRIDGE_Z1 + (STRADDLE_H + 4.0) / 2.0)
    part = part - rail_ch

    # 5. Cut the Ø61.4 mm center driver-cap bore cleanly straight through the entire height (Z = 0..Z_TOT)!
    #    - Eliminates ANY center bridge completely (ZERO supports, ZERO bridging over the 61.4 mm bore!)
    #    - Splits rail straddle into two massive 37 mm-long monolithic clamping jaws (X = -57..-20 & +20..+57)
    #      supported 100% from below by the solid Ø80 mm pedestal + 45° side gussets!
    #    - Gives 22.7 mm vertical clearance + open airflow around the Ø60x12 mm rear driver cap!
    part = part - cyl(CAP_BORE, Z_TOT + 4.0, cz=Z_TOT / 2.0, segs=96)

    # 6. Cut the wide rear (-Y) cable exit tunnel (26.0 mm wide x 15.3 mm tall, Z = DECK_T+0.2..PED_Z1+0.5)
    # Centered at X = 0, Y < 0 -> passes dead-center between the 240° and 300° M3 bolts (X = ±17.0 mm)!
    tun_h = (PED_Z1 + 0.5) - (DECK_T + 0.2)
    cable_tunnel = box(26.0, 48.0, tun_h, cx=0.0, cy=-26.0, cz=(DECK_T + 0.2) + tun_h / 2.0)
    part = part - cable_tunnel

    # 7. Exact RMD-X6 V2 6x M3 motor mounting holes on PCD Ø68.0 mm at {0, 60, 120, 180, 240, 300} deg!
    #    - 0° & 180° (X=±34, Y=0): Ø3.65 mm M3 thru-hole in Z=0..5.5 + Ø7.2 mm vertical bolt-drop chimney through Z=5.5..29!
    #    - 60°, 120°, 240°, 300° (X=±17.0, Y=±29.44): Ø3.65 mm M3 thru-hole in Z=0..5.5 + open Ø7.2 mm scallop above Z=5.5
    #      (completely outside the BASE_Y=±23.3 mm rail deck -> 100% open Allen access even with base bolted to rail!)
    for deg in [0, 60, 120, 180, 240, 300]:
        rad = math.radians(deg)
        mx = 34.0 * math.cos(rad)
        my = 34.0 * math.sin(rad)
        # M3 clearance thru-hole through 5.5 mm motor deck (Ø3.65 -> prints ~Ø3.30 mm slip fit!)
        part = part - cyl(3.65, DECK_T + 4.0, cx=mx, cy=my, cz=DECK_T / 2.0, segs=32)
        # Open bolt-head & Allen-key clearance above Z = DECK_T (leaves exact 5.5 mm solid flange!)
        part = part - cyl(7.2, Z_TOT, cx=mx, cy=my, cz=DECK_T + Z_TOT / 2.0, segs=32)

    # 8. 2x Top-Slot M5x12 mm rail clamping bolts at X = ±49.0 mm, Y = 0.0 mm (completely outside Ø84 mm motor!)
    #    - Solid 7.2 mm flange (Z = 21.0..28.2 -> 4.8 mm into 6.0 mm top T-slot!)
    #    - Classic Voron 0.30 mm 1-layer sacrificial bridge film at Z = 21.0..21.30 mm so the 20.6 mm bridge prints
    #      in crisp unbroken straight lines with ZERO circular floating-perimeter warnings (poke through w/ Allen key!)
    for mx in (-49.0, 49.0):
        part = part - cyl(5.70, BRIDGE_T + 2.0, cx=mx, cy=0.0, cz=PED_Z1 + 0.30 + (BRIDGE_T + 2.0) / 2.0, segs=32)

    # 9. 4x Upper-Side-Slot M5x12 mm rail clamping bolts at X = ±46.0 mm, Z = BRIDGE_Z1 + 10.0 = 38.2 mm!
    #    - Wall thickness = 13.0 mm -> 7.2 mm solid clamping flange (|Y| = 10.3..17.5 mm -> 4.8 mm into side T-slot!)
    #    - 5.8 mm deep Ø10.2 mm counterbore (|Y| = 17.5..23.3 mm -> 5.0 mm M5 cap head sits cleanly recessed 0.8 mm!)
    z_side_bolt = BRIDGE_Z1 + 10.0  # 38.2 mm (8.5 mm from top edge Z=46.7 -> 3.4 mm solid meat past Ø10.2 cbore!)
    for mx in (-46.0, 46.0):
        for sy in (-1.0, 1.0):
            thru = m3d.Manifold.cylinder(32.0, 5.70 / 2.0, 5.70 / 2.0, 32, center=True).rotate([90.0, 0.0, 0.0]).translate([mx, sy * 16.0, z_side_bolt])
            cbore = m3d.Manifold.cylinder(10.0, 10.2 / 2.0, 10.2 / 2.0, 32, center=True).rotate([90.0, 0.0, 0.0]).translate([mx, sy * (17.5 + 5.0), z_side_bolt])
            part = part - thru - cbore

    return part


def check_floating(man: m3d.Manifold, dz: float = 0.24):
    b = man.bounding_box()
    z_min, z_max = b[2], b[5]
    prev = man.slice(float(z_min + 0.1))
    floats = []
    for z in np.arange(z_min + 0.1 + dz, z_max - 0.05, dz):
        cur = man.slice(float(z))
        for comp in cur.decompose():
            if (comp ^ prev).area() < 1e-4:
                floats.append((round(float(z), 2), round(comp.area(), 2)))
        prev = cur
    return floats


def main():
    man = build_pan_motor_base_v2()
    floats = check_floating(man)
    print(f"Floating regions check (0.24 mm step): {len(floats)} {floats[:5]}")
    assert len(floats) == 0, f"FOUND FLOATING REGIONS: {floats[:5]}"

    tm = to_trimesh(man)
    assert tm.is_watertight, "In-memory mesh NOT watertight!"
    min_z = tm.bounds[0][2]
    if abs(min_z) > 1e-6:
        tm.apply_translation([0.0, 0.0, -min_z])

    name = "06_pan_motor_base_RMD_X6_V2.stl"
    out_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, name)
        tm.export(out_path)
        re = trimesh.load(out_path)
        assert re.is_watertight, f"Reloaded STL {out_path} NOT watertight!"

    dims = tm.extents
    vol_cm3 = tm.volume / 1000.0
    est_g = vol_cm3 * 1.29 * 0.65
    print(f"EXPORTED: {name} | DIMS: {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} mm | VOL: {vol_cm3:.1f} cm3 | ~{est_g:.1f} g PETG-CF | WATERTIGHT: True | FLOATS: 0")

    # Render comprehensive 4-panel engineering visual audit (3 cross-sections + 3D isometric)!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor="#ffffff")

    def plot_slice(ax, origin, normal, title, xl, yl, paxes):
        sec = tm.section(plane_origin=origin, plane_normal=normal)
        if sec is not None:
            for ent in sec.entities:
                pts = sec.vertices[ent.points]
                ax.plot(pts[:, paxes[0]], pts[:, paxes[1]], color="#0f172a", lw=1.9)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xl); ax.set_ylabel(yl)

    # 1. XY @ Z = 2.5 mm (Motor seating deck: Ø62.2 bore + 6x M3 on PCD Ø68.0!)
    plot_slice(axes[0, 0], [0, 0, 2.5], [0, 0, 1], "XY @ Z=2.5 mm (Motor Deck — Prints Flat on Bed)\nPCD Ø68.0 6×M3 + Ø62.2 Rear Cap Bore", "X (mm)", "Y (mm)", (0, 1))
    axes[0, 0].add_patch(Circle((0, 0), 30.0, fill=False, edgecolor="#ef4444", ls="--", lw=1.5, label="RMD-X6 Ø60 Cap"))
    axes[0, 0].add_patch(Circle((0, 0), 38.0, fill=False, edgecolor="#3b82f6", ls="--", lw=1.5, label="RMD-X6 Ø76 Body"))
    axes[0, 0].legend(fontsize=8)

    # 2. XZ @ Y = 0.0 mm (Centerline along rail: 0°/180° M3 chimneys + X=±49 top M5 + Ø62.2 cap recess!)
    plot_slice(axes[0, 1], [0, 0, 0], [0, 1, 0], "XZ @ Y=0.0 mm (Along Bar — Upside-Down Print)\n5.5mm Motor Deck + 15.5mm Cap Recess + ±49 M5 Ears", "X (mm)", "Z (mm)", (0, 2))
    axes[0, 1].add_patch(Rectangle((-30.0, 0.0), 60.0, 12.0, facecolor="#ef4444", alpha=0.22, edgecolor="#dc2626", label="Ø60×12 Rear Cap"))
    axes[0, 1].add_patch(Rectangle((-57.0, 28.2), 114.0, 18.5, facecolor="#94a3b8", alpha=0.2, edgecolor="#64748b", ls="--", label="2040 Rail (Top 18.5mm)"))
    axes[0, 1].legend(fontsize=8, loc="lower center")

    # 3. YZ @ X = 46.0 mm (Side clamping bolts + 45° gusset + 20.60 mm rail channel!)
    plot_slice(axes[1, 0], [46.0, 0, 0], [1, 0, 0], "YZ @ X=46.0 mm (Side M5 Bolts + 20.60mm Channel)\n7.2mm Flange + 5.8mm Cbore + 3.4mm Meat", "Y (mm)", "Z (mm)", (1, 2))
    axes[1, 0].add_patch(Rectangle((-10.0, 28.2), 20.0, 18.5, facecolor="#94a3b8", alpha=0.25, edgecolor="#475569", label="20.0mm Bar"))
    axes[1, 0].legend(fontsize=8)

    # 4. 3D Isometric view (flipped right-side-up mentally / shown in actual print orientation!)
    ax3 = fig.add_subplot(2, 2, 4, projection="3d", facecolor="#ffffff")
    axes[1, 1].remove()
    tris = tm.vertices[tm.faces]
    light = np.array([0.45, -0.55, 0.72]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.55 * np.clip(tm.face_normals @ light, 0.0, 1.0)
    colors = np.column_stack([0.16*shade+0.08, 0.20*shade+0.10, 0.26*shade+0.12, np.ones(len(tris))])
    ax3.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolor="#0f172a", linewidths=0.04))
    bmin, bmax = tm.bounds; ctr = (bmin+bmax)/2; span = max(tm.extents)*0.56
    ax3.set_xlim(ctr[0]-span, ctr[0]+span); ax3.set_ylim(ctr[1]-span, ctr[1]+span); ax3.set_zlim(ctr[2]-span, ctr[2]+span)
    ax3.view_init(elev=28, azim=-48)
    ax3.set_title("06_pan_motor_base_RMD_X6_V2.stl\n(Shown Upside-Down in Zero-Support Print Orientation)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    audit_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "pan_base_audit.png")
    plt.savefig(audit_path, dpi=150)
    print("Saved visual audit:", audit_path)


if __name__ == "__main__":
    main()
