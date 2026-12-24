#!/usr/bin/env python3
"""
Generate watertight, support-free right-side-up
MIL-STD-1913 Picatinny Clamp Riser (12a + 12b) for mounting the stripped G&G CM16 Raider 2.0 Short
directly onto Aidan's already-printed 08_tilt_cradle!

NO GUN CALIPERING REQUIRED — interfaces strictly to 2 exact global/known standards:
  1. Bottom: 08_tilt_cradle exact 4x M5 pattern (X=±16.0, Y=±17.0 mm, fits inside 51.0 mm rails -> 48.0 mm base!)
     with wide-open wrench access around all 4x nuts (works w/ M5x25 + M5 nuts OR Fgruh M3x25 + washers + nuts!).
  2. Top: Exact MIL-STD-1913 Picatinny (21.20 mm dovetail tips, 15.68 mm neck, 5.23 mm cross-slots @ 10.00 mm pitch)
     via a 2-piece split clamp (12a fixed left jaw + 12b removable right jaw) pulled tight by 3x Fgruh M3x30 mm
     cross-bolts passing directly through the Picatinny cross-slots at Y = {-20, 0, +20} mm!
  3. Support-Free Print Orientations:
     - 12a prints upright on huge 48 x 52 mm base, 45-deg self-supporting flares & jaw, ZERO supports, 0 floats!
     - 12b prints FLAT on its wide 12.8 x 52 mm outer back face (only 10.1 mm tall!), Picatinny 45-deg V-groove
       facing straight UP (ZERO overhangs!), 0.24 mm 1-layer Voron bridge film over vertical M3 hex nut traps -> 0 floats!

Verified Kinematics Clearance (Python -10..+45 deg sweep against 07_gimbal_u_yoke):
  - H_SEAT = 60.0 mm above 08_tilt_cradle deck -> clears 08_tilt_cradle cheeks, 07_gimbal_u_yoke arms,
    and clears 07_gimbal_u_yoke floor by +20 mm across -10..+45 deg with a short VN M4 mid-cap!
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


def cyl(diameter, height, cx=0.0, cy=0.0, cz=0.0, segs=48) -> m3d.Manifold:
    return m3d.Manifold.cylinder(height, diameter / 2.0, diameter / 2.0, segs, center=True).translate([cx, cy, cz])


def hex_prism(across_flats, height, cx=0.0, cy=0.0, cz=0.0) -> m3d.Manifold:
    r = (across_flats / 2.0) / math.cos(math.radians(30.0))
    return m3d.Manifold.cylinder(height, r, r, 6, center=True).translate([cx, cy, cz])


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


def build_picatinny_riser_and_jaw():
    BASE_X = 48.0     # Drops cleanly inside 08_tilt_cradle's 51.0 mm rails (+1.3 mm/side slip!)
    BASE_Y = 52.0     # Flush with 08_tilt_cradle's 52.0 mm deck AND clamps 5 full Picatinny slots!
    FLANGE_Z = 7.5    # 8.5 mm cradle deck + 7.5 mm flange = 16.0 mm stack -> M5x25 (or M3x25 + washer) fits cleanly!
    H_SEAT = 60.0     # Picatinny rail flat crest seat Z = 60.0 mm
    LEDGE_Z = 54.8    # Right-side sliding ledge for 12b (3.1 mm solid wall below M3 hex nut pockets!)
    JAW_OUT_X = 18.0  # Left outer face = -18.0, Right outer face = +18.0 (36.0 mm total across jaws)
    Z_BOLT = H_SEAT + 1.5  # 61.5 mm -> dead-center inside 3.00 mm deep MIL-STD-1913 cross-slots!

    M_xz_to_xyz = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]

    # 1. Base mounting flange (48 x 52 x 7.5 mm)
    riser = chamfered_box_xy(BASE_X, BASE_Y, FLANGE_Z, ch=2.5, cz=FLANGE_Z / 2.0)

    # 2. Monolithic central structural column (X = -10.8..+10.8 -> clears M5 nuts @ X=±16 by +0.6 mm!)
    #    Flares cleanly at exact 45 deg from Z = 44.0 -> Z = 51.2 out to X = ±18.0 mm up to Z = H_SEAT!
    col_xz = [
        (-10.8, FLANGE_Z - 1.0),
        (+10.8, FLANGE_Z - 1.0),
        (+10.8, 44.0),
        (+JAW_OUT_X, 44.0 + (JAW_OUT_X - 10.8)),  # Z = 51.2 (exact 45 deg!)
        (+JAW_OUT_X, H_SEAT),
        (-JAW_OUT_X, H_SEAT),
        (-JAW_OUT_X, 44.0 + (JAW_OUT_X - 10.8)),  # Z = 51.2
        (-10.8, 44.0),
    ]
    # Keep column Y slightly inset (50.0 mm) only at bottom chamfers? Wait: BASE_Y=52.0 with ch=2.5 means at X=±10.8, Y runs full -26..+26!
    col_body = m3d.Manifold.extrude(m3d.CrossSection([col_xz]), BASE_Y).translate([0.0, 0.0, -BASE_Y / 2.0]).transform(M_xz_to_xyz)
    riser = riser + col_body

    # Lateral center stiffening gussets at Y = -6.5..+6.5 (between Y=±17 bolts -> 5.9 mm clear of M5 nuts!)
    side_gus_xz = [
        (-22.0, FLANGE_Z - 1.0),
        (+22.0, FLANGE_Z - 1.0),
        (+22.0, FLANGE_Z + 1.0),
        (+10.3, FLANGE_Z + 1.0 + 11.7),  # Z = 20.2 (exact 45 deg!)
        (-10.3, FLANGE_Z + 1.0 + 11.7),
        (-22.0, FLANGE_Z + 1.0),
    ]
    side_gus = m3d.Manifold.extrude(m3d.CrossSection([side_gus_xz]), 13.0).translate([0.0, 0.0, -6.5]).transform(M_xz_to_xyz)
    riser = riser + side_gus

    # 3. Fixed LEFT (-X) MIL-STD-1913 Picatinny Dovetail Jaw (Z = 60.0 .. 67.8 mm, exact 45-deg overhangs!)
    left_jaw_xz = [
        (-JAW_OUT_X, H_SEAT - 1.0),
        (-8.2, H_SEAT - 1.0),
        (-8.2, H_SEAT),
        (-10.8, H_SEAT + 2.6),
        (-10.8, H_SEAT + 3.1),
        (-7.9, H_SEAT + 6.0),
        (-7.9, H_SEAT + 7.8),
        (-JAW_OUT_X, H_SEAT + 7.8),
    ]
    left_jaw = m3d.Manifold.extrude(m3d.CrossSection([left_jaw_xz]), BASE_Y).translate([0.0, 0.0, -BASE_Y / 2.0]).transform(M_xz_to_xyz)
    riser = riser + left_jaw

    # 4. Carve clean right-side sliding jaw ledge on 12a (X > +8.3 mm, Z = LEDGE_Z .. H_SEAT + 2)
    riser = riser - box(14.0, BASE_Y + 4.0, 8.0, cx=8.3 + 7.0, cy=0.0, cz=LEDGE_Z + 4.0)

    # 5. Cut 4x M5 corner mounting holes @ X = ±16.0, Y = ±17.0 (Ø6.10 mm P2S calibrated!)
    for sx in (-16.0, 16.0):
        for sy in (-17.0, 17.0):
            riser = riser - cyl(6.10, FLANGE_Z + 4.0, cx=sx, cy=sy, cz=FLANGE_Z / 2.0, segs=32)

    # 6. Cut 3x horizontal M3x30 clamping bolt holes + outer counterbores on 12a @ Y = {-20, 0, +20}, Z = 61.5 mm
    for by in (-20.0, 0.0, 20.0):
        thru = m3d.Manifold.cylinder(22.0, 3.85 / 2.0, 3.85 / 2.0, 32, center=True).rotate([0.0, 90.0, 0.0]).translate([-12.5, by, Z_BOLT])
        cbore = m3d.Manifold.cylinder(8.0, 6.50 / 2.0, 6.50 / 2.0, 32, center=True).rotate([0.0, 90.0, 0.0]).translate([-13.5 - 4.0, by, Z_BOLT])
        riser = riser - thru - cbore

    # 7. PART 12b: Matching Removable RIGHT (+X) Picatinny Clamping Jaw (Z = 55.0 .. 67.8 mm -> 12.8 mm tall!)
    #    Built in assembled coords first (for cross-section audit), then laid FLAT on outer +X face (X=+18.0 -> Z=0!)
    #    so it prints ONLY 10.1 mm tall on a flat 12.8 x 52.0 mm bed footprint with ZERO overhangs!
    jaw_xz = [
        (8.6, LEDGE_Z + 0.2),       # Z = 55.0 (0.2 mm slip above ledge)
        (JAW_OUT_X, LEDGE_Z + 0.2),
        (JAW_OUT_X, H_SEAT + 7.8),  # Z = 67.8
        (7.9, H_SEAT + 7.8),
        (7.9, H_SEAT + 6.0),
        (10.8, H_SEAT + 3.1),
        (10.8, H_SEAT + 2.6),
        (8.6, H_SEAT + 0.4),
    ]
    jaw_asm = m3d.Manifold.extrude(m3d.CrossSection([jaw_xz]), BASE_Y).translate([0.0, 0.0, -BASE_Y / 2.0]).transform(M_xz_to_xyz)

    # Rotate 12b so outer flat face X = +18.0 lies DEAD-FLAT on Z = 0 (rotate +90 deg around Y -> old +X becomes -Z!)
    # Check: rotate([0, 90, 0]) maps (x, y, z) -> (z, y, -x), so x=+18 -> z=-18 (bottom!) and x=+7.9 -> z=-7.9 (top!)
    jaw_print = jaw_asm.rotate([0.0, 90.0, 0.0]).translate([0.0, 0.0, JAW_OUT_X])
    # Now in jaw_print coords:
    #   Z = 0.0 .. 10.1 mm (bottom bed = old X=+18.0, top V-groove tip = old X=+7.9!)
    #   X = 55.0 .. 67.8 mm (bolt centerline at X = Z_BOLT = 61.5 mm!)
    #   Y = -26.0 .. +26.0 mm (bolts at Y = -20.0, 0.0, +20.0 mm!)
    # Cut 3x VERTICAL calibrated M3 holes (Ø4.10 mm P2S vertical!) + VERTICAL captive M3 hex nut traps (6.15 mm AF, Z = 0..4.5 mm!)
    # Add 0.24 mm 1-layer Voron bridge film at Z = 4.50..4.74 mm so hex-to-circle transition has ZERO floating perimeters!
    for by in (-20.0, 0.0, 20.0):
        # Hex nut pocket on bed side Z = -1..4.5 mm (prints ~5.50 mm AF vertical on P2S -> dead-snug zero-spin M3 nut!)
        nut_hex = hex_prism(6.15, 5.5, cx=Z_BOLT, cy=by, cz=4.5 - 5.5 / 2.0)
        # Thru-hole above 0.24 mm sacrificial bridge film: Z = 4.74 .. 13.0 mm (poke cleanly w/ M3 bolt!)
        thru_top = cyl(4.10, 10.0, cx=Z_BOLT, cy=by, cz=4.74 + 5.0, segs=32)
        jaw_print = jaw_print - nut_hex - thru_top

    # Rebuild jaw_asm cleanly from jaw_print rotated back into assembled coordinates so X-ray matches exact printed part!
    jaw_asm_exact = jaw_print.translate([0.0, 0.0, -JAW_OUT_X]).rotate([0.0, -90.0, 0.0])

    # Center jaw_print nicely around X = 0 for Bambu Studio drop-in
    jaw_print = jaw_print.translate([-Z_BOLT, 0.0, 0.0])

    return riser, jaw_asm_exact, jaw_print


def main():
    riser, jaw_asm, jaw_print = build_picatinny_riser_and_jaw()
    out_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    meshes_print = {}
    for name, man in [
        ("12a_picatinny_rifle_riser.stl", riser),
        ("12b_picatinny_rifle_jaw.stl", jaw_print),
    ]:
        floats = check_floating(man)
        print(f"Checking {name}: floats={len(floats)} {floats[:5]}")
        assert len(floats) == 0, f"{name} has floating regions: {floats}"
        tm = to_trimesh(man)
        assert tm.is_watertight, f"{name} NOT watertight!"
        min_z = tm.bounds[0][2]
        if abs(min_z) > 1e-6:
            tm.apply_translation([0.0, 0.0, -min_z])
        for d in out_dirs:
            out_p = os.path.join(d, name)
            tm.export(out_p)
            assert trimesh.load(out_p).is_watertight, f"Reloaded {out_p} NOT watertight!"
        meshes_print[name] = tm
        est_g = (tm.volume / 1000.0) * 1.29 * 0.65
        dims = tm.extents
        print(f"EXPORTED: {name:<34} | {dims[0]:5.1f} x {dims[1]:5.1f} x {dims[2]:5.1f} mm | ~{est_g:5.1f} g | WT: True | FLOATS: 0")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(14, 5.8), facecolor="#ffffff")

    ax1 = fig.add_subplot(1, 3, 1)
    tm_a = to_trimesh(riser)
    tm_b = to_trimesh(jaw_asm)
    for tm, col in [(tm_a, "#1e293b"), (tm_b, "#2563eb")]:
        sec = tm.section(plane_origin=[0, 0, 0], plane_normal=[0, 1, 0])
        if sec is not None:
            for e in sec.entities:
                pts = sec.vertices[e.points]
                ax1.plot(pts[:, 0], pts[:, 2], color=col, lw=2.0)
    rail_x = [-7.84, 7.84, 10.60, 7.84, 7.84, -7.84, -7.84, -10.60, -7.84]
    rail_z = [60.0, 60.0, 62.76, 65.52, 70.0, 70.0, 65.52, 62.76, 60.0]
    ax1.fill(rail_x, rail_z, color="#ef4444", alpha=0.22, label="MIL-STD-1913 Rail (21.2mm)")
    ax1.plot(rail_x, rail_z, color="#dc2626", lw=1.8, ls="--")
    ax1.plot([-13.5, 16.5], [61.5, 61.5], color="#16a34a", lw=3.0, label="M3x30 Bolt (in 3mm slot)")
    ax1.axvline(-25.5, color="#f59e0b", ls=":", lw=1.5, label="08 Cradle Guide Rails (±25.5)")
    ax1.axvline(+25.5, color="#f59e0b", ls=":", lw=1.5)
    ax1.set_aspect("equal")
    ax1.set_xlim(-28, 28)
    ax1.set_ylim(-2, 74)
    ax1.set_title("XZ Cross-Section @ Y=0 (Bolt & Rail Fit)", fontsize=10, fontweight="bold")
    ax1.legend(loc="lower center", fontsize=7.5)
    ax1.grid(True, alpha=0.25)

    for idx, (name, tm) in enumerate(meshes_print.items(), start=2):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        tris = tm.vertices[tm.faces]
        light = np.array([0.45, -0.55, 0.72]); light /= np.linalg.norm(light)
        shade = 0.35 + 0.55 * np.clip(tm.face_normals @ light, 0.0, 1.0)
        colors = np.column_stack([0.16*shade+0.08, 0.20*shade+0.10, 0.26*shade+0.12, np.ones(len(tris))])
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolor="#0f172a", linewidths=0.05))
        bmin, bmax = tm.bounds; ctr = (bmin+bmax)/2; span = max(tm.extents)*0.58
        ax.set_xlim(ctr[0]-span, ctr[0]+span); ax.set_ylim(ctr[1]-span, ctr[1]+span); ax.set_zlim(ctr[2]-span, ctr[2]+span)
        ax.view_init(elev=25, azim=-40)
        ax.set_title(f"{name}\n({tm.extents[0]:.1f}×{tm.extents[1]:.1f}×{tm.extents[2]:.1f} mm)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    out_img = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "picatinny_rifle_mount_audit.png")
    os.makedirs(os.path.dirname(out_img), exist_ok=True)
    plt.savefig(out_img, dpi=150)
    print("Saved visual audit:", out_img)


if __name__ == "__main__":
    main()
