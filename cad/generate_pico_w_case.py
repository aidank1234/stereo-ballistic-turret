#!/usr/bin/env python3
"""
Generate watertight, support-free
Waveshare Raspberry Pi Pico W Rail Case + Lid (09a & 09b) for the back of the 2040 bar.

Verified Hardware Ground Truth:
- Raspberry Pi Pico W PCB: 21.0 x 51.0 mm x 1.0 mm (cavity 22.6 x 52.8 mm compensated for P2S ~0.35 mm shrink!)
- Pre-soldered 2x20 male pins stick ~8.5 mm down along the two 51 mm edges ->
  built-in 11.2 mm wide x 9.6 mm tall center support spine with twin 5.7 mm wide x 9.6 mm deep pin trenches!
- Top clearance above PCB: 9.5 mm -> easily clears Micro-USB port, Wi-Fi shield, AND top-soldered GP15/GND wires!
- Outer height: 35.0 mm (< 40.0 mm tall 2040 bar -> 100% hidden behind the silver bar from the front!)
- External left/right mounting ears (X = ±38.5 mm, 7.2 mm thick) -> bolts cleanly into either back 2040 T-slot
  using 2x M5x12 mm bolts + 2x Boeray M5 T-nuts (4.8 mm into 6.0 mm T-slot)!
- Drop-in open wire exit notches at BOTH ends -> ZERO desoldering required!
- 4x M3x8 or M3x10 lid screws (Ø3.00 mm pilots, Ø3.65 mm lid holes) + Ø5 mm green LED heartbeat peek window!
"""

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


def chamfered_box_xy(sx, sy, sz, ch=2.0, cx=0.0, cy=0.0, cz=0.0) -> m3d.Manifold:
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


def build_pico_w_rail_case():
    """
    Orientation on the back of the 2040 bar:
      - X (long axis): 65.0 mm body (+ external rail ears out to ±45.5 mm -> 91 mm total)
      - Y (vertical height along 40 mm bar): 35.0 mm (< 40 mm bar -> completely hidden from front!)
      - Z (depth sticking out behind bar): 23.0 mm (3.5 mm back floor + 9.6 mm pin trench + 1.0 mm PCB + 8.9 mm top room)
      - Prints flat on Z = 0 with ZERO supports and ZERO floating regions!
    """
    CAV_X = 53.0   # 51.0 mm Pico W + 2.0 mm slip (prints ~52.65 mm)
    CAV_Y = 22.8   # 21.0 mm Pico W + 1.8 mm slip (prints ~22.45 mm)
    WALL_X = 6.0   # Solid end walls for 4x M3 lid screws!
    WALL_Y = 6.1   # Solid top/bottom walls -> outer Y = 22.8 + 12.2 = 35.0 mm (< 40 mm bar!)
    OUT_X = CAV_X + 2.0 * WALL_X  # 65.0 mm
    OUT_Y = CAV_Y + 2.0 * WALL_Y  # 35.0 mm
    FLOOR_Z = 3.5
    PIN_H = 9.6    # 8.5 mm downward pre-soldered pins + 1.1 mm clearance!
    TOP_ROOM = 9.9 # 1.0 mm PCB + 8.9 mm clearance for Micro-USB, Wi-Fi shield & top-soldered GP15/GND wires!
    OUT_Z = FLOOR_Z + PIN_H + TOP_ROOM  # 23.0 mm

    # 1. Main body box (65 x 35 x 23 mm)
    body = chamfered_box_xy(OUT_X, OUT_Y, OUT_Z, ch=2.5, cz=OUT_Z / 2.0)

    # 2. External left/right M5x12 rail mounting ears (total X = 91.0 mm, ear Y = 20.0 mm, thickness Z = 7.2 mm)
    #    Centered at Y = 0 -> bolts cleanly onto either upper or lower back 2040 T-slot!
    EAR_X = 91.0
    EAR_Y = 20.0
    EAR_Z = 7.2
    ears = chamfered_box_xy(EAR_X, EAR_Y, EAR_Z, ch=2.5, cz=EAR_Z / 2.0)
    body = body + ears

    # 3. Cut open interior cavity (Z = FLOOR_Z .. OUT_Z + 2)
    body = body - box(CAV_X, CAV_Y, OUT_Z - FLOOR_Z + 2.0, cz=FLOOR_Z + (OUT_Z - FLOOR_Z + 2.0) / 2.0)

    # 4. Add center support spine (49.0 mm long x 11.0 mm wide x 9.6 mm tall) between the two 20-pin header rows!
    #    Leaves twin 5.9 mm wide x 9.6 mm deep trenches along Y = ±8.45 mm for all 40 pre-soldered pins!
    spine = box(48.0, 11.0, PIN_H + 1.0, cx=0.0, cy=0.0, cz=FLOOR_Z + PIN_H / 2.0 - 0.5)
    body = body + spine

    # 5. Micro-USB cable exit U-slot on LEFT end (-X wall): 15.0 mm wide in Y, open from PCB level (Z = 12.0) to top (Z = 24)!
    #    Drop your already-plugged Micro-USB cable straight down into this open slot!
    usb_slot = box(WALL_X + 6.0, 15.0, OUT_Z - 11.5 + 2.0, cx=-OUT_X / 2.0, cy=0.0, cz=11.5 + (OUT_Z - 11.5 + 2.0) / 2.0)
    body = body - usb_slot

    # 6. Open trigger-wire exit U-slot on RIGHT end (+X wall, GP15/GND end!):
    #    14.0 mm wide in Y, open from Z = 13.0 to top -> both Yellow & Black pairs exit cleanly with ZERO desoldering!
    wire_slot = box(WALL_X + 6.0, 14.0, OUT_Z - 13.0 + 2.0, cx=+OUT_X / 2.0, cy=0.0, cz=13.0 + (OUT_Z - 13.0 + 2.0) / 2.0)
    body = body - wire_slot

    # 7. Side wire-routing exit notches on TOP/BOTTOM walls near the GP15/GND (+X) end (X = +16..+24 mm)
    #    so Left & Right camera trigger pairs can route directly left/right along the bar without sharp bends!
    for sy in (-1.0, 1.0):
        side_notch = box(9.0, WALL_Y + 4.0, OUT_Z - 14.0 + 2.0, cx=+19.0, cy=sy * (OUT_Y / 2.0), cz=14.0 + (OUT_Z - 14.0 + 2.0) / 2.0)
        body = body - side_notch

    # 8. 2x M5x12 rail clamping holes in external ears at X = ±39.0 mm, Y = 0.0 mm (Ø5.70 mm P2S calibrated slip fit!)
    for mx in (-39.0, 39.0):
        body = body - cyl(5.70, EAR_Z + 4.0, cx=mx, cy=0.0, cz=EAR_Z / 2.0, segs=32)

    # 9. 4x M3 lid screw pilot holes (Ø3.00 mm x 11.0 mm deep) in the 4 solid corners (X = ±29.4, Y = ±14.4)
    lid_screws = [(-29.4, -14.4), (29.4, -14.4), (-29.4, 14.4), (29.4, 14.4)]
    for lx, ly in lid_screws:
        body = body - cyl(3.00, 11.5, cx=lx, cy=ly, cz=OUT_Z - 5.5, segs=24)

    # 10. Matching Flat Lid (65 x 35 x 3.2 mm, prints flat on Z = 0, ZERO supports!)
    LID_T = 3.2
    lid = chamfered_box_xy(OUT_X, OUT_Y, LID_T, ch=2.5, cz=LID_T / 2.0)
    for lx, ly in lid_screws:
        lid = lid - cyl(3.65, LID_T + 2.0, cx=lx, cy=ly, cz=LID_T / 2.0, segs=24)
    # Small Ø6.0 mm green heartbeat LED peek-hole near the USB end (X = -15.0, Y = +3.5 on Pico W)
    # Plus subtle ventilation slot over the RP2040 chip!
    lid = lid - cyl(6.0, LID_T + 2.0, cx=-15.0, cy=3.5, cz=LID_T / 2.0, segs=24)
    lid = lid - box(18.0, 5.0, LID_T + 2.0, cx=2.0, cy=0.0, cz=LID_T / 2.0)

    return body, lid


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
    body, lid = build_pico_w_rail_case()
    out_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    meshes = {}
    for name, man in [("09a_pico_w_rail_case.stl", body), ("09b_pico_w_rail_lid.stl", lid)]:
        floats = check_floating(man)
        assert len(floats) == 0, f"{name} has floating regions: {floats}"
        tm = to_trimesh(man)
        assert tm.is_watertight, f"{name} NOT watertight!"
        min_z = tm.bounds[0][2]
        if abs(min_z) > 1e-6:
            tm.apply_translation([0.0, 0.0, -min_z])
        for d in out_dirs:
            out_path = os.path.join(d, name)
            tm.export(out_path)
            assert trimesh.load(out_path).is_watertight, f"Reloaded {out_path} NOT watertight!"
        meshes[name] = tm
        vol = tm.volume / 1000.0
        est_g = vol * 1.29 * 0.65
        dims = tm.extents
        print(f"EXPORTED: {name:<28} | {dims[0]:5.1f} x {dims[1]:5.1f} x {dims[2]:5.1f} mm | ~{est_g:5.1f} g | WATERTIGHT: True | FLOATS: 0")

    # Quick visual verification render
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(11, 5), facecolor="#ffffff")
    for i, (name, tm) in enumerate(meshes.items(), start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d", facecolor="#ffffff")
        tris = tm.vertices[tm.faces]
        light = np.array([0.45, -0.55, 0.72]); light /= np.linalg.norm(light)
        shade = 0.35 + 0.55 * np.clip(tm.face_normals @ light, 0.0, 1.0)
        colors = np.column_stack([0.16*shade+0.08, 0.20*shade+0.10, 0.26*shade+0.12, np.ones(len(tris))])
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolor="#0f172a", linewidths=0.05))
        bmin, bmax = tm.bounds; ctr = (bmin+bmax)/2; span = max(tm.extents)*0.56
        ax.set_xlim(ctr[0]-span, ctr[0]+span); ax.set_ylim(ctr[1]-span, ctr[1]+span); ax.set_zlim(ctr[2]-span, ctr[2]+span)
        ax.view_init(elev=28, azim=-42)
        ax.set_title(f"{name}\n({tm.extents[0]:.1f}×{tm.extents[1]:.1f}×{tm.extents[2]:.1f} mm)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "pico_case_audit.png")
    plt.savefig(out, dpi=150)
    print("Saved visual audit:", out)


if __name__ == "__main__":
    main()
