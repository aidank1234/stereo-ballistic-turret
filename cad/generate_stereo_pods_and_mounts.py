#!/usr/bin/env python3
"""
Generate watertight, support-free stereo camera pods, tripod saddle, E-stop box, and fit gauges
(0.6 mm hardened steel nozzle, Inland Black PETG-CF).

Verified Hardware Ground Truth:
- McMaster 20x40 rail: 20.0 mm wide (Y) x 40.0 mm tall (Z), 6.0 mm T-slots
- Arducam B0332 (OV9281): 38.0 x 38.0 mm PCB, centered M12 lens, 34.0 x 34.0 mm M2 holes
- MyActuator RMD-X6-P6-7-C-N (V2): Output hub PCD Ø20.0 mm (6x M3 + 1x Ø3 H7 dowel @ 180 deg)
- SHKI 608-2RS Bearing: Ø22.0 mm OD x 7.0 mm thick x Ø8.0 mm ID
- BNUOK 1/4"-20 Hex Nut: 11.11 mm (7/16") across flats x 5.5 mm thick
- mxuteuk HB2-BS544 2NC E-Stop: Ø22.0 mm panel hole, max 6 mm panel, ~45 mm behind panel
"""

import math
import os
import shutil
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


def hex_prism(across_flats, height, cx=0.0, cy=0.0, cz=0.0) -> m3d.Manifold:
    # Circumradius R = (AF / 2) / cos(30 deg)
    r = (across_flats / 2.0) / math.cos(math.radians(30.0))
    return m3d.Manifold.cylinder(height, r, r, 6, center=True).translate([cx, cy, cz])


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
    cs = m3d.CrossSection([pts])
    return m3d.Manifold.extrude(cs, sz).translate([cx, cy, cz - sz / 2.0])


# ==============================================================================
# PART 1: All-in-One Tolerance Test Puck (~12 min print, ~15 g PETG-CF)
# ==============================================================================
def build_tolerance_puck() -> m3d.Manifold:
    W, D, H = 96.0, 58.0, 8.0
    part = chamfered_box_xy(W, D, H, ch=3.0, cz=H / 2.0)

    # Small side T-slot alignment tongue (5.85 mm wide x 2.5 mm protruding on +X edge)
    # Flush with bottom Z=0..4.0 so ZERO supports needed!
    tongue = box(2.5, 5.85, 4.0, cx=W / 2.0 + 1.25, cy=-14.0, cz=2.0)
    part = part + tongue

    cuts = []

    # 1. Left zone: 2x 608-2RS bearing pockets (7.0 mm deep from top Z=8 -> Z=1.0)
    #    Top: Ø22.10 mm (1 dot marker), Bottom: Ø22.25 mm (2 dot markers)
    for idx, (cy_pos, bore_d) in enumerate([(13.8, 22.10), (-13.8, 22.25)], start=1):
        cuts.append(cyl(bore_d, 7.2, cx=-31.0, cy=cy_pos, cz=H - 3.5))
        cuts.append(cyl(14.0, H + 2.0, cx=-31.0, cy=cy_pos, cz=H / 2.0))  # push-out hole
        # Top marker dots
        for d in range(idx):
            cuts.append(cyl(2.0, 1.4, cx=-17.5, cy=cy_pos - 2.0 + d * 4.0, cz=H - 0.5))

    # 2. Center-top: Exact RMD-X6 V2 Output Hub Pattern (PCD Ø20.0 mm)
    #    6x M3 clearance (Ø3.35 mm) at 30, 90, 150, 210, 270, 330 deg + 1x Ø3.15 mm dowel @ 180 deg
    hub_cx, hub_cy = 0.0, 10.0
    cuts.append(cyl(10.0, H + 2.0, cx=hub_cx, cy=hub_cy, cz=H / 2.0))  # center relief
    for deg in [30, 90, 150, 210, 270, 330]:
        rad = math.radians(deg)
        cuts.append(cyl(3.35, H + 2.0, cx=hub_cx + 10.0 * math.cos(rad), cy=hub_cy + 10.0 * math.sin(rad), cz=H / 2.0))
    # Single Ø3 H7 dowel hole at 180 deg (verified on official RMD-X6 V2 drawing!)
    cuts.append(cyl(3.15, H + 2.0, cx=hub_cx - 10.0, cy=hub_cy, cz=H / 2.0))
    # Subtle recess ring showing Ø28 mm hub boss outline
    ring_outer = cyl(28.3, 0.8, cx=hub_cx, cy=hub_cy, cz=H - 0.3)
    ring_inner = cyl(26.5, 1.2, cx=hub_cx, cy=hub_cy, cz=H - 0.3)
    cuts.append(ring_outer - ring_inner)

    # 3. Center-bottom: M2 camera PCB pair (34.0 mm exact B0332 pitch: Ø2.25 mm left, Ø2.40 mm right)
    cuts.append(cyl(2.25, H + 2.0, cx=-17.0 + 6.0, cy=-20.0, cz=H / 2.0))
    cuts.append(cyl(2.40, H + 2.0, cx=+17.0 + 6.0, cy=-20.0, cz=H / 2.0))

    # 4. Right-top: 4 calibrated 3 mm dowel pin bores (Ø3.05, Ø3.15, Ø3.25, Ø3.35 mm)
    #    Marked with 1, 2, 3, 4 tiny dots above each hole
    for i, diam in enumerate([3.05, 3.15, 3.25, 3.35]):
        hx = 21.0 + i * 7.5
        hy = 15.0
        cuts.append(cyl(diam, H + 2.0, cx=hx, cy=hy, cz=H / 2.0))
        for dot in range(i + 1):
            cuts.append(cyl(1.4, 1.2, cx=hx, cy=hy + 5.0 + dot * 2.5, cz=H - 0.5))

    # 5. Right-bottom: 1/4"-20 stainless hex nut trap (11.35 mm AF x 5.8 mm deep) + M5 clearance hole
    cuts.append(hex_prism(11.35, 6.0, cx=27.0, cy=-4.0, cz=H - 2.9))
    cuts.append(cyl(6.8, H + 2.0, cx=27.0, cy=-4.0, cz=H / 2.0))
    cuts.append(cyl(5.4, H + 2.0, cx=41.0, cy=-14.0, cz=H / 2.0))

    for c in cuts:
        part = part - c
    return part


# ==============================================================================
# PART 2A & 2B: Permanent +28 deg Upward-Canted Stereo Camera Pod (PRINT QTY: 2x)
# Verified directly against Official Arducam B0332 Datasheet V1.0 (Page 4):
# - 38.00 x 38.00 mm PCB, centered sensor/lens (19.00, 19.00), Ø2.60 mm M2 holes @ 34.00 x 34.00 mm
# - B4B-ZR (JST-ZH 4-pin) rear USB header at 3.47 mm from bottom, 8.24 mm from left (7.56 x 3.81 mm)
# - M12 lens Ø14.0 mm x 15.86 mm barrel -> clears Ø28.0 mm front aperture + 18/20 mm holder ears!
# - External 20 mm-wide low-profile M5x12 rail ears (X=±33.0 mm) -> 100% open Allen access & bolt-free interior!
# Zero supports, prints 100% flat on Z=0!
# ==============================================================================
def build_stereo_pod_28deg():
    tilt_deg = 28.0
    tilt_rad = math.radians(tilt_deg)
    tan28 = math.tan(tilt_rad)

    # Outer body X = 52.0 mm -> 6.0 mm side walls -> 40.0 mm unobstructed cavity (38.0 mm PCB + 1.0 mm/side slip)
    W = 52.0
    WALL_X = 6.0
    CAV_W = W - 2.0 * WALL_X  # 40.0 mm
    Y_REAR = -24.0
    Y_FRONT_BOT = 18.0
    Z_TOP = 56.0
    Z_CEIL = 52.0
    FLOOR_Z = 4.5             # Bolt-free interior floor -> massive clearance under angled B4B-ZR USB plug!
    FRONT_WALL = 3.5

    # Front slanted wall starts at Z = 6.0 mm and rises at +28 deg tilt (leaned back into -Y)
    y_front_top = Y_FRONT_BOT - (Z_TOP - 6.0) * tan28  # ~ -8.59 mm

    profile_yz = [
        (Y_REAR, 0.0),
        (Y_FRONT_BOT, 0.0),
        (Y_FRONT_BOT, 6.0),
        (y_front_top, Z_TOP),
        (Y_REAR, Z_TOP),
    ]
    M_yz_to_xyz = [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    body = m3d.Manifold.extrude(m3d.CrossSection([profile_yz]), W).translate([0.0, 0.0, -W / 2.0]).transform(M_yz_to_xyz)

    # Crisp 45-degree edge bevels strictly along top-left & top-right outside corners
    for sx in (-1, 1):
        bevel = m3d.Manifold.cube([4.0, 60.0, 4.0], center=True).rotate([0.0, 45.0, 0.0]).translate([sx * (W / 2.0 + 0.5), 0.0, Z_TOP + 0.5])
        body = body - bevel

    # External low-profile rail mounting ears (matches 20.0 mm 2040 rail width cleanly, X = -39.5..+39.5 mm)
    # Thickness Z = 0..7.2 mm -> M5x12 bolt protrudes 4.8 mm into 6.0 mm T-slot (cannot bottom out!)
    # Open from above -> tighten/slide pod on rail in 5 seconds without opening the camera housing!
    EAR_TOT_X = 79.0
    EAR_W_Y = 20.0
    EAR_H_Z = 7.2
    ears = chamfered_box_xy(EAR_TOT_X, EAR_W_Y, EAR_H_Z, ch=2.5, cx=0.0, cy=0.0, cz=EAR_H_Z / 2.0)
    body = body + ears

    # Unobstructed rear-entry hollow cavity (open at Y = Y_REAR, ZERO internal bolt heads or lugs!)
    dy_front = FRONT_WALL / math.cos(tilt_rad)
    y_cav_bot = Y_FRONT_BOT - dy_front
    y_cav_top = Y_FRONT_BOT - (Z_CEIL - 6.0) * tan28 - dy_front

    cav_yz = [
        (Y_REAR - 2.0, FLOOR_Z),
        (y_cav_bot, FLOOR_Z),
        (y_cav_top, Z_CEIL),
        (Y_REAR - 2.0, Z_CEIL),
    ]
    cavity = m3d.Manifold.extrude(m3d.CrossSection([cav_yz]), CAV_W).translate([0.0, 0.0, -CAV_W / 2.0]).transform(M_yz_to_xyz)
    body = body - cavity

    # Exact optical center on +28 deg front bezel (Z = 34.0 mm):
    # - PCB bottom sits at Z = 13.3 mm (+8.8 mm above Z=4.5 floor)
    # - PCB top sits at Z = 46.8 mm (-5.2 mm below Z_CEIL=52.0)
    # - Rear B4B-ZR USB plug (18 mm deep) sits at Z = 8.9 mm -> 4.4 mm clear above floor & zero bolt interference!
    z_opt_outer = 34.0
    y_opt_outer = Y_FRONT_BOT - (z_opt_outer - 6.0) * tan28
    ny, nz = math.cos(tilt_rad), math.sin(tilt_rad)
    ty, tz = -math.sin(tilt_rad), math.cos(tilt_rad)

    y_inner_c = y_opt_outer - FRONT_WALL * ny
    z_inner_c = z_opt_outer - FRONT_WALL * nz

    def tilted_cyl(diam, length, local_x, local_u, offset_from_inner):
        cx = local_x
        cy = y_inner_c + local_u * ty + offset_from_inner * ny
        cz = z_inner_c + local_u * tz + offset_from_inner * nz
        return m3d.Manifold.cylinder(length, diam / 2.0, diam / 2.0, 48, center=True).rotate([-(90.0 - tilt_deg), 0.0, 0.0]).translate([cx, cy, cz])

    # 4x self-supporting, side-wall-bonded 3.5 mm PCB corner standoffs at exact 34.00 x 34.00 mm B0332 pitch!
    # Built strictly in front of the PCB plane (offset >= -3.5 mm) with a crisp 45-degree self-supporting underside
    # ramp tapering straight into the inner front bezel AND bonded directly into the X = ±20 mm side walls ->
    # ZERO floating islands, ZERO supports, and 100% unobstructed rear slide-in for the 38x38 mm PCB!
    # Stack with Sutemribor M2x10 mm: 2.0 mm wall + 3.5 mm standoff + 1.6 mm PCB = 7.1 mm -> 2.9 mm for M2 nut!
    off_pcb = -3.5
    off_embed = +1.5
    for su in (-17.0, 17.0):
        # Compute YZ vertices of the standoff seating pad (u in [su - 2.8, su + 2.8]) + 45-deg underside ramp to inner bezel
        u_top = su + 2.8
        u_bot = su - 2.8
        y_top_pcb = y_inner_c + u_top * ty + off_pcb * ny
        z_top_pcb = z_inner_c + u_top * tz + off_pcb * nz
        y_bot_pcb = y_inner_c + u_bot * ty + off_pcb * ny
        z_bot_pcb = z_inner_c + u_bot * tz + off_pcb * nz
        # Intersect 45-deg line downward-forward from (y_bot_pcb, z_bot_pcb): y = y_bot_pcb + (z_bot_pcb - z)
        # with inner front bezel line: y = y_inner_c - (z - z_inner_c) * tan28
        # => y_bot_pcb + z_bot_pcb - z = y_inner_c + z_inner_c * tan28 - z * tan28
        # => z * (1 - tan28) = y_bot_pcb + z_bot_pcb - y_inner_c - z_inner_c * tan28
        z_ramp_hit = (y_bot_pcb + z_bot_pcb - y_inner_c - z_inner_c * tan28) / (1.0 - tan28)
        z_ramp_hit = max(z_ramp_hit, FLOOR_Z - 1.0)
        y_ramp_hit = y_inner_c - (z_ramp_hit - z_inner_c) * tan28
        # Front-embedded points inside the 3.5 mm front wall (zero coplanar outer face!)
        y_top_emb = y_inner_c + u_top * ty + off_embed * ny
        z_top_emb = z_inner_c + u_top * tz + off_embed * nz
        y_hit_emb = y_ramp_hit + off_embed * ny
        z_hit_emb = z_ramp_hit + off_embed * nz
        boss_yz = [
            (y_top_pcb, z_top_pcb),
            (y_bot_pcb, z_bot_pcb),
            (y_ramp_hit, z_ramp_hit),
            (y_hit_emb, z_hit_emb),
            (y_top_emb, z_top_emb),
        ]
        boss_cs = m3d.CrossSection([boss_yz])
        # Extrude X span [14.3 .. 22.0] (7.7 mm wide -> clears Ø28 aperture @ 14.0 & embeds 2.0 mm into side wall!)
        boss_w = 7.7
        for side in (-1.0, 1.0):
            x_center = side * (14.3 + boss_w / 2.0)
            boss_3d = m3d.Manifold.extrude(boss_cs, boss_w).translate([0.0, 0.0, -boss_w / 2.0]).transform(M_yz_to_xyz).translate([x_center, 0.0, 0.0])
            body = body + boss_3d

    # Centered Ø28.0 mm aperture (clears BOTH 18 mm & 20 mm M12 holder ears + finger grip on Ø14.0 mm lens!)
    body = body - tilted_cyl(28.0, 22.0, 0.0, 0.0, 0.0)

    # 4x M2 clearance holes (Ø2.40 mm) + outer counterbores (Ø4.8 mm x 1.5 mm deep) on exact 34.00 x 34.00 mm pitch
    for sx in (-17.0, 17.0):
        for su in (-17.0, 17.0):
            body = body - tilted_cyl(2.40, 24.0, sx, su, 0.0)
            body = body - tilted_cyl(4.8, 4.0, sx, su, FRONT_WALL + 0.5)

    # 2x M5x12 rail mounting holes through external ears at X = ±33.0 mm, Y = 0.0 mm (66 mm wide stance!)
    for mx in (-33.0, 33.0):
        body = body - cyl(5.45, 18.0, cx=mx, cy=0.0, cz=EAR_H_Z / 2.0)

    # 4x M3 rear-cover pilot holes drilled straight into solid 6.0 mm side walls at X = ±23.0 mm
    cover_screws = [(-23.0, 12.0), (23.0, 12.0), (-23.0, 46.0), (23.0, 46.0)]
    for lx, lz in cover_screws:
        pilot = m3d.Manifold.cylinder(11.0, 2.85 / 2.0, 2.85 / 2.0, 32, center=True).rotate([90.0, 0.0, 0.0]).translate([lx, Y_REAR + 4.5, lz])
        body = body - pilot

    # Matching Rear Cover Plate (52 x 54 x 3.2 mm, prints flat on Z=0, mounts w/ 4x M3x8 or M3x10 screws)
    # Flush width W=52.0 mm & clean Ø3.45 mm thru-holes (no oversized cbore clipping the side wall!)
    COVER_W = W            # 52.0 mm (flush with pod side walls -> 1.28 mm solid margin around every M3 hole!)
    COVER_H = Z_TOP - 2.0  # 54.0 mm (covers Z = 1..55, center Z = 28.0)
    COVER_T = 3.2
    cover = chamfered_box_xy(COVER_W, COVER_H, COVER_T, ch=1.5, cx=0.0, cy=0.0, cz=COVER_T / 2.0)
    for lx, lz in cover_screws:
        cy_cov = lz - 28.0
        cover = cover - cyl(3.45, COVER_T + 2.0, cx=lx, cy=cy_cov, cz=COVER_T / 2.0)
    # Wide bottom cable exit notch (22 mm wide x 14 mm tall, X = -14..+8 mm -> straight exit for B4B-ZR @ X=-7 + F/G wires!)
    cover = cover - box(22.0, 15.0, COVER_T + 2.0, cx=-3.0, cy=-COVER_H / 2.0 + 6.5, cz=COVER_T / 2.0)

    return body, cover


# ==============================================================================
# PART 3: Center 20x40 Tripod Saddle Block (~50 g PETG-CF)
# Captive side-slide pocket for BNUOK 1/4"-20 stainless nyloc nut + 6x M5x12 T-slot bolts!
# Prints 100% flat on Z=0 with ZERO supports!
# ==============================================================================
def build_tripod_bar_saddle() -> m3d.Manifold:
    W = 66.0        # X along the 610 mm rail
    D = 46.0        # Y front-to-back (cleanly matches NEEWER TP77 Arca plate + 7.2 mm side bolt flanges)
    H_BASE = 14.0   # Z=0..14.0 bottom Arca clamping pad
    H_WALL = 20.0   # Z=14.0..34.0 side walls hugging lower 20 mm of the 40 mm tall rail (5.1 mm meat above side M5 cbore!)
    H_TOT = H_BASE + H_WALL  # 34.0 mm total height

    part = chamfered_box_xy(W, D, H_TOT, ch=2.5, cz=H_TOT / 2.0)

    # Top open U-channel for the 20.0 mm wide McMaster rail (exact Z=14.000 mm floor, 20.30 mm slip fit!)
    rail_ch = box(W + 4.0, 20.30, H_WALL + 2.0, cx=0.0, cy=0.0, cz=H_BASE + (H_WALL + 2.0) / 2.0)
    part = part - rail_ch

    # Captive side-slide pocket for BNUOK 1/4"-20 stainless nyloc lock nut (11.11 mm AF x ~8.1 mm tall):
    # - Bottom compression wall: Z = 0..2.0 mm (Ø6.8 mm hole -> standard 5.5 mm Arca screw engages 3.5 mm of steel threads!)
    # - Captive hex nut slot: Z = 2.0..10.6 mm (8.6 mm tall, 11.45 mm AF; flat walls parallel to Y, slides in from +Y!)
    # - Solid 3.4 mm PETG-CF roof (Z = 10.6..14.0 mm) locks nut down so Arca screw CANNOT push nut upward!
    # - Center Ø7.0 mm thru-relief above nut so longer 1/4"-20 x 1/2" bolts pass cleanly into bottom 2040 T-slot!
    NUT_Z0 = 2.0
    NUT_H = 8.6
    NUT_AF = 11.45
    part = part - cyl(6.8, H_BASE + 2.0, cx=0.0, cy=0.0, cz=H_BASE / 2.0)
    # Rotate hex_prism 30 deg around Z so parallel flats lie on X = ±(NUT_AF/2) matching the side-entry channel!
    nut_hex = hex_prism(NUT_AF, NUT_H, cx=0.0, cy=0.0, cz=0.0).rotate([0.0, 0.0, 30.0]).translate([0.0, 0.0, NUT_Z0 + NUT_H / 2.0])
    nut_slide = box(NUT_AF, D / 2.0 + 2.0, NUT_H, cx=0.0, cy=(D / 2.0 + 2.0) / 2.0, cz=NUT_Z0 + NUT_H / 2.0)
    part = part - nut_hex - nut_slide

    # 2x Bottom M5x12 T-slot bolts (X = ±22.0 mm, Y = 0.0 mm):
    # Counterbore Z = 0..6.8 mm (Ø9.8 mm -> 5.0 mm M5 cap head recessed 1.8 mm clear of Arca plate!)
    # Solid flange Z = 6.8..14.0 mm (7.2 mm thick -> 4.8 mm bolt into 6.0 mm bottom T-slot, CANNOT bottom out!)
    for mx in (-22.0, 22.0):
        part = part - cyl(5.45, H_BASE + 2.0, cx=mx, cy=0.0, cz=H_BASE / 2.0)
        part = part - cyl(9.8, 7.0, cx=mx, cy=0.0, cz=3.3)

    # 4x Side M5x12 T-slot clamping bolts (front & back lower rail T-slots at Z = 14.0 + 10.0 = 24.0 mm, X = ±18.0 mm):
    # Wall thickness = (46.0 - 20.30)/2 = 12.85 mm.
    # Solid clamping flange = 7.2 mm (|Y| = 10.15..17.35 mm -> 4.8 mm bolt into 6.0 mm side T-slot!)
    # Outer counterbore = 5.65 mm deep (|Y| = 17.35..23.0 mm -> 5.0 mm M5 cap head sits cleanly recessed 0.65 mm!)
    for mx in (-18.0, 18.0):
        for sy in (-1.0, 1.0):
            thru = m3d.Manifold.cylinder(30.0, 5.45 / 2.0, 5.45 / 2.0, 32, center=True).rotate([90.0, 0.0, 0.0]).translate([mx, sy * 16.0, 24.0])
            cbore = m3d.Manifold.cylinder(8.0, 9.8 / 2.0, 9.8 / 2.0, 32, center=True).rotate([90.0, 0.0, 0.0]).translate([mx, sy * (17.35 + 4.0), 24.0])
            part = part - thru - cbore

    return part


# ==============================================================================
# PART 4A & 4B: Desktop 22 mm E-Stop Enclosure (fits mxuteuk HB2-BS544 2NC!)
# Prints upside-down (top panel flat on Z=0) with ZERO supports!
# ==============================================================================
def build_estop_box():
    # Outer box: 74 x 74 x 68 mm
    # Top panel thickness: 4.5 mm (HB2-BS544 max panel thickness is 6.0 mm!)
    # Interior depth: 63.5 mm (HB2-BS544 is ~45-50 mm deep behind panel -> 13.5-18.5 mm wire room!)
    W = 74.0
    H = 68.0
    WALL = 4.0
    TOP_T = 4.5

    # Build oriented upside-down for zero-support printing (top panel with Ø22.4 mm hole lies flat on Z=0!)
    outer = chamfered_box_xy(W, W, H, ch=4.0, cz=H / 2.0)
    inner = chamfered_box_xy(W - 2 * WALL, W - 2 * WALL, H - TOP_T + 2.0, ch=2.0, cz=TOP_T + (H - TOP_T) / 2.0 + 1.0)
    box_body = outer - inner

    # Standard 22 mm E-Stop cutout (Ø22.7 mm compensated for P2S 0.6mm ~0.35mm shrink + anti-rotation key notch)
    box_body = box_body - cyl(22.7, TOP_T + 4.0, cx=0.0, cy=0.0, cz=TOP_T / 2.0)
    box_body = box_body - box(3.6, 4.2, TOP_T + 4.0, cx=0.0, cy=11.7, cz=TOP_T / 2.0)

    # 4 internal corner screw columns for bottom lid (M3 x 10 mm or M3 x 12 mm socket cap screws)
    IN_HALF = (W - 2 * WALL) / 2.0  # 33.0 mm
    col_off = IN_HALF - 4.2         # 28.8 mm
    for sx in (-1, 1):
        for sy in (-1, 1):
            col = cyl(9.0, H - TOP_T, cx=sx * col_off, cy=sy * col_off, cz=TOP_T + (H - TOP_T) / 2.0, segs=32)
            box_body = box_body + col
    for sx in (-1, 1):
        for sy in (-1, 1):
            # M3 thread-forming pilot Ø3.00 mm (prints ~Ø2.65 mm on P2S 0.6mm -> crisp M3 bite w/o cracking column!)
            box_body = box_body - cyl(3.00, 13.0, cx=sx * col_off, cy=sy * col_off, cz=H - 6.0, segs=24)

    # Two opposite cable entry U-slots at bottom rim (Z = H - 10..H+1) for 14 AWG in & out (11 mm wide x 10 mm tall)
    for sx in (-1, 1):
        slot = box(WALL + 4.0, 11.0, 12.0, cx=sx * (W / 2.0 - WALL / 2.0), cy=0.0, cz=H - 5.0)
        box_body = box_body - slot

    # Bottom lid (prints flat on Z=0, 5.0 mm thick, 3.3 mm deep counterbores -> 3.0 mm M3 cap heads sit 100% flush!)
    LID_T = 5.0
    lid = chamfered_box_xy(W, W, LID_T, ch=4.0, cz=LID_T / 2.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            lid = lid - cyl(3.45, LID_T + 2.0, cx=sx * col_off, cy=sy * col_off, cz=LID_T / 2.0)
            lid = lid - cyl(6.4, 3.5, cx=sx * col_off, cy=sy * col_off, cz=LID_T - 1.55)

    return box_body, lid


# ==============================================================================
# PART 5: Ultra-Compact Bearing & Dowel Fit Strip (~8 g PETG-CF, zero supports!)
# Lets Aidan test his real 608-2RS bearing & 3 mm dowel pins BEFORE printing the heavy U-Yoke!
# ==============================================================================
def build_bearing_dowel_strip() -> m3d.Manifold:
    W, D, H = 68.0, 30.0, 8.0
    strip = chamfered_box_xy(W, D, H, ch=2.5, cz=H / 2.0)

    # 2x 608-2RS bearing sockets (7.0 mm deep from top, calibrated for P2S 0.6mm ~0.35 mm shrink):
    #   Left (1 dot): Ø22.35 mm (firm press fit), Center (2 dots): Ø22.55 mm (light hand press fit)
    for idx, (cx_pos, bore_d) in enumerate([(-20.0, 22.35), (6.5, 22.55)], start=1):
        strip = strip - cyl(bore_d, 7.2, cx=cx_pos, cy=-1.0, cz=H - 3.5)
        strip = strip - cyl(14.0, H + 2.0, cx=cx_pos, cy=-1.0, cz=H / 2.0)  # finger push-out hole
        for d in range(idx):
            strip = strip - cyl(1.8, 1.4, cx=cx_pos - 1.5 + d * 3.0, cy=12.2, cz=H - 0.5)

    # 3x 3.00 mm stainless dowel pin bores on right end (Ø3.25, Ø3.40, Ø3.55 mm -> 1, 2, 3 marker dots!)
    for idx, (cy_pos, bore_d) in enumerate([(8.5, 3.25), (0.0, 3.40), (-8.5, 3.55)], start=1):
        strip = strip - cyl(bore_d, H + 2.0, cx=25.0, cy=cy_pos, cz=H / 2.0)
        for d in range(idx):
            strip = strip - cyl(1.4, 1.4, cx=29.2 + d * 1.8 if idx < 3 else 28.6 + d * 1.6, cy=cy_pos, cz=H - 0.5)

    return strip


def main():
    pod_body, pod_cover = build_stereo_pod_28deg()
    estop_body, estop_lid = build_estop_box()

    parts = {
        "01_tolerance_test_puck.stl": build_tolerance_puck(),
        "02a_stereo_pod_28deg_PRINT_2X.stl": pod_body,
        "02b_stereo_pod_rear_cover_PRINT_2X.stl": pod_cover,
        "03_tripod_bar_saddle.stl": build_tripod_bar_saddle(),
        "04a_estop_box_body.stl": estop_body,
        "04b_estop_box_lid.stl": estop_lid,
        "05_bearing_dowel_fit_strip.stl": build_bearing_dowel_strip(),
    }

    out_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    print(f"{'FILE':<42} {'DIMS (mm)':<24} {'VOL cm3':>8} {'~PETG-CF g':>10} {'WATERTIGHT':>11}")
    print("-" * 100)
    meshes = {}
    for name, man in parts.items():
        tm = to_trimesh(man)
        assert tm.is_watertight, f"{name} is NOT watertight!"
        assert tm.volume > 0, f"{name} volume <= 0!"
        # Snap min Z to exactly 0.000 mm so Bambu Studio drops it flat on the bed automatically
        min_z = tm.bounds[0][2]
        if abs(min_z) > 1e-6:
            tm.apply_translation([0.0, 0.0, -min_z])
        dims = tm.extents
        vol_cm3 = tm.volume / 1000.0
        est_g = vol_cm3 * 1.29 * 0.65  # ~5 walls + 40% gyroid effective density
        for d in out_dirs:
            out_path = os.path.join(d, name)
            tm.export(out_path)
            reloaded = trimesh.load(out_path)
            assert reloaded.is_watertight, f"Reloaded STL {out_path} is NOT watertight!"
        meshes[name] = tm
        print(f"{name:<42} {dims[0]:5.1f} x {dims[1]:5.1f} x {dims[2]:5.1f}   {vol_cm3:8.1f} {est_g:10.1f} {str(tm.is_watertight):>11}")

    # Render clean multi-panel orthographic/isometric inspection sheet
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(18, 9), facecolor="#f8fafc")
    items = list(meshes.items())
    for idx, (name, tm) in enumerate(items, start=1):
        ax = fig.add_subplot(2, 4, idx, projection="3d", facecolor="#ffffff")
        # Subsample only if huge, here meshes are crisp & compact
        tris = tm.vertices[tm.faces]
        # Compute simple Lambertian shading for crystal-clear geometry readability
        normals = tm.face_normals
        light = np.array([0.45, -0.55, 0.70])
        light /= np.linalg.norm(light)
        shade = 0.35 + 0.55 * np.clip(normals @ light, 0.0, 1.0)
        colors = np.zeros((len(tris), 4))
        colors[:, 0] = 0.16 * shade + 0.08
        colors[:, 1] = 0.20 * shade + 0.10
        colors[:, 2] = 0.26 * shade + 0.12
        colors[:, 3] = 1.0
        coll = Poly3DCollection(tris, facecolors=colors, edgecolor="#0f172a", linewidths=0.06)
        ax.add_collection3d(coll)

        bmin, bmax = tm.bounds
        ctr = (bmin + bmax) / 2.0
        span = max(tm.extents) * 0.62
        ax.set_xlim(ctr[0] - span, ctr[0] + span)
        ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span)
        ax.view_init(elev=26, azim=-48 if "pod" not in name else -35)
        ax.set_title(f"{name}\n({tm.extents[0]:.1f}×{tm.extents[1]:.1f}×{tm.extents[2]:.1f} mm)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("X", fontsize=7)
        ax.set_ylabel("Y", fontsize=7)
        ax.set_zlabel("Z", fontsize=7)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    preview_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stereo_pods_preview.png")
    plt.savefig(preview_path, dpi=150)
    print("Saved 3D preview sheet:", preview_path)


if __name__ == "__main__":
    main()
