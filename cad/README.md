# Parametric CAD & 3D-Printed Parts (`PETG-CF`)

All structural gimbal parts, stereo camera pods, enclosures, and rifle-mounting hardware were generated programmatically in Python using `manifold3d` + `trimesh`. Every exported STL in [`stl/`](stl/) is checked for watertightness (`trimesh`) and floating layers before printing.

<p align="center">
  <img src="../media/cad_assembly.gif" alt="3D CAD Assembly" width="600" />
</p>

## Print Settings & Tolerance Compensation

Parts were printed in **black carbon-fiber PETG (`PETG-CF`)** on an enclosed CoreXY printer (`0.6 mm` hardened steel nozzle, textured PEI build plate):

| Parameter | Setting |
| :--- | :--- |
| Material | `PETG-CF` (`1.75 mm`, matte black) |
| Nozzle | `0.6 mm` Hardened Steel (`255 °C` nozzle / `70 °C` bed) |
| Layer Height | `0.24 mm` |
| Walls / Infill | `5` perimeters / `40%` Gyroid |
| Supports | **OFF** — all parts are modeled in self-supporting print orientations |

**Measured Shrink Compensation Baked into STLs:**
- **Flat rail slots / straight walls:** `+0.35 mm` total clearance (`~0.17 mm` per side) for smooth, zero-play fits onto `20×40 mm` extruded aluminum.
- **Vertical cylindrical bores:** `+0.77 mm` compensation on Z-axis holes (bearing seats, `3 mm` dowel holes, and `M3`/`M5`/`M8` clearances), while maintaining `< 0.1 mm` center-to-center bolt-circle accuracy.

Print `01_tolerance_test_puck.stl` and `05_bearing_dowel_fit_strip.stl` first to verify fit on your own printer/filament before printing the main yoke and pan base.

## Part Inventory ([`cad/stl/`](stl/))

| STL File | Qty | Generator Script | Role |
| :--- | :-: | :--- | :--- |
| `01_tolerance_test_puck.stl` | 1 | `generate_stereo_pods_and_mounts.py` | Printer tolerance calibration puck (`2040` slot & fastener holes) |
| `02a_stereo_pod_28deg_PRINT_2X.stl` | 2 | `generate_stereo_pods_and_mounts.py` | `+28°` upward sky-canted `Arducam B0332` (`OV9281`) stereo camera housings |
| `02b_stereo_pod_rear_cover_PRINT_2X.stl` | 2 | `generate_stereo_pods_and_mounts.py` | Rear snap/bolt covers for stereo pods with USB + trigger strain relief |
| `03_tripod_bar_saddle.stl` | 1 | `generate_stereo_pods_and_mounts.py` | `2040` spine-to-Arca tripod saddle with captive `1/4"-20` nut pocket |
| `04a_estop_box_body.stl` | 1 | `generate_stereo_pods_and_mounts.py` | Desktop `22 mm` mushroom E-stop switch enclosure body |
| `04b_estop_box_lid.stl` | 1 | `generate_stereo_pods_and_mounts.py` | Desktop E-stop enclosure lid |
| `05_bearing_dowel_fit_strip.stl` | 1 | `generate_stereo_pods_and_mounts.py` | `608-2RS` bearing + `3 mm` locating dowel test gauge |
| `06_pan_motor_base_RMD_X6_V2.stl` | 1 | `generate_pan_base.py` | Center Pan `RMD-X6 V2` mount on `2040` rail + mechanical `M6` stop pockets |
| `07_gimbal_u_yoke_RMD_X6_V2.stl` | 1 | `generate_gimbal_yoke_and_cradle.py` | Ribbed U-yoke coupling Pan output hub to Tilt `RMD-X6 V2` & `608-2RS` idler |
| `08_tilt_cradle_ELP_AR0234.stl` | 1 | `generate_gimbal_yoke_and_cradle.py` | Balanced Tilt cradle (optical seeker bay + modular `4× M5` payload floor) |
| `08b_m8_bearing_spacer.stl` | 1 | `generate_gimbal_yoke_and_cradle.py` | Concentric inner-race bushing for the `608-2RS` tilt idler bearing |
| `09a_pico_w_rail_case.stl` | 1 | `generate_pico_w_case.py` | `2040` rail-mounted Raspberry Pi Pico W enclosure body |
| `09b_pico_w_rail_lid.stl` | 1 | `generate_pico_w_case.py` | Raspberry Pi Pico W enclosure lid |
| `11_rail_wire_clips_4x.stl` | 1 | `generate_gimbal_yoke_and_cradle.py` | `4×` snap-in `2040` back-groove wire retainers |
| `12a_picatinny_rifle_riser.stl` | 1 | `generate_picatinny_rifle_mount.py` | Symmetric M-LOK/Picatinny rifle mounting riser (bolts inside `08` cradle) |
| `12b_picatinny_rifle_jaw.stl` | 1 | `generate_picatinny_rifle_mount.py` | Removable clamping jaw (`3× M3×30` cross-bolts) for quick rifle mount/removal |

## Regenerating STLs

All generators output directly into `cad/stl/` and print watertight/volume verification tables:

```bash
python cad/generate_stereo_pods_and_mounts.py
python cad/generate_pan_base.py
python cad/generate_gimbal_yoke_and_cradle.py
python cad/generate_pico_w_case.py
python cad/generate_picatinny_rifle_mount.py
```
