# Bill of Materials (BOM)

Complete hardware list for reproducing the **3-camera stereo tracking gimbal** (`~$1,150` excluding 3D printer) and the **modular HPA airsoft payload** (`~$850`).

> **Note:** Prices are approximate US retail prices at build time and exclude tax/shipping.

---

## 1. Stereo Vision, Boresight & Hardware Sync

| Qty | Component | Spec / Model | Approx. Cost | Role |
| :-: | :--- | :--- | :-: | :--- |
| 2 | **Arducam `B0332` (`OV9281`) Monochrome Global-Shutter USB Camera** | `1280×800`, `100 fps`, `2.74 mm` M12 lens, `3.3V` external trigger pads (`F`/`G`) | `$100` (`$50` ea) | Left & right hardware-synced stereo eyes (`532 mm` baseline) |
| 1 | **ELP `AR0234` Color Global-Shutter USB 3.0 Camera** | `1920×1200@120fps`, `2.8–12 mm` manual CS zoom lens, `1/4"-20` base | `$111` | Center boresight / seeker verification camera (`74.5 mm` above barrel) |
| 1 | **Raspberry Pi Pico W** | RP2040 (`3.3V` logic), pre-soldered headers | `$15` | Hardware PWM camera shutter clock (`GP15`) + safety interlock controller |
| 1 | **4-Port USB-C to USB-A 10 Gbps Hub** | Compact inline hub (`~30×11×103 mm`, `1 m` lead) | `$12` | Consolidates stereo cameras, boresight cam & Pico W to host laptop |
| 1 | **USB-C to USB-A Adapter (2-Pack)** | Dedicated second port for isolated CAN adapter | `$10` | Keeps CAN adapter on a separate host USB port |

---

## 2. 2-Axis Brushless Gimbal, CAN Bus & Power

| Qty | Component | Spec / Model | Approx. Cost | Role |
| :-: | :--- | :--- | :-: | :--- |
| 2 | **MyActuator `RMD-X6 V2` Brushless Actuator** | `RMD-X6-P6-7-C-N`, `1:6` planetary, `7 N·m` peak, `18-bit` encoder, `1 Mbps` CAN | `$473` (`$236` ea) | Direct Pan (ID `1`) and Tilt (ID `2`) gimbal actuators |
| 1 | **DSD TECH `SH-C31G` Isolated USB-to-CAN FD Adapter** | Galvanically isolated `CANable 2.0 Pro` (`STM32G431`), ElmueSoft SLCAN / SocketCAN | `$25` | `1 Mbps` isolated host-to-motor CAN link |
| 1 | **24V 10A (`240W`) Sealed Desktop DC Power Supply** | Regulated `24V` brick (converted to `XT60`) | `$42` | Main actuator bus power |
| 1 | **`22 mm` Red Mushroom Emergency Stop Switch** | `HB2-BS544`, `2NC` (`10A`), wired in series on `+24V` | `$10` | Immediate physical power cutoff on the operator desk |
| 1 | **`XT60` / `XT30` Connector Kit + `14 AWG` Silicone Wire** | Red/black stranded tinned copper (`10 ft` ea) | `$28` | `24V` bus umbilical & quick-disconnect motor leads |
| 1 | **`24 AWG` Flexible Silicone Wire Kit + `120Ω` Resistors** | Multi-color `24 AWG` + `1/4W` `120Ω` bus terminator | `$20` | Camera trigger harness, twisted-pair CAN bus & far-end termination |
| 1 | **`1/2"` Split Braided Cable Sleeve (`10 ft`)** | Black expandable loom | `$9` | Single clean umbilical down the tripod leg |

---

## 3. Structure, Bearings & Fasteners

| Qty | Component | Spec / Model | Approx. Cost | Role |
| :-: | :--- | :--- | :-: | :--- |
| 1 | **`20×40 mm` (`2040`) Extruded Aluminum T-Slot Rail** | `610 mm` (`2 ft`), `6 mm` T-slots (McMaster-Carr) | `$12` | Rigid optical spine establishing the `532 mm` stereo baseline |
| 1 | **Heavy-Duty Aluminum Tripod w/ Arca QR Plate** | `NEEWER TP77` (`34 lb` rated) *(upgradeable to a rigid bench/pedestal mount)* | `$61` | Portable stand (`1/4"-20` captive nut in `03_tripod_bar_saddle`) |
| 2 kg | **Carbon-Fiber PETG (`PETG-CF`) Filament** | `1.75 mm`, matte black (printed w/ `0.6 mm` hardened steel nozzle) | `$36` | All 16 structural gimbal, pod, riser & enclosure prints (`cad/stl/`) |
| 1 kit | **`608-2RS` Double-Sealed Ball Bearings** | `8×22×7 mm` (1 required for tilt idler) | `$7` | Opposite-side U-yoke tilt support bearing |
| 1 kit | **`3 mm × 10 mm` 304 Stainless Dowel Pins** | Locating pins (`2` per motor hub) | `$7` | Locating shear pins into `RMD-X6 V2` output hubs |
| 1 kit | **`M2` Nylon Standoff & Screw Kit + `M2×10` Screws** | Non-conductive mounting for `OV9281` PCBs | `$22` | Mounting stereo camera boards cleanly inside `PETG-CF` pods |
| 1 kit | **`M3` Stainless Socket-Cap Screw/Nut/Washer Assortment** | `6–30 mm` (`≤3 mm` motor rear thread depth; `≤5 mm` hub depth) | `$10` | Motor mounts, lid screws & Picatinny jaw clamping (`3× M3×30`) |
| 1 kit | **`M5×12` Socket Screws + `M5` Slide-In T-Nuts** | `2020/2040` `6 mm` slot T-nuts | `$16` | Bolting stereo pods, pan base, Pico case & saddle onto `2040` bar |
| 1 kit | **`M6×45` Hex Bolts + `M8×40` Hex Bolts + `1/4"-20` Hardware** | Stainless hex bolts, nyloc nuts & washers | `$28` | Mechanical pan hard-stops (`M6`), tilt idler axle (`M8`), camera/tripod mount (`1/4"-20`) |

---

## 4. HPA Payload, Electronic Firing & Safety Interlocks

| Qty | Component | Spec / Model | Approx. Cost | Role |
| :-: | :--- | :--- | :-: | :--- |
| 1 | **PolarStar Jack V2 HPA Player Package** | Electronic solenoid HPA engine, standard FCU, SLP regulator, `42"` line, `48/3000` SLP tank, `7.4V` Li-Ion + charger | `$490` | Low-latency, zero-gearbox-windup electronic firing (`80 PSI`) |
| 1 | **G&G `CM16 Raider 2.0 Short` Host Rifle** | Lightweight polymer V2 receiver (`~5 lb` total payload w/ HPA & optics) | `$217` | Drop-in HPA host mounted via bottom M-LOK Picatinny rail |
| 1 | **Acetech `Brighter C` UV Tracer Unit** | `14 mm` CCW thread | `$58` | Illuminates tracer BBs for 60 fps ballistic/latency calibration |
| 1 | **Short M4 Mid-Cap Magazine + Speedloader + `0.28 g` Bio Tracer BBs** | Compact mag keeps tilt clearance margin inside U-yoke | `$48` | Low-profile feeding + biodegradable tracer ammo |
| 1 | **`TFS-1` Momentary Foot Pedal Switch** | Wired active-LOW to Pico W `GP14` + `GND` | `$15` | **Firmware-enforced dead-man foot switch** — gates relay output in firmware *(for MCU-independent physical cutoff, wire a second dry-contact pedal directly in series with the solenoid/relay load line)* |
| 1 | **`3V` 1-Channel Optocoupler Relay Module** | `SRD-03VDC-SL-C`, driven by Pico W `GP16` (`3.3V`) | `$8` | Galvanically isolated trigger interface to PolarStar FCU `JST-ZH` harness |
| 1 | **M-LOK 7-Slot Picatinny Rail + Picatinny-to-`1/4"-20` Mount** | Bottom handguard mount & top boresight camera mount | `$18` | Couples rifle to `12a/12b` riser and `ELP` camera to top rail |
| 2+ | **ANSI `Z87.1+` Full-Seal Safety Goggles + Moving Blankets** | `72"×80"` quilted backstop blankets + floor tarp | `$73` | Mandatory eye protection + silent BB catch curtain |

---

## 5. Recommended Bench Tools

- **3D Printer:** Enclosed CoreXY capable of `PETG-CF` with a `0.6 mm` hardened steel nozzle (built on a Bambu Lab `P2S`).
- **Digital Calipers (`150 mm`)** for measuring printer shrink & camera-to-barrel vertical offset (`74.5 mm`).
- **Soldering Station + `63/37` Rosin-Core Solder** for camera trigger pads (`F`/`G`), `RMD-X6 V2` power/CAN leads, and FCU trigger T-splice.
- **Metric Hex Keys (`1.5–10 mm`)** and a printed [`docs/reference/STEREO_CHECKERBOARD_9x6_25mm.pdf`](reference/STEREO_CHECKERBOARD_9x6_25mm.pdf) mounted flat on rigid board.
