"""
Raspberry Pi Pico W (RP2040, 3.3V Logic) — Zero-Jitter Hardware PWM Camera Sync
& Hardware Dead-Man Interlock Firmware.

Drop onto a Raspberry Pi Pico W running MicroPython as `main.py`
(or run `python tools/flash_pico_w.py`).

WIRING (3.3V LOGIC — COMPATIBLE WITH ARDUCAM B0332 UC-844 Rev.B):
  - GP15 (Pin 20) -> Y-splice to Left & Right Arducam B0332 'F' (top round pad)
  - GND  (Pin 18) -> Y-splice to Left & Right Arducam B0332 'G' (bottom square pad)
  - GP14 (Pin 19) -> Wired Dead-Man Foot Switch (active-LOW to GND)
  - GP16 (Pin 21) -> Opto-Isolated Solenoid Relay Control (active-HIGH)

USB SERIAL COMMANDS (115200 baud, newline-terminated):
  - RATE,<hz>  : Set hardware PWM trigger rate (e.g. RATE,60 or RATE,100; 1..120 Hz)
  - OFF        : Pause trigger pulses (0V low -> cameras freeze at 0 FPS in trigger mode)
  - ON         : Resume trigger pulses at current rate
  - STATUS     : Print immediate SYNC_STATUS line
  - FIRE,<ms>  : Solenoid burst request (hard-capped 250 ms, gated by GP14 dead-man switch)
  - STOP       : Immediately kill solenoid output and clear active fire latch

SAFETY DESIGN:
  - Non-blocking byte-at-a-time serial accumulation (`SerialLineBuffer` + `poll_and_step`):
    never calls blocking `readline()`, so fragmented or delayed serial messages cannot
    stall dead-man pedal polling or burst expiration.
  - Explicit `fire_active` boolean latch (`SyncInterlockState`): immune to MicroPython's
    30-bit `time.ticks_ms()` / `time.ticks_diff()` wraparound after STOP or >6.2-day uptime.
  - GPIO rising-edge IRQ on GP14 + 5 ms periodic MicroPython virtual Timer (`machine.Timer`)
    enforce solenoid shutoff alongside the main loop. Hardware-in-the-loop timing validation
    on the target RP2040 board is still required before live firing.
"""
import sys
import time

DEFAULT_HZ = 100
PULSE_WIDTH_US = 200  # B0332 needs >= 2 us; 200 us provides a clean 3.3V trigger edge
MAX_FIRE_MS = 250
MAX_LINE_LEN = 64
MAX_CHARS_PER_TICK = 16


class SerialLineBuffer:
    """Non-blocking, bounded single-character line accumulator for USB CDC serial.

    Feeding characters one at a time via `poll(0)` + `read(1)` guarantees a partial or
    delayed host transmission can NEVER block the firmware main loop.
    """

    def __init__(self, max_len=MAX_LINE_LEN):
        self._max_len = max_len
        self._buf = []
        self._overflow = False

    def feed_char(self, ch):
        """Consume one character; return a completed line on CR/LF, else None."""
        if not ch:
            return None
        if ch in ("\n", "\r"):
            if self._overflow:
                self._buf = []
                self._overflow = False
                return None
            if not self._buf:
                return None
            line = "".join(self._buf)
            self._buf = []
            return line
        if self._overflow:
            return None
        if len(self._buf) >= self._max_len:
            # Discard oversized/corrupted line cleanly until next newline
            self._buf = []
            self._overflow = True
            return None
        self._buf.append(ch)
        return None


class SyncInterlockState:
    """Wraparound-safe camera trigger & dead-man solenoid interlock state machine.

    Uses an explicit `fire_active` boolean latch instead of a sentinel `fire_until_ms = 0`
    so MicroPython's 30-bit wrapping `time.ticks_ms()` / `time.ticks_diff()` can NEVER
    wrap positive after a STOP command, idle boot, or >6.2-day uptime.

    Fail-safe invariants:
      1. `fire_active` starts False and is ONLY evaluated with `ticks_diff` while True.
      2. `FIRE,<ms>` is ignored (and clears `fire_active`) unless `deadman_ok` is True
         and `0 < dur <= MAX_FIRE_MS` (no latent/queued firing on later pedal press).
      3. `STOP`, pulse expiration, malformed commands, or releasing the dead-man pedal
         all immediately clear `fire_active = False`.
    """

    def __init__(self, ticks_add_fn, ticks_diff_fn, default_hz=DEFAULT_HZ):
        self._ticks_add = ticks_add_fn
        self._ticks_diff = ticks_diff_fn
        self.trigger_hz = default_hz
        self.trigger_enabled = True
        self.fire_active = False
        self.fire_until_ms = 0

    def disarm_fire(self):
        self.fire_active = False
        self.fire_until_ms = 0

    def handle_command(self, raw_line, now_ms, deadman_ok):
        """Process one completed host command line.

        Returns `(pwm_changed, send_status)`.
        """
        line = raw_line.strip().upper()
        if not line:
            return False, False
        if line.startswith("RATE,"):
            try:
                hz = int(line.split(",")[1])
                if 1 <= hz <= 120:
                    self.trigger_hz = hz
                    self.trigger_enabled = True
                    return True, True
            except (ValueError, IndexError):
                pass
            return False, True
        if line == "OFF":
            self.trigger_enabled = False
            return True, True
        if line == "ON":
            self.trigger_enabled = True
            return True, True
        if line == "STATUS":
            return False, True
        if line.startswith("FIRE,"):
            try:
                dur = min(MAX_FIRE_MS, max(0, int(line.split(",")[1])))
            except (ValueError, IndexError):
                self.disarm_fire()
                return False, False
            if deadman_ok and dur > 0:
                self.fire_until_ms = self._ticks_add(now_ms, dur)
                self.fire_active = True
            else:
                self.disarm_fire()
            return False, False
        if line == "STOP":
            self.disarm_fire()
            return False, False
        return False, False

    def solenoid_output(self, now_ms, deadman_ok):
        """Return True iff solenoid relay should be energized right now."""
        if not deadman_ok:
            # Releasing the dead-man pedal immediately cancels any in-flight burst
            self.disarm_fire()
            return False
        if not self.fire_active:
            return False
        if self._ticks_diff(self.fire_until_ms, now_ms) > 0:
            return True
        # Pulse expired -> explicitly clear latch so wraparound can never re-arm it
        self.disarm_fire()
        return False


def poll_and_step(
    state,
    line_buf,
    poll_ready_fn,
    read_char_fn,
    now_ms,
    deadman_ok,
    max_chars=MAX_CHARS_PER_TICK,
):
    """Execute one non-blocking firmware tick (never calls blocking readline()).

    Reads at most `max_chars` already-buffered bytes, dispatches any complete newline-
    terminated commands, and evaluates the wraparound-safe dead-man solenoid gate.
    Returns `(solenoid_on, pwm_changed, send_status)`.
    """
    # Check dead-man safety BEFORE draining serial so a release is acted on immediately
    if not deadman_ok:
        state.disarm_fire()

    pwm_changed = False
    send_status = False
    chars_read = 0
    while chars_read < max_chars and poll_ready_fn():
        ch = read_char_fn()
        if not ch:
            break
        chars_read += 1
        completed = line_buf.feed_char(ch)
        if completed is not None:
            pc, ss = state.handle_command(completed, now_ms, deadman_ok)
            pwm_changed = pwm_changed or pc
            send_status = send_status or ss

    solenoid_on = state.solenoid_output(now_ms, deadman_ok)
    return solenoid_on, pwm_changed, send_status


def main():
    import select
    from machine import PWM, Pin, Timer

    # Fail-safe GPIO initialization: force solenoid output LOW before enabling anything
    pin_solenoid = Pin(16, Pin.OUT, value=0)
    pin_deadman = Pin(14, Pin.IN, Pin.PULL_UP)  # Active-LOW: 0 = human holding dead-man switch
    pin_led = Pin("LED", Pin.OUT, value=0)
    pwm_trig = PWM(Pin(15))

    state = SyncInterlockState(time.ticks_add, time.ticks_diff, default_hz=DEFAULT_HZ)
    line_buf = SerialLineBuffer(max_len=MAX_LINE_LEN)

    # Failsafe 1: GPIO rising-edge IRQ on dead-man pedal release
    def _on_deadman_release(_pin):
        if pin_deadman.value() != 0:
            pin_solenoid.value(0)
            state.disarm_fire()

    pin_deadman.irq(trigger=Pin.IRQ_RISING, handler=_on_deadman_release)

    # Failsafe 2: 5 ms periodic RP2040 virtual Timer (`machine.Timer`) enforces timeout & pedal gate
    def _safety_timer_cb(_timer):
        if not state.solenoid_output(time.ticks_ms(), pin_deadman.value() == 0):
            pin_solenoid.value(0)

    safety_timer = Timer()
    safety_timer.init(period=5, mode=Timer.PERIODIC, callback=_safety_timer_cb)

    def apply_pwm():
        """Configure true RP2040 silicon hardware PWM on GP15 (zero software jitter)."""
        if state.trigger_enabled and state.trigger_hz > 0:
            pwm_trig.freq(state.trigger_hz)
            duty = max(1, min(65534, int(65535 * PULSE_WIDTH_US * state.trigger_hz / 1_000_000)))
            pwm_trig.duty_u16(duty)
        else:
            pwm_trig.duty_u16(0)

    def write_status(now_ms):
        deadman_held = 1 if pin_deadman.value() == 0 else 0
        en = 1 if state.trigger_enabled else 0
        sys.stdout.write(
            f"SYNC_STATUS,en={en},hz={state.trigger_hz},pw_us={PULSE_WIDTH_US},deadman={deadman_held},ms={now_ms}\n"
        )

    apply_pwm()

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)

    def _poll_ready():
        return bool(poll.poll(0))

    def _read_char():
        return sys.stdin.read(1)

    last_blink_ms = time.ticks_ms()
    last_hb_ms = last_blink_ms
    led_state = 0

    try:
        while True:
            now_ms = time.ticks_ms()
            deadman_ok = (pin_deadman.value() == 0)

            solenoid_on, pwm_changed, send_status = poll_and_step(
                state, line_buf, _poll_ready, _read_char, now_ms, deadman_ok
            )
            if pwm_changed:
                apply_pwm()
            if send_status:
                write_status(now_ms)

            if solenoid_on:
                pin_solenoid.value(1)
                pin_led.value(1)
            else:
                pin_solenoid.value(0)
                # Visual heartbeat LED: 1 Hz blink while pulsing, rapid 5 Hz if paused
                blink_period = 500 if state.trigger_enabled else 100
                if time.ticks_diff(now_ms, last_blink_ms) >= blink_period:
                    led_state = 0 if led_state else 1
                    pin_led.value(led_state)
                    last_blink_ms = now_ms

            # Periodic 1 Hz telemetry line over USB serial
            if time.ticks_diff(now_ms, last_hb_ms) >= 1000:
                write_status(now_ms)
                last_hb_ms = now_ms
    finally:
        safety_timer.deinit()
        pin_deadman.irq(handler=None)
        state.disarm_fire()
        pin_solenoid.value(0)


if __name__ == "__main__":
    main()
