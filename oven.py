# oven.py — Pi temperature profile controller (Pico ADC NTC thermistors + PI control + SSR PWM heater)
import sys
import time
import glob
import math
import csv
import statistics
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from collections import deque


def _bundle_base_dir() -> Path:
    """Directory holding bundled files: PyInstaller unpack dir, the exe's dir, or this file's dir."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_path(relative: str) -> Path:
    return _bundle_base_dir() / relative


# ============================================================
# CONFIG (EDIT THESE ONLY)
# ============================================================

# ---- Timing ----
CONTROL_LOOP_HZ = 1.0             # control rate; each tick uses the median of all Pico samples (~10) since the last
PROFILE_MAP_HZ = 1.0              # setpoint map resolution (Hz)
PLOT_HZ = 0.5                     # GUI plot redraw rate
HISTORY_WINDOW_MIN = 30.0         # minutes of history kept for the plot

# PWM frequency for heater output (SSR only; do NOT use with a mechanical relay)
HEATER_PWM_HZ = 30.0

# ---- GPIO pins (BCM) ----
HEATER_GPIO_BCM = 18
FANS_GPIO_BCM = 21
FANS_RELAY_ACTIVE_HIGH = False    # relay is active-LOW (verified 2026-12-12)

# ---- Safety ----
TEMP_MAX_C = 140.0                # ANY single sensor above this -> heater off + fault
SENSOR_STALE_S = 5.0              # sensor without a valid reading this long is dropped from the average
SENSOR_VALID_MIN_C = -30.0        # outside this range a reading is treated as a wiring fault (open/short)
SENSOR_VALID_MAX_C = 250.0

# ---- PI control ----
# Tuned during calibration 2026-12-12: held 60..110 °C within ±0.2 °C. Steady duty was ~0.3 at all those temps.
PID_KP = 0.22                     # duty per °C of error
PID_KI = 0.002                    # duty per °C·s; slow on purpose — sensors lag the air ~25 °C at full power
PID_I_BAND_C = 1.5                # integrate only within this error band (anti-windup)
HEATER_BASE_DUTY = 0.3            # starting integral so the heater lands near the measured steady duty

# ---- Profile ----
SETPOINT_RES_C = 0.1
INITIAL_BAND_C = 0.2              # "preheat reached" tolerance
HOLD_NUDGE_STEP_C = 1.0           # each hold nudge click, °C

# ---- Pico serial ----
PICO_BAUD = 115200
PICO_READ_TIMEOUT_S = 0.05

# ---- ADC / thermistor model ----
VREF = 3.3
ADC_MAX = 65535
R_FIXED_OHM = 10_000.0
NTC_R25_OHM = 10_000.0
NTC_BETA_K = 3950.0
NTC_T0_K = 25.0 + 273.15
DIVIDER_PULLUP = True

# ---- Calibration LUT (maps model temp -> real temp, per sensor) ----
CALIBRATION_CSV_FILENAME = "thermistor_calibration_20261212_183412.csv"   # run 1, 60..120 °C, 5 °C steps
CALIBRATION_CSV_PATH = str(resource_path(CALIBRATION_CSV_FILENAME))
ALLOW_UNCALIBRATED_FALLBACK = True


# ============================================================
# Hardware helpers
# ============================================================
def fans_on():
    """Fans always run. pinctrl (not gpiozero) so the pin stays driven after this program exits."""
    subprocess.run(["pinctrl", "set", str(FANS_GPIO_BCM), "op", "dh" if FANS_RELAY_ACTIVE_HIGH else "dl"],
                   check=True)


def find_pico_port() -> str:
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]
    raise FileNotFoundError("No /dev/ttyACM* or /dev/ttyUSB* device found. Is the Pico plugged in?")


def parse_pico_line(line: str):
    parts = line.strip().split(",")
    if len(parts) != 4:
        raise ValueError(f"Bad column count: {parts}")
    return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])


def adc_to_temp_c(adc: int) -> float:
    v = (max(0, min(int(adc), ADC_MAX)) / ADC_MAX) * VREF
    v = max(1e-6, min(VREF - 1e-6, v))
    r_th = R_FIXED_OHM * v / (VREF - v) if DIVIDER_PULLUP else R_FIXED_OHM * (VREF - v) / v
    inv_t = (1.0 / NTC_T0_K) + (1.0 / NTC_BETA_K) * math.log(max(1e-3, r_th) / NTC_R25_OHM)
    return 1.0 / inv_t - 273.15


# ============================================================
# Calibration LUT + interpolation
# ============================================================
def _interp_extrap(x: float, xp: list[float], yp: list[float]) -> float:
    """Piecewise-linear interpolation, linear extrapolation from the end segments."""
    if len(xp) < 2:
        return float("nan")
    if x <= xp[0]:
        i = 0
    elif x >= xp[-1]:
        i = len(xp) - 2
    else:
        lo, hi = 0, len(xp) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if x < xp[mid]:
                hi = mid
            else:
                lo = mid
        i = lo
    x0, x1, y0, y1 = xp[i], xp[i + 1], yp[i], yp[i + 1]
    if abs(x1 - x0) < 1e-12:
        return y0
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


class ThermistorCalibrator:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.ok = False
        self.note = ""
        self.xp = [[], [], []]
        self.yp = [[], [], []]
        try:
            rows = []
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                required = {"real_temp_c", "thermometer0_c", "thermometer1_c", "thermometer2_c"}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"CSV missing columns: {sorted(missing)}")
                for r in reader:
                    try:
                        vals = [float(r[k]) for k in ("real_temp_c", "thermometer0_c", "thermometer1_c", "thermometer2_c")]
                    except (TypeError, ValueError):
                        continue
                    if not any(math.isnan(v) for v in vals):
                        rows.append(vals)
            if len(rows) < 2:
                raise ValueError("Need at least 2 calibration rows to interpolate.")
            for i in range(3):
                pairs = sorted((row[i + 1], row[0]) for row in rows)
                # Average duplicates of the same measured value
                xs, ys = [], []
                for meas, real in pairs:
                    if xs and abs(meas - xs[-1]) < 1e-9:
                        n = ys[-1][1] + 1
                        ys[-1] = ((ys[-1][0] * (n - 1) + real) / n, n)
                    else:
                        xs.append(meas)
                        ys.append((real, 1))
                self.xp[i] = xs
                self.yp[i] = [y for y, _ in ys]
            self.ok = True
            self.note = f"Calibration: {Path(csv_path).name}"
        except Exception as e:
            self.note = f"Calibration load failed: {e}"

    def calibrate(self, meas_temp_c: float, sensor_index: int) -> float:
        if math.isnan(meas_temp_c) or not self.ok:
            return meas_temp_c
        return _interp_extrap(meas_temp_c, self.xp[sensor_index], self.yp[sensor_index])


# ============================================================
# Sensor reading: median per tick, per-sensor validity + staleness (never freezes)
# ============================================================
class SensorReader:
    def __init__(self, ser, cal: ThermistorCalibrator):
        self.ser = ser
        self.cal = cal
        self.last_valid_t: list[float | None] = [None, None, None]
        self.last_temp = [float("nan")] * 3

    def read(self, now: float) -> tuple[list[float], list[bool]]:
        """Return (calibrated temps, ok flags). A sensor is ok if it had a valid reading within SENSOR_STALE_S."""
        samples = [[], [], []]
        while self.ser.in_waiting or not any(samples):
            raw = self.ser.readline()
            if not raw:
                break
            try:
                _, *adc = parse_pico_line(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            for i in range(3):
                samples[i].append(adc_to_temp_c(adc[i]))

        for i in range(3):
            if not samples[i]:
                continue
            # Median of this tick's samples kills single spikes without any memory that could lock up.
            t = self.cal.calibrate(statistics.median(samples[i]), i)
            if SENSOR_VALID_MIN_C <= t <= SENSOR_VALID_MAX_C:
                self.last_temp[i] = t
                self.last_valid_t[i] = now

        ok = [lt is not None and now - lt <= SENSOR_STALE_S for lt in self.last_valid_t]
        temps = [self.last_temp[i] if ok[i] else float("nan") for i in range(3)]
        return temps, ok


# ============================================================
# Profile generation
# ============================================================
@dataclass
class Profile:
    t_s: list[int]
    sp_c: list[float]
    total_s: int
    hold_start_s: int
    hold_end_s: int


def quantize_temp(x: float) -> float:
    return round(x / SETPOINT_RES_C) * SETPOINT_RES_C


def build_profile(start_temp_c, ramp_c_per_min, hold_temp_c, hold_time_min, soak_c_per_min, end_temp_c) -> Profile:
    if ramp_c_per_min <= 0:
        raise ValueError("Ramp rate must be > 0")
    if soak_c_per_min <= 0:
        raise ValueError("Soak rate must be > 0")
    if hold_time_min < 0:
        raise ValueError("Hold time must be >= 0")

    dt = 1.0 / PROFILE_MAP_HZ
    t_s: list[int] = []
    sp: list[float] = []

    def ramp(temp, t, target, rate_per_min):
        direction = 1.0 if target >= temp else -1.0
        step = rate_per_min / 60.0 * dt * direction
        while (target - temp) * direction > 0:
            temp += step
            t += dt
            if t > 24 * 3600:
                raise ValueError("Profile exceeds 24 hours — check rates/targets")
            t_s.append(int(round(t)))
            sp.append(quantize_temp(temp))
        if sp:
            sp[-1] = quantize_temp(target)
        return target, t

    t_s.append(0)
    sp.append(quantize_temp(start_temp_c))
    temp, t = ramp(start_temp_c, 0.0, hold_temp_c, ramp_c_per_min)

    hold_start_s = t_s[-1]
    hold_s = int(round(hold_time_min * 60))
    for _ in range(hold_s):
        t += 1.0
        t_s.append(int(round(t)))
        sp.append(quantize_temp(temp))
    hold_end_s = hold_start_s + hold_s

    ramp(temp, t, end_temp_c, soak_c_per_min)
    return Profile(t_s=t_s, sp_c=sp, total_s=t_s[-1], hold_start_s=hold_start_s, hold_end_s=hold_end_s)


# ============================================================
# PI controller with conditional integration
# ============================================================
class PI:
    def __init__(self):
        self.integral = HEATER_BASE_DUTY / PID_KI

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        err = setpoint - measurement
        if abs(err) < PID_I_BAND_C:
            self.integral = min(max(self.integral + err * dt, 0.0), 1.0 / PID_KI)
        return min(max(PID_KP * err + PID_KI * self.integral, 0.0), 1.0)


# ============================================================
# Control thread (reads Pico + drives heater via PWM)
# ============================================================
def _make_control_thread_class():
    from PySide6.QtCore import QThread, Signal
    from gpiozero import PWMOutputDevice
    from gpiozero.pins.rpigpio import RPiGPIOFactory
    import serial

    class ControlThread(QThread):
        update = Signal(dict)
        fault = Signal(str)

        def __init__(self, profile: Profile, initial_target_c: float, parent=None):
            super().__init__(parent)
            self.profile = profile
            self.initial_target_c = float(initial_target_c)
            self._running = True
            self._force_off = False
            self._hold_lock = threading.Lock()
            self._hold_offset_c = 0.0

            self.cal = ThermistorCalibrator(CALIBRATION_CSV_PATH)
            if not self.cal.ok and not ALLOW_UNCALIBRATED_FALLBACK:
                raise RuntimeError(self.cal.note)

            self.heater = PWMOutputDevice(HEATER_GPIO_BCM, active_high=True, initial_value=0.0,
                                          frequency=HEATER_PWM_HZ, pin_factory=RPiGPIOFactory())
            self._serial_mod = serial

        def stop(self):
            self._running = False

        def force_heater_off(self):
            self._force_off = True
            try:
                self.heater.value = 0.0
            except Exception:
                pass

        def adjust_hold(self, delta_c: float):
            with self._hold_lock:
                self._hold_offset_c += float(delta_c)

        def run(self):
            ser = None
            try:
                ser = self._serial_mod.Serial(find_pico_port(), baudrate=PICO_BAUD, timeout=PICO_READ_TIMEOUT_S)
                ser.reset_input_buffer()
                reader = SensorReader(ser, self.cal)
                pi = PI()
                period = 1.0 / CONTROL_LOOP_HZ
                wall_t0 = time.time()
                profile_t0 = None            # set when preheat is reached
                idx = 0
                last_t = time.time()

                while self._running:
                    loop_start = time.time()
                    time.sleep(max(0.0, period - (loop_start - last_t)))
                    now = time.time()
                    dt = now - last_t
                    last_t = now

                    temps, ok = reader.read(now)
                    valid = [t for t, k in zip(temps, ok) if k]
                    if any(t > TEMP_MAX_C for t in valid):
                        raise RuntimeError(f"Over-temperature: sensors {temps} °C > {TEMP_MAX_C} °C")
                    if not valid:
                        if now - wall_t0 > SENSOR_STALE_S:
                            raise RuntimeError("Lost temperature data from all sensors")
                        self.heater.value = 0.0
                        continue
                    pv = sum(valid) / len(valid)

                    in_hold = False
                    hold_offset = 0.0
                    if profile_t0 is None:
                        stage = "initial"
                        t_stage = int(now - wall_t0)
                        sp = self.initial_target_c
                        if pv >= sp - INITIAL_BAND_C:
                            profile_t0 = now
                    else:
                        stage = "profile"
                        t_stage = int(now - profile_t0)
                        while idx + 1 < len(self.profile.t_s) and t_stage >= self.profile.t_s[idx + 1]:
                            idx += 1
                        sp = self.profile.sp_c[idx]
                        in_hold = self.profile.hold_start_s <= t_stage <= self.profile.hold_end_s
                        if in_hold:
                            with self._hold_lock:
                                held = min(TEMP_MAX_C, quantize_temp(sp + self._hold_offset_c))
                                self._hold_offset_c = held - sp   # keep GUI offset consistent with clamping
                                hold_offset = self._hold_offset_c
                            sp = held

                    duty = 0.0 if self._force_off else pi.update(sp, pv, dt)
                    self.heater.value = duty
                    done = stage == "profile" and t_stage >= self.profile.total_s

                    bad = [str(i) for i in range(3) if not ok[i]]
                    self.update.emit({
                        "stage": stage, "t_total_s": int(now - wall_t0), "t_stage_s": t_stage,
                        "setpoint_c": sp, "actual_c": pv, "temps_c": temps, "sensor_ok": ok,
                        "forced_off": self._force_off, "duty": duty, "done": done,
                        "in_hold": in_hold, "hold_target_c": sp if in_hold else float("nan"),
                        "hold_offset_c": hold_offset,
                        "note": self.cal.note + (f" | SENSOR FAULT: {','.join(bad)} dropped" if bad else ""),
                    })
                    if done:
                        break
            except Exception as e:
                self.force_heater_off()
                self.fault.emit(str(e))
            finally:
                self.force_heater_off()
                if ser is not None:
                    ser.close()
                self.heater.close()

    return ControlThread


# ============================================================
# GUI
# ============================================================
def run_gui():
    from PySide6.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QDoubleSpinBox, QMessageBox, QGroupBox
    )
    import pyqtgraph as pg

    ControlThread = _make_control_thread_class()

    class MainWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Oven Profile Controller")
            fans_on()

            def spin(lo, hi, val, suffix):
                s = QDoubleSpinBox()
                s.setRange(lo, hi)
                s.setValue(val)
                s.setSuffix(suffix)
                return s

            self.initial_temp = spin(-50.0, 200.0, 25.0, " °C")
            self.ramp = spin(0.1, 200.0, 10.0, " °C/min")
            self.hold_temp = spin(-50.0, 200.0, 60.0, " °C")
            self.hold_time = spin(0.0, 999.0, 10.0, " min")
            self.soak = spin(0.1, 200.0, 10.0, " °C/min")
            self.end_temp = spin(-50.0, 200.0, 25.0, " °C")

            self.btn_generate = QPushButton("Generate Profile")
            self.btn_start = QPushButton("Start")
            self.btn_stop = QPushButton("Stop")
            self.btn_stop.setEnabled(False)

            self.btn_emergency_off = QPushButton("⛔ EMERGENCY HEATER OFF")
            self.btn_emergency_off.setMinimumHeight(70)
            self.btn_emergency_off.setStyleSheet("""
                QPushButton { font-size: 22px; font-weight: 800; background-color: #b00020;
                              color: white; border-radius: 12px; padding: 12px; }
                QPushButton:pressed { background-color: #7a0016; }
            """)

            self.btn_hold_down = QPushButton("▼ Hold -")
            self.btn_hold_up = QPushButton("▲ Hold +")
            for b in (self.btn_hold_down, self.btn_hold_up):
                b.setEnabled(False)
                b.setMinimumHeight(40)
            self.lbl_hold = QLabel("Hold adjust: --")
            self.lbl_hold.setStyleSheet("font-weight: 700;")

            self.lbl_sensors = QLabel("Sensors: --")
            self.lbl_sensors.setStyleSheet("font-weight: 700;")
            self.lbl_status = QLabel(f"Status: idle | fans always ON | {Path(CALIBRATION_CSV_PATH).name}")
            self.lbl_now = QLabel("stage=-- | t=-- min | SP=-- °C | PV=-- °C | duty=--")

            pg.setConfigOptions(antialias=True)
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Time (min)")
            self.plot.setLabel("left", "Temperature (°C)")
            self.plot.addLegend()
            self.curves = {
                "sp": self.plot.plot([], [], name="Setpoint", pen=pg.mkPen(width=3)),
                "avg": self.plot.plot([], [], name="Average (PV)", pen=pg.mkPen("y", width=2)),
                "t0": self.plot.plot([], [], name="Sensor 0", pen=pg.mkPen("r", width=1)),
                "t1": self.plot.plot([], [], name="Sensor 1", pen=pg.mkPen("g", width=1)),
                "t2": self.plot.plot([], [], name="Sensor 2", pen=pg.mkPen("c", width=1)),
            }
            max_samples = max(10, int(HISTORY_WINDOW_MIN * 60.0 * CONTROL_LOOP_HZ))
            self.hist = {k: deque(maxlen=max_samples) for k in ("t", *self.curves)}
            self._last_plot_t = 0.0

            self.profile: Profile | None = None
            self.worker = None
            self._in_hold_last = False

            controls = QGroupBox("Profile Settings")
            c_layout = QVBoxLayout()
            for label, w in (("Initial temp (preheat):", self.initial_temp), ("Ramp rate:", self.ramp),
                             ("Hold temp:", self.hold_temp), ("Hold time:", self.hold_time),
                             ("Soak rate:", self.soak), ("End temp:", self.end_temp)):
                h = QHBoxLayout()
                h.addWidget(QLabel(label))
                h.addWidget(w)
                c_layout.addLayout(h)
            btns = QHBoxLayout()
            for b in (self.btn_generate, self.btn_start, self.btn_stop):
                btns.addWidget(b)
            c_layout.addLayout(btns)
            controls.setLayout(c_layout)

            hold_box = QGroupBox("Hold Nudge (active ONLY during HOLD phase)")
            hold_layout = QHBoxLayout()
            for w in (self.btn_hold_down, self.btn_hold_up, self.lbl_hold):
                hold_layout.addWidget(w)
            hold_box.setLayout(hold_layout)

            layout = QVBoxLayout()
            for w in (self.btn_emergency_off, controls, hold_box, self.lbl_status, self.lbl_sensors,
                      self.lbl_now, self.plot):
                layout.addWidget(w)
            self.setLayout(layout)

            self.btn_generate.clicked.connect(self.on_generate)
            self.btn_start.clicked.connect(self.on_start)
            self.btn_stop.clicked.connect(self.on_stop)
            self.btn_emergency_off.clicked.connect(self.on_emergency_off)
            self.btn_hold_down.clicked.connect(lambda: self.worker and self.worker.adjust_hold(-HOLD_NUDGE_STEP_C))
            self.btn_hold_up.clicked.connect(lambda: self.worker and self.worker.adjust_hold(+HOLD_NUDGE_STEP_C))

        def _clear_history(self):
            for d in self.hist.values():
                d.clear()
            for c in self.curves.values():
                c.setData([], [])
            self._last_plot_t = 0.0

        def _set_running(self, running: bool):
            self.btn_start.setEnabled(not running)
            self.btn_generate.setEnabled(not running)
            self.btn_stop.setEnabled(running)
            self.btn_hold_down.setEnabled(False)
            self.btn_hold_up.setEnabled(False)
            self._in_hold_last = False

        def on_emergency_off(self):
            if self.worker is not None:
                self.worker.force_heater_off()
            self.lbl_status.setText("Status: EMERGENCY OFF pressed — heater forced OFF")

        def on_generate(self):
            try:
                self.profile = build_profile(self.initial_temp.value(), self.ramp.value(), self.hold_temp.value(),
                                             self.hold_time.value(), self.soak.value(), self.end_temp.value())
                self._clear_history()
                self.lbl_status.setText(
                    f"Status: profile generated (preheat to {self.initial_temp.value():.1f} °C, hold window "
                    f"{self.profile.hold_start_s}s..{self.profile.hold_end_s}s, length {self.profile.total_s}s)")
            except Exception as e:
                QMessageBox.critical(self, "Generate profile failed", str(e))

        def on_start(self):
            if self.profile is None:
                QMessageBox.warning(self, "No profile", "Generate the profile first.")
                return
            try:
                self.worker = ControlThread(profile=self.profile, initial_target_c=self.initial_temp.value())
            except Exception as e:
                QMessageBox.critical(self, "Start failed", str(e))
                return
            self._set_running(True)
            self.lbl_hold.setText("Hold adjust: waiting for HOLD phase...")
            self._clear_history()
            self.worker.update.connect(self.on_update)
            self.worker.fault.connect(self.on_fault)
            self.worker.finished.connect(self.on_finished)
            self.worker.start()
            self.lbl_status.setText("Status: running")

        def on_stop(self):
            if self.worker is not None:
                self.worker.stop()
            self.lbl_status.setText("Status: stopping...")

        def on_update(self, d: dict):
            temps = d["temps_c"]
            ok = d["sensor_ok"]
            sp, pv, duty = d["setpoint_c"], d["actual_c"], d["duty"]
            t_min = d["t_total_s"] / 60.0

            for k, v in (("t", t_min), ("sp", sp), ("avg", pv), ("t0", temps[0]), ("t1", temps[1]), ("t2", temps[2])):
                self.hist[k].append(v)
            now = time.time()
            if now - self._last_plot_t >= 1.0 / PLOT_HZ:
                self._last_plot_t = now
                t = list(self.hist["t"])
                for k, c in self.curves.items():
                    c.setData(t, list(self.hist[k]), connect="finite")

            self.lbl_sensors.setText("Sensors: " + "  ".join(
                f"T{i}={temps[i]:.2f} °C" if ok[i] else f"T{i}=FAULT (dropped)" for i in range(3)))
            self.lbl_sensors.setStyleSheet("font-weight: 700;" + ("" if all(ok) else " color: #b00020;"))

            in_hold = d["in_hold"]
            if in_hold != self._in_hold_last:
                self.btn_hold_down.setEnabled(in_hold)
                self.btn_hold_up.setEnabled(in_hold)
                self._in_hold_last = in_hold
            if in_hold:
                self.lbl_hold.setText(f"Hold adjust: offset {d['hold_offset_c']:+.1f} °C | hold target "
                                      f"{d['hold_target_c']:.1f} °C (step {HOLD_NUDGE_STEP_C:.1f} °C/click)")
            else:
                self.lbl_hold.setText("Hold adjust: (inactive) — buttons enable during HOLD phase only")

            heater = "FORCED OFF" if d["forced_off"] else "PWM"
            self.lbl_now.setText(f"stage={d['stage']} | t={t_min:6.2f} min | SP={sp:6.1f} °C | PV={pv:6.2f} °C"
                                 f" | heater={heater} | duty={duty:0.2f} | {d['note']}")
            if d["done"]:
                self.lbl_status.setText("Status: profile complete (heater OFF, fans ON)")

        def on_fault(self, msg: str):
            self.lbl_status.setText(f"Status: FAULT — {msg} (heater OFF)")
            QMessageBox.critical(self, "Fault", msg)

        def on_finished(self):
            self._set_running(False)
            self.lbl_hold.setText("Hold adjust: --")
            self.worker = None

        def closeEvent(self, event):
            # Fans intentionally stay ON after close (driven by pinctrl).
            if self.worker is not None:
                self.worker.force_heater_off()
                self.worker.stop()
                self.worker.wait(3000)
            event.accept()

    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(900, 700)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()
