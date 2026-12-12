#!/usr/bin/env python3
"""Headless calibration run: hold the oven at each target until stable, record
uncalibrated sensor temps against a reference thermometer reading.

Run:   python3 calibrate.py --start 60 --stop 120 --step 5
Feed:  echo 63.4 > cal_input.txt   (reference reading -> record point, go to next target)
       echo stop > cal_input.txt   (abort)
Watch: cat cal_status.txt
"""
import argparse
import csv
import json
import math
import signal
import statistics
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import serial
from gpiozero import PWMOutputDevice
from gpiozero.pins.rpigpio import RPiGPIOFactory

from oven import (
    CALIBRATION_CSV_PATH, FANS_GPIO_BCM, FANS_RELAY_ACTIVE_HIGH, HEATER_GPIO_BCM,
    HEATER_PWM_HZ, PICO_BAUD, PID_KP, TEMP_MAX_C,
    ThermistorCalibrator, adc_to_temp_c, find_pico_port, parse_pico_line,
)

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "cal_input.txt"
STATUS_FILE = HERE / "cal_status.txt"

STABLE_WINDOW_S = 180      # stable = calibrated avg moved less than STABLE_RANGE_C over this window
STABLE_RANGE_C = 0.3
RECORD_WINDOW_S = 60       # recorded value = mean of the last N seconds
DATA_TIMEOUT_S = 5.0       # no valid Pico data for this long -> heater off, exit
I_BAND_C = 1.5             # only integrate when this close to target (anti-windup)
CAL_KI = 0.002             # slow on purpose: sensors lag the air ~25 °C while heating, fast I overshoots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--stop", type=float, default=120.0)
    ap.add_argument("--step", type=float, default=5.0)
    args = ap.parse_args()
    assert args.step > 0 and args.start <= args.stop <= TEMP_MAX_C - 10

    targets = []
    t = args.start
    while t <= args.stop + 1e-9:
        targets.append(round(t, 2))
        t += args.step

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = HERE / f"thermistor_calibration_{stamp}.csv"
    log_path = HERE / f"cal_log_{stamp}.csv"

    # Targets are in approximately-real °C via the existing calibration (it maps model temp -> real).
    cal = ThermistorCalibrator(CALIBRATION_CSV_PATH)
    print(cal.note, flush=True)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    factory = RPiGPIOFactory()
    heater = PWMOutputDevice(HEATER_GPIO_BCM, active_high=True, initial_value=0.0,
                             frequency=HEATER_PWM_HZ, pin_factory=factory)
    # Fans always on, and must stay on after exit: pinctrl-driven pins are not reset by gpiozero cleanup.
    subprocess.run(["pinctrl", "set", str(FANS_GPIO_BCM), "op", "dh" if FANS_RELAY_ACTIVE_HIGH else "dl"], check=True)
    ser = serial.Serial(find_pico_port(), baudrate=PICO_BAUD, timeout=0.2)
    ser.reset_input_buffer()
    INPUT_FILE.unlink(missing_ok=True)

    hist = deque(maxlen=max(STABLE_WINDOW_S, RECORD_WINDOW_S))  # (t, avg_cal, [model0..2])
    integral = 0.0
    last_data_t = time.time()
    idx = 0
    target_since = time.time()

    with open(out_path, "w", newline="") as fo, open(log_path, "w", newline="") as fl:
        out = csv.writer(fo)
        out.writerow(["real_temp_c", "thermometer0_c", "thermometer1_c", "thermometer2_c"])
        log = csv.writer(fl)
        log.writerow(["time", "target_c", "avg_cal_c", "m0_c", "m1_c", "m2_c", "duty"])
        try:
            while idx < len(targets):
                loop_t = time.time()
                # Collect ~1 s of Pico samples, median per sensor (kills single-sample spikes).
                samples = [[], [], []]
                while time.time() - loop_t < 1.0:
                    raw = ser.readline().decode("utf-8", errors="replace").strip()
                    try:
                        _, *adc = parse_pico_line(raw)
                    except Exception:
                        continue
                    for i in range(3):
                        samples[i].append(adc_to_temp_c(adc[i]))

                now = time.time()
                if not all(samples):
                    if now - last_data_t > DATA_TIMEOUT_S:
                        raise RuntimeError("No Pico data")
                    heater.value = 0.0
                    continue
                last_data_t = now

                model = [statistics.median(s) for s in samples]
                cal_t = [cal.calibrate(m, i) for i, m in enumerate(model)]
                avg = sum(cal_t) / 3
                if max(cal_t + model) > TEMP_MAX_C or any(math.isnan(x) for x in cal_t):
                    raise RuntimeError(f"Over-temp / bad reading: cal={cal_t} model={model}")

                target = targets[idx]
                err = target - avg
                if abs(err) < I_BAND_C:
                    integral = min(max(integral + err, 0.0), 1.0 / CAL_KI)  # ki*I stays in [0,1]
                duty = min(max(PID_KP * err + CAL_KI * integral, 0.0), 1.0)
                heater.value = duty

                hist.append((now, avg, model))
                log.writerow([f"{now:.1f}", target, f"{avg:.3f}", *(f"{m:.3f}" for m in model), f"{duty:.3f}"])
                fl.flush()

                win = [h[1] for h in hist if now - h[0] <= STABLE_WINDOW_S]
                full_window = now - target_since >= STABLE_WINDOW_S
                span = max(win) - min(win)
                stable = full_window and span < STABLE_RANGE_C
                STATUS_FILE.write_text(json.dumps({
                    "point": f"{idx + 1}/{len(targets)}", "target_c": target, "avg_cal_c": round(avg, 2),
                    "cal_c": [round(x, 2) for x in cal_t], "model_c": [round(x, 2) for x in model],
                    "duty": round(duty, 3), "span_3min_c": round(span, 3), "STABLE": stable,
                    "at_target_s": int(now - target_since), "out": out_path.name,
                }) + "\n")

                if INPUT_FILE.exists():
                    cmd = INPUT_FILE.read_text().strip()
                    INPUT_FILE.unlink()
                    if cmd == "stop":
                        print("Stopped by user", flush=True)
                        break
                    try:
                        real = float(cmd)
                    except ValueError:
                        print(f"Ignored input {cmd!r}", flush=True)
                        continue
                    rec = [h[2] for h in hist if now - h[0] <= RECORD_WINDOW_S]
                    means = [sum(r[i] for r in rec) / len(rec) for i in range(3)]
                    out.writerow([f"{real:.2f}", *(f"{m:.6f}" for m in means)])
                    fo.flush()
                    print(f"Recorded real={real} model={means}", flush=True)
                    idx += 1
                    target_since = now
        finally:
            heater.value = 0.0
            heater.close()
            ser.close()
            print(f"Heater off. Calibration: {out_path.name}  log: {log_path.name}", flush=True)


if __name__ == "__main__":
    main()
