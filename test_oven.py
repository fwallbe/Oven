"""Hardware-free checks: python3 test_oven.py"""
import math
import oven


class FakeSerial:
    def __init__(self, lines):
        self.lines = [l.encode() for l in lines]

    @property
    def in_waiting(self):
        return len(self.lines)

    def readline(self):
        return self.lines.pop(0) if self.lines else b""


def adc_for(temp_c):
    return min(range(0, 65536, 8), key=lambda a: abs(oven.adc_to_temp_c(a) - temp_c))


class NoCal:
    ok, note = False, ""

    def calibrate(self, t, i):
        return t


# Profile: ramp 25->60 @10/min, hold 1 min, down to 25
p = oven.build_profile(25, 10, 60, 1, 10, 25)
assert p.sp_c[0] == 25 and p.sp_c[p.t_s.index(p.hold_start_s)] == 60
assert p.hold_end_s - p.hold_start_s == 60 and p.sp_c[-1] == 25
assert abs(p.hold_start_s - 210) <= 1, p.hold_start_s

# Interpolation / extrapolation
xp, yp = [0.0, 10.0, 20.0], [0.0, 20.0, 30.0]
assert oven._interp_extrap(5, xp, yp) == 10 and oven._interp_extrap(-5, xp, yp) == -10
assert oven._interp_extrap(30, xp, yp) == 40

# Sensor reader: a single spike is removed by the median, never frozen
a50, a51 = adc_for(50), adc_for(51)
r = oven.SensorReader(FakeSerial([f"0,{a50},{a50},{a50}"] * 9 + ["0,1,1,1"]), NoCal())
temps, ok = r.read(100.0)
assert all(ok) and all(abs(t - 50) < 0.2 for t in temps), temps
# A real 20 °C jump is followed immediately (old code froze on jumps > ~8 °C)
r.ser = FakeSerial([f"0,{adc_for(70)},{a51},{a51}"] * 10)
temps, ok = r.read(101.0)
assert abs(temps[0] - 70) < 0.2, temps
# Sensor 2 shorts/open (out of valid range): dropped after SENSOR_STALE_S, others still fine
for k in range(7):
    r.ser = FakeSerial([f"0,{a51},{a51},0"] * 10)
    temps, ok = r.read(102.0 + k)
assert ok == [True, True, False] and math.isnan(temps[2]), (temps, ok)
# ...and comes back on its own
r.ser = FakeSerial([f"0,{a51},{a51},{a51}"] * 10)
temps, ok = r.read(110.0)
assert all(ok), ok

# PI: no windup far from target, holds base duty at target
pi = oven.PI()
for _ in range(100):
    d = pi.update(60, 20, 1.0)
assert d == 1.0 and abs(pi.integral * oven.PID_KI - oven.HEATER_BASE_DUTY) < 1e-9
assert abs(pi.update(60, 60, 1.0) - oven.HEATER_BASE_DUTY) < 1e-9

# Calibration CSV loads
c = oven.ThermistorCalibrator(oven.CALIBRATION_CSV_PATH)
print("calibration:", c.note)
print("all checks passed")
