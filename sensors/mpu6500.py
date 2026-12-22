#!/usr/bin/env python3
"""MPU-6500 IMU driver + CLI logger, timestamped against the shared session clock.

WIRING (confirmed, I2C)
    MPU VCC -> Pi pin 1  (3.3V)
    MPU GND -> Pi pin 6  (GND)
    MPU SDA -> Pi pin 3  (GPIO 2, I2C1 SDA)
    MPU SCL -> Pi pin 5  (GPIO 3, I2C1 SCL)
    Confirmed present at I2C address 0x68 on bus 1 (`i2cdetect -y 1`).

REGISTER MAP
    Standard MPU-6500/6050 layout: 14 contiguous bytes starting at
    ACCEL_XOUT_H (0x3B) give accel (3x16-bit), temp (16-bit), gyro (3x16-bit)
    in one burst read -- one I2C transaction instead of seven, which matters
    at higher sample rates on a Pi Zero 2 W's single I2C controller.

DEFAULT RANGES
    Accel +/-2g (16384 LSB/g), gyro +/-250 deg/s (131 LSB/(deg/s)) -- the
    most sensitive ranges, appropriate for a rig moving by hand/on a slow
    platform rather than absorbing hard shocks. For crash recording use
    MPU6500(accel_range_g=8): a bump easily passes 2 g and would be cut off.

Run on the Pi:
    python3 sync_clock.py --start      # once, before starting any sensor
    python3 mpu6500.py --rate 100 --out imu_log.csv
    python3 mpu6500.py --seconds 30 --rate 50 --out imu_log.csv
"""
import argparse
import csv
import json
import os
import sys
import time

import sync_clock

try:
    from smbus2 import SMBus
except ImportError:
    print("ERROR: smbus2 not installed. sudo apt install python3-smbus2",
          file=sys.stderr)
    raise

BIAS_FILE = os.path.expanduser("~/mpu6500_bias.json")

MPU_ADDR = 0x68
WHO_AM_I = 0x75
PWR_MGMT_1 = 0x6B
SMPLRT_DIV = 0x19
CONFIG = 0x1A
GYRO_CONFIG = 0x1B
ACCEL_CONFIG = 0x1C
ACCEL_XOUT_H = 0x3B

ACCEL_SCALE = 16384.0   # LSB per g, at +/-2g
GYRO_SCALE = 131.0      # LSB per deg/s, at +/-250 deg/s
ACCEL_RANGES = {2: 0x00, 4: 0x08, 8: 0x10, 16: 0x18}   # g -> ACCEL_CONFIG bits


class MPU6500:
    def __init__(self, bus_num=1, addr=MPU_ADDR, bias_file=BIAS_FILE, accel_range_g=2):
        if accel_range_g not in ACCEL_RANGES:
            raise ValueError(f"accel_range_g must be one of {sorted(ACCEL_RANGES)}")
        self.accel_range_g = accel_range_g
        self.accel_scale = ACCEL_SCALE * 2 / accel_range_g      # LSB per g
        self.bus = SMBus(bus_num)
        self.addr = addr
        # Gyro zero-offset, subtracted from every read. See calibrate_gyro().
        self.gyro_bias = (0.0, 0.0, 0.0)
        if bias_file and os.path.exists(bias_file):
            try:
                with open(bias_file) as f:
                    b = json.load(f)
                self.gyro_bias = (b["gx"], b["gy"], b["gz"])
            except (OSError, ValueError, KeyError):
                print(f"WARNING: could not read {bias_file}; using zero bias",
                      file=sys.stderr)
        who = self.bus.read_byte_data(self.addr, WHO_AM_I)
        if who not in (0x70, 0x68, 0x71, 0x73):
            # Not fatal -- some clones report other IDs -- but worth a warning
            # since a wrong WHO_AM_I usually means a wrong address/wiring.
            print(f"WARNING: unexpected WHO_AM_I=0x{who:02x} "
                  f"(expected MPU-6500 family)", file=sys.stderr)
        self._wake()

    def _wake(self):
        self.bus.write_byte_data(self.addr, PWR_MGMT_1, 0x00)  # exit sleep
        time.sleep(0.05)
        self.bus.write_byte_data(self.addr, SMPLRT_DIV, 0x00)
        self.bus.write_byte_data(self.addr, CONFIG, 0x00)
        self.bus.write_byte_data(self.addr, GYRO_CONFIG, 0x00)   # +/-250 dps
        self.bus.write_byte_data(self.addr, ACCEL_CONFIG, ACCEL_RANGES[self.accel_range_g])

    @staticmethod
    def _to_signed16(high, low):
        val = (high << 8) | low
        return val - 65536 if val > 32767 else val

    def read(self, apply_bias=True):
        """One (ax, ay, az, gx, gy, gz) sample in g and deg/s."""
        data = self.bus.read_i2c_block_data(self.addr, ACCEL_XOUT_H, 14)
        ax = self._to_signed16(data[0], data[1]) / self.accel_scale
        ay = self._to_signed16(data[2], data[3]) / self.accel_scale
        az = self._to_signed16(data[4], data[5]) / self.accel_scale
        # data[6:8] is temperature -- unused here
        gx = self._to_signed16(data[8], data[9]) / GYRO_SCALE
        gy = self._to_signed16(data[10], data[11]) / GYRO_SCALE
        gz = self._to_signed16(data[12], data[13]) / GYRO_SCALE
        if apply_bias:
            bx, by, bz = self.gyro_bias
            gx, gy, gz = gx - bx, gy - by, gz - bz
        return ax, ay, az, gx, gy, gz

    def calibrate_gyro(self, seconds=5.0, rate=100.0, save_to=BIAS_FILE):
        """Measure and store the gyro zero-offset. Rig MUST be still.

        WHY THIS IS NEEDED
            A gyro at rest should read 0 deg/s on every axis. This unit does
            not: measured over 150 stationary samples it reads gx=-0.18,
            gy=+1.85, gz=-0.21 deg/s. The y-axis offset is stable (std 0.14),
            so it is a bias, not noise -- the classic uncalibrated MPU-6500
            zero-offset.

            It is harmless for instantaneous rotation-rate readings, which is
            why it went unnoticed. It is NOT harmless if anyone integrates
            the gyro to track orientation: +1.85 deg/s accumulates about 111
            degrees of phantom rotation per minute.

            The fix is to average a few seconds at rest and subtract. Bias
            drifts with temperature, so re-run this if the rig will operate
            somewhere much warmer or colder than where it was calibrated.
        """
        n = int(seconds * rate)
        period = 1.0 / rate
        sx = sy = sz = 0.0
        for _ in range(n):
            _, _, _, gx, gy, gz = self.read(apply_bias=False)
            sx, sy, sz = sx + gx, sy + gy, sz + gz
            time.sleep(period)
        bias = (sx / n, sy / n, sz / n)
        self.gyro_bias = bias
        if save_to:
            with open(save_to, "w") as f:
                json.dump({"gx": bias[0], "gy": bias[1], "gz": bias[2],
                           "samples": n, "calibrated_epoch": time.time()},
                          f, indent=2)
        return bias


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=50.0, help="samples/sec (default 50)")
    ap.add_argument("--seconds", type=float, default=None,
                     help="stop after this many seconds (default: run until Ctrl+C)")
    ap.add_argument("--out", default="imu_log.csv")
    ap.add_argument("--bus", type=int, default=1)
    ap.add_argument("--calibrate-gyro", action="store_true",
                    help="measure the gyro zero-offset (keep the rig STILL) "
                         "and save it, then exit")
    args = ap.parse_args()

    if args.calibrate_gyro:
        imu = MPU6500(bus_num=args.bus)
        print("Calibrating gyro bias -- keep the rig COMPLETELY STILL...")
        bx, by, bz = imu.calibrate_gyro()
        print(f"Gyro bias: gx={bx:+.3f}  gy={by:+.3f}  gz={bz:+.3f} deg/s")
        print(f"Saved to {BIAS_FILE}; it is applied automatically from now on.")
        return

    session = sync_clock.create_session()
    print(f"Attached to session {session['session_id']}")

    imu = MPU6500(bus_num=args.bus)
    period = 1.0 / args.rate

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch_time", "elapsed_s", "ax_g", "ay_g", "az_g",
                          "gx_dps", "gy_dps", "gz_dps"])
        print(f"Logging to {args.out} at {args.rate}Hz "
              f"({'until Ctrl+C' if args.seconds is None else f'{args.seconds}s'})")
        count = 0
        t_start = sync_clock.now()
        try:
            while args.seconds is None or (sync_clock.now() - t_start) < args.seconds:
                loop_t0 = sync_clock.now()
                ax, ay, az, gx, gy, gz = imu.read()
                ts = sync_clock.now()
                # 3 decimals: the sensor's own resolution (1/16384 g,
                # 1/131 deg/s per LSB) doesn't support more than that.
                writer.writerow([f"{ts:.6f}", f"{sync_clock.elapsed(session):.6f}",
                                  f"{ax:.3f}", f"{ay:.3f}", f"{az:.3f}",
                                  f"{gx:.3f}", f"{gy:.3f}", f"{gz:.3f}"])
                count += 1
                sleep_left = period - (sync_clock.now() - loop_t0)
                if sleep_left > 0:
                    time.sleep(sleep_left)
        except KeyboardInterrupt:
            pass
        print(f"Wrote {count} samples to {args.out}")


if __name__ == "__main__":
    main()
