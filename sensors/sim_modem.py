#!/usr/bin/env python3
"""SIM module control with standard AT commands (SIM800/900, SIM7600, A7670...).

    python3 sim_modem.py status
    python3 sim_modem.py sms  +91XXXXXXXXXX "hello from the Pi"
    python3 sim_modem.py call +91XXXXXXXXXX --seconds 20
    python3 sim_modem.py inbox
    python3 sim_modem.py at "AT+CSQ"
"""
import argparse
import re
import sys
import time

import hw_config as cfg

BAUDS = (115200, 9600, 57600, 38400, 19200)
REG = {0: "not registered", 1: "registered (home)", 2: "searching",
       3: "registration DENIED", 4: "unknown", 5: "registered (roaming)"}
FINAL = re.compile(r"^(OK|ERROR|NO CARRIER|BUSY|NO ANSWER|NO DIALTONE|"
                   r"\+CM[ES] ERROR:.*)\r?$", re.M)


class ModemError(RuntimeError):
    pass


def check_number(number):
    n = re.sub(r"[\s-]", "", number)
    if not re.fullmatch(r"\+?\d{3,15}", n):
        raise ValueError(f"not a phone number: {number!r}")
    return n


def check_text(text):
    """Plain ASCII, one SMS long. Other characters need a different SMS mode."""
    if not text or len(text) > 160:
        raise ValueError("SMS text must be 1-160 characters")
    if not all(c == "\n" or 32 <= ord(c) < 127 for c in text):
        raise ValueError("SMS text must be plain English characters")
    return text


class Modem:
    def __init__(self, ser):
        self.ser = ser

    @classmethod
    def open(cls, port=None, baud=None):
        import serial
        port = port or cfg.SIM_PORT
        fixed = baud or cfg.SIM_BAUD
        ser = serial.Serial(port, fixed or BAUDS[0], timeout=0.1, write_timeout=3)
        m = cls(ser)
        for b in ([fixed] if fixed else BAUDS):
            ser.baudrate = b
            for _ in range(3):            # first ones let the module auto-detect
                try:
                    m.at("AT", timeout=0.7)
                    m.at("ATE0")          # stop echoing commands
                    return m
                except ModemError:
                    pass
        ser.close()
        raise ModemError(f"no answer from the SIM module on {port}. Check its power, "
                         "that TX/RX are crossed, GND is shared, and the serial "
                         "login console is off.")

    def close(self):
        self.ser.close()

    def _read_until(self, pattern, timeout):
        end, buf = time.monotonic() + timeout, ""
        while time.monotonic() < end:
            buf += self.ser.read(self.ser.in_waiting or 1).decode("ascii", "replace")
            if pattern.search(buf):
                return buf
        raise ModemError(f"timed out after {timeout:g}s (got {buf.strip()!r})")

    def _finish(self, timeout, what):
        buf = self._read_until(FINAL, timeout)
        result = FINAL.search(buf).group(1).strip()
        if result != "OK":
            raise ModemError(f"{what}: {result}")
        return buf[:FINAL.search(buf).start()].strip()

    def at(self, cmd, timeout=5):
        self.ser.reset_input_buffer()
        self.ser.write((cmd + "\r").encode("ascii"))
        return self._finish(timeout, cmd)

    def _ask(self, cmd, pattern):
        try:
            m = re.search(pattern, self.at(cmd))
            return m.group(1) if m else None
        except ModemError:
            return None

    def registration(self):
        """Best state over 2G/3G/4G registration reports."""
        states = []
        for c in ("CREG", "CGREG", "CEREG"):
            v = self._ask(f"AT+{c}?", rf"\+{c}: *\d+, *(\d+)")
            if v is not None:
                states.append(int(v))
        for good in (1, 5):
            if good in states:
                return good
        return states[0] if states else 4

    def status(self):
        try:
            sim = re.sub(r"^\+CPIN: *", "", self.at("AT+CPIN?"))
        except ModemError as e:
            sim = f"problem ({e})"
        csq = self._ask("AT+CSQ", r"\+CSQ: *(\d+)")
        sig = "unknown"
        if csq is not None and int(csq) <= 31:
            dbm = -113 + 2 * int(csq)
            word = "good" if dbm >= -85 else "ok" if dbm >= -97 else "weak"
            sig = f"{dbm} dBm ({word})"
        return {"module": " ".join(self.at("ATI").split()), "sim": sim, "signal": sig,
                "network": REG.get(self.registration(), "unknown"),
                "operator": self._ask("AT+COPS?", r'"([^"]+)"') or "none"}

    def wait_network(self, timeout=60):
        end = time.monotonic() + timeout
        while True:
            state = self.registration()
            if state in (1, 5):
                return
            if time.monotonic() >= end:
                raise ModemError(f"no mobile network: {REG.get(state, state)}")
            time.sleep(2)

    def send_sms(self, number, text):
        """Returns once the NETWORK accepts it (not proof of delivery)."""
        number, text = check_number(number), check_text(text)
        self.wait_network()
        self.at("AT+CMGF=1")
        self.at('AT+CSCS="GSM"')
        self.ser.reset_input_buffer()
        self.ser.write(f'AT+CMGS="{number}"\r'.encode("ascii"))
        buf = self._read_until(re.compile(r"> |ERROR"), 10)
        if "ERROR" in buf:
            raise ModemError(f"module refused the SMS: {buf.strip()}")
        self.ser.write(text.encode("ascii") + b"\x1a")      # Ctrl-Z sends
        self._finish(60, "SMS")

    def call(self, number, seconds=20):
        number = check_number(number)
        self.wait_network()
        self.at(f"ATD{number};", timeout=20)
        try:
            time.sleep(seconds)
        finally:
            self.hang_up()

    def hang_up(self):
        try:
            self.at("AT+CHUP")
        except ModemError:
            self.at("ATH")

    def inbox(self):
        self.at("AT+CMGF=1")
        return self.at('AT+CMGL="ALL"', timeout=20)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help=f"default {cfg.SIM_PORT}")
    ap.add_argument("--baud", type=int)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("sms"); p.add_argument("number"); p.add_argument("text")
    p = sub.add_parser("call"); p.add_argument("number")
    p.add_argument("--seconds", type=float, default=20)
    sub.add_parser("inbox")
    p = sub.add_parser("at"); p.add_argument("command")
    a = ap.parse_args()
    try:
        m = Modem.open(a.port, a.baud)
        try:
            if a.cmd == "status":
                for k, v in m.status().items():
                    print(f"{k:9s}: {v}")
            elif a.cmd == "sms":
                m.send_sms(a.number, a.text)
                print("SMS accepted by the network")
            elif a.cmd == "call":
                m.call(a.number, a.seconds)
                print("call ended")
            elif a.cmd == "inbox":
                print(m.inbox() or "(empty)")
            else:
                print(m.at(a.command, timeout=15) or "OK")
        finally:
            m.close()
    except (ModemError, ValueError, OSError, ImportError) as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
