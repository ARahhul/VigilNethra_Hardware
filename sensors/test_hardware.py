"""Checks with a simulated SIM module and GPS: python test_hardware.py"""
import queue
import unittest
from datetime import datetime

import gps_reader
import impact_monitor as im
import sim_modem


class FakeSerial:
    """Answers AT commands like a SIM800."""
    def __init__(self, creg="1", sms="\r\n+CMGS: 5\r\n\r\nOK\r\n"):
        self.out, self.creg, self.sms, self.sent, self.body = b"", creg, sms, [], False

    in_waiting = property(lambda self: len(self.out))
    def reset_input_buffer(self): self.out = b""
    def close(self): pass

    def read(self, n):
        r, self.out = self.out[:n], self.out[n:]
        return r

    def write(self, data):
        self.sent.append(data)
        if self.body:
            self.body, self.out = False, self.sms.encode()
            return
        c = data.decode().strip()
        if c.startswith("AT+CMGS"):
            self.body, self.out = True, b"\r\n> "
            return
        ans = {"AT+CPIN?": "+CPIN: READY", "AT+CSQ": "+CSQ: 20,0",
               "AT+CREG?": f"+CREG: 0,{self.creg}", "ATI": "SIM800 R14.18",
               "AT+COPS?": '+COPS: 0,0,"airtel"'}
        if c in ("AT+CEREG?", "AT+CGREG?"):
            self.out = b"\r\nERROR\r\n"
        else:
            self.out = (f"\r\n{ans[c]}\r\n" if c in ans else "").encode() + b"\r\nOK\r\n"


class Sim(unittest.TestCase):
    def test_status(self):
        s = sim_modem.Modem(FakeSerial()).status()
        self.assertEqual((s["sim"], s["operator"]), ("READY", "airtel"))
        self.assertEqual(s["signal"], "-73 dBm (good)")
        self.assertIn("home", s["network"])

    def test_sms_bytes(self):
        f = FakeSerial()
        sim_modem.Modem(f).send_sms("+91 00000-00000", "hi")
        self.assertEqual(f.sent[-2:], [b'AT+CMGS="+910000000000"\r', b"hi\x1a"])

    def test_sms_rejected(self):
        f = FakeSerial(sms="\r\n+CMS ERROR: 38\r\n")
        with self.assertRaisesRegex(sim_modem.ModemError, "CMS ERROR: 38"):
            sim_modem.Modem(f).send_sms("12345", "hi")

    def test_no_network(self):
        with self.assertRaisesRegex(sim_modem.ModemError, "DENIED"):
            sim_modem.Modem(FakeSerial(creg="3")).wait_network(timeout=0)

    def test_bad_input(self):
        for n in ('1"\rATD1', "abc", ""):
            self.assertRaises(ValueError, sim_modem.check_number, n)
        for t in ("", "x" * 161, "a\x1ab", "caf\u00e9"):
            self.assertRaises(ValueError, sim_modem.check_text, t)


GGA = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
RMC = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"


class Gps(unittest.TestCase):
    def test_fix(self):
        g = gps_reader.GPS(); g.feed(GGA); g.feed(RMC)
        f = g.fix()
        self.assertAlmostEqual(f["lat"], 48.1173, 4)
        self.assertAlmostEqual(f["lon"], 11.516667, 5)
        self.assertAlmostEqual(f["speed_kmh"], 41.48, 1)
        self.assertEqual((f["altitude_m"], f["satellites"]), (545.4, 8))

    def test_corrupt_and_stale(self):
        g = gps_reader.GPS(); g.feed(GGA.replace("4807", "4907"))
        self.assertIsNone(g.fix())
        g.feed(GGA)
        self.assertIsNone(g.fix(max_age=-1))

    def test_south_west(self):
        self.assertAlmostEqual(gps_reader.to_degrees("3330.000", "S"), -33.5)


class Hits(unittest.TestCase):
    def test_bounce(self):
        h = im.HitFilter(0.3)
        self.assertEqual([h.accept("front", t) for t in (0, .002, .01, .2, .6)],
                         [True, False, False, False, True])
        self.assertTrue(h.accept("left", .601))

    def test_message_is_sendable(self):
        g = gps_reader.GPS(); g.feed(GGA)
        for fix in (g.fix(), None):
            sim_modem.check_text(im.message("front", datetime.now(), fix))

    def run_worker(self, jobs, error=None):
        calls = []
        class M:
            def send_sms(self, n, t):
                calls.append(t)
                if error: raise sim_modem.ModemError(error)
            def close(self): pass
        q = queue.Queue()
        for j in jobs + [None]: q.put(j)
        im.sms_worker(q, "123", 60, M)
        return calls

    def test_worker(self):
        self.assertEqual(self.run_worker(["a", "b"]), ["a"])               # cooldown
        self.assertEqual(self.run_worker(["a"], "no network"), ["a", "a"])  # retry
        self.assertEqual(self.run_worker(["a"], "timed out"), ["a"])        # no double


if __name__ == "__main__":
    unittest.main()
