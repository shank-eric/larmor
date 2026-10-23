"""app/bridge_auto.py: readiness() (firewall and home-network checks before Away starts the
phone bridge) and AwayAutostart (the menu bar starting the bridge when Away begins and
stopping it a while after). Fakes stand in for the bridge and the firewall; the cert is
generated in a temp dir. Runs on both Pythons (cryptography is in both venvs).
"""
import datetime
import ipaddress
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import bridge_auto  # noqa: E402
import firewall  # noqa: E402
import phone_bridge  # noqa: E402
import phone_contracts as pc  # noqa: E402


def write_cert(path: Path, ip: str) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "larmor test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(1)
            .not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName(
                [x509.DNSName("mac.local"), x509.IPAddress(ipaddress.ip_address(ip))]), critical=False)
            .sign(key, hashes.SHA256()))
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


class TempHome(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.verdict = firewall.Verdict("signed", "/py")
        saved = phone_bridge.PhoneBridge.firewall
        phone_bridge.PhoneBridge.firewall = lambda bridge: self.verdict
        self.addCleanup(setattr, phone_bridge.PhoneBridge, "firewall", saved)


class ReadinessTests(TempHome):
    def test_on_the_cert_network_with_an_allowed_python(self):
        write_cert(self.base / "phone.pem", "192.168.86.44")
        self.assertEqual(bridge_auto.cert_ips(self.base), {"192.168.86.44"})
        ok, why = bridge_auto.readiness(self.base, ips=lambda: {"192.168.86.44", "100.64.0.1"})
        self.assertEqual((ok, why), (True, ""))

    def test_away_from_the_cert_network(self):
        write_cert(self.base / "phone.pem", "192.168.86.44")
        ok, why = bridge_auto.readiness(self.base, ips=lambda: {"10.0.0.7"})
        self.assertFalse(ok)
        self.assertIn("192.168.86.44", why)

    def test_a_blocked_python_says_what_to_do(self):
        self.verdict = firewall.Verdict("blocked", "/py", "Open System Settings and allow it.")
        ok, why = bridge_auto.readiness(self.base, ips=lambda: set())
        self.assertEqual((ok, why), (False, "Open System Settings and allow it."))

    def test_no_cert_means_no_network_check(self):
        self.assertEqual(bridge_auto.cert_ips(self.base), set())
        self.assertTrue(bridge_auto.readiness(self.base, ips=lambda: set())[0])

    def test_local_ips_skips_loopback(self):
        ips = bridge_auto.local_ips()
        self.assertFalse(any(ip.startswith("127.") for ip in ips))


class FakeBridge:
    def __init__(self):
        self.ours = False
        self.external = False                  # started by hand or from the menu earlier
        self.starts = self.stops = 0

    @property
    def running(self):
        return self.ours or self.external

    def start(self):
        self.starts += 1
        self.ours = True

    def stop(self):
        self.stops += 1
        self.ours = self.external = False


class AwayAutostartTests(TempHome):
    def setUp(self):
        super().setUp()
        self.ready = (True, "")
        saved = bridge_auto.readiness
        bridge_auto.readiness = lambda base: self.ready
        self.addCleanup(setattr, bridge_auto, "readiness", saved)
        self.bridge = FakeBridge()
        self.messages = []
        self.auto = bridge_auto.AwayAutostart(self.bridge, self.base, log=self.log, stop_after_s=60)

    def log(self, *parts):
        self.messages.append(" ".join(str(part) for part in parts))

    def away(self, on, since=1000.0):
        if on:
            pc.write_json(pc.away_path(self.base), pc.away_record(True, by="voice", since=since))
        else:
            pc.away_path(self.base).unlink()

    def test_away_starts_the_bridge_once_and_stops_it_a_while_after(self):
        self.auto.tick(now=0)
        self.assertEqual(self.bridge.starts, 0)
        self.away(True)
        self.auto.tick(now=1)
        self.auto.tick(now=2)
        self.assertEqual(self.bridge.starts, 1)
        self.away(False)
        self.auto.tick(now=10)
        self.auto.tick(now=69)
        self.assertEqual(self.bridge.stops, 0)
        self.auto.tick(now=70)
        self.assertEqual(self.bridge.stops, 1)

    def test_coming_back_into_away_in_time_keeps_it_running(self):
        self.away(True, since=1000.0)
        self.auto.tick(now=1)
        self.away(False)
        self.auto.tick(now=10)
        self.away(True, since=1050.0)
        self.auto.tick(now=50)
        self.away(False)
        self.auto.tick(now=100)
        self.auto.tick(now=150)
        self.assertEqual((self.bridge.starts, self.bridge.stops), (1, 0))
        self.auto.tick(now=160)
        self.assertEqual(self.bridge.stops, 1)

    def test_a_menu_stop_during_away_sticks(self):
        self.away(True)
        self.auto.tick(now=1)
        self.bridge.stop()                                  # the user, from the menu
        self.auto.tick(now=2)
        self.auto.tick(now=3)
        self.assertEqual(self.bridge.starts, 1)

    def test_a_bridge_already_running_is_never_stopped_by_away(self):
        self.bridge.external = True
        self.away(True)
        self.auto.tick(now=1)
        self.away(False)
        self.auto.tick(now=10)
        self.auto.tick(now=1000)
        self.assertEqual((self.bridge.starts, self.bridge.stops), (0, 0))

    def test_not_ready_logs_why_and_starts_nothing(self):
        self.ready = (False, "The Mac isn't on the network the phone was set up on.")
        self.away(True)
        self.auto.tick(now=1)
        self.assertEqual(self.bridge.starts, 0)
        self.assertTrue(any("isn't on the network" in message for message in self.messages))


if __name__ == "__main__":
    unittest.main()
