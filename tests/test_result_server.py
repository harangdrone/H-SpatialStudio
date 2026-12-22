"""Result files served to the web viewer: file kinds, folder boundary, allowed web addresses."""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("HD_LANG", "en")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import netcfg  # noqa: E402
import studio  # noqa: E402

BIN = bytes(range(100))


class ResultServer(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        root = Path(t.name).resolve()
        self.settings = root / "settings.json"
        for d in ("site/segments", "site/work", "site_other"):
            (root / d).mkdir(parents=True)
        for rel in ("site/model.ply", "site/segments/segments.json", "site/segments/segments.bin", "site/segments/segments_conf.bin",
                    "site/segments/segments_lod_conf.bin", "site/lod_order.bin", "site/work/images.bin", "site/log.txt",
                    "site_other/model.ply", "outside.json"):
            (root / rel).write_bytes(BIN)
        env = {k: v for k, v in os.environ.items() if k not in netcfg._ENV.values()}
        for p in (mock.patch.object(netcfg, "SETTINGS", self.settings), mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.dict(studio.STATE, {"job": None, "result_dir": root / "site"})):
            p.start(); self.addCleanup(p.stop)
        self.srv, self.port = studio._serve(8950)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close); self.addCleanup(self.srv.shutdown)

    def req(self, path, method="GET", origin=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, headers={k: v for k, v in (("Origin", origin), ("Host", host)) if v})
        r = c.getresponse(); body = r.read(); c.close()
        return r, body

    def allowed(self, origin):
        r, _ = self.req("/result/segments/segments.json", "HEAD", origin)
        self.assertNotEqual(r.getheader("Access-Control-Allow-Origin"), "*")
        return r.getheader("Access-Control-Allow-Origin") == origin

    def test_head_and_classification_files(self):
        for n in ("segments.json", "segments.bin", "segments_conf.bin", "segments_lod_conf.bin"):
            r, body = self.req("/result/segments/" + n)
            self.assertEqual((r.status, body), (200, BIN), n)
            r, body = self.req("/result/segments/" + n, "HEAD")
            self.assertEqual((r.status, body, r.getheader("Content-Length")), (200, b"", str(len(BIN))), n)
        self.assertEqual(self.req("/result/segments/none.json", "HEAD")[0].status, 404)
        self.assertEqual(self.req("/api/state", "HEAD")[0].status, 404)

    def test_other_files_and_outside_stay_closed(self):
        for p in ("lod_order.bin", "work/images.bin", "log.txt", "../outside.json", "%2e%2e/outside.json",
                  "../site_other/model.ply", "%2e%2e%2fsite_other%2fmodel.ply"):
            for m in ("GET", "HEAD"):
                self.assertEqual(self.req("/result/" + p, m)[0].status, 404, (m, p))

    def test_only_configured_addresses(self):
        lan, cloud = "http://192.168.0.10:8787", "https://spatial.example.com"
        self.assertTrue(self.allowed("https://harangdrone.com"))
        for o in (lan, cloud, "null", "https://evil.example"):
            self.assertFalse(self.allowed(o), o)
        netcfg.save({"h_space_url": lan + "/h-space", "h_spatial_url": "https://Spatial.Example.com:443/h-spatial"})
        self.assertTrue(self.allowed(lan)); self.assertTrue(self.allowed(cloud))
        for o in ("http://192.168.0.10", "http://192.168.0.10:8788", "https://192.168.0.10:8787", "http://192.168.0.11:8787",
                  cloud + ".evil.example", "https://evil.example", "null"):
            self.assertFalse(self.allowed(o), o)
        netcfg.save({"h_space_url": "", "h_spatial_url": ""})
        self.assertFalse(self.allowed(lan))

    def test_configured_address_cannot_call_the_api(self):
        lan = "http://192.168.0.10:8787"
        netcfg.save({"h_space_url": lan + "/h-space"})
        self.assertEqual(self.req("/api/state", origin=lan)[0].status, 403)
        self.assertEqual(self.req("/api/net", "POST", lan)[0].status, 403)

    def test_settings_only_for_the_program_window(self):
        netcfg.save({"packages": "/private/engines", "h_space_url": "http://192.168.0.10:8787/h-space"})
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            for origin in (None, "http://" + host):
                r, body = self.req("/api/net", origin=origin, host=host)
                self.assertEqual((r.status, json.loads(body)["packages"]), (200, "/private/engines"))
                self.assertEqual(self.req("/api/state", origin=origin, host=host)[0].status, 200)
        for o in ("http://192.168.0.10:8787", "https://harangdrone.com", "http://localhost:8765", "http://127.0.0.1:8765",
                  "http://localhost.evil.example", "http://127.0.0.1.evil.example", "null"):
            for path, method in (("/api/net", "GET"), ("/api/state", "GET"), ("/api/net", "POST")):
                r, body = self.req(path, method, o)
                self.assertEqual(r.status, 403, (o, path, method))
                self.assertNotIn(b"/private/engines", body)
        self.assertEqual(self.req("/api/net", host="evil.example")[0].status, 403)

    def test_loopback_only_and_bad_addresses(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.settings.write_text(json.dumps({"net": {"h_space_url": "http://a:bad/", "h_spatial_url": "*"}}), encoding="utf-8")
        self.assertTrue(self.allowed("https://harangdrone.com"))
        self.assertFalse(self.allowed("https://evil.example"))


if __name__ == "__main__":
    unittest.main()
