"""Who can read a result: the program's own window, and one web page per ticket."""
import http.client
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("HD_LANG", "en")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import netcfg  # noqa: E402
import share  # noqa: E402
import studio  # noqa: E402

BIN = bytes(range(100))
PLY = b"ply\nformat binary_little_endian 1.0\nelement vertex 1234\nend_header\n" + BIN
LAN = "http://192.168.0.10:8787"
WEB = "https://harangdrone.com"


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root = root = Path(t.name).resolve()
        for d in ("site/segments", "site/tiles", "site/mesh", "site/work", "site_other"):
            (root / d).mkdir(parents=True)
        for rel in ("segments/segments.json", "segments/segments.bin", "segments/segments_conf.bin", "tiles/t0.glb", "tiles/segments.json",
                    "mesh/model.glb", "mesh/model.json", "mesh/texture_0.jpg", "mesh/_tsdf.npz", "mesh/tileset.json", "model.rad",
                    "lod_order.bin", "work/images.bin", "log.txt"):
            (root / "site" / rel).write_bytes(BIN)
        (root / "site/model.ply").write_bytes(PLY)
        (root / "site/align.json").write_text(json.dumps({"mode": "gps", "georef": {"lat": 37.5, "lon": 127.1, "residual": 1}}))
        (root / "site/tiles/tileset.json").write_text(json.dumps({"asset": {"extras": {"hdGeoref": {"name": "Site A"}}}}))
        (root / "outside.json").write_bytes(BIN); (root / "site_other/model.ply").write_bytes(PLY)
        self.now, self.opened = 0.0, []
        env = {k: v for k, v in os.environ.items() if k not in netcfg._ENV.values()}
        for p in (mock.patch.object(netcfg, "SETTINGS", root / "settings.json"), mock.patch.object(studio, "SETTINGS", root / "settings.json"),
                  mock.patch.dict(os.environ, env, clear=True), mock.patch.object(studio, "SHARE", share.Share(lambda: self.now)),
                  mock.patch.object(studio.browsers, "open_page", lambda url, needs_local=True: self.opened.append(url) or "default"),
                  mock.patch.dict(studio.STATE, {"job": None, "result_dir": root / "site", "result_file": "model.ply"})):
            p.start(); self.addCleanup(p.stop)
        self.srv, self.port = studio._serve(8950)
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(self.srv.server_close); self.addCleanup(self.srv.shutdown)

    def req(self, path, method="GET", origin=None, host=None, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={**{k: v for k, v in (("Origin", origin), ("Host", host)) if v}, **headers})
        r = c.getresponse(); data = r.read(); c.close()
        return r, data

    def ticket(self, target="space"):
        r, b = self.req("/api/share", "POST", body={"target": target})
        self.assertEqual(r.status, 200, b)
        q = parse_qs(urlsplit(self.opened[-1]).query)
        self.assertEqual(q["studio"], [f"http://127.0.0.1:{self.port}"])
        return q["t"][0]

    def open(self, t, origin=WEB):
        r, b = self.req("/share/open?t=" + t, origin=origin)
        return r, json.loads(b)


class Tickets(Base):
    def test_mesh_made_again_in_the_same_folder(self):
        site = self.root / "site"
        def make(name, data, at):
            (site / name).mkdir(exist_ok=True)
            for f in ("model.glb", "model.json"):
                (site / name / f).write_bytes(data); os.utime(site / name / f, (at, at))
        def mesh():
            d = self.open(self.ticket())[1]
            self.assertEqual(d["items"]["mesh"], "mesh/model.glb")
            self.assertEqual([f["size"] for f in d["files"] if f["path"] == "mesh/model.glb"], [len(self.req(d["base"] + "mesh/model.glb", origin=WEB)[1])])
            self.assertFalse([f["path"] for f in d["files"] if f["path"].startswith("mesh_")])
            self.assertEqual(self.req(d["base"] + "mesh_2/model.glb", origin=WEB)[0].status, 404)
            return self.req(d["base"] + "mesh/model.glb", origin=WEB)[1], {f["path"] for f in d["files"] if f["path"].startswith("mesh/")}
        make("mesh", b"first", 1000); make("mesh_2", b"second!", 2000)
        self.assertEqual(mesh(), (b"second!", {"mesh/model.glb", "mesh/model.json"}))      # no files left over from the first mesh
        make("mesh_10", b"tenth", 2000); self.assertEqual(mesh()[0], b"tenth")             # same time: the higher number
        make("mesh", b"newest", 3000); self.assertEqual(mesh()[0], b"newest")              # the first folder was removed and made again
        (site / "mesh_11").mkdir(); (site / "mesh_old").mkdir(); (site / "mesh_old/model.glb").write_bytes(BIN)
        self.assertEqual(mesh()[0], b"newest")                                             # unfinished or renamed folders do not count
        self.assertEqual((site / "mesh_2/model.glb").read_bytes(), b"second!")             # earlier meshes stay as they were

    def test_open_and_read_everything_listed(self):
        r, d = self.open(self.ticket())
        self.assertEqual((r.status, r.getheader("Access-Control-Allow-Origin")), (200, WEB))
        self.assertEqual((d["format"], d["name"], d["splats"], d["georef"]), (share.FORMAT, "Site A", 1234, {"lat": 37.5, "lon": 127.1}))
        self.assertEqual(d["items"], {"ply": "model.ply", "tiles": "tiles/tileset.json", "segments": "segments/segments.json", "mesh": "mesh/model.glb"})
        self.assertEqual({f["path"] for f in d["files"]}, {
            "model.ply", "model.rad", "segments/segments.json", "segments/segments.bin", "segments/segments_conf.bin", "tiles/tileset.json",
            "tiles/t0.glb", "tiles/segments.json", "mesh/model.glb", "mesh/model.json", "mesh/texture_0.jpg"})
        for f in d["files"]:
            want = (self.root / "site" / f["path"]).read_bytes()
            r, b = self.req(d["base"] + f["path"], origin=WEB)
            self.assertEqual((r.status, b, r.getheader("Access-Control-Allow-Origin")), (200, want, WEB))
            r, b = self.req(d["base"] + f["path"], "HEAD", WEB)
            self.assertEqual((r.status, b, r.getheader("Content-Length")), (200, b"", str(f["size"])))

    def test_ticket_works_once_and_expires(self):
        t = self.ticket()
        self.assertEqual(self.open(t)[0].status, 200)
        r, d = self.open(t)
        self.assertEqual((r.status, d), (403, {"error": "ticket"}))
        t = self.ticket(); self.now += share.TICKET_TTL + 1
        self.assertEqual(self.open(t)[0].status, 403)
        for bad in ("", "x", "../x"):
            self.assertEqual(self.open(bad)[0].status, 403)

    def test_only_the_page_that_was_opened(self):
        t = self.ticket()
        for o in (None, "null", "https://evil.example", LAN, "http://harangdrone.com", WEB + ".evil.example"):
            r, _ = self.open(t, o)
            self.assertEqual(r.status, 403, o)
        base = self.open(t)[1]["base"]               # a wrong page does not use up the ticket
        for o in (None, "null", "https://evil.example", LAN):
            r, b = self.req(base + "model.ply", origin=o)
            self.assertEqual((r.status, r.getheader("Access-Control-Allow-Origin")), (403, None), o)
            self.assertNotIn(BIN, b)
        self.assertEqual(self.req(base + "model.ply", origin=WEB, host="evil.example")[0].status, 403)

    def test_key_lasts_while_in_use_and_only_for_its_result(self):
        d = self.open(self.ticket())[1]
        for _ in range(3):
            self.now += share.KEY_TTL - 1
            self.assertEqual(self.req(d["base"] + "model.ply", origin=WEB)[0].status, 200)
        studio.STATE["result_dir"] = self.root / "site_other"           # another result opened later: the old key keeps its own folder
        self.assertEqual(self.req(d["base"] + "mesh/model.json", origin=WEB)[1], BIN)
        self.now += share.KEY_TTL + 1
        r, b = self.req(d["base"] + "model.ply", origin=WEB)
        self.assertEqual((r.status, json.loads(b)), (403, {"error": "expired"}))

    def test_unlisted_files_stay_closed(self):
        base = self.open(self.ticket())[1]["base"]
        for p in ("lod_order.bin", "work/images.bin", "log.txt", "align.json", "mesh/_tsdf.npz", "../outside.json", "%2e%2e/outside.json",
                  "tiles/../log.txt", "../site_other/model.ply", "%2e%2e%2fsite_other%2fmodel.ply", ""):
            for m in ("GET", "HEAD"):
                self.assertEqual(self.req(base + p, m, WEB)[0].status, 404, (m, p))

    def test_ranges(self):
        base = self.open(self.ticket())[1]["base"]
        for h, status, want in (("bytes=10-19", 206, BIN[10:20]), ("bytes=90-", 206, BIN[90:]), ("bytes=-5", 206, BIN[-5:]),
                                ("bytes=95-900", 206, BIN[95:]), ("bytes=100-", 416, b""), ("nonsense", 200, BIN)):
            r, b = self.req(base + "tiles/t0.glb", origin=WEB, Range=h)
            self.assertEqual((r.status, b), (status, want), h)

    def test_targets(self):
        self.ticket("space"); self.ticket("spatial"); self.ticket("platform")
        self.assertEqual([u.split("?")[0] for u in self.opened],
                         [WEB + "/h-space.html", WEB + "/h-spatial.html", "https://spatial.harangdrone.com/library"])
        netcfg.save({"platform_url": LAN + "/"})
        for t in ("space", "spatial", "platform"):
            self.assertEqual(self.open(self.ticket(t), LAN)[0].status, 200)
        self.assertEqual([u.split("?")[0] for u in self.opened[-3:]], [LAN + "/h-space", LAN + "/h-spatial", LAN + "/library"])
        netcfg.save({"h_space_url": "https://Other.example:443/view"})
        self.assertEqual(self.open(self.ticket("space"), "https://other.example")[0].status, 200)
        for p in ("tiles", "mesh"):
            (self.root / "site" / p).rename(self.root / p)
        self.assertEqual(self.req("/api/share", "POST", body={"target": "spatial"})[0].status, 400)
        self.assertEqual(self.req("/api/share", "POST", body={"target": "x"})[0].status, 400)

    def test_single_file_shares_only_that_file(self):
        (self.root / "other").mkdir(); (self.root / "other/scan.spz").write_bytes(BIN); (self.root / "other/private.ply").write_bytes(PLY)
        studio.STATE.update(result_dir=self.root / "other", result_file="scan.spz")
        d = self.open(self.ticket())[1]
        self.assertEqual((d["items"], [f["path"] for f in d["files"]]), ({"splat": "scan.spz"}, ["scan.spz"]))
        self.assertEqual(self.req(d["base"] + "private.ply", origin=WEB)[0].status, 404)
        self.assertEqual(self.req("/api/share", "POST", body={"target": "platform"})[0].status, 400)


class Window(Base):
    def test_without_a_ticket_no_page_reads_anything(self):
        netcfg.save({"packages": "/private/engines", "platform_url": LAN})
        for o in (LAN, WEB, "http://localhost:8765", "http://localhost.evil.example", "http://127.0.0.1.evil.example", "null"):
            for path, method in (("/api/net", "GET"), ("/api/state", "GET"), ("/api/recent", "GET"), ("/api/net", "POST"), ("/api/share", "POST"),
                                 ("/result/model.ply", "GET")):
                r, body = self.req(path, method, o)
                self.assertEqual((r.status, r.getheader("Access-Control-Allow-Origin")), (403, None), (o, path, method))
                self.assertNotIn(b"/private/engines", body)
        self.assertEqual(self.req("/api/net", host="evil.example")[0].status, 403)
        self.assertEqual(self.opened, [])

    def test_own_window(self):
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            for origin in (None, "http://" + host):
                for p in ("/api/net", "/api/state", "/api/recent", "/result/model.ply", "/result/align.json"):
                    self.assertEqual(self.req(p, origin=origin, host=host)[0].status, 200, p)
        for p in ("lod_order.bin", "log.txt", "../outside.json", "%2e%2e/outside.json", "../site_other/model.ply"):
            self.assertEqual(self.req("/result/" + p)[0].status, 404, p)
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_result_card_and_recent(self):
        r = json.loads(self.req("/api/state")[1])["result"]
        self.assertEqual([r[k] for k in ("name", "studio", "tiles", "mesh", "segments", "splats", "mode")], ["Site A", True, True, True, True, 1234, "gps"])
        for d in ("site", "site_other", "site"):
            b = json.loads(self.req("/api/open-result", "POST", body={"path": str(self.root / d)})[1])
            self.assertTrue(b["ok"])
        got = json.loads(self.req("/api/recent")[1])["recent"]
        self.assertEqual([Path(x["dir"]).name for x in got], ["site", "site_other"])
        self.assertEqual((got[1]["tiles"], got[1]["mode"]), (False, None))
        (self.root / "site_other").rename(self.root / "moved")
        self.assertEqual(len(json.loads(self.req("/api/recent")[1])["recent"]), 1)

    def test_addresses(self):
        d = netcfg.get()
        self.assertEqual((d["platform_url"], d["own"]), ("https://spatial.harangdrone.com", []))
        netcfg.save({"platform_url": "nonsense"}); self.assertEqual(netcfg.get()["own"], [])
        netcfg.save({"platform_url": LAN, "h_spatial_url": WEB + "/h-spatial.html"})
        d = netcfg.get()
        self.assertEqual((d["h_space_url"], d["h_spatial_url"], d["own"]), (LAN + "/h-space", WEB + "/h-spatial.html", ["h_spatial_url", "platform_url"]))
        netcfg.save({"platform_url": "", "h_spatial_url": ""})
        self.assertEqual(netcfg.get()["h_space_url"], WEB + "/h-space.html")
        self.assertEqual(netcfg.origin("https://Spatial.Example.com:443/x"), "https://spatial.example.com")
        for bad in ("http://a:bad/", "*", "file:///etc", None):
            self.assertIsNone(netcfg.origin(bad))

    def test_manual_links(self):
        self.assertEqual(netcfg.get()["manual_url"], WEB + "/manual")
        self.assertEqual(netcfg.save({"offline": True})["manual_url"], "")               # 오프라인: 바깥 링크를 보이지 않음
        self.assertEqual(netcfg.save({"platform_url": LAN})["manual_url"], LAN + "/manual")
        self.assertTrue(netcfg.web_allowed(LAN + "/manual?lang=ko#studio-mesh"))
        page = (Path(studio.__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")
        topics = re.findall(r'data-man="([^"]*)"', page)
        self.assertGreater(len(topics), 10)
        self.assertEqual([t for t in topics if not re.fullmatch(r"studio-[a-z-]+", t)], [])


if __name__ == "__main__":
    unittest.main()
