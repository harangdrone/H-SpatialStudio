"""Without an extension the program behaves exactly as before; with one, its hooks run and its errors stay contained.

Run: python -m unittest discover tests
"""
import importlib
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "recon")]

EXT = '''
NAME, VERSION = "test-ext", "1"
CALLS = []
def register(api):
    api.on_step_done(lambda job, key: CALLS.append(key))
    api.on_step_done(lambda job, key: 1 / 0)          # a broken hook must not stop the job
    api.route("POST", "/api/ext/echo", lambda b: {"echo": b})
    api.route("GET", "/api/ext/fail", lambda q: 1 / 0)
    api.add_state(lambda: {"ready": True})
'''


def fresh(path=None):
    os.environ.pop("HS_EXT_PATH", None)
    if path:
        os.environ["HS_EXT_PATH"] = str(path)
    for m in ("hs_ext", "extensions"):
        sys.modules.pop(m, None)
    if path is None:
        sys.path[:] = [p for p in sys.path if not Path(p, "hs_ext").exists()]
    import extensions
    return importlib.reload(extensions)


class Http:
    def __init__(self):
        import studio
        self.studio = importlib.reload(studio)
        self.srv, self.port = self.studio._serve(18960)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class NoExtension(unittest.TestCase):
    def test_nothing_changes(self):
        ext = fresh(None)
        self.assertFalse(ext.loaded())
        self.assertIsNone(ext.state())
        self.assertIsNone(ext.handle("POST", "/api/ext/echo", {}))
        ext.step_done(None, "train")                     # no-op
        h = Http()
        try:
            code, st = h.get("/api/state")
            self.assertEqual(code, 200)
            self.assertEqual(set(st), {"version", "lang", "engines", "presets", "steps", "job", "window", "resultDir"})
            self.assertEqual(h.get("/api/ext/fail")[0], 404)
            self.assertEqual(h.post("/api/ext/echo", {"a": 1})[0], 404)
        finally:
            h.close()


class WithExtension(unittest.TestCase):
    def test_hooks_routes_state(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "hs_ext").mkdir()
            (Path(d) / "hs_ext" / "__init__.py").write_text(EXT, encoding="utf-8")
            ext = fresh(d)
            self.assertTrue(ext.loaded())
            ext.step_done(None, "train")
            self.assertEqual(sys.modules["hs_ext"].CALLS, ["train"])
            h = Http()
            try:
                code, st = h.get("/api/state")
                self.assertEqual(st["ext"], {"info": {"name": "test-ext", "version": "1"}, "ready": True})
                self.assertEqual(h.post("/api/ext/echo", {"a": 1}), (200, {"echo": {"a": 1}}))
                self.assertEqual(h.get("/api/ext/fail")[0], 500)
                self.assertEqual(h.get("/api/state")[0], 200)    # still serving after a failed route
            finally:
                h.close()
            fresh(None)

    def test_broken_extension_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "hs_ext").mkdir()
            (Path(d) / "hs_ext" / "__init__.py").write_text("def register(api):\n    raise RuntimeError('boom')\n", encoding="utf-8")
            ext = fresh(d)
            self.assertFalse(ext.loaded())
            self.assertIsNone(ext.state())
            fresh(None)


if __name__ == "__main__":
    unittest.main()
