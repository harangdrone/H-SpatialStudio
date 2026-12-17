"""Optional extensions.

This program ships with no extension. When none is installed, nothing here changes how it behaves:
no extra steps, routes or state fields.

An extension is a Python package named ``hs_ext`` that can be imported (bundled into a build, or found in the
folder named by the HS_EXT_PATH environment variable). It must define ``register(api)``; ``api`` is an ``Api``.
An extension that fails to load or raises is logged and ignored, so the program keeps working without it.
"""
from __future__ import annotations

import importlib
import os
import sys
import traceback

NAME = "hs_ext"


class Api:
    """What an extension may add."""

    def __init__(self):
        self.step_hooks = []      # fn(job, key) after a pipeline step ends
        self.routes = {}          # ("GET"|"POST", path) -> fn(payload) -> (obj, status)
        self.state_fns = []       # fn() -> dict, merged into /api/state under "ext"
        self.info = {}            # name, version shown in the state

    def on_step_done(self, fn):
        self.step_hooks.append(fn)

    def route(self, method: str, path: str, fn):
        if not path.startswith("/api/ext/"):
            raise ValueError("extension routes must start with /api/ext/")
        self.routes[(method.upper(), path)] = fn

    def add_state(self, fn):
        self.state_fns.append(fn)


_API: Api | None = None
_TRIED = False


def _log(msg: str):
    print("[extension]", msg, flush=True)


def load() -> Api | None:
    """Load the extension once. Returns None when there is none (the normal case)."""
    global _API, _TRIED
    if _TRIED:
        return _API
    _TRIED = True
    extra = os.environ.get("HS_EXT_PATH")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        mod = importlib.import_module(NAME)
    except ModuleNotFoundError as e:
        if e.name == NAME:
            return None
        _log("failed to load: " + repr(e))
        return None
    except Exception as e:  # noqa: BLE001
        _log("failed to load: " + repr(e))
        return None
    api = Api()
    try:
        mod.register(api)
    except Exception:  # noqa: BLE001
        _log("register() failed:\n" + traceback.format_exc())
        return None
    api.info = {"name": getattr(mod, "NAME", NAME), "version": getattr(mod, "VERSION", "")}
    _API = api
    _log(f"loaded {api.info['name']} {api.info['version']}".rstrip())
    return api


def loaded() -> bool:
    return load() is not None


def step_done(job, key: str):
    api = load()
    if not api:
        return
    for fn in api.step_hooks:
        try:
            fn(job, key)
        except Exception:  # noqa: BLE001
            _log(f"step hook failed after {key}:\n" + traceback.format_exc())


def handle(method: str, path: str, payload):
    """(obj, status) for an extension route, or None when it is not one."""
    api = load()
    if not api:
        return None
    fn = api.routes.get((method.upper(), path))
    if not fn:
        return None
    try:
        r = fn(payload)
        return r if isinstance(r, tuple) else (r, 200)
    except Exception as e:  # noqa: BLE001
        _log(f"route {path} failed:\n" + traceback.format_exc())
        return ({"error": str(e)}, 500)


def state() -> dict | None:
    """Extra state for /api/state, or None when no extension is loaded (the key is then left out)."""
    api = load()
    if not api:
        return None
    out = {"info": api.info}
    for fn in api.state_fns:
        try:
            out.update(fn() or {})
        except Exception:  # noqa: BLE001
            _log("state hook failed:\n" + traceback.format_exc())
    return out
