"""HTTPS for downloads (engines, classification models) that also works in the packaged app.

A frozen macOS app has no OpenSSL certificate folder: python.org Python looks for its CA bundle inside its own
framework, which is not in the app, so every HTTPS download failed with CERTIFICATE_VERIFY_FAILED.
Verification is never turned off. The context trusts:
  - the platform defaults (Windows certificate store, SSL_CERT_FILE / SSL_CERT_DIR if set — e.g. a company proxy CA),
  - certifi's Mozilla bundle when it is bundled (it is in both builds),
  - on macOS, the system bundle /etc/ssl/cert.pem.
"""
from __future__ import annotations

import os
import ssl
import sys
import urllib.request

_CTX: ssl.SSLContext | None = None


def ssl_context() -> ssl.SSLContext:
    global _CTX
    if _CTX is None:
        ctx = ssl.create_default_context()
        try:
            import certifi
            ctx.load_verify_locations(cafile=certifi.where())
        except Exception:  # noqa: BLE001 — certifi missing or its file not bundled: keep the other sources
            pass
        if sys.platform == "darwin" and os.path.isfile("/etc/ssl/cert.pem"):
            try:
                ctx.load_verify_locations(cafile="/etc/ssl/cert.pem")
            except Exception:  # noqa: BLE001
                pass
        _CTX = ctx
    return _CTX


def urlopen(req, timeout: float = 60):
    """urllib.request.urlopen with the context above (certificate checks stay on)."""
    return urllib.request.urlopen(req, timeout=timeout, context=ssl_context())
