"""
Language switch for messages shown to the user (English / Korean).

The language comes from the HD_LANG environment variable ("en" or "ko").
H-Spatial Studio sets it at start-up from `lang.txt` next to the program (written by build.py --lang),
so the same code builds an English and a Korean edition. Without either, English is used.
"""
from __future__ import annotations

import os


def lang() -> str:
    return "ko" if os.environ.get("HD_LANG", "en").lower().startswith("ko") else "en"


def tr(ko: str, en: str) -> str:
    """Pick the message for the current language (Korean first, English second)."""
    return ko if lang() == "ko" else en
