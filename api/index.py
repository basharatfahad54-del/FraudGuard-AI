"""Vercel Python Function entrypoint for FraudGuard AI.

Exposes the existing FastAPI application (including /api/* routes) as a single
ASGI app for Vercel's Python runtime. Model loading happens in the FastAPI
lifespan (once per cold start, reused while the instance is warm).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for path in (str(ROOT), str(BACKEND)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.main import app  # noqa: E402

# Compatibility: some Vercel Python runtimes look for `handler`.
handler = app
