"""
Hugging Face Gradio Space entrypoint for FraudGuard AI FastAPI backend.

This lets the project run on a FREE Hugging Face Gradio Space (CPU basic)
while exposing the existing FastAPI endpoints used by the Vercel frontend:
  /api/health, /api/model-info, /api/predict, /api/predict/batch, /api/metrics, etc.

The FastAPI app is mounted under the same server.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr
import uvicorn

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.main import app as fastapi_app  # noqa: E402

with gr.Blocks(title="FraudGuard AI API") as demo:
    gr.Markdown(
        """
# FraudGuard AI — Backend API (Free Space)

This Space hosts the **FastAPI backend** used by the FraudGuard AI frontend.

**Endpoints**
- `GET /api/health`
- `GET /api/model-info`
- `GET /api/metrics`
- `GET /api/feature-importance`
- `POST /api/predict`
- `POST /api/predict/batch`
- Docs: `/docs`

Set Space variable `CORS_ORIGINS` to your Vercel frontend URL.
        """.strip()
    )

# Mount FastAPI on the same server. Gradio UI is available at /ui.
app = gr.mount_gradio_app(fastapi_app, demo, path="/ui")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
