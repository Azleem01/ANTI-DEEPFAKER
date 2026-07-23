"""
server.py
Single-process host for AntiDeepfaker:

  /       →  the branded landing page (web/)
  /app    →  the Gradio protection app (mounted in-process)

Run:  python server.py
Then open http://localhost:7860/

Deploys as one target (e.g. a GPU box or Hugging Face Space). The landing page
embeds the app via an <iframe src="/app">, so both live at the same origin.
"""

from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import build_ui

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="AntiDeepfaker")

# Mount the Gradio Blocks at /app (registered before the catch-all static mount).
demo = build_ui()
app = gr.mount_gradio_app(app, demo, path="/app")

# Serve the landing page and its assets at the root.
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
