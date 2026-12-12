"""Vision-language model clients for wound outlining.

ask_ollama  local Gemma through Ollama (default; images never leave the machine)
ask_gemini  Google Gemini API (needs GEMINI_API_KEY; sends the image to Google)

Both take an image path or a BGR numpy frame and return the JSON described in
derma.wounds.prompts.WOUND_PROMPT.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import requests

from .prompts import WOUND_PROMPT

OLLAMA_MODEL = os.environ.get("DERMA_OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_URL = os.environ.get("DERMA_OLLAMA_URL", "http://localhost:11434/api/chat")
GEMINI_MODEL = os.environ.get("DERMA_GEMINI_MODEL", "gemini-3.8-flash")


class ModelError(RuntimeError):
    pass


def _encode(image) -> tuple[str, str]:
    """Return (base64 data, mime type) for a path or a BGR frame."""
    if isinstance(image, np.ndarray):
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Could not encode frame")
        return base64.standard_b64encode(buf.tobytes()).decode(), "image/jpeg"
    path = Path(image)
    mime = {".png": "image/png", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
    return base64.standard_b64encode(path.read_bytes()).decode(), mime


def _parse_json(text: str) -> dict:
    return json.loads(re.sub(r"```json|```", "", text).strip())


def ask_ollama(image, prompt: str = WOUND_PROMPT, timeout: float = 600) -> dict:
    data, _ = _encode(image)
    payload = {"model": OLLAMA_MODEL, "stream": False, "format": "json", "options": {"temperature": 0},
               "messages": [{"role": "user", "content": prompt, "images": [data]}]}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    except requests.ConnectionError as e:
        raise ModelError("Ollama is not running. Open the Ollama app, or run: ollama serve") from e
    if resp.status_code != 200:
        raise ModelError(f"Ollama error {resp.status_code}: {resp.text[:500]}")
    return _parse_json(resp.json()["message"]["content"])


def ask_gemini(image, prompt: str = WOUND_PROMPT, timeout: float = 120) -> dict:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ModelError("Set your key first: export GEMINI_API_KEY='your-key'")
    data, mime = _encode(image)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {"contents": [{"parts": [{"inline_data": {"mime_type": mime, "data": data}}, {"text": prompt}]}],
               "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    resp = requests.post(url, headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                         json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise ModelError(f"Gemini error {resp.status_code}: {resp.text[:500]}")
    parts = resp.json()["candidates"][0]["content"]["parts"]
    return _parse_json("".join(p.get("text", "") for p in parts))


BACKENDS = {"ollama": ask_ollama, "gemini": ask_gemini}
