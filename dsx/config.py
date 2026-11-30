"""Central settings. Override with environment variables where noted."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"          # generated lessons (one folder per lesson)
MODELS_DIR = ROOT / "models"          # local TTS voice files

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("DSX_MODEL", "llama3.2:1b")

PIPER_VOICE = MODELS_DIR / "en_US-lessac-medium.onnx"
WHISPER_MODEL = os.getenv("DSX_WHISPER", "base.en")

MANIM_QUALITY = os.getenv("DSX_QUALITY", "medium_quality")  # 720p30
MIN_VIDEO_SECONDS = 30
MIN_STEPS, MAX_STEPS = 4, 10
