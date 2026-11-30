"""Local speech-to-text for spoken revisions (faster-whisper, CPU, int8: no cloud, low RAM)."""
import subprocess

import imageio_ffmpeg
import numpy as np

from . import config

_model = None          # loaded once: loading takes seconds, transcribing a short clip is fast

# A short hint biases Whisper toward our vocabulary ("step four", not "stuff for").
HINT = "Slow down step four. Speed up step two. Explain step three again for a beginner."


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel   # lazy: importing it is slow and the UI may never need it
        _model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
    return _model


def _load_audio(path: str) -> np.ndarray:
    """Any recording -> 16 kHz mono float32, via the bundled ffmpeg.
    (faster-whisper's own PyAV decoder breaks with PyAV 19: open() lost 'metadata_errors'.)"""
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(path),
                          "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def transcribe(audio_path: str) -> str:
    """Return the spoken text; VAD drops silence so an empty recording gives ''.
    Greedy decoding (beam_size=1): same text as beam 5 on our phrases, about twice as fast on CPU."""
    segments, _ = _get_model().transcribe(_load_audio(audio_path), beam_size=1, vad_filter=True,
                                          initial_prompt=HINT)
    return " ".join(s.text.strip() for s in segments).strip()
