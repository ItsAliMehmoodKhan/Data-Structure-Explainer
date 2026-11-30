"""Local text to speech with Piper (no cloud). The voice is loaded once and reused."""
import urllib.request
import wave
from pathlib import Path

from . import config

VOICE_URL = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
             "en/en_US/lessac/medium/en_US-lessac-medium.onnx")
_voice = None                                    # module-level cache: loading takes ~1 s


def _ensure_voice_files() -> Path:
    """Download the voice model (.onnx + .onnx.json) into models/ the first time only."""
    path = config.PIPER_VOICE
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", ".json"):
        f = Path(str(path) + suffix)
        if not f.exists():
            urllib.request.urlretrieve(VOICE_URL + suffix, f)
    return path


def get_voice():
    global _voice
    if _voice is None:
        from piper import PiperVoice
        _voice = PiperVoice.load(str(_ensure_voice_files()))
    return _voice


def synthesize(text: str, out_wav: Path, pace: float = 1.0) -> float:
    """Speak `text` into a 16-bit mono wav; pace > 1 is slower. Returns duration in seconds."""
    from piper import SynthesisConfig
    voice = get_voice()
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        if text.strip():
            voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=pace))
        else:                                    # nothing to say: half a second of silence
            rate = voice.config.sample_rate
            wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(rate)
            wf.writeframes(b"\0\0" * (rate // 2))
    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / wf.getframerate()
