"""Speak a revision with Piper, transcribe it with faster-whisper, parse it. Slow: loads two models."""
import time

import pytest

from dsx import examples, llm
from dsx.revision import Edit, parse_revision

pytest.importorskip("faster_whisper", reason="faster-whisper not installed")
tts = pytest.importorskip("dsx.tts", reason="dsx/tts.py (Piper) not written yet: no way to make speech")


@pytest.mark.slow
def test_spoken_revision_round_trip(tmp_path, monkeypatch):
    from dsx import stt

    wav = tmp_path / "say.wav"
    tts.synthesize("Slow down step four.", wav)
    start = time.perf_counter()
    text = stt.transcribe(str(wav))
    print(f"transcribed {text!r} in {time.perf_counter() - start:.2f}s (incl. first model load)")

    low = text.lower()
    assert "slow" in low and "step" in low and ("four" in low or "4" in low)
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"edits": []})  # must be understood by regex
    assert parse_revision(text, examples.example_plan("stack")) == [Edit(action="slow_down", step=4)]


@pytest.mark.slow
def test_silence_gives_empty_text(tmp_path):
    import wave
    from dsx import stt

    wav = tmp_path / "silence.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000)
    assert stt.transcribe(str(wav)) == ""
