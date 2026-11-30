"""TTS test: real local Piper synthesis (skipped if piper-tts is not installed)."""
import wave

import pytest

pytest.importorskip("piper")
from dsx import tts  # noqa: E402


def test_synthesize_writes_wav_and_pace_slows_it(tmp_path):
    text = "We push 42 onto the stack. The new top is 42."
    normal = tts.synthesize(text, tmp_path / "a.wav", pace=1.0)
    slow = tts.synthesize(text, tmp_path / "b.wav", pace=1.5)
    assert 1.0 < normal < 10.0
    assert slow > normal * 1.15                  # silences do not stretch, so not a full 1.5x
    with wave.open(str(tmp_path / "a.wav"), "rb") as wf:
        assert wf.getsampwidth() == 2 and wf.getnchannels() == 1


def test_empty_text_gives_short_silence(tmp_path):
    assert tts.synthesize("  ", tmp_path / "s.wav") == pytest.approx(0.5, abs=0.01)
