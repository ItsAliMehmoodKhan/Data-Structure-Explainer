"""Glue: plan -> verify -> narrate -> quiz -> (TTS + render + mux per scene) -> concat.

Scene clips are cached by a hash of everything that affects them, so after a revision only
the changed scenes are re-rendered; the rest are reused from disk.
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg

from . import config, narration, planner, quiz, renderer, simulators, tts, verifier
from .schema import LessonPlan, VerificationReport

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
HOLD = 0.8          # seconds of picture after the narration ends
QUIZ_THINK = 3.0    # extra seconds on quiz scenes so the learner can think


def create_plan(topic: str, level: str, log=print) -> tuple[LessonPlan, VerificationReport, dict]:
    """Planner draft -> verifier repair -> narration -> quiz. Returns plan, repair report, timings."""
    t = {}
    s = time.perf_counter()
    draft = planner.plan_lesson(topic, level)
    t["plan"] = time.perf_counter() - s
    log(f"Planned {len(draft.steps)} steps for '{draft.structure}'")

    s = time.perf_counter()
    plan, report = verifier.repair(draft)
    t["verify"] = time.perf_counter() - s
    log(f"Verifier: {report.summary()}")

    s = time.perf_counter()
    plan = narration.write_narration(plan)
    plan.quiz = quiz.make_quiz(plan)
    t["narrate+quiz"] = time.perf_counter() - s

    final = verifier.verify_plan(plan)          # nothing is rendered unless the whole plan is true
    if not final.ok or not all(q.verified for q in plan.quiz):
        raise RuntimeError(f"Plan failed final verification: {final.model_dump()}")
    return plan, report, t


def _scene_text(plan: LessonPlan, sid: str) -> tuple[str, float]:
    if sid == "intro":
        return plan.intro, 1.0
    if sid == "summary":
        return plan.summary, 1.0
    if sid.startswith("step-"):
        st = plan.step(int(sid[5:]))
        return st.narration, st.pace
    i = int(sid[5:])
    return quiz.quiz_narration(plan.quiz[i - 1], i), 1.0


def _scene_key(plan: LessonPlan, sid: str, text: str, pace: float) -> str:
    """Hash of everything the scene's picture and sound depend on."""
    if sid.startswith("step-"):
        k = int(sid[5:])
        prev = (plan.step(k - 1).state if k > 1
                else simulators.initial_state(plan.structure, plan.initial))
        data = [plan.step(k).model_dump(), prev]
    elif sid.startswith("quiz-"):
        data = plan.quiz[int(sid[5:]) - 1].model_dump()
    else:
        data = [plan.title, plan.level, plan.initial, plan.steps[-1].state]
    blob = json.dumps([sid, plan.structure, text, pace, data], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _ffmpeg(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


def build_video(plan: LessonPlan, lesson_dir: Path, log=print) -> tuple[Path, list[str], dict]:
    """Render (or reuse) every scene and concatenate. Returns video path, re-rendered ids, timings."""
    cache = lesson_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    t = {"tts": 0.0, "render": 0.0}

    # pass 1: voice for every scene (cheap) so total length is known before rendering
    scenes = []
    for sid in plan.scene_ids():
        text, pace = _scene_text(plan, sid)
        key = _scene_key(plan, sid, text, pace)
        wav = cache / f"{key}.wav"
        s = time.perf_counter()
        secs = tts.synthesize(text, wav, pace) if not wav.exists() else _wav_secs(wav)
        t["tts"] += time.perf_counter() - s
        dur = secs + HOLD * pace + (QUIZ_THINK if sid.startswith("quiz-") else 0)
        scenes.append([sid, key, wav, dur])

    total = sum(sc[3] for sc in scenes)
    if total < config.MIN_VIDEO_SECONDS:                 # spec: every video >= 30 s
        scenes[-1][3] += config.MIN_VIDEO_SECONDS - total + 0.5

    # pass 2: picture + mux, only for scenes not already cached
    rendered, clips = [], []
    for sid, key, wav, dur in scenes:
        clip = cache / f"{key}_{dur:.2f}.mp4"
        if not clip.exists():
            log(f"Rendering {sid} ({dur:.1f}s)")
            s = time.perf_counter()
            silent = renderer.render_scene(plan, sid, dur, cache / f"{key}_silent.mp4")
            _ffmpeg("-i", str(silent), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-ar", "44100",
                    "-af", "apad", "-t", f"{dur:.3f}", str(clip))
            t["render"] += time.perf_counter() - s
            rendered.append(sid)
        clips.append(clip)

    listing = lesson_dir / f"concat_v{plan.version}.txt"
    listing.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips))
    out = lesson_dir / f"lesson_v{plan.version}.mp4"
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out))
    (lesson_dir / f"plan_v{plan.version}.json").write_text(plan.model_dump_json(indent=2))
    t["video_seconds"] = imageio_ffmpeg.count_frames_and_secs(str(out))[1]
    return out, rendered, t


def _wav_secs(path: Path) -> float:
    import wave
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def new_lesson_dir(plan: LessonPlan) -> Path:
    d = config.OUTPUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{plan.structure}"
    d.mkdir(parents=True, exist_ok=True)
    return d
