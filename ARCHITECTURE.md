# DSX — Data Structure Explainer: Architecture & Module Contracts

Learner types a topic ("how does a queue work", "show BFS on this graph: A-B, A-C, B-D")
and a level → the system plans a lesson, verifies it against real code, narrates it with a
local voice, renders it with Manim, and exports an MP4 ending with a quiz. The learner can then
revise ("slow down step 4", "explain it for a beginner") by typing or speaking; only the affected
scenes are re-rendered.

## Core principle
**The LLM never draws and never decides facts.** It drafts a structured plan and writes words.
Real data-structure code (`dsx/simulators.py`) is the source of truth. The verifier compares every
claimed state, result, and narration sentence against it and repairs what is wrong. Every LLM
call has a deterministic fallback, because the local model (`llama3.2:1b` on Ollama) is small.

## Stack (fixed — do not change)
| Concern | Choice |
|---|---|
| Python | 3.13, venv at `.venv` (`.venv/Scripts/python`) |
| LLM | Ollama, `llama3.2:1b`, via `dsx/llm.py` only (`chat`, `chat_json`, `available`) |
| Renderer | Manim Community (`manim`), Text/shape mobjects only — **no LaTeX** (`Tex`/`MathTex` forbidden; not installed) |
| TTS (local) | Piper (`piper-tts`), voice `models/en_US-lessac-medium.onnx` |
| STT (local) | `faster-whisper`, model `base.en`, CPU int8 |
| Video/audio mux | ffmpeg binary from `imageio_ffmpeg.get_ffmpeg_exe()` (no system ffmpeg) |
| UI | Gradio (`app.py`) |
| Tests | pytest; tests must pass **without Ollama running** (monkeypatch `dsx.llm.chat` / `chat_json`) |

Supported structures: `linked_list`, `stack`, `queue`, `bst` (tree), `bfs` (graph).
Levels: `beginner`, `intermediate`, `advanced`.

## Data flow
```
topic, level
  │
  ▼ planner.plan_lesson ──► LessonPlan (draft: ops + CLAIMED states/results; schema-validated)
  ▼ verifier.repair      ──► states/results replaced by simulator truth; illegal ops removed; report
  ▼ narration.write_narration ─► intro/step/summary narration (LLM, checked by verifier.check_narration,
  │                              template fallback if it fails twice)
  ▼ quiz.make_quiz       ──► 3 questions, answers computed by simulators (verified=True)
  ▼ pipeline.build_video (per scene, cached by content hash):
  │     tts.synthesize(narration) → wav, duration d
  │     renderer.render_scene(plan, scene_id, d + hold) → silent mp4
  │     mux → scene mp4;  concat all scenes → lesson.mp4 (≥ 30 s enforced)
  ▼ app.py shows video, verification report, interactive quiz, plan JSON, revision history
revision: text or mic (stt.transcribe) → revision.apply_revision → new plan version +
          changed scene ids → pipeline rebuilds; unchanged scenes are cache hits.
```
Scene ids, in video order: `intro`, `step-1` … `step-N`, `summary`, `quiz-1` … `quiz-3`
(`LessonPlan.scene_ids()`). "step 4" in a revision = `Step.index == 4`.

## Shared files (owned by the architect — do NOT edit; report needed changes instead)
`dsx/config.py`, `dsx/schema.py`, `dsx/llm.py`, `dsx/simulators.py`, `dsx/examples.py`,
`dsx/pipeline.py`, `app.py`, `requirements.txt`, `README.md`, this file.
Exception: the **verifier** engineer may fix bugs in `dsx/simulators.py` and must report each fix.

`dsx/examples.py` gives ready fixtures: `example_plan(structure, level, seed)` returns a plan whose
states/results are already true (narration empty). Use it in tests and during development.

## Module contracts

### 1. Lesson planner — `dsx/planner.py`
- `class UnsupportedTopic(ValueError)` — message lists supported topics.
- `detect_structure(topic: str) -> Structure` — keyword rules first, LLM fallback, else raise.
- `extract_data(topic: str, structure) -> tuple[dict, list[tuple[str, list]]] | None` —
  learner-supplied values/graph from the text ("insert 5, 3, 8", "edges A-B, B-C start A"); regex first.
- `validate_plan(plan_dict: dict) -> list[str]` — schema + legality: ops in `ALLOWED_OPS`, arg arity,
  `MIN_STEPS..MAX_STEPS`, indexes 1..N, bfs graph well-formed. Empty list = valid.
- `plan_lesson(topic: str, level: Level, seed: int | None = None) -> LessonPlan` — LLM drafts title,
  ops and claimed states/results (JSON). Validated before anything else; on failure retry, then fall back
  to `extract_data` or `examples.default_scenario` + `examples.true_plan`. Narration may be empty.

### 2. Animation renderer — `dsx/renderer.py`
- `render_scene(plan: LessonPlan, scene_id: str, duration: float, out_path: Path) -> Path` —
  silent MP4 of ≈`duration` seconds, 1280×720 @30fps (`config.MANIM_QUALITY`).
  - `intro`: title + level + empty/initial structure. `summary`: final state + 2-3 key-point text lines.
  - `step-k`: draw previous state (step k-1's `state`, or `simulators.initial_state` for k=1),
    animate the op (≈1.5 s; e.g. push slides in, dequeue leaves front, BST search highlights
    `simulators.bst_path`, BFS colours current/queued/visited) → hold the new state for the rest.
    Show caption "Step k: push(42)" on screen. Draw only from plan data — never from narration.
  - `quiz-i`: question + lettered options; correct option highlighted for the last 35 % of duration.
- Must run Manim programmatically (`tempconfig`) and work on Windows.

### 3. Step verifier — `dsx/verifier.py` (+ tests for `dsx/simulators.py`)
- `verify_plan(plan: LessonPlan) -> VerificationReport` — replays ops in the simulators; per step
  compares claimed `state` and `result` with truth; checks non-empty narration via `check_narration`;
  plan-level issues for illegal ops (`OpError`).
- `check_narration(plan: LessonPlan, step: Step) -> list[str]` — rule-based, no LLM:
  op's key value must be mentioned (pushed/popped/searched value, BFS current node); every number
  in the text must be a value in args/state/result, the structure size, or the step index;
  claims like "top is X", "front is X", "head is X", "root is X", "rear/tail is X" must match truth;
  `search`: "found"/"not found" must match the result.
- `repair(plan: LessonPlan) -> tuple[LessonPlan, VerificationReport]` — returns a NEW plan where wrong
  states/results are replaced by truth, illegal ops dropped (indexes renumbered), narration that fails
  the check is blanked (`""`) so the narration module rewrites it; `report.repaired` counts fixes.
  After `repair`, `verify_plan` on the result must be `ok`.

### 4. Narration & voice — `dsx/narration.py`, `dsx/tts.py`
- `template_step(plan, step) -> str` — deterministic, always-correct narration per op and level
  (beginner: analogy + simple words; advanced: mention time complexity, e.g. push O(1)).
- `narrate_step(plan, step) -> str` — LLM writes 2–3 sentences given the TRUE previous state, op,
  result, new state and level; accepted only if `verifier.check_narration` returns no issues
  (max 2 tries), else `template_step`.
- `write_narration(plan) -> LessonPlan` — fills `intro`, every empty step narration, and `summary`.
- `tts.synthesize(text: str, out_wav: Path, pace: float = 1.0) -> float` — local Piper; `pace` maps to
  `length_scale`; returns duration in seconds. Voice file downloaded once into `models/`.

### 5. Quiz generator — `dsx/quiz.py`
- `make_quiz(plan: LessonPlan, n: int = 3) -> list[QuizQuestion]` — question types computed from the
  simulators (final state, result of a step, BFS order, inorder, what happens on pop/dequeue…);
  distractors plausible and distinct from the answer; LLM may only rephrase the question stem.
- `verify_question(plan, q) -> bool` — recompute the answer independently; `verified=True` only if correct.
- `quiz_narration(q: QuizQuestion, number: int) -> str` — reads the question and options, pauses
  ("think about it"), then gives the answer and the reason.

### 6. Revision control — `dsx/revision.py`, `dsx/stt.py`
- `class Edit(BaseModel)`: `action: Literal["slow_down","speed_up","re_explain","set_level"]`,
  `step: int | None`, `level: Level | None`.
- `parse_revision(text: str, plan: LessonPlan) -> list[Edit]` — regex first ("slow down step 4",
  "speed up step 2", "explain step 3 again", "explain it for a beginner", "make step 5 advanced"),
  LLM JSON fallback; validate the step exists; raise `ValueError` with a helpful message if not understood.
- `apply_revision(plan: LessonPlan, text: str) -> tuple[LessonPlan, list[str], str]` — returns the new plan
  (`version+1`, `history` appended), the scene ids that changed, and a message for the UI.
  slow_down: `pace *= 1.4`; speed_up: `pace /= 1.4`; re_explain: new narration via
  `narration.narrate_step`; set_level with a step: that step only; without a step: `plan.level` changes and
  intro, every step, and summary are re-narrated. Plan versions are never mutated in place.
- `stt.transcribe(audio_path: str) -> str` — faster-whisper `base.en`, CPU int8, model loaded once.

## Engineering rules (course requirement: minimal code you can explain)
- Smallest code that meets the contract. No extra frameworks, no classes where functions do.
- Short docstrings explaining *why*. Every module needs pytest tests in `tests/test_<module>.py`.
- Only edit the files you own. Run tests with `.venv/Scripts/python -m pytest tests -q`.
