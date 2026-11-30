# DSX: Data Structure Explainer

**Ali Mehmood Khan, 22I-2547 (individual)**

**Project choice:** Project 1, *Data Structure Explainer*. The learner types a topic and a level, for example
"how does a stack work" at beginner level. DSX plans a lesson, checks every step against real
data-structure code, narrates it with a local voice, animates it with Manim, and exports an MP4 that ends
with a quiz. The learner can then revise the video by typing or speaking ("slow down step 2"). Only the
scenes that changed are rendered again.

The full report is in [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)). The prompts used to build the
project are in [docs/PROMPTS.md](docs/PROMPTS.md).

## Models, APIs and what runs locally

**Everything runs locally. No cloud API is called.** The network is used only once, to download the models.

| Part | Model / library | Where it runs |
|---|---|---|
| LLM (plan drafts, optional rephrasing, revision fallback) | `llama3.2:1b` through Ollama (`http://localhost:11434`) | Local (Ollama server on the laptop) |
| Text to speech | Piper (`piper-tts` 1.8.0), voice `en_US-lessac-medium` | Local, CPU |
| Speech to text (spoken revisions) | `faster-whisper` 1.2.1, model `base.en`, CPU int8 | Local, CPU |
| Animation | Manim Community 0.22.1 (Text and shapes, no LaTeX), 1280x720 at 30 fps | Local |
| Audio/video mux and concat | ffmpeg binary from `imageio-ffmpeg` (no system install) | Local |
| UI | Gradio 6.32 (analytics turned off in `app.py`) | Local, `http://127.0.0.1:7860` |
| Ground truth | `dsx/simulators.py` (plain Python) | Local |

## Architecture

![DSX architecture](docs/architecture.png)

The core rule is that **the LLM never draws and never decides facts**. The small local model drafts a
structured plan (`LessonPlan`, a pydantic schema) and may write words. Real data-structure code
(`dsx/simulators.py`) is the source of truth:

1. **Lesson planner** (`dsx/planner.py`): finds the structure with keyword rules (and an explicit list of
   topics we do not teach), extracts learner data with regex ("insert 50, 30, 70", "A-B, A-C"), and asks the
   LLM for a JSON draft. If the draft is invalid or Ollama is slow or down, it builds the plan from the
   simulators instead.
2. **Step verifier** (`dsx/verifier.py`): replays every operation in the simulators, compares each claimed
   state and result with the truth, and repairs the plan (writes in the truth, drops illegal operations,
   blanks narration that makes false claims).
3. **Narration and voice** (`dsx/narration.py`, `dsx/tts.py`): deterministic templates per structure,
   operation and level. An LLM rephrase is opt-in and kept only if it passes the verifier's narration
   check. Piper speaks each scene.
4. **Quiz generator** (`dsx/quiz.py`): three multiple-choice questions whose answers are computed from the
   simulators, then checked again by an independent replay.
5. **Animation renderer** (`dsx/renderer.py`) and **pipeline** (`dsx/pipeline.py`): for each scene, TTS, then
   a Manim render drawn only from plan data, then an ffmpeg mux. Clips are cached by a content hash and
   concatenated into `lesson_vN.mp4`.
6. **Revision control** (`dsx/revision.py`, `dsx/stt.py`): typed text or microphone audio (faster-whisper)
   becomes edits (regex first, LLM fallback). Each revision creates a new plan version, and only scenes
   whose hash changed are rendered again.

The detailed design and module contracts are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup (Windows)

1. Install [Ollama](https://ollama.com/download), then pull the model:
   ```powershell
   ollama pull llama3.2:1b
   ```
2. Create the virtual environment (Python 3.13) and install the dependencies:
   ```powershell
   py -3.13 -m venv .venv
   ```
   ```powershell
   .venv\Scripts\pip install -r requirements.txt
   ```
3. Start the app and open http://127.0.0.1:7860:
   ```powershell
   .venv\Scripts\python app.py
   ```

On first use, the Piper voice (`en_US-lessac-medium.onnx` and `.onnx.json`, from the `rhasspy/piper-voices`
Hugging Face repository) is downloaded into `models/`. The Whisper `base.en` model is downloaded by
faster-whisper into the Hugging Face cache the first time you record a revision. After that, no network is
needed. If Ollama is not running, the app still works: it warns you and uses simulator-built plans and
template narration.

## Usage

Type a topic, pick a level (beginner, intermediate or advanced), and press **Generate lesson**. Examples:

- `how does a queue work`
- `explain stacks with push and pop`
- `insert 50, 30, 70, 20, 40 into a binary search tree`
- `show BFS on this graph: A-B, A-C, B-D, C-E, D-F starting at A`
- `how do linked lists work`

The page shows the video, the verifier report ("7 steps checked, 0 mismatches, ..."), timings, the quiz
(answer it and press **Check answers**), the scene plan as JSON, and the revision history.

To revise, type or record a request and press **Apply revision**:

- `slow down step 2`, `speed up step 3`, `slow down the last step`
- `explain step 2 again`
- `explain it for a beginner` (whole lesson), `make step 5 advanced` (one step)
- several at once: `slow down step 2 and explain step 3 for a beginner`

**Supported topics:** linked list, stack, queue, binary search tree (BST), and breadth-first search (BFS) on
a graph. Other topics (heap, priority queue, hash table, trie, AVL tree, DFS, Dijkstra, sorting, and so on) are
**refused with a clear message**, not guessed. For example, "what is a heap" answers *"Sorry, I can't explain
'heap' ... yet. I can teach: linked list, stack, queue, binary search tree, or BFS on a graph."*

## Configuration

Environment variables (see `dsx/config.py`, `dsx/narration.py`, `dsx/quiz.py`):

| Variable | Default | Effect |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `DSX_MODEL` | `llama3.2:1b` | Ollama model name |
| `DSX_WHISPER` | `base.en` | faster-whisper model for spoken revisions |
| `DSX_QUALITY` | `medium_quality` | Manim quality preset (720p30) |
| `DSX_LLM_NARRATION` | `0` | `1` lets the LLM rephrase narration and quiz stems (still checked); `0` uses templates only |

## Tests

```powershell
.venv\Scripts\python -m pytest tests -q
```

196 tests pass (about 33 s). They do not need Ollama: LLM calls are monkeypatched. The renderer, TTS and STT
tests render and speak for real.

## Repository layout

```
app.py              Gradio UI
dsx/
  schema.py         LessonPlan, Step, QuizQuestion, VerificationReport (the shared contract)
  simulators.py     real linked list, stack, queue, BST and BFS code (ground truth)
  planner.py        lesson planner
  verifier.py       step verifier and repair
  narration.py      narration templates and checked LLM rephrasing
  tts.py            Piper text to speech
  quiz.py           quiz generator and verifier
  renderer.py       Manim scenes
  revision.py       revision parser and plan versions
  stt.py            faster-whisper speech to text
  pipeline.py       plan -> verify -> narrate -> quiz -> per-scene TTS/render/mux -> concat, with cache
  llm.py            minimal Ollama client
  examples.py       default scenarios and fixtures
  config.py         settings and environment variables
tests/              pytest suite, one file per module
docs/               REPORT.md / REPORT.pdf, architecture.svg / .png, PROMPTS.md, build_pdf.py
models/             Piper voice (downloaded on first use)
output/             generated lessons: one folder per lesson with cache/, lesson_vN.mp4, plan_vN.json
```
