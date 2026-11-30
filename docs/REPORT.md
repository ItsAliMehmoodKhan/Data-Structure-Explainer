<div class="title-page" markdown="1">

# DSX: Data Structure Explainer

## A verified, locally generated video tutor for data structures

**Course project report: Natural Language Processing, Project 1 ("Data Structure Explainer")**

**Author:** Ali Mehmood Khan  
**Registration number:** 22I-2547  
**Submission:** individual  
**Date:** 30 November 2026

**Models:** llama3.2:1b (Ollama), Piper en_US-lessac-medium, faster-whisper base.en. **Everything runs locally.**

</div>

## 1. Introduction

Students learn data structures best when they can *see* an operation happen: a value being pushed onto a
stack, a node being linked into a list, a breadth-first search spreading through a graph. Making such
animations by hand takes hours per topic. DSX (Data Structure Explainer) generates them from a short
request in plain English. The learner types a topic and a level, for example "insert 50, 30, 70, 20, 40 into a
binary search tree" at beginner level, and receives a narrated MP4 lesson that ends with a short quiz. The
learner can then revise the video in natural language, typed or spoken: "slow down step 2", "explain step 3
again", "explain it for a beginner". Only the parts of the video that changed are generated again.

The central difficulty is **correctness**. A language model can write fluent explanations, but it can also
state that the top of a stack is 5 when it is 9. In an educational tool, a confident wrong explanation does
more damage than no explanation. DSX is therefore built around one rule: **the language model never draws
and never decides facts.** Real data-structure code computes every state, result and quiz answer, and a
verifier checks every claim the model makes before anything is rendered.

The whole system runs on a student laptop (Intel i5-13420H, 8 GB RAM, RTX 3050 6 GB) with no cloud service:
a 1-billion-parameter model (llama3.2:1b) served by Ollama, Piper for speech, faster-whisper for speech
recognition, Manim for animation, and ffmpeg for video assembly, behind a Gradio web interface.

## 2. System overview

![DSX architecture: every component runs locally](architecture.png)

A lesson is described by one shared data structure, the **LessonPlan** (`dsx/schema.py`, a pydantic model).
It holds the topic, the structure (`linked_list`, `stack`, `queue`, `bst` or `bfs`), the level, optional
initial data, and a list of **steps**. Each step has an operation (`push`, `dequeue`, `insert`, `visit`, ...),
its arguments, the state *after* the operation, the result (a popped value, `true`/`false` for a search),
the narration, an optional per-step level, and a pace. The plan also holds intro and summary narration,
the quiz, a version number and a revision history. Every module reads and writes this one object, and the
renderer draws only from it.

The flow (`dsx/pipeline.py`) is:

1. **Plan**: the planner turns the topic into a draft plan. The LLM's states and results are *claims*.
2. **Verify and repair**: the verifier replays the operations in the simulators and replaces wrong claims
   with the truth.
3. **Narrate and quiz**: narration is written for the intro, each step and the summary; three quiz questions
   are generated with computed answers.
4. **Final check**: `verify_plan` runs again on the complete plan, and every quiz question must be verified.
   If anything fails, nothing is rendered.
5. **Build the video**: for each scene (intro, step-1 ... step-N, summary, quiz-1 ... quiz-3), Piper speaks
   the narration, Manim renders a silent clip of the same length, and ffmpeg muxes them. Clips are cached
   by a content hash. All clips are concatenated into `lesson_vN.mp4` (at least 30 s).
6. **Revise**: a typed or spoken request becomes edits on a new plan version; unchanged scenes keep their
   hash and are reused.

## 3. Core modules

### 3.1 Lesson planner (`dsx/planner.py`)

**Purpose.** Turn free text into a valid draft `LessonPlan` of 4 to 10 steps.

**How it works.** `detect_structure` first removes topics DSX does not teach (heap, priority queue, hash
table, trie, AVL and red-black trees, B-trees, DFS, Dijkstra, sorting, arrays, deques, union-find, dynamic
programming, recursion, ...), then applies *strong* keywords ("bfs", "breadth", "binary search tree",
"linked", "stack", "push", "queue", "fifo") and, only if no other topic was named, *weak* keywords
("graph", "tree", "node"). If a recognised but unsupported topic was named, it raises `UnsupportedTopic`.
Only when no keyword matches is the LLM asked, and its answer must be one of the five names or "none".
`extract_data` uses regular expressions to take the learner's own data: numbers ("push 3, 7, 9") or graph
edges in several notations ("A-B", "A->B", "(A,B)", "starting at A"). For learner data, the sequence of
operations is fixed by code (for example, BFS visits come from `simulators.bfs_order`). The LLM is then asked
for a JSON draft: title, operations (if not fixed) and the claimed state and result after each step. The
prompt is short and contains a two-step example plan, because a 1B model follows examples better than
instructions. `validate_plan` checks schema, allowed operations, argument count, step count and indexes,
graph well-formedness, and replays the operations to catch illegal ones such as `pop` on an empty stack.

**Key design decisions.** (a) Keyword rules before the LLM, because they are instant, predictable and
testable. (b) An explicit list of unsupported topics: integration testing found that "what is a heap" was
mapped to a *stack* lesson by the LLM fallback, so other data-structure topics are now refused before the
LLM is asked. (c) A time budget of 25 s per LLM call and 40 s in total; after two invalid drafts, or if
Ollama is down, the planner builds the plan from the simulators (`examples.true_plan`). A slow model can
never block a lesson. (d) For BFS without learner data, a default graph is used, since a 1B model cannot
invent a consistent graph.

**Correctness.** The planner checks only shape and legality. It deliberately does *not* overwrite the LLM's
claimed states: the truth is the verifier's job, and keeping the claims makes the verifier's report honest
about how often the model was wrong. 65 tests cover structure detection (including "priority queue" not
becoming a queue and "depth-first" not becoming BFS), data extraction, validation, timeouts and fallbacks.

### 3.2 Step verifier (`dsx/verifier.py`, ground truth in `dsx/simulators.py`)

**Purpose.** Make sure that every fact in the lesson is true before it is shown.

**How it works.** `simulators.py` contains small, plain implementations of the five structures (stack and
queue as lists, a linked list, an immutable BST with `bst_path` and `bst_inorder`, and BFS over an undirected
graph with sorted neighbours). `verify_plan` replays the plan's operations from the initial state and, for
each step, compares the claimed state and result with the simulator's (after normalising JSON types, for
example `"5"` to `5`). Illegal operations become plan-level issues. `check_narration` applies deterministic
text rules, with no LLM: the operation's key value must be mentioned (the pushed value, the popped value, the
BFS node being visited); every number in the text must be a value of this step, the structure's size or the
step index; claims such as "the top is X", "the front is X", "the root is X" must match the true state; and
for a search, "found" or "not found" must match the result. Intro and summary may only contain numbers that
appear somewhere in the lesson. `repair` returns a *new* plan: true states and results are written in,
illegal operations are dropped and steps renumbered, too-short plans are topped up with legal operations,
and narration that fails the check is blanked so that the narration module rewrites it.

**Key design decisions.** The rules err on the side of rejecting: a false rejection only costs a template
sentence, while a false acceptance teaches something wrong. Big-O expressions such as O(1) and O(log n) are
not treated as numeric claims. In BFS lessons, node names are matched case-sensitively, and the article "A"
at the start of a sentence is not taken as node A.

**Correctness.** The invariant `verify_plan(repair(p)[0]).ok` is tested on deliberately corrupted plans for
all five structures and with a seeded property test (31 verifier tests, 9 simulator tests). In the BFS run on
a learner graph (A-B, A-C, B-D, C-E, D-F), the verifier found 6 steps whose LLM-claimed state was wrong and
made 9 repairs before rendering.

### 3.3 Narration and voice (`dsx/narration.py`, `dsx/tts.py`)

**Purpose.** Produce short spoken explanations for every scene, adapted to the learner's level, and turn
them into audio.

**How it works.** `template_step` builds narration from the true plan data for every combination of
structure, operation and level. Beginner text uses an everyday analogy and simple words (a stack of plates,
a line of people); intermediate text is plain technical language; advanced text mentions time complexity
and edge cases. Values are written as digits so that the verifier can check them. Intro and summary also
come from templates; the summary's final-state sentence is always built by code. If `DSX_LLM_NARRATION=1`,
the LLM is asked to *rephrase* the template, given the true previous state, operation, result and new state.
A rephrase is kept only if `verifier.check_narration` finds no issue *and* extra rules pass: exactly the same
numbers as the template, at most 45 words, no code residue (brackets, `None`, `True`), a key phrase of the
structure ("top", "front", "left", ...), and none of a list of known wrong phrases. Otherwise the template is
used. `explain_again` produces narration that differs from the previous text and adds detail, still
verifier-clean, for "explain step 3 again" revisions. `tts.synthesize` speaks the text with Piper, voice
`en_US-lessac-medium`, loaded once and reused; the revision pace is passed as Piper's `length_scale`.

**Key design decisions.** LLM narration is **opt-in**. On 15 example plans with llama3.2:1b, free LLM
narration passed the numeric checks on 83 % of steps but was often wrong in meaning ("54 is removed and
becomes the new top"). Even rephrasings of a correct template that passed every rule were still sometimes
false ("34 is smaller than 6"). The verifier checks numbers and named claims, not general meaning, so it
cannot catch these errors. Templates are therefore the default.

**Correctness.** Tests check that every template passes `check_narration` for every operation and level
across several seeds and edge cases (search miss, delete miss, BST duplicate, pop to empty), and that a
false LLM sentence is replaced by the template. Piper's real-time factor was 0.12 on an idle machine.

### 3.4 Quiz generator (`dsx/quiz.py`)

**Purpose.** End each lesson with three multiple-choice questions about the lesson the learner just saw.

**How it works.** Each structure has three question kinds plus one conceptual question. Stack and queue: the
final top or front, the value removed at step k, and a hypothetical ("if we push 8 and then pop, what comes
out?"). Linked list: final order, head, membership. BST: root, in-order sequence, search path. BFS: visit
order, the k-th node visited, the queue contents after visiting a node. A question kind is a function that
returns the stem, the answer, plausible distractors (values from the same lesson, slightly changed lists) and
a one-sentence explanation. Options are distinct; the answer position is random but reproducible (seeded by
a hash of the plan). `verify_question` ignores the plan's stored states, replays the operations in the
simulators, recomputes the answer with the same rule and checks that it sits at `answer_index`; only
verified questions are kept. `quiz_narration` reads the question and lettered options, says "take a moment
to think", and then gives the answer and the reason; the renderer highlights the correct option for the last
35 % of the scene.

**Key design decisions.** The LLM may only reword the stem, and only with `DSX_LLM_NARRATION=1`: a 1B
rephrase once turned a correct question into "How many times would we pop the 7?". When enabled, a rephrase
is rejected if it drops a number or node name, is more than 1.5 times longer, has no question mark, or loses
the key verb.

**Correctness.** 37 tests cover every structure and several seeds, and check that tampering with an answer
index or a stored state makes verification fail.

### 3.5 Animation renderer (`dsx/renderer.py`) and pipeline (`dsx/pipeline.py`)

**Purpose.** Draw each scene as a silent clip of a given length and assemble the lesson video.

**How it works.** `render_scene` runs Manim Community programmatically (`tempconfig`, `Scene.render()`) at
1280x720, 30 fps, with Text and shape objects only (no LaTeX, which is not installed). Each structure has a
`draw_*` function that turns a state into labelled cells and decorations: boxes and arrows with a head label
for a linked list, a vertical stack with a "top" marker, a horizontal queue with front and rear, a BST laid
out by in-order position and depth, and a BFS graph on a circle coloured by current, queued and visited
nodes, with a queue strip. A step scene draws the previous state, morphs it into the new one in about 1.5 s
(matching cells slide, new ones fade in, removed ones fade out; BST searches highlight the true search path),
and holds the new state for the rest of the clip. An on-screen caption shows the operation ("Step 3:
push(42)") and a result line. Intro, summary (final state and key points) and quiz scenes have their own
layouts.

The pipeline first synthesises the audio for every scene to know each duration, then renders each scene for
its audio length plus a short hold (plus 3 s thinking time on quiz scenes), muxes video and AAC audio with
the ffmpeg binary that ships with `imageio-ffmpeg`, and concatenates the clips without re-encoding.

**Key design decisions.** The renderer draws **only from plan data, never from narration**, so a wrong
sentence can never become a wrong picture. Each clip is cached under a SHA-1 hash of everything its picture
and sound depend on (scene id, structure, narration text, pace, the step and its previous state, or the quiz
question). A revision that changes one step changes one hash, so only that clip is rebuilt.

**Correctness.** Tests render every scene type for real and check that the clip length is within 0.3 s of
the requested duration (8 tests).

### 3.6 Revision control (`dsx/revision.py`, `dsx/stt.py`)

**Purpose.** Let the learner change the video in natural language, by text or voice, with versioning.

**How it works.** `stt.transcribe` decodes the recording to 16 kHz mono with the bundled ffmpeg and runs
faster-whisper `base.en` on the CPU (int8), with voice-activity detection and a short hint prompt that biases
recognition toward phrases like "step four". `parse_revision` splits the request into clauses and uses
regular expressions to find actions (slow down, speed up, explain again, set level to beginner, intermediate
or advanced) and step references ("step 4", "step four", "the 4th step", "step #4", "the last step").
Several edits per request are supported ("slow down step 2 and explain step 3 for a beginner"). Only if the
regex finds nothing is the LLM asked for JSON, which must validate against the `Edit` model. Steps that do
not exist and "explain it again" without a step produce a helpful error instead of a guess. `apply_revision`
deep-copies the plan, applies the edits (pace multiplied or divided by 1.4, capped between 0.6 and 2.5; new
narration via `explain_again`; a new level for one step or the whole lesson, which re-narrates intro, steps
and summary), increments the version, appends to the history, and returns the ids of the scenes whose
content changed.

**Key design decisions.** Plan versions are never mutated in place, so every version can be rebuilt and
compared. Regex first because revision phrases are few and predictable; the LLM is a fallback.

**Correctness.** 29 revision tests include a check that untouched scenes keep the same pipeline cache key;
the STT test speaks a phrase with Piper and transcribes it back with Whisper. In the measured run, "slow
down step 2" re-rendered only `step-2` (TTS 0.5 s, render 3.0 s); every other scene was a cache hit.

## 4. Setup and technical details

**Software.** Python 3.13 in a virtual environment; `requirements.txt` pins manim 0.22.1, piper-tts 1.8.0,
faster-whisper 1.2.1, gradio 6.32.0, pydantic 2.14.4, requests 2.34.2, imageio-ffmpeg 0.8.2 and pytest 9.2.0.
Ollama serves `llama3.2:1b` on `localhost:11434`.

**Installation (Windows).** Install Ollama and run `ollama pull llama3.2:1b`; create the environment with
`py -3.13 -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`; start with
`.venv\Scripts\python app.py` and open http://127.0.0.1:7860. On first use the Piper voice files are
downloaded into `models/`, and faster-whisper downloads `base.en` the first time a revision is recorded.

**Configuration.** `OLLAMA_URL`, `DSX_MODEL` (default `llama3.2:1b`), `DSX_WHISPER` (default `base.en`),
`DSX_QUALITY` (default `medium_quality`, 720p30) and `DSX_LLM_NARRATION` (default `0`; `1` enables checked LLM
rephrasing of narration and quiz stems).

**LLM access.** `dsx/llm.py` is a 45-line client for Ollama's `/api/chat` endpoint with a JSON mode. Every call
site catches `LLMError` and has a deterministic fallback, so the app also works when Ollama is not running
(the UI shows a warning).

**Output.** Each lesson gets a folder in `output/` with `cache/` (per-scene wav and mp4 files named by their
hash), `lesson_vN.mp4`, `plan_vN.json` for every version, and the ffmpeg concat lists.

**User interface.** The Gradio page has a topic box with examples, a level selector, the video, the verifier
report and timings, the revision history, a revision box with a microphone input, an interactive quiz with
feedback, and the plan as JSON. Gradio analytics are disabled before Gradio is imported.

## 5. Evaluation

All numbers were measured on the laptop described above.

**Automated tests.** `python -m pytest tests -q`: **196 passed in 32.6 s** (planner 65, quiz 37, verifier 31,
revision 29, narration 13, simulators 9, renderer 8, TTS 2, STT 2). Tests do not need Ollama; LLM calls are
replaced by test doubles. Renderer, TTS and STT tests run the real engines.

**End-to-end lesson.** Beginner "how does a stack work":

| Stage | Time |
|---|---|
| Planning (LLM draft) | 18.1 s |
| Verification and repair | 0.003 s |
| Narration and quiz | 6.8 s |
| TTS (all scenes) | 8.7 s |
| Manim render and mux (all scenes) | 52.5 s |
| **Total wall time** | **87 s** |

The plan had 7 steps and 12 scenes (intro, 7 steps, summary, 3 quiz questions); the final video was 140.3 s.

**Revision.** "slow down step 2" re-rendered only `step-2` (TTS 0.5 s, render 3.0 s); the video grew to
142.0 s, and all other scenes were cache hits. A full re-render would have cost about a minute.

**Verifier effectiveness.** BFS on the learner graph A-B, A-C, B-D, C-E, D-F: 6 of the LLM's claimed steps did
not match the simulator, and the verifier made 9 repairs before rendering. The final video showed the true
traversal.

**Planner robustness.** On 8 test topics, llama3.2:1b always produced a valid plan *after fallback*, but only
4 plans used the LLM's draft; the other 4 fell back to simulator-built plans because the draft was invalid
or too slow.

**Narration and quiz quality.** Template narration passes the verifier on every operation and level by
construction and test. LLM narration passed numeric checks on 83 % of steps but was often wrong in meaning;
with stricter rephrasing rules, 46 % of rephrasings were accepted and some accepted ones were still wrong.
This result decided that LLM narration and quiz rephrasing are opt-in.

**Bug found by integration testing.** "what is a heap" produced a stack lesson, because no keyword matched
and the 1B model picked the closest allowed answer. It was fixed with an explicit list of unsupported topics
that is checked before the LLM, and covered by tests.

## 6. Critical Analysis

### Problem Statement

The task is to turn a learner's natural-language request into a correct, narrated, animated lesson about a
data structure, with a quiz and with natural-language revisions, under two hard constraints: the content
must be correct, and the whole system must run on a student laptop with a small local language model. The
core problem is not generating *a* video; it is guaranteeing that every state shown, every sentence spoken
and every quiz answer is true, when the only available language model often gets simple facts wrong.

### Complexity Drivers

- **An unreliable 1B model.** llama3.2:1b produces invalid JSON, wrong states (6 wrong steps in one BFS
  plan), wrong meanings in fluent sentences, and maps unknown topics to the nearest allowed answer.
- **Multimodal synchronisation.** Audio, animation and on-screen captions must agree per scene; clip length
  depends on narration length, which depends on level and pace.
- **Free-form input.** Topics and revisions come in many phrasings, by text or speech ("step four", "the
  last step", several edits in one sentence), and speech adds recognition errors.
- **Incremental editing.** A revision must change only what the learner asked for, without rebuilding the
  whole video, while keeping older versions intact.
- **Limited hardware.** 8 GB of RAM shared by Ollama, Manim, Piper and Whisper; rendering dominates runtime.
- **Five different structures**, each with its own operations, layout and question kinds.

### Design Justification

The chosen design is a *verified pipeline*: the LLM proposes, real code decides, and a declarative scene
plan is the only thing the renderer draws. These alternatives were considered and rejected:

1. **Letting the LLM generate Manim code directly.** This is the most flexible option, and it is how many
   "text to animation" demos work. It was rejected because the result is unverifiable: there is no way to
   check that arbitrary drawing code shows the right state. Small models also produce code that crashes or
   renders nothing, and running generated code is a safety risk. The guiding principle was that the LLM
   should not draw freely. DSX instead fixes a small set of operations per structure, and the renderer draws
   them from data that the verifier has checked.
2. **A cloud LLM API** (a large hosted model). It would give much better plans and narration. It was rejected
   because the user chose a fully local setup: learner requests and voice recordings never leave the
   machine (privacy), there is no per-request cost, and the tool works offline. The weaker model is
   compensated for by architecture (code computes facts) rather than by model size.
3. **Remotion (React-based programmatic video).** It renders quickly and is good for web-style motion
   graphics. It was rejected because it would add a second language stack (Node.js and TypeScript) next to
   Python. With Manim, the simulators, the verifier, the narration and the renderer run in one Python
   process and share the same `LessonPlan` object, with no serialisation boundary and one set of tests.
   Manim is also designed for exactly this kind of explanatory animation.
4. **Trusting LLM narration without checks.** It would give the most varied and natural language. It was
   rejected on measured evidence: 1B narration was fluent but wrong in meaning, and even text that passed
   numeric checks said things like "34 is smaller than 6". DSX uses deterministic templates by default and
   accepts an LLM rephrase only if the verifier and extra rules accept it, and only when the user opts in.

Smaller choices follow the same reasoning: regex before LLM for topics and revisions (fast, predictable,
testable), pydantic schemas at every boundary, and content-hash caching rather than a separate change
tracker.

### Trade-off Analysis

- **A 1B local model versus quality.** The local model keeps the system private, free and offline, but its
  output cannot be trusted. The trade-off is resolved by giving it the least important job: code computes
  every fact, the LLM only drafts and phrases, and LLM narration is opt-in. The cost is less varied
  language and a planner that falls back to simulator-built plans half of the time.
- **Render quality versus speed.** Manim renders at 720p and 30 fps (`medium_quality`) rather than 1080p60.
  Rendering is already the largest cost (52.5 s of 87 s), and 720p is clear enough for boxes, numbers and
  text. Higher quality can be selected with `DSX_QUALITY`.
- **Template determinism versus variety.** Templates are always correct and reproducible, which also makes
  caching and testing simple, but they sound repetitive, and "explain step 3 again" needs a dedicated
  `explain_again` function to give different words. Correctness was valued above variety.
- **Scene-level caching versus whole-video re-render.** Caching each scene by content hash makes revisions
  fast (3.5 s instead of about a minute for "slow down step 2") and needs no change-tracking code, at the
  cost of disk space for cached clips and a small risk that the hash misses something a scene depends on.
  The revision tests check that untouched scenes keep the same key.
- **Strict verification versus coverage.** The narration rules reject some correct sentences, and
  unsupported topics are refused rather than attempted. Both reduce what the system can say in exchange
  for what it says being true.

### Societal and Ethical Impact

- **Correctness of educational content.** A wrong video is worse than no video: a learner has no reason to
  doubt a confident animation. This is why every state, result, narration claim and quiz answer is checked
  against real code, and why nothing is rendered unless the whole plan passes a final verification. The
  limit must be stated honestly: the verifier checks numbers and named claims, not general meaning, which
  is why LLM narration is off by default.
- **Privacy.** Everything runs locally. Topics, generated lessons and voice recordings stay on the learner's
  machine; Gradio's analytics are disabled; the network is used only to download the models once.
- **Accessibility.** Lessons combine spoken narration with on-screen captions of each operation and its
  result, so the content is not carried by sound alone; full subtitles of the narration are not yet
  provided. Three levels adapt vocabulary from everyday analogies to complexity analysis, and learners can
  slow down or repeat any step, by voice if typing is hard.
- **Honest scope limits.** DSX teaches five structures. Other topics are refused with a clear message that
  lists what is supported, instead of being mapped to the nearest structure, which was the behaviour that
  produced a stack lesson for "what is a heap".
- **Voice licence.** The Piper voice `en_US-lessac-medium` is downloaded from the `rhasspy/piper-voices`
  repository. No licence or model-card file is stored locally with the voice (only the `.onnx` model and
  its `.onnx.json` config, which names the dataset as "lessac"). The voice's licence terms on its model
  card must be checked before the generated videos are redistributed or used commercially.
- **Disclosure of AI assistance.** The course allows generative AI tools if the prompts can be reproduced.
  This project was built with Claude Code; the prompts and follow-up instructions for every module are
  recorded in `docs/PROMPTS.md`. The design decisions, measurements and evaluation in this report reflect
  the system as built and tested.

## 7. Conclusion

DSX shows that a useful, correct multimodal tutor can be built around a very small local language model,
provided the model is kept away from facts. Real data-structure code is the ground truth, a verifier checks
and repairs every claim, templates guarantee correct narration, quiz answers are computed and re-checked,
and scene-level caching makes natural-language revisions fast. The main limitations are the narrow scope
(five structures), repetitive template wording, and narration checks that cover facts but not general
meaning. A larger local model, full subtitles, and more structures (heaps, hash tables, DFS) would be
natural next steps, each added behind the same simulator-plus-verifier gate.
