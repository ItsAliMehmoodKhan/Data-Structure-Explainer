# Prompts used to build this project

The course allows generative AI tools if the prompts can be reproduced. The architecture, shared
contract files (`dsx/schema.py`, `dsx/simulators.py`, `dsx/examples.py`, `dsx/llm.py`, `dsx/config.py`),
`ARCHITECTURE.md`, the pipeline and the UI were written by the lead (Claude Code, Opus 5.5). Each core
module was then built by a separate Claude Code session (Opus 5.5, medium effort) from the brief below.

## Shared background given to every module session
> Course NLP project, Project 1 "Data Structure Explainer", due tonight. Folder
> `C:\Users\Ali Khan\Desktop\Project_NLP`. Read `ARCHITECTURE.md` first — it is the binding contract
> (stack, data flow, scene ids, module interfaces, file ownership). Shared files `dsx/schema.py`,
> `dsx/simulators.py`, `dsx/examples.py`, `dsx/llm.py`, `dsx/config.py` already exist; read them.
> Other engineers work in parallel in the same folder, so edit only the files you own, run no git
> commands, and do not edit `requirements.txt` (pip install into `.venv` and list new packages in
> your report). The LLM is local Ollama `llama3.2:1b` (small, unreliable): every LLM use needs a
> deterministic fallback; code is the source of truth. Course rule: minimal code the student can
> explain in a viva. Python: `.venv/Scripts/python`. Time budget about 60 minutes. Final report:
> files created, public functions, test results, what you could not do, contract changes you need.

## Module briefs
One section per session: the brief sent, then any follow-up the lead sent after integration testing.

### Module 1 — Lesson planner (`dsx/planner.py`)
> You own `dsx/planner.py` and `tests/test_planner.py`. Implement the contract in ARCHITECTURE.md §1:
> UnsupportedTopic, detect_structure, extract_data, validate_plan, plan_lesson.
> - detect_structure: keyword rules first (linked list/node/pointer → linked_list; stack/push/pop/lifo → stack;
>   queue/enqueue/fifo → queue; tree/bst/binary search → bst; bfs/breadth/graph → bfs), then an LLM fallback
>   constrained to the five names, else raise UnsupportedTopic listing what is supported.
> - extract_data: regex for learner data ("insert 50, 30, 70 into a bst", "push 3, 7, 9", "enqueue 4 and 8",
>   "BFS on A-B, A-C, B-D starting at A", "A->B", "edges: (A,B)"); BFS ops = simulators.bfs_order; build a sensible
>   op sequence with ≥ MIN_STEPS steps; None if there is no usable data.
> - validate_plan: pydantic schema + legality; human-readable problems (semantic truth is the verifier's job).
> - plan_lesson: learner data fixes the ops, else the LLM proposes them; the LLM drafts CLAIMED states/results and
>   a title, which are NOT overwritten (the verifier checks them). After 2 failed validations or Ollama down → fall
>   back to examples.true_plan. Always 4–10 steps. Short prompts with an example JSON (1B model).
> - Tests without Ollama (monkeypatch); try the real LLM on ~5 topics; report validity rate and latency.
>
> Follow-up: "what is a heap" produced a STACK lesson. Before the LLM fallback, check a list of other DSA topics
> (heap, priority queue, hash table, trie, AVL, red-black, B-tree, segment tree, DFS, Dijkstra, A*, Kruskal, Prim,
> topological, sorting, array binary search, array, deque, union-find, DP, recursion) → UnsupportedTopic;
> "priority queue" must not become queue, "depth-first" must not become bfs; the LLM may answer "none". Cap LLM
> time (~25 s per call, ~40 s total, then fall back). Add tests.

### Module 2 — Animation renderer (`dsx/renderer.py`)
> You own `dsx/renderer.py`, `tests/test_renderer.py`, `output/_renderer_check/`. Implement
> render_scene(plan, scene_id, duration, out_path) per ARCHITECTURE.md §2.
> - Manim CE programmatically (tempconfig, Scene.render()), media in a temp folder, 720p30 from config, Text and
>   shapes only (no LaTeX), no progress bar. Clip length ≈ duration (±0.2 s): animate ~1.5 s, then wait.
> - Visuals only from plan data, never narration: linked list boxes + arrows + head label; stack vertical + "top"
>   marker; queue horizontal + front/rear; BST by in-order index × depth (insert grows, search highlights bst_path,
>   inorder highlights in order); BFS circular layout coloured current/queued/visited + queue strip.
>   Caption "Step k: op(args)" + result line. Intro: title, level, initial picture. Summary: final state + 2–3 key
>   points. Quiz: question + lettered options, correct one green for the last 35 %.
> - Dark background, large fonts, compact code. Tests render every scene type and check duration within 0.3 s;
>   inspect frames by eye; report render times.

### Module 3 — Step verifier (`dsx/verifier.py`, tests for `dsx/simulators.py`)
> You own `dsx/verifier.py`, `tests/test_verifier.py`, `tests/test_simulators.py`; you may fix real bugs in
> `dsx/simulators.py` (report each).
> - verify_plan: replay ops through simulators.apply; compare claimed state and result to truth (normalise JSON
>   types); readable issues; OpError → plan issue; narration via check_narration; flag numbers in intro/summary
>   that never appear in the lesson.
> - check_narration: deterministic rules — the op's key value is mentioned; digits must be lesson values, the
>   size or the step index; "top/front/head/root/rear/tail is X" must match; found/not found must match; BFS
>   current node mentioned (ignore the sentence-initial article "A").
> - repair: new plan with truth substituted, illegal ops dropped and renumbered (top up to MIN_STEPS legally),
>   failing narration blanked; pre-repair report with repaired count. Invariant: verify_plan(repair(p)[0]).ok.
> - Tests: corrupted example plans for all five structures, a seeded property test, simulator edge cases.

### Module 4 — Narration and voice (`dsx/narration.py`, `dsx/tts.py`)
> You own `dsx/narration.py`, `dsx/tts.py`, their tests, and `models/`.
> - Short spoken narration per scene (1–3 sentences per step; intro/summary 2–4). Levels: beginner = everyday
>   analogy, no jargon; intermediate = plain technical; advanced = complexity + edge cases. Digits for values.
> - template_step: deterministic per (structure, op, level), always passes verifier.check_narration.
> - narrate_step: the LLM gets the TRUE previous state, op, args, result, new state, level; accepted only if
>   check_narration is clean (2 tries), else the template. Intro/summary: LLM with template fallback.
> - write_narration fills only EMPTY fields. tts.synthesize: Piper (piper-tts), cached voice, pace → length_scale,
>   16-bit wav, returns seconds; downloads en_US-lessac-medium from rhasspy/piper-voices if missing.
> - Tests; measure the TTS real-time factor and the LLM narration pass rate.
>
> Follow-up: add explain_again(plan, step, previous) → narration DIFFERENT from `previous`, more detailed, still
> verifier-clean (an accepted LLM rephrase if enabled, else analogy + template + one sentence on what changed,
> ≤ ~60 words, different on repeated calls). Tests.

### Module 5 — Quiz generator (`dsx/quiz.py`)
> You own `dsx/quiz.py`, `tests/test_quiz.py`.
> - Questions from the lesson's own data, 3–4 types per structure (final top/front/head, result of step k,
>   hypothetical push-then-pop, inorder, root, BST search path, left/right placement, BFS order, k-th visited,
>   queue after visiting Y) + one conceptual question per structure.
> - 4 distinct options (2–3 for small domains), reproducible random answer position, 1-sentence explanation.
> - verify_question recomputes the answer independently from the simulators; make_quiz returns only verified
>   questions. The LLM may only rephrase the stem (kept only if all numbers/nodes survive). quiz_narration reads
>   the question and options, pauses, then gives the answer and reason. Tests for all structures and seeds.
>
> Follow-up: a 1B rephrase produced "How many times would we pop the 7?". Rephrase only when
> DSX_LLM_NARRATION=1; when on, also reject > 1.5× length, no "?", or a dropped key verb. Tests.

### Module 6 — Revision control (`dsx/revision.py`, `dsx/stt.py`)
> You own `dsx/revision.py`, `dsx/stt.py`, `tests/test_revision.py`, `tests/test_stt.py`.
> - parse_revision: regex (slow down/slower; speed up/faster; explain again/more detail; beginner/simpler;
>   advanced/more technical; intermediate; "step four", "the 4th step", "step #4"; multiple edits per sentence);
>   LLM JSON fallback only if the regex finds nothing; ValueError with an example if not understood or the step is
>   missing.
> - apply_revision: deep copy; slow_down pace×1.4 (cap 2.5), speed_up ÷1.4 (floor 0.6), re_explain, set_level for
>   one step or the whole lesson; version+1, history; return (plan, changed scene ids, message). Test that untouched
>   scenes keep the same pipeline._scene_key (only that part of the video changes).
> - stt.transcribe: faster-whisper base.en, CPU int8, cached, vad_filter. Piper → Whisper round-trip test.
>
> Follow-up: re_explain uses narration.explain_again so the narration always changes; "explain it again" without a
> step → ValueError asking which step. Add pytest.ini registering the `slow` mark.

### Documentation
> README (author, models/APIs/local table, diagram, setup, usage), docs/architecture.svg/png, and
> docs/REPORT.md → REPORT.pdf with a section per module, evaluation using measured numbers, and the five Critical
> Analysis headings, including rejected alternatives (LLM-generated Manim code, cloud LLM API, Remotion,
> unchecked LLM narration).
