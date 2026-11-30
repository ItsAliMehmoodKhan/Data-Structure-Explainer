"""Step verifier: the LLM's plan is only a claim; the simulators are the truth.

verify_plan  -> replay every op in dsx/simulators.py and compare claimed state/result/narration.
check_narration -> a few deterministic text rules (no LLM), always checked against the TRUE state.
repair       -> a NEW plan with truth written in, illegal ops dropped and bad narration blanked.
"A wrong video is worse than no video", so every rule errs on the side of rejecting.
"""
import re

from . import config, examples, simulators
from .schema import LessonPlan, Step, StepCheck, VerificationReport

ILLEGAL = (simulators.OpError, TypeError)   # TypeError: e.g. unhashable / odd values from the LLM


# ---------- small helpers ----------

def _norm(x, numeric: bool):
    """JSON-normalise for comparison: tuples -> lists, "5" -> 5 for numeric structures."""
    if isinstance(x, dict):
        return {k: _norm(v, numeric) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v, numeric) for v in x]
    if numeric and isinstance(x, str) and re.fullmatch(r"-?\d+", x.strip()):
        return int(x)
    return x


def _flat(x) -> list:
    """All scalar values inside nested dicts/lists (tree values, items, nodes...)."""
    if isinstance(x, dict):
        return [y for v in x.values() for y in _flat(v)]
    if isinstance(x, list):
        return [y for v in x for y in _flat(v)]
    return [] if x is None or isinstance(x, bool) else [x]


def _size(structure: str, state: dict) -> int:
    if structure == "bst":
        return len(simulators.bst_inorder(state.get("tree")))
    key = {"linked_list": "nodes", "stack": "items", "queue": "items", "bfs": "visited"}[structure]
    return len(state.get(key, []))


def _numbers(text: str) -> list[str]:
    """Digit tokens only ("three" is ignored). Big-O like O(1) or O(log n) is not a claim."""
    text = re.sub(r"O\([^)]*\)", " ", text)
    return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)", text)


def _mentions(text: str, value, bfs: bool) -> bool:
    v = re.escape(str(value))
    if not bfs:
        return re.search(rf"(?<![\w-]){v}(?!\w)", text, re.I) is not None
    for m in re.finditer(rf"(?<!\w){v}(?!\w)", text):        # node names: case-sensitive
        at_sentence_start = re.search(r"(^|[.!?]\s+)$", text[:m.start()]) is not None
        if not (str(value) == "A" and at_sentence_start):      # "A queue ..." is an article
            return True
    return False


# which element "top/front/head/..." names, per structure (index into the list)
_ENDS = {"stack": {"top": -1}, "queue": {"front": 0, "head": 0, "rear": -1, "tail": -1},
         "linked_list": {"head": 0, "tail": -1}}
_CLAIM = re.compile(r"\b(top|front|rear|head|tail|root)\b(?:\s+of\s+the\s+\w+)?\s+(?:is|was|becomes|became)"
                    r"\s+(?:now\s+)?(?:still\s+)?(?:the\s+)?(?:value\s+|number\s+|node\s+)?(-?\d+(?:\.\d+)?)(?!\w)",
                    re.I)
_NOT_FOUND = re.compile(r"(?:\bnot|n't|\bnever|\bcannot)\s+(?:\w+\s+)?found\b|\bnot\s+(?:in|present)\b", re.I)


def _end(structure: str, state: dict, word: str):
    """True value of an end ("top", "root"...), None if empty, "n/a" if the word does not apply."""
    if structure == "bst":
        return state["tree"]["value"] if word == "root" and state.get("tree") else (None if word == "root" else "n/a")
    pos = _ENDS.get(structure, {}).get(word)
    if pos is None:
        return "n/a"
    items = state.get("nodes" if structure == "linked_list" else "items", [])
    return items[pos] if items else None


# ---------- narration rules ----------

def _check(plan: LessonPlan, step: Step, prev: dict, new: dict, result) -> list[str]:
    """Rules for one step's narration, given the TRUE previous/new state and result."""
    text, s, k = step.narration, plan.structure, step.index
    if not text.strip():
        return []
    issues = []
    args = _norm(step.args, s != "bfs")
    # 1. the op's key value must be mentioned
    if s == "bfs":
        key = new["current"]
    elif step.op in ("pop", "dequeue", "peek"):
        key = result
    elif step.op == "inorder":
        key = None
    else:
        key = args[0] if args else None
    if key is not None and not _mentions(text, key, s == "bfs"):
        issues.append(f"step {k} narration: does not mention {key!r}")
    # 2. every number must come from this step
    allowed = {str(v) for v in _flat([args, prev, new, result])}
    allowed |= {str(_size(s, prev)), str(_size(s, new)), str(k)}
    for tok in _numbers(text):
        if tok not in allowed:
            issues.append(f"step {k} narration: number {tok} is not in this step")
    # 3. "top is X" style claims (before or after the op both count as true)
    for word, tok in _CLAIM.findall(text):
        word = word.lower()
        truth = [_end(s, prev, word), _end(s, new, word)]
        if "n/a" not in truth and tok not in {str(t) for t in truth}:
            issues.append(f"step {k} narration: says {word} is {tok} but it is {_end(s, new, word)!r}")
    # 4. search: "found" / "not found" must match the result
    if step.op == "search":
        claim = False if _NOT_FOUND.search(text) else (True if re.search(r"\bfound\b", text, re.I) else None)
        if claim is not None and claim != result:
            issues.append(f"step {k} narration: says {'found' if claim else 'not found'} "
                          f"but search returned {result}")
    return issues


def check_narration(plan: LessonPlan, step: Step) -> list[str]:
    """Check step.narration against the truth (replay of plan steps before step.index)."""
    numeric = plan.structure != "bfs"
    try:
        state = simulators.initial_state(plan.structure, _norm(plan.initial, numeric))
        for s in plan.steps:
            if s.index < step.index:
                try:
                    state, _ = simulators.apply(plan.structure, state, s.op, _norm(s.args, numeric), plan.initial)
                except ILLEGAL:
                    pass                                    # illegal earlier ops are skipped, as in repair
        new, result = simulators.apply(plan.structure, state, step.op, _norm(step.args, numeric), plan.initial)
    except ILLEGAL as e:
        return [f"step {step.index}: illegal op {step.op}{tuple(step.args)}: {e}"]
    return _check(plan, step, state, new, result)


def _lesson_number_issues(plan: LessonPlan, states: list[dict], results: list) -> list[str]:
    """Intro/summary may only use numbers that appear somewhere in the TRUE lesson."""
    allowed = {str(v) for v in _flat([plan.initial, states, results, [s.args for s in plan.steps]])}
    allowed |= {str(_size(plan.structure, st)) for st in states} | {str(i) for i in range(1, len(plan.steps) + 1)}
    issues = []
    for name in ("intro", "summary"):
        for tok in _numbers(getattr(plan, name)):
            if tok not in allowed:
                issues.append(f"{name} narration: number {tok} never appears in the lesson")
    return issues


# ---------- verify ----------

def verify_plan(plan: LessonPlan) -> VerificationReport:
    """Replay the ops in the simulators and list every claim that does not match the truth."""
    numeric = plan.structure != "bfs"
    try:
        state = simulators.initial_state(plan.structure, _norm(plan.initial, numeric))
    except ILLEGAL as e:
        return VerificationReport(ok=False, plan_issues=[f"initial data is invalid: {e}"])
    plan_issues, checks, states, results = [], [], [state], []
    for pos, step in enumerate(plan.steps, 1):
        if step.index != pos:
            plan_issues.append(f"step at position {pos} has index {step.index}")
        try:
            new, result = simulators.apply(plan.structure, state, step.op, _norm(step.args, numeric), plan.initial)
        except ILLEGAL as e:
            plan_issues.append(f"step {step.index}: illegal op {step.op}{tuple(step.args)}: {e}")
            continue                                        # truth stays where it was
        issues = []
        if _norm(step.state, numeric) != _norm(new, numeric):
            issues.append(f"step {step.index} state: claimed {step.state} but true {new}")
        if _norm(step.result, numeric) != _norm(result, numeric):
            issues.append(f"step {step.index} result: claimed {step.result!r} but true {result!r}")
        issues += _check(plan, step, state, new, result)
        checks.append(StepCheck(index=step.index, ok=not issues, issues=issues))
        state = new
        states.append(new)
        results.append(result)
    plan_issues += _lesson_number_issues(plan, states, results)
    return VerificationReport(ok=not plan_issues and all(c.ok for c in checks),
                              plan_issues=plan_issues, steps=checks)


# ---------- repair ----------

def repair(plan: LessonPlan) -> tuple[LessonPlan, VerificationReport]:
    """Return (fixed copy, report of what was wrong BEFORE repair). Never mutates `plan`.

    Too few legal steps left -> continue from the current truth with the default scenario's ops.
    BFS: if a visit was dropped, keep visiting the queue front until the traversal ends, so the
    learner still sees the full order (a tiny graph may stay below MIN_STEPS: short but true).
    """
    report = verify_plan(plan)
    new_plan = plan.model_copy(deep=True)
    s, numeric, fixes = plan.structure, plan.structure != "bfs", 0
    try:
        state = simulators.initial_state(s, _norm(new_plan.initial, numeric))
        old_steps = new_plan.steps
    except ILLEGAL:                                         # unusable initial data: restart from the default
        new_plan.initial, _ = examples.default_scenario(s, seed=0)
        state, old_steps, fixes = simulators.initial_state(s, new_plan.initial), [], 1
    new_plan.initial = _norm(new_plan.initial, numeric)

    kept, states, dropped = [], [state], False
    for step in old_steps:
        step.args = _norm(step.args, numeric)
        try:
            new, result = simulators.apply(s, state, step.op, step.args, new_plan.initial)
        except ILLEGAL:
            fixes, dropped = fixes + 1, True                # illegal op dropped
            continue
        fixes += (_norm(step.state, numeric) != new) + (_norm(step.result, numeric) != result)
        fixes += step.index != len(kept) + 1
        step.index, step.state, step.result = len(kept) + 1, new, result
        if _check(new_plan, step, state, new, result):
            step.narration, fixes = "", fixes + 1
        kept.append(step)
        state = new
        states.append(new)

    extra = [] if s == "bfs" else list(examples.default_scenario(s, seed=0)[1])
    while len(kept) < config.MIN_STEPS or (s == "bfs" and dropped and len(kept) < config.MAX_STEPS):
        if s == "bfs":
            if not state["queue"]:
                break                                       # traversal finished
            op, args = "visit", [state["queue"][0]]
        elif extra:
            op, args = extra.pop(0)
        else:
            break
        try:
            new, result = simulators.apply(s, state, op, args, new_plan.initial)
        except ILLEGAL:
            continue
        kept.append(Step(index=len(kept) + 1, op=op, args=args, state=new, result=result))
        state, fixes = new, fixes + 1
        states.append(new)
    new_plan.steps = kept

    for issue in _lesson_number_issues(new_plan, states, [st.result for st in kept]):
        name = issue.split()[0]
        if getattr(new_plan, name):
            setattr(new_plan, name, "")
            fixes += 1
    report.repaired = fixes
    return new_plan, report
