"""Lesson planner: topic text -> draft LessonPlan.

The LLM drafts the title, ops and CLAIMED states/results; the verifier checks those claims later.
Here we only check shape and legality. Every LLM use has a deterministic fallback.
"""
import json
import re
import time

from pydantic import ValidationError

from . import config, examples, llm, simulators
from .schema import ALLOWED_OPS, LessonPlan, Level, Structure

STRUCTURES = list(ALLOWED_OPS)
NO_ARG_OPS = {"pop", "dequeue", "peek", "inorder"}        # every other op takes exactly one value
STATE_KEYS = {"linked_list": {"nodes"}, "stack": {"items"}, "queue": {"items"},
              "bst": {"tree"}, "bfs": {"current", "queue", "visited"}}
STATE_HELP = {"linked_list": '{"nodes": [head, ..., tail]}', "stack": '{"items": [bottom, ..., top]}',
              "queue": '{"items": [front, ..., rear]}',
              "bst": '{"tree": {"value": v, "left": <tree or null>, "right": <tree or null>}}',
              "bfs": '{"current": node, "queue": [nodes waiting], "visited": [nodes done]}'}

LLM_TIMEOUT, LLM_BUDGET = 25, 40      # seconds per LLM call / for all LLM calls of one plan

# Strong keywords name a structure outright. Checked in this order: BFS/tree first, because their
# topics also say "node" or "queue". Weak words only count when no other DSA topic is mentioned.
STRONG = [("bfs", r"\bbfs\b|breadth"), ("bst", r"\bbsts?\b|binary search trees?"),
          ("linked_list", r"linked"), ("stack", r"\bstacks?\b|\bpush|\bpop\b|\blifo\b"),
          ("queue", r"queue|\bfifo\b")]
WEAK = [("bfs", r"\bgraph"), ("bst", r"\btree"), ("linked_list", r"\bnode|\bpointer")]
# Topics we do NOT teach. Matched first and removed, so "priority queue" is not a queue,
# "depth-first" is not BFS, and "avl tree" is not a BST; "stack using an array" stays a stack.
OTHER = (r"priority queues?|\bheaps?(?: trees?)?|\bhash\w*(?: ?(?:tables?|maps?|sets?))?|\btries?\b"
         r"|\bavl(?: trees?)?|red[- ]black(?: trees?)?|\bb[- ]?trees?\b|segment trees?"
         r"|\bdfs\b|depth[- ]first(?: search)?|dijkstra\w*|\ba\*|kruskal\w*|\bprim'?s?\b"
         r"|topological(?: sort\w*)?|\w*sort\w*|binary search(?! ?trees?)(?: on (?:an )?arrays?)?"
         r"|\barrays?\b|\bdeques?\b|union[- ]find|dynamic programming|recursi\w*")


class UnsupportedTopic(ValueError):
    def __init__(self, topic: str, name: str | None = None):
        what = f"{name!r} (from {topic!r})" if name else repr(topic)
        super().__init__(f"Sorry, I can't explain {what} yet. I can teach: linked list, stack, "
                         "queue, binary search tree, or BFS on a graph.")


def ask_json(prompt: str, timeout: float = LLM_TIMEOUT, system: str | None = None) -> dict:
    """One JSON call with a hard timeout (llm.chat_json has no timeout and retries 3x)."""
    try:
        out = json.loads(llm.chat(prompt, system=system, json_mode=True, timeout=timeout))
    except json.JSONDecodeError as e:
        raise llm.LLMError(f"LLM did not return JSON: {e}") from e
    return out if isinstance(out, dict) else {}


def detect_structure(topic: str) -> Structure:
    """Keyword rules are reliable; the 1B model is only asked when no keyword matches."""
    text = topic.lower()
    others = [m.group(0) for m in re.finditer(OTHER, text)]
    text = re.sub(OTHER, " ", text)
    for structure, pattern in STRONG:
        if re.search(pattern, text):
            return structure
    if others:
        raise UnsupportedTopic(topic, others[0])
    for structure, pattern in WEAK:
        if re.search(pattern, text):
            return structure
    try:
        answer = ask_json(f'Topic: "{topic}"\nIs it about one of these data structures: {STRUCTURES}? '
                          'If not, or if it is not about data structures, answer "none". '
                          'Reply as JSON: {"structure": "none"}')
        guess = str(answer.get("structure", "")).strip().lower()
    except llm.LLMError:
        guess = ""
    if guess in STRUCTURES:
        return guess
    raise UnsupportedTopic(topic)


def _graph(topic: str) -> dict | None:
    """Edges like A-B, A->B, (A,B); start from 'start(ing) at X' or the first node."""
    dash = r"(?=\b([A-Za-z0-9]{1,2})\s*(?:<->|->|--|-|–)\s*([A-Za-z0-9]{1,2})\b)"   # lookahead: A-B-C chains
    paren = r"\(\s*([A-Za-z0-9]{1,2})\s*,\s*([A-Za-z0-9]{1,2})\s*\)"
    edges = [[a.upper(), b.upper()] for p in (dash, paren) for a, b in re.findall(p, topic)]
    if not edges:
        return None
    nodes = list(dict.fromkeys(n for e in edges for n in e))
    m = re.search(r"start(?:ing)?(?:\s+(?:at|from))?\s*:?\s*([A-Za-z0-9]{1,2})\b", topic, re.I)
    start = m.group(1).upper() if m and m.group(1).upper() in nodes else nodes[0]
    return {"nodes": nodes, "edges": edges, "start": start}


def extract_data(topic: str, structure: Structure) -> tuple[dict, list[tuple[str, list]]] | None:
    """Learner-supplied data -> (initial, ops), or None when the text has no usable data."""
    if structure == "bfs":
        initial = _graph(topic)
        if not initial:
            return None
        ops = [("visit", [n]) for n in simulators.bfs_order(initial)][:config.MAX_STEPS]
        return (initial, ops) if len(ops) >= config.MIN_STEPS else None

    values = [int(x) for x in re.findall(r"-?\d+", topic)][:config.MAX_STEPS - 3]
    if structure == "bst" and values:          # inserts, a hit, a miss, then the sorted order
        return {}, ([("insert", [v]) for v in values] + [("search", [values[-1]]),
                    ("search", [max(values) + 1]), ("inorder", [])])
    if len(values) < 2:
        return None
    if structure == "linked_list":
        return {}, ([("insert_tail", [v]) for v in values]
                    + [("search", [values[-1]]), ("delete", [values[0]]), ("insert_head", [values[0]])])
    add, remove = ("push", "pop") if structure == "stack" else ("enqueue", "dequeue")
    return {}, [(add, [v]) for v in values] + [("peek", []), (remove, []), (remove, [])]


def validate_plan(plan_dict: dict) -> list[str]:
    """Shape and legality only (truth of claims is the verifier's job). [] means valid."""
    try:
        plan = LessonPlan.model_validate(plan_dict)
    except ValidationError as e:
        return [f"schema: {'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
    problems, n = [], len(plan.steps)
    if not config.MIN_STEPS <= n <= config.MAX_STEPS:
        problems.append(f"plan has {n} steps; need {config.MIN_STEPS}-{config.MAX_STEPS}")
    if [s.index for s in plan.steps] != list(range(1, n + 1)):
        problems.append("step indexes must be 1..N in order")
    for s in plan.steps:
        if s.op not in ALLOWED_OPS[plan.structure]:
            problems.append(f"step {s.index}: {s.op!r} is not a {plan.structure} operation")
        elif len(s.args) != (0 if s.op in NO_ARG_OPS else 1):
            problems.append(f"step {s.index}: {s.op} takes {0 if s.op in NO_ARG_OPS else 1} argument(s)")
        if set(s.state) != STATE_KEYS[plan.structure]:
            problems.append(f"step {s.index}: state must look like {STATE_HELP[plan.structure]}")
    if plan.structure == "bfs":
        g = plan.initial
        nodes = g.get("nodes") if isinstance(g.get("nodes"), list) else []
        edges = g.get("edges") if isinstance(g.get("edges"), list) else []
        if not nodes or g.get("start") not in nodes:
            problems.append("bfs initial needs a node list and a start node from it")
        if not all(isinstance(e, list) and len(e) == 2 and set(e) <= set(nodes) for e in edges):
            problems.append("bfs edges must be [a, b] pairs of known nodes")
    if not problems:                            # replay only well-formed plans: catches pop on empty etc.
        try:
            simulators.run(plan.structure, plan.initial, [(s.op, s.args) for s in plan.steps])
        except (simulators.OpError, TypeError, KeyError) as e:
            problems.append(f"illegal operation: {e}")
    return problems


def _prompt(topic: str, structure: str, level: str, fixed) -> str:
    ex = examples.example_plan(structure, seed=99)
    example = {"title": ex.title, "initial": ex.initial,
               "steps": [{"op": s.op, "args": s.args, "state": s.state, "result": s.result}
                         for s in ex.steps[:2]]}
    ops = ", ".join(f"{op}(value)" if op not in NO_ARG_OPS else f"{op}()"
                    for op in sorted(ALLOWED_OPS[structure]))
    if fixed:
        initial, steps = fixed
        task = (f"Initial data: {json.dumps(initial)}\nUse exactly these operations in this order: "
                + ", ".join(f"{op}({', '.join(map(str, args))})" for op, args in steps))
    else:
        task = "Choose 5 to 8 operations that teach the topic well."
    return (f"Plan a {level} lesson about {structure.replace('_', ' ')}: \"{topic}\".\n"
            f"Allowed operations: {ops}\n{task}\n"
            f"For every step give the state AFTER it, shaped like {STATE_HELP[structure]}, "
            f"and the result (popped value, true/false for search, else null).\n"
            f"Reply with JSON like this example:\n{json.dumps(example)}")


def _draft(topic: str, structure: str, level: str, fixed, timeout: float = LLM_TIMEOUT) -> dict:
    """Turn the LLM's JSON into a plan dict. Learner ops are fixed: only claims come from the LLM."""
    out = ask_json(_prompt(topic, structure, level, fixed), timeout=timeout,
                   system="You plan short data-structure lessons. Reply with JSON only.")
    raw = out.get("steps")
    raw = [s if isinstance(s, dict) else {} for s in raw] if isinstance(raw, list) else []
    if fixed:
        initial, ops = fixed
        if len(raw) != len(ops):
            raw = []                            # wrong length: claims can't be matched to ops
        raw = [{**s, "op": op, "args": args} for s, (op, args) in zip(raw, ops)]
    else:
        initial = out.get("initial") if isinstance(out.get("initial"), dict) else {}
    steps = [{"index": i + 1, "op": s.get("op"), "args": s.get("args") or [],
              "state": s.get("state") or {}, "result": s.get("result")} for i, s in enumerate(raw)]
    return {"topic": topic, "structure": structure, "level": level, "initial": initial, "steps": steps,
            "title": str(out.get("title") or examples.TITLES[structure])}


def plan_lesson(topic: str, level: Level, seed: int | None = None) -> LessonPlan:
    """LLM draft (2 tries, LLM_BUDGET seconds in total) -> validated LessonPlan;
    otherwise a simulator-built plan, so a slow model never blocks the lesson."""
    deadline = time.monotonic() + LLM_BUDGET
    structure = detect_structure(topic)
    fixed = extract_data(topic, structure)
    if fixed is None and structure == "bfs":    # a 1B model cannot invent a consistent graph
        fixed = examples.default_scenario("bfs", seed)
    for _ in range(2):
        left = deadline - time.monotonic()
        if left < 5:                            # not enough time for a useful answer
            break
        try:
            draft = _draft(topic, structure, level, fixed, timeout=min(LLM_TIMEOUT, left))
        except llm.LLMError:
            break                               # Ollama down: retrying will not help
        if not validate_plan(draft):
            return LessonPlan.model_validate(draft)
    initial, ops = fixed or examples.default_scenario(structure, seed)
    return examples.true_plan(topic, structure, level, initial, ops)
