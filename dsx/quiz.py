"""Quiz generator: every answer is computed by code, never by the LLM.

How a question is made and verified (and why the check is not a tautology):
  * Each question type ("kind") is one function  kind(plan, trace, param) -> (stem, answer, distractors, why),
    where `trace` is the list of (state, result) after each step.
  * make_quiz builds the question from the plan's OWN step data (step.state / step.result).
  * verify_question ignores those claimed states: it replays plan.initial + the ops in dsx/simulators.py,
    then recomputes the answer with the same rule. If a claimed state was wrong, or the answer_index or
    options were changed, the two disagree and the question is rejected.
  * To know which rule built a question we remember (kind, param) in _RECIPES, keyed by question text.
The LLM may only reword the stem, and only when DSX_LLM_NARRATION=1; see _rephrase for the checks.
"""
import hashlib
import json
import os
import random
import re

from . import llm, simulators
from .schema import LessonPlan, QuizQuestion

_RECIPES: dict[str, tuple[str, object]] = {}     # question text -> (kind, param)
LETTERS = "ABCD"


# ---------- small helpers ----------

def _fmt(v) -> str:
    if isinstance(v, list):
        return ", ".join(map(str, v)) if v else "nothing"
    return "nothing" if v is None else str(v)


def _before(plan, trace, k):
    """State before step k (k is 1-based)."""
    return trace[k - 2][0] if k > 1 else simulators.initial_state(plan.structure, plan.initial)


def _scalars(obj, out):
    """Collect every number/name in the lesson data: the pool of plausible distractors."""
    if isinstance(obj, dict):
        for v in obj.values():
            _scalars(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _scalars(v, out)
    elif isinstance(obj, (int, float, str)) and not isinstance(obj, bool) and obj not in out:
        out.append(obj)
    return out


def _pool(plan) -> list:
    return _scalars([plan.initial] + [s.args for s in plan.steps] + [s.state for s in plan.steps], [])


def _value_distractors(answer, pool) -> list[str]:
    out = [str(v) for v in pool]
    if isinstance(answer, int):                    # neighbours of the answer if the pool is small
        out += [str(answer + d) for d in (1, -1, 2, 10)]
    return out


def _list_distractors(lst, pool, extra=()) -> list[str]:
    """Wrong orders of the same values (reversed, sorted, rotated, one missing, one extra)."""
    cands = list(extra) + [lst[::-1], lst[1:] + lst[:1], lst[:-1], lst[1:]]
    try:
        cands += [sorted(lst), sorted(lst, reverse=True)]
    except TypeError:
        pass
    if len(lst) >= 2:
        cands.append([lst[1], lst[0]] + lst[2:])
    cands += [lst + [v] for v in pool if v not in lst][:2]
    return [_fmt(c) for c in cands]


# ---------- question kinds: (plan, trace, param) -> (stem, answer, distractors, why) ----------

def _end(plan, trace, _):
    items = trace[-1][0]["items"]
    top = plan.structure == "stack"
    word, ans = ("top of the stack", items[-1] if items else None) if top else \
                ("front of the queue", items[0] if items else None)
    order = "bottom to top" if top else "front to rear"
    return (f"After all the steps, which value is at the {word}?", _fmt(ans),
            _value_distractors(ans, _pool(plan)),
            f"After step {len(trace)} the {plan.structure} holds {_fmt(items)} from {order}, "
            f"so the {word} is {_fmt(ans)}.")


def _removed(plan, trace, k):
    op, before, ans = plan.steps[k - 1].op, _before(plan, trace, k)["items"], trace[k - 1][1]
    end = "top" if plan.structure == "stack" else "front"
    return (f"What did step {k}, {op}, return?", _fmt(ans), _value_distractors(ans, _pool(plan)),
            f"Before step {k} the {plan.structure} was {_fmt(before)}, and {op} returns the {end} value, {ans}.")


def _hypo(plan, trace, x):
    final = trace[-1][0]
    if plan.structure == "stack":
        s, _ = simulators.apply("stack", final, "push", [x], plan.initial)
        _, ans = simulators.apply("stack", s, "pop", [], plan.initial)
        stem = f"If we pushed {x} now and then popped once, which value would come out?"
        why = f"A stack is last in, first out, so pop removes the value pushed most recently, {ans}."
    else:
        s, _ = simulators.apply("queue", final, "enqueue", [x], plan.initial)
        _, ans = simulators.apply("queue", s, "dequeue", [], plan.initial)
        stem = f"If we enqueued {x} now and then dequeued once, which value would come out?"
        why = f"A queue is first in, first out, so dequeue removes the oldest value at the front, {ans}."
    return stem, _fmt(ans), _value_distractors(ans, [x] + _pool(plan)), why


def _ll_order(plan, trace, _):
    nodes = trace[-1][0]["nodes"]
    return ("After all the steps, what is the list from head to tail?", _fmt(nodes),
            _list_distractors(nodes, _pool(plan)),
            f"Replaying every insert and delete leaves the nodes {_fmt(nodes)} from head to tail.")


def _ll_head(plan, trace, _):
    nodes = trace[-1][0]["nodes"]
    ans = nodes[0] if nodes else None
    return ("After all the steps, which value is at the head of the list?", _fmt(ans),
            _value_distractors(ans, _pool(plan)),
            f"The final list is {_fmt(nodes)}, so the head, the first node, is {_fmt(ans)}.")


def _ll_member(plan, trace, param):
    k, x = param
    nodes = trace[k - 1][0]["nodes"]
    yes = x in nodes
    return (f"Is {x} in the list right after step {k}?", "Yes" if yes else "No", ["No" if yes else "Yes"],
            f"After step {k} the list is {_fmt(nodes)}, so {x} {'is' if yes else 'is not'} in it.")


def _bst_root(plan, trace, _):
    tree = trace[-1][0]["tree"]
    ans = tree["value"] if tree else None
    return ("Which value is at the root of the final tree?", _fmt(ans), _value_distractors(ans, _pool(plan)),
            f"The first value inserted, {_fmt(ans)}, becomes the root and later values go below it.")


def _bst_inorder(plan, trace, _):
    ans = simulators.bst_inorder(trace[-1][0]["tree"])
    inserted = [s.args[0] for s in plan.steps if s.op == "insert"]
    return ("What does an inorder traversal of the final tree output?", _fmt(ans),
            _list_distractors(ans, _pool(plan), extra=[inserted]),
            "Inorder visits left subtree, node, then right subtree, so a BST comes out sorted: "
            f"{_fmt(ans)}.")


def _bst_path(plan, trace, x):
    path = simulators.bst_path(trace[-1][0]["tree"], x)
    return (f"Searching the final tree for {x}, which values are compared, in order?", _fmt(path),
            _list_distractors(path, _pool(plan)),
            f"Starting at the root we go left when {x} is smaller and right when it is larger, "
            f"comparing {_fmt(path)}.")


def _bfs_order(plan, trace, _):
    visited = trace[-1][0]["visited"]
    start = plan.initial.get("start")
    return (f"In what order does BFS starting at {start} visit the nodes?", _fmt(visited),
            _list_distractors(visited, plan.initial.get("nodes", [])),
            f"BFS visits {start}, then its neighbours, then theirs, giving {_fmt(visited)}.")


def _bfs_kth(plan, trace, k):
    visited = trace[-1][0]["visited"]
    return (f"Which node is visited at position {k} in the BFS order?", _fmt(visited[k - 1]),
            [str(n) for n in plan.initial.get("nodes", [])],
            f"The BFS visit order is {_fmt(visited)}, so position {k} is {visited[k - 1]}.")


def _bfs_queue(plan, trace, k):
    st = trace[k - 1][0]
    return (f"Which nodes are waiting in the queue right after BFS visits {st['current']}?",
            _fmt(st["queue"]), _list_distractors(st["queue"], plan.initial.get("nodes", []),
                                                 extra=[_before(plan, trace, k)["queue"], []]),
            f"Visiting {st['current']} removes it from the front and adds its undiscovered neighbours "
            f"at the back, so the queue holds {_fmt(st['queue'])}.")


CONCEPTS = {   # structure -> (stem, answer, distractors, why); fixed facts, correct by construction
    "stack": ("Which rule does a stack follow?", "Last in, first out (LIFO)",
              ["First in, first out (FIFO)", "Smallest value out first", "Random order"],
              "Push and pop both work at the top, so the newest item leaves first."),
    "queue": ("Which rule does a queue follow?", "First in, first out (FIFO)",
              ["Last in, first out (LIFO)", "Largest value out first", "Random order"],
              "Enqueue adds at the rear and dequeue removes from the front, so the oldest item leaves first."),
    "linked_list": ("How long does inserting a new node at the head of a linked list take?", "O(1)",
                    ["O(n)", "O(log n)", "O(n squared)"],
                    "We only point the new node at the old head and move the head pointer, whatever the length."),
    "bst": ("In a binary search tree, where are values smaller than a node stored?", "In its left subtree",
            ["In its right subtree", "Always at the root", "In a separate list"],
            "The BST rule keeps smaller values on the left and larger values on the right."),
    "bfs": ("Which data structure does BFS use to decide which node to visit next?", "A queue",
            ["A stack", "A binary search tree", "A sorted array"],
            "A first in, first out queue makes BFS finish one distance level before starting the next."),
}


def _concept(plan, trace, _):
    return CONCEPTS[plan.structure]


KINDS = {"end": _end, "removed": _removed, "hypo": _hypo, "ll_order": _ll_order, "ll_head": _ll_head,
         "ll_member": _ll_member, "bst_root": _bst_root, "bst_inorder": _bst_inorder, "bst_path": _bst_path,
         "bfs_order": _bfs_order, "bfs_kth": _bfs_kth, "bfs_queue": _bfs_queue, "concept": _concept}

BY_STRUCTURE = {"stack": ["end", "removed", "hypo"], "queue": ["end", "removed", "hypo"],
                "linked_list": ["ll_order", "ll_head", "ll_member"],
                "bst": ["bst_root", "bst_inorder", "bst_path"],
                "bfs": ["bfs_order", "bfs_kth", "bfs_queue"]}


def _params(kind, plan, rng) -> list:
    """Candidate parameters for a kind on this plan ([] = kind not usable here, [None] = no parameter)."""
    steps = plan.steps
    if kind == "removed":
        return [s.index for s in steps if s.op in ("pop", "dequeue", "peek")]
    if kind == "hypo":
        used = set(_pool(plan))
        return [rng.choice([v for v in range(1, 100) if v not in used])]
    if kind == "ll_member":
        return [(s.index, x) for s in steps for x in _pool(plan)]
    if kind == "bst_path":
        tree = steps[-1].state["tree"]
        values = simulators.bst_inorder(tree)
        return [v for v in values if v != tree["value"]] or values       # skip the trivial root
    if kind == "bfs_kth":
        return list(range(1, len(steps[-1].state.get("visited", [])) + 1))
    if kind == "bfs_queue":
        return [s.index for s in steps if s.state.get("queue")] or [s.index for s in steps]
    return [None]


# ---------- public API ----------

def _seed(plan: LessonPlan) -> int:
    """Seed from the lesson data (not the narration) so the same lesson always gets the same quiz."""
    data = json.dumps([plan.structure, plan.initial, [(s.op, s.args) for s in plan.steps]], default=str)
    return int(hashlib.md5(data.encode()).hexdigest(), 16)


KEY_VERBS = ("pop", "push", "dequeue", "enqueue", "visit", "search", "insert", "delete",
             "front", "top", "root", "head", "inorder")


def _rephrase(stem: str, level: str) -> str:
    """Optionally let the LLM reword the stem (opt-in: DSX_LLM_NARRATION=1, like narration).

    The 1b model can keep the numbers yet destroy the meaning, so the rewording is kept only if
    it keeps every number/node name and every key verb, is at most 1.5x the words, and ends with '?'.
    """
    if os.getenv("DSX_LLM_NARRATION", "0") != "1":
        return stem
    try:
        new = llm.chat(f"Rephrase this quiz question for a {level} learner. Keep every number and "
                       f"letter exactly. Reply with the question only.\n\n{stem}", temperature=0.5)
    except llm.LLMError:
        return stem
    new = new.strip().strip('"').strip()
    keep = re.findall(r"\b(?:\d+|[A-Z])\b", stem)
    verbs = [v for v in KEY_VERBS if re.search(rf"\b{v}", stem, re.I)]      # "pop" also matches "popped"
    ok = (new.endswith("?") and len(new.split()) <= 1.5 * len(stem.split()) and "\n" not in new
          and all(re.search(rf"\b{re.escape(t)}\b", new) for t in keep)
          and all(re.search(rf"\b{v}", new, re.I) for v in verbs)
          and (" not " in stem) == (" not " in new))
    return new if ok else stem


def make_quiz(plan: LessonPlan, n: int = 3) -> list[QuizQuestion]:
    """Up to n questions about this lesson's data (n-1 data questions + 1 concept), all verified."""
    rng = random.Random(_seed(plan))
    trace = [(s.state, s.result) for s in plan.steps]          # the plan's own (claimed) states
    kinds = BY_STRUCTURE[plan.structure][:]
    rng.shuffle(kinds)
    order = kinds[:max(n - 1, 0)] + ["concept"] + kinds[max(n - 1, 0):]
    quiz = []
    for kind in order:
        if len(quiz) == n:
            break
        try:
            params = _params(kind, plan, rng)
            if not params:
                continue
            param = rng.choice(params)
            stem, answer, distractors, why = KINDS[kind](plan, trace, param)
        except (simulators.OpError, KeyError, IndexError, TypeError, AttributeError):
            continue
        wrong = list(dict.fromkeys(d for d in distractors if d != answer))
        options = rng.sample(wrong, min(3, len(wrong)))
        if not options:
            continue
        idx = rng.randrange(len(options) + 1)
        options.insert(idx, answer)
        stem = _rephrase(stem, plan.level)
        _RECIPES[stem] = (kind, param)
        q = QuizQuestion(question=stem, options=options, answer_index=idx, explanation=why)
        q.verified = verify_question(plan, q)
        if q.verified:
            quiz.append(q)
    return quiz


def verify_question(plan: LessonPlan, q: QuizQuestion) -> bool:
    """Recompute the answer from a fresh simulator replay and check it sits at q.answer_index."""
    if q.question not in _RECIPES or len(set(q.options)) != len(q.options):
        return False
    kind, param = _RECIPES[q.question]
    try:
        truth = simulators.run(plan.structure, plan.initial, [(s.op, s.args) for s in plan.steps])
        _, answer, _, _ = KINDS[kind](plan, truth, param)
    except (simulators.OpError, KeyError, IndexError, TypeError, AttributeError):
        return False
    return 0 <= q.answer_index < len(q.options) and q.options[q.answer_index] == answer


def quiz_narration(q: QuizQuestion, number: int) -> str:
    """Spoken text: question, lettered options, a pause cue, then the answer and the reason."""
    opts = [f"{LETTERS[i]}: {o}" for i, o in enumerate(q.options)]
    listed = ", ".join(opts[:-1]) + f", or {opts[-1]}" if len(opts) > 1 else opts[0]
    return (f"Question {number}. {q.question} Is it {listed}? Take a moment to think. "
            f"The answer is {opts[q.answer_index]}. {q.explanation}")
