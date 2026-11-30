"""Narration: the words spoken over each scene.

Templates are deterministic and always true (built from simulator data). The LLM may write
nicer sentences, but its text is kept only if `verifier.check_narration` finds no issues;
otherwise we fall back to the template. Intro/summary: the LLM text may contain no digits
(so it cannot invent values); the summary's final-state sentence always comes from code.
"""
import os
import re

from . import llm, simulators
from .schema import LessonPlan, Step

NAMES = {"linked_list": "linked list", "stack": "stack", "queue": "queue",
         "bst": "binary search tree", "bfs": "breadth-first search"}


# ---------- small helpers ----------

def _say(values) -> str:
    """[5, 9, 12] -> '5, 9 and 12' (digits, because the verifier checks digits)."""
    v = [str(x) for x in values]
    return "nothing" if not v else v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def prev_state(plan: LessonPlan, step: Step) -> dict:
    """True state before `step`: previous step's state, or the initial state for step 1."""
    before = [s for s in plan.steps if s.index < step.index]
    return before[-1].state if before else simulators.initial_state(plan.structure, plan.initial)


def _values(plan: LessonPlan, state: dict) -> list:
    """The state as a flat list in reading order (BST: sorted order)."""
    if plan.structure == "bst":
        return simulators.bst_inorder(state.get("tree"))
    if plan.structure == "bfs":
        return state.get("visited", [])
    return state.get("items", state.get("nodes", []))


def _pick(level: str, beginner: str, intermediate: str, advanced: str) -> str:
    return {"beginner": beginner, "intermediate": intermediate, "advanced": advanced}[level]


# ---------- step templates ----------

def template_step(plan: LessonPlan, step: Step) -> str:
    """Deterministic, always-correct narration for one step at its level."""
    lv, op, r = plan.level_for(step), step.op, step.result
    x = step.args[0] if step.args else None
    before, after = prev_state(plan, step), step.state
    s = plan.structure

    if s == "stack":
        items = after["items"]
        top = (f"The new top is {items[-1]}." if items else "The stack is now empty.")
        if op == "push":
            return _pick(lv,
                f"Think of a pile of plates. We put plate {x} on the top of the pile, "
                f"so now the pile has {_plural(len(items), 'plate')} and {x} sits on top.",
                f"We push {x} onto the stack. It goes on top, so the stack now holds "
                f"{_say(items)}, from bottom to top.",
                f"Push {x}: it is placed on top in constant time, nothing else moves. "
                f"The stack now holds {_say(items)}, from bottom to top.")
        if op == "pop":
            return _pick(lv,
                f"We take the top plate off the pile. That plate is {r}, the last one we put on. "
                + (f"Now {items[-1]} sits on top." if items else "The pile is now empty."),
                f"We pop the stack, which removes and returns the top item, {r}. "
                f"Last in, first out. {top}",
                f"Pop removes and returns {r} in constant time. {top} "
                f"Popping an empty stack would be an underflow error, so real code checks first.")
        return _pick(lv,  # peek
            f"We just look at the top plate without lifting it. It is {r}, and the pile stays the same.",
            f"Peek returns the top item, {r}, without removing it. The stack does not change.",
            f"Peek reads the top item, {r}, in constant time and leaves the stack unchanged. "
            f"On an empty stack it would fail, so check for that first.")

    if s == "queue":
        items = after["items"]
        front = (f"The new front is {items[0]}." if items else "The queue is now empty.")
        if op == "enqueue":
            return _pick(lv,
                f"Picture a line at a shop. A new customer, {x}, joins the back of the line. "
                f"The line is now {_say(items)}, from front to back.",
                f"We enqueue {x} at the rear of the queue. The queue now holds {_say(items)}, "
                f"from front to rear.",
                f"Enqueue adds {x} at the rear in constant time. The queue now holds "
                f"{_say(items)}, from front to rear.")
        if op == "dequeue":
            return _pick(lv,
                f"The customer at the front of the line, {r}, is served and leaves. "
                f"First to arrive, first to leave. "
                + (f"Now {items[0]} is first in line." if items else "The line is now empty."),
                f"We dequeue, which removes the front item, {r}. First in, first out. {front}",
                f"Dequeue removes {r} from the front in constant time, using a linked list or a "
                f"circular buffer. {front} Dequeuing an empty queue would be an underflow error.")
        return _pick(lv,  # peek
            f"We look at who is first in line without serving them. It is {r}, and the line stays the same.",
            f"Peek returns the front item, {r}, without removing it. The queue does not change.",
            f"Peek reads the front item, {r}, in constant time and leaves the queue unchanged. "
            f"On an empty queue it would fail.")

    if s == "linked_list":
        nodes = after["nodes"]
        now = f"The list is now {_say(nodes)}." if nodes else "The list is now empty."
        if op == "insert_head":
            return _pick(lv,
                f"Think of a train. We hook a new carriage, {x}, onto the front of the train. "
                f"The train is now {_say(nodes)}.",
                f"We insert {x} at the head. Its next pointer points to the old first node. {now}",
                f"Inserting {x} at the head takes constant time: one new node, no walking. {now}")
        if op == "insert_tail":
            return _pick(lv,
                f"We add a new carriage, {x}, to the back of the train. The train is now {_say(nodes)}.",
                f"We insert {x} at the tail by walking to the last node and linking it in. {now}",
                f"Inserting {x} at the tail costs linear time, O of n, because we walk from the head, "
                f"unless we keep a tail pointer. {now}")
        if op == "delete":
            if not r:
                return f"We look for {x} to delete it, but it is not in the list, so nothing changes."
            return _pick(lv,
                f"We unhook carriage {x} and join its neighbours together. The train is now {_say(nodes)}.",
                f"We delete {x}: the node before it now points past it. {now}",
                f"Deleting {x} needs a linear search, O of n, then a constant time pointer change. {now}")
        found = f"{x} is found." if r else f"{x} is not found."
        return _pick(lv,  # search
            f"We walk along the train, carriage by carriage, looking for {x}. {found}",
            f"We search for {x} by following next pointers from the head. {found}",
            f"Searching for {x} is a linear scan from the head, O of n in the worst case. {found}")

    if s == "bst":
        if op == "insert":
            path = simulators.bst_path(before.get("tree"), x)
            if not path:
                where = f"The tree was empty, so {x} becomes the root."
            elif x in path:
                where = f"{x} is already in the tree, so nothing changes."
            else:
                side = "left" if x < path[-1] else "right"
                where = f"Comparing with {_say(path)}, it becomes the {side} child of {path[-1]}."
            return _pick(lv,
                f"Like a family tree, smaller values go to the left and bigger values go to the right. "
                f"We place {x}. {where}",
                f"We insert {x}, going left when it is smaller and right when it is bigger. {where}",
                f"Insert {x}. {where} This costs O of h, the tree height: log n when balanced, "
                f"but n in the worst case, for sorted input.")
        if op == "search":
            path = simulators.bst_path(after.get("tree"), x)
            found = f"{x} is found." if r else f"We reach an empty spot, so {x} is not found."
            return _pick(lv,
                f"We look for {x}, going left for smaller and right for bigger, checking {_say(path)}. {found}",
                f"We search for {x}, comparing with {_say(path)} on the way down. {found}",
                f"Searching for {x} compares {_say(path)}, one node per level, so it costs O of h. {found}")
        return _pick(lv,  # inorder
            f"We visit every member: the left side first, then the parent, then the right side. "
            f"That reads the values in order: {_say(r)}.",
            f"An inorder traversal visits left subtree, node, then right subtree, "
            f"which gives sorted order: {_say(r)}.",
            f"Inorder traversal gives sorted order, {_say(r)}. It touches every node once, "
            f"linear time, and uses stack space equal to the tree height.")

    # bfs: visit u
    q, new = after["queue"], r or []
    one = len(new) == 1
    added = (f"Its new neighbour{'' if one else 's'} {_say(new)} join{'s' if one else ''} the queue."
             if new else "It has no new neighbours to add.")
    wait = (f"The queue is now {_say(q)}." if q else "The queue is empty, so the search is finished.")
    return _pick(lv,
        f"Like ripples in water, we spread out from the start one ring at a time. "
        f"We visit {x}. " + (f"Its new neighbour{'' if one else 's'} {_say(new)} will be visited later."
                             if new else "It has no new neighbours."),
        f"We take {x} from the front of the queue and visit it. {added} {wait}",
        f"We dequeue and visit {x}. {added} {wait} Each node is queued at most once, "
        f"so BFS runs in O of V plus E time.")


# ---------- intro / summary templates ----------

INTRO = {
    "stack": ("A stack is like a pile of plates: you only add or take plates at the top.",
              "A stack is a last in, first out data structure.",
              "A stack is a last in, first out structure where push, pop and peek all take constant time."),
    "queue": ("A queue is like a line at a shop: people join at the back and leave from the front.",
              "A queue is a first in, first out data structure.",
              "A queue is a first in, first out structure where enqueue and dequeue take constant time."),
    "linked_list": ("A linked list is like a train: each carriage is hooked to the next one.",
                    "A linked list is a chain of nodes, where each node points to the next one.",
                    "A linked list is a chain of nodes linked by pointers, with no random access."),
    "bst": ("A binary search tree is like a family tree where smaller values go left and bigger values go right.",
            "A binary search tree keeps smaller keys in the left subtree and bigger keys in the right subtree.",
            "A binary search tree keeps left keys smaller and right keys bigger, so operations cost O of h."),
    "bfs": ("Breadth-first search explores a graph like ripples in water, one ring at a time.",
            "Breadth-first search visits a graph level by level, using a queue.",
            "Breadth-first search visits a graph level by level with a queue, in O of V plus E time."),
}
PLAN_OF = {"stack": "push and pop values and watch the top",
           "queue": "enqueue and dequeue values and watch the front",
           "linked_list": "insert, search and delete nodes",
           "bst": "insert values, search for one, and read them back in order",
           "bfs": "visit the nodes from the start node and watch the queue"}
RULE = {"stack": "The key rule is last in, first out: the newest item always leaves first.",
        "queue": "The key rule is first in, first out: the oldest item always leaves first.",
        "linked_list": "The key idea is that nodes are joined by pointers, so we change links instead of moving data.",
        "bst": "The key rule is smaller to the left, bigger to the right, so an inorder walk is sorted.",
        "bfs": "The key rule is level by level: a queue makes us finish nearer nodes before farther ones."}
LEVELS = ("beginner", "intermediate", "advanced")


def template_intro(plan: LessonPlan) -> str:
    what = INTRO[plan.structure][LEVELS.index(plan.level)]
    return f"Welcome! {what} In this lesson we will {PLAN_OF[plan.structure]}, step by step."


def final_state_sentence(plan: LessonPlan) -> str:
    """Code-built recap of the true final state (the only digits a summary may contain)."""
    st = plan.steps[-1].state if plan.steps else simulators.initial_state(plan.structure, plan.initial)
    v = _values(plan, st)
    return {"stack": f"At the end, the stack holds {_say(v)}, from bottom to top.",
            "queue": f"At the end, the queue holds {_say(v)}, from front to rear.",
            "linked_list": f"At the end, the list reads {_say(v)}, from head to tail.",
            "bst": f"At the end, the tree holds {_say(v)} in sorted order.",
            "bfs": f"We visited the nodes in the order {_say(v)}."}[plan.structure]


def template_summary(plan: LessonPlan) -> str:
    return f"{RULE[plan.structure]} {final_state_sentence(plan)}"


# ---------- LLM narration ----------

STYLE = {"beginner": "Use an everyday analogy and simple words, no jargon.",
         "intermediate": "Use plain technical language.",
         "advanced": "Mention time or space complexity and an edge case."}
SYSTEM = ("You write the voice-over for an animated data structure lesson. Reply with plain "
          "spoken English only: no lists, no markdown, no quotes, no preamble.")


def clean(text: str, max_sentences: int = 3) -> str:
    """Strip markdown/quotes/preambles from LLM output and keep at most `max_sentences`."""
    text = re.sub(r"[*_#`\"“”]", "", text)
    text = re.sub(r"^\s*(here\b[^:\n]*|narration|voice-?over)\s*:\s*", "", text, flags=re.I)
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:max_sentences]).strip()


def _describe(plan: LessonPlan, state: dict) -> str:
    s = plan.structure
    if s == "stack":
        return f"items bottom to top {state['items']}"
    if s == "queue":
        return f"items front to rear {state['items']}"
    if s == "linked_list":
        return f"nodes head to tail {state['nodes']}"
    if s == "bst":
        t = state.get("tree")
        return f"root {t['value'] if t else None}, values in order {simulators.bst_inorder(t)}"
    return f"current {state['current']}, queue {state['queue']}, visited {state['visited']}"


# A 1b model often gets the meaning wrong even when its numbers are right ("pushed to the bottom"),
# so the LLM only REPHRASES the code-written template, and strict checks decide if we keep it.
# Measured on the 15 example plans: even text that passed every check was often wrong in meaning
# ("34 is smaller than 6"), so LLM narration is opt-in. Templates are the safe default.
LLM_NARRATION = os.getenv("DSX_LLM_NARRATION", "0") == "1"
MAX_WORDS = 45                                   # about 15 s of speech
JUNK = re.compile(r"[\[\]{}()]|'\w+'|\bNone\b|\bTrue\b|\bFalse\b|:\s*$")
KEY = {"stack": r"last in|top", "queue": r"first in|front|rear|back|line", "linked_list": r"node|pointer|list|train",
       "bst": r"left|right|tree", "bfs": r"level|queue|neighbour|ring|ripple"}


def _acceptable(plan: LessonPlan, text: str, reference: str, max_words: int = MAX_WORDS) -> bool:
    """Shared rules for LLM text: same numbers as the reference, short, no code residue, on topic."""
    low = text.lower()
    return (bool(text) and len(text.split()) <= max_words and not JUNK.search(text)
            and set(re.findall(r"\d+", text)) == set(re.findall(r"\d+", reference))
            and re.search(KEY[plan.structure], low) is not None
            and not any(w in low for w in WRONG.get(plan.structure, ())))


def _rephrase(plan: LessonPlan, reference: str, level: str, facts: str = "") -> list[str]:
    """Up to 2 LLM rephrasings of `reference` (empty list if Ollama fails)."""
    prompt = (f"Topic: {NAMES[plan.structure]}. Learner level: {level}. {STYLE[level]}\n{facts}"
              f"Correct explanation: {reference}\n"
              f"Rewrite the correct explanation as natural spoken English in at most 3 short sentences "
              f"and under {MAX_WORDS} words. Keep every fact and every number exactly; add no new numbers.")
    out = []
    for _ in range(2 if LLM_NARRATION else 0):
        try:
            out.append(clean(llm.chat(prompt, system=SYSTEM, temperature=0.4)))
        except llm.LLMError:
            break
    return out


def narrate_step(plan: LessonPlan, step: Step) -> str:
    """LLM narration accepted only if the verifier AND our rules agree (2 tries), else the template."""
    from . import verifier                        # lazy: verifier module is developed in parallel
    ref = template_step(plan, step)
    facts = (f"Before: {_describe(plan, prev_state(plan, step))}. "
             f"Operation: {step.op} {' '.join(map(str, step.args))}. Result: {step.result}. "
             f"After: {_describe(plan, step.state)}.\n")
    for text in _rephrase(plan, ref, plan.level_for(step), facts):
        if (_acceptable(plan, text, ref)
                and not verifier.check_narration(plan, step.model_copy(update={"narration": text}))):
            return text
    return ref


WRONG = {"stack": ("first in, first out", "fifo"), "queue": ("last in, first out", "lifo")}


def narrate_intro(plan: LessonPlan) -> str:
    """Intro: LLM rephrasing of the template (no digits allowed), else the template."""
    ref = template_intro(plan)
    return next((t for t in _rephrase(plan, ref, plan.level) if _acceptable(plan, t, ref, 55)), ref)


def narrate_summary(plan: LessonPlan) -> str:
    """Summary: rephrased key rule + the code-built final state sentence."""
    rule = RULE[plan.structure]
    rule = next((t for t in _rephrase(plan, rule, plan.level) if _acceptable(plan, t, rule, 35)), rule)
    return f"{rule} {final_state_sentence(plan)}"


# ---------- "explain step k again" (revisions) ----------

ANALOGY = {"stack": "Remember the pile of plates: you can only touch the top one.",
           "queue": "Remember the line at a shop: you join at the back and leave from the front.",
           "linked_list": "Remember the train: each carriage only knows the carriage behind it.",
           "bst": "Remember the family tree: smaller to the left, bigger to the right, at every branch.",
           "bfs": "Remember the ripples in water: closer rings come before farther ones."}
CLOSERS = ("Take a moment to compare the picture before and after.",
           "Watch the animation once more to see the change.",
           "This one rule is all the step needs.")


def _change_sentence(plan: LessonPlan, step: Step) -> str:
    """Before vs after, from the TRUE states (so every number is allowed by the verifier)."""
    if plan.structure == "bfs":
        b, a = prev_state(plan, step)["queue"], step.state["queue"]
        return f"Before this step the queue was {_say(b)}; now it is {_say(a)}."
    b, a = _values(plan, prev_state(plan, step)), _values(plan, step.state)
    name = NAMES[plan.structure]
    if b == a:
        return f"Nothing in the {name} moves: it still holds {_say(a)}."
    return f"Before this step the {name} held {_say(b)}; now it holds {_say(a)}."


def explain_again(plan: LessonPlan, step: Step, previous: str) -> str:
    """Slower, more detailed narration for one step that always differs from `previous`."""
    from . import verifier
    base = template_step(plan, step)
    detailed = f"{ANALOGY[plan.structure]} {base} {_change_sentence(plan, step)}"
    if len(detailed.split()) > 60:                 # keep it about 20 s: drop the analogy first
        detailed = f"{base} {_change_sentence(plan, step)}"
    if LLM_NARRATION and llm.available():
        for t in _rephrase(plan, detailed, plan.level_for(step)):
            if (t != previous and _acceptable(plan, t, detailed, 60)
                    and not verifier.check_narration(plan, step.model_copy(update={"narration": t}))):
                return t
    if detailed != previous:
        return detailed
    return next(f"{detailed} {c}" for c in CLOSERS if f"{detailed} {c}" != previous)


def write_narration(plan: LessonPlan) -> LessonPlan:
    """New plan with every EMPTY narration field filled (filled ones are kept, for revisions)."""
    use_llm = LLM_NARRATION and llm.available()   # skip slow timeouts when Ollama is down
    new = plan.model_copy(deep=True)
    if not new.intro:
        new.intro = narrate_intro(new) if use_llm else template_intro(new)
    for st in new.steps:
        if not st.narration:
            st.narration = narrate_step(new, st) if use_llm else template_step(new, st)
    if not new.summary:
        new.summary = narrate_summary(new) if use_llm else template_summary(new)
    return new
