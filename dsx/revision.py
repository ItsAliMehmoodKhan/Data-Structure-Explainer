"""Turn a learner's revision ("slow down step 4") into edits on a NEW plan version.

Regex handles the common phrasings (fast, predictable, testable); the small LLM is only a
fallback for odd wording, and its JSON is validated by the `Edit` model before use.
Only scenes whose narration, pace or level changed get new cache keys, so only they re-render.
"""
import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from . import llm
from .schema import Level, LessonPlan

EXAMPLE = "Try e.g. 'slow down step 4', 'explain step 2 again' or 'explain it for a beginner'."


class Edit(BaseModel):
    action: Literal["slow_down", "speed_up", "re_explain", "set_level"]
    step: int | None = None          # None = whole lesson
    level: Level | None = None       # only for set_level


NUMBER_WORDS = {w: i + 1 for i, w in enumerate(
    "one two three four five six seven eight nine ten".split())}
NUMBER_WORDS |= {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split())}

# "step 4", "step four", "step #4", "steps 2", "step number 4"  |  "the 4th step", "fourth step"
STEP = re.compile(r"\bsteps?\s*(?:number\s*|no\.?\s*|#\s*)?(\w+)|\b(\w+)(?=\s+step\b)")
SLOW = re.compile(r"\bslow|\btoo fast\b")
FAST = re.compile(r"\bspeed\b|\bfaster\b|\bquicker\b|\bhurry\b|\btoo slow\b")
LEVELS = [("beginner", re.compile(r"beginner|simpl|easier|novice|newbie|\bi'?m new\b|\bnew to\b")),
          ("advanced", re.compile(r"advanced|technical|in[- ]depth|expert|deeper")),
          ("intermediate", re.compile(r"intermediate"))]
AGAIN = re.compile(r"explain|more detail|repeat|differently|clarify|elaborate|once more|didn'?t get")
SPLIT = re.compile(r"\band\b|\bthen\b|\balso\b|\bplus\b|[,;.]")


def _number(word: str, n_steps: int) -> int | None:
    """'4', '4th', 'four', 'fourth', 'last' -> int; anything else -> None."""
    word = word.lower()
    if word == "last":
        return n_steps
    digits = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", word)
    return int(digits.group(1)) if digits else NUMBER_WORDS.get(word)


def _step_in(clause: str, n_steps: int) -> int | None:
    for m in STEP.finditer(clause):
        n = _number(m.group(1) or m.group(2), n_steps)
        if n is not None:
            return n
    bare = re.fullmatch(r"\s*(\w+)\s*", clause)        # "... steps 2 and 3": the "3" clause
    return _number(bare.group(1), n_steps) if bare else None


def _actions(clause: str) -> list[tuple[str, str | None]]:
    """(action, level) pairs found in one clause; pace and wording can both appear."""
    found = []
    if SLOW.search(clause):
        found.append(("slow_down", None))
    elif FAST.search(clause):
        found.append(("speed_up", None))
    level = next((name for name, rx in LEVELS if rx.search(clause)), None)
    if level:
        found.append(("set_level", level))
    elif AGAIN.search(clause):
        found.append(("re_explain", None))
    return found


def _regex_edits(text: str, n_steps: int) -> list[Edit]:
    edits, last_actions = [], []
    for clause in SPLIT.split(text.lower()):
        step, actions = _step_in(clause, n_steps), _actions(clause)
        if not actions and step is not None:            # "slow down step 2 and 3"
            actions = last_actions
        for a, lv in actions:
            if (e := Edit(action=a, step=step, level=lv)) not in edits:   # "technical, in depth" = 1 edit
                edits.append(e)
        last_actions = actions or last_actions
    return edits


def _llm_edits(text: str, n_steps: int) -> list[Edit]:
    """Fallback for wording the regex missed. Any malformed output counts as 'not understood'."""
    prompt = (f"A video lesson has steps 1 to {n_steps}. Convert the learner's request into JSON "
              '{"edits": [{"action": "slow_down|speed_up|re_explain|set_level", "step": <int or null>, '
              '"level": "beginner|intermediate|advanced or null"}]}. '
              f'Return {{"edits": []}} if it is not a request about the lesson.\nRequest: {text}')
    try:
        data = llm.chat_json(prompt)
        items = data.get("edits", []) if isinstance(data, dict) else data
        edits = [Edit.model_validate(e) for e in items]
    except (llm.LLMError, ValidationError, AttributeError, TypeError):
        return []
    return [e for e in edits if e.action != "set_level" or e.level]


def parse_revision(text: str, plan: LessonPlan) -> list[Edit]:
    """Regex first, LLM fallback; every step must exist in this plan."""
    n = len(plan.steps)
    edits = _regex_edits(text, n) or _llm_edits(text, n)
    if not edits:
        raise ValueError(f"Sorry, I did not understand '{text}'. {EXAMPLE}")
    valid = {s.index for s in plan.steps}
    for e in edits:
        if e.step is not None and e.step not in valid:
            raise ValueError(f"There is no step {e.step}: this lesson has {n} steps. {EXAMPLE}")
        if e.action == "re_explain" and e.step is None:     # never silently re-narrate every step
            raise ValueError(f"Which step should I explain again? This lesson has {n} steps. "
                             "Try e.g. 'explain step 2 again'.")
    return edits


def describe(e: Edit) -> str:
    where = f"step {e.step}" if e.step else "the whole lesson"
    if e.action == "set_level":
        return f"{e.level} level for {where}"
    return f"{e.action.replace('_', ' ')} {where}"


def _signature(plan: LessonPlan, sid: str):
    """What a scene's sound depends on (narration, pace, level); quiz scenes never change here."""
    if sid.startswith("step-"):
        return plan.step(int(sid[5:])).model_dump()
    if sid in ("intro", "summary"):
        return getattr(plan, sid), plan.level
    return None


def apply_revision(plan: LessonPlan, text: str) -> tuple[LessonPlan, list[str], str]:
    """Return (new plan version, ids of scenes that changed, message for the UI)."""
    from . import narration                                   # lazy: avoids import cycles
    edits = parse_revision(text, plan)
    new = plan.model_copy(deep=True)                           # never mutate the old version
    for e in edits:
        steps = [new.step(e.step)] if e.step else new.steps
        if e.action == "slow_down":
            for s in steps:
                s.pace = round(min(2.5, s.pace * 1.4), 3)
        elif e.action == "speed_up":
            for s in steps:
                s.pace = round(max(0.6, s.pace / 1.4), 3)
        elif e.action == "set_level" and e.step is None:      # whole lesson at a new level
            new.level, new.intro, new.summary = e.level, "", ""
            for s in new.steps:
                s.level, s.narration = None, ""
            new = narration.write_narration(new)
        elif e.action == "set_level":                          # one step at a new level
            s = new.step(e.step)
            s.level, s.narration = e.level, ""
            s.narration = narration.narrate_step(new, s)
        else:                                                  # re_explain: always new, more detailed words
            s = new.step(e.step)
            previous, s.narration = s.narration, ""
            s.narration = narration.explain_again(new, s, previous)
    new.version = plan.version + 1
    summary = "; ".join(describe(e) for e in edits)
    new.history.append(f"v{new.version}: {summary}")
    changed = [sid for sid in plan.scene_ids() if _signature(plan, sid) != _signature(new, sid)]
    msg = (f"v{new.version}: {summary}. Re-rendering {', '.join(changed)}." if changed
           else f"v{new.version}: {summary}. Nothing changed (already at that pace or wording).")
    return new, changed, msg
