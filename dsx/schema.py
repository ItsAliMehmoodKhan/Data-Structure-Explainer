"""The scene plan: the single contract shared by every module.

The LLM never draws. It (helps) fill a LessonPlan; the renderer draws the plan.
State shapes (exact, compared by the verifier):
  linked_list : {"nodes": [v, ...]}                 head -> tail
  stack       : {"items": [v, ...]}                 bottom -> top
  queue       : {"items": [v, ...]}                 front -> rear
  bst         : {"tree": None | {"value": v, "left": <tree|None>, "right": <tree|None>}}
  bfs         : {"current": node|None, "queue": [node, ...], "visited": [node, ...]}
Initial data (LessonPlan.initial):
  linked_list {"nodes": [...]}, stack/queue {"items": [...]}, bst {"values": [...]}  (all optional)
  bfs {"nodes": ["A",...], "edges": [["A","B"], ...], "start": "A"}   (undirected)
"""
from typing import Any, Literal

from pydantic import BaseModel, Field

Structure = Literal["linked_list", "stack", "queue", "bst", "bfs"]
Level = Literal["beginner", "intermediate", "advanced"]

ALLOWED_OPS: dict[str, set[str]] = {
    "linked_list": {"insert_head", "insert_tail", "delete", "search"},
    "stack": {"push", "pop", "peek"},
    "queue": {"enqueue", "dequeue", "peek"},
    "bst": {"insert", "search", "inorder"},
    "bfs": {"visit"},
}


class Step(BaseModel):
    index: int                                  # 1-based; "step 4" in a revision means index 4
    op: str                                     # one of ALLOWED_OPS[structure]
    args: list[Any] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)  # claimed state AFTER the op
    result: Any = None                          # claimed return value (pop -> value, search -> bool, ...)
    narration: str = ""
    level: Level | None = None                  # per-step override set by revisions; None -> plan.level
    pace: float = 1.0                           # >1 slower (longer audio + hold), <1 faster


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    answer_index: int
    explanation: str = ""
    verified: bool = False                      # True only after the answer is recomputed in code


class LessonPlan(BaseModel):
    version: int = 1
    topic: str                                  # what the learner typed
    structure: Structure
    level: Level = "intermediate"
    title: str
    initial: dict[str, Any] = Field(default_factory=dict)
    intro: str = ""                             # intro narration
    steps: list[Step]
    summary: str = ""                           # summary narration
    quiz: list[QuizQuestion] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)  # human-readable revision log

    def scene_ids(self) -> list[str]:
        """Scene order of the final video."""
        return (["intro"] + [f"step-{s.index}" for s in self.steps] + ["summary"]
                + [f"quiz-{i + 1}" for i in range(len(self.quiz))])

    def step(self, index: int) -> Step:
        return next(s for s in self.steps if s.index == index)

    def level_for(self, step: Step) -> Level:
        return step.level or self.level


class StepCheck(BaseModel):
    index: int
    ok: bool
    issues: list[str] = Field(default_factory=list)   # e.g. "state: claimed [3,7] but true [7,3]"


class VerificationReport(BaseModel):
    ok: bool
    plan_issues: list[str] = Field(default_factory=list)  # illegal ops, bad args, ...
    steps: list[StepCheck] = Field(default_factory=list)
    repaired: int = 0                                    # how many steps were corrected

    def summary(self) -> str:
        bad = [c for c in self.steps if not c.ok]
        return (f"{len(self.steps)} steps checked, {len(bad)} mismatches, "
                f"{self.repaired} repaired, {len(self.plan_issues)} plan issues")
