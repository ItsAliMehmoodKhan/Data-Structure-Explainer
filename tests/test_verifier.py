"""Verifier: corrupt known-true plans and check every error is caught and repaired."""
import random

import pytest

from dsx import config, examples, simulators
from dsx.schema import ALLOWED_OPS, LessonPlan, Step
from dsx.verifier import check_narration, repair, verify_plan

STRUCTURES = ["linked_list", "stack", "queue", "bst", "bfs"]


def narrated(structure: str, seed: int = 0) -> LessonPlan:
    """A true example plan with simple, correct narration on every step."""
    p = examples.example_plan(structure, seed=seed)
    for s in p.steps:
        key = (s.state["current"] if structure == "bfs" else s.result if s.op in ("pop", "dequeue", "peek")
               else s.args[0] if s.args else "")
        s.narration = f"In step {s.index} we {s.op} {key}."
        if s.op == "search":
            s.narration += " It was found." if s.result else " It was not found."
    p.intro = f"Let's learn about {p.title}."
    p.summary = f"That was {len(p.steps)} steps."
    return p


def all_issues(report) -> str:
    return " | ".join(report.plan_issues + [i for c in report.steps for i in c.issues])


def first(plan, op):
    return next(s for s in plan.steps if s.op == op)


def stack_plan(ops, initial=None):
    return examples.true_plan("stack", "stack", "intermediate", initial or {}, ops)


# ---------- correct plans pass untouched ----------

@pytest.mark.parametrize("structure", STRUCTURES)
def test_correct_plan_passes_and_repair_changes_nothing(structure):
    p = narrated(structure)
    report = verify_plan(p)
    assert report.ok, all_issues(report)
    fixed, report = repair(p)
    assert report.repaired == 0
    assert fixed.model_dump() == p.model_dump()


# ---------- wrong state / result ----------

@pytest.mark.parametrize("structure", STRUCTURES)
def test_wrong_state_detected_and_repaired(structure):
    good = narrated(structure)
    bad = good.model_copy(deep=True)
    bad.steps[2].state = good.steps[0].state                  # a stale state
    report = verify_plan(bad)
    assert not report.ok and "step 3 state: claimed" in all_issues(report)
    fixed, report = repair(bad)
    assert report.repaired == 1 and fixed.model_dump() == good.model_dump()
    assert verify_plan(fixed).ok


@pytest.mark.parametrize("structure,op", [("stack", "pop"), ("queue", "dequeue"), ("linked_list", "search"),
                                          ("bst", "search"), ("bfs", "visit")])
def test_wrong_result_detected_and_repaired(structure, op):
    good = narrated(structure)
    bad = good.model_copy(deep=True)
    step = first(bad, op)
    step.result = (not step.result) if op == "search" else ["Z"] if op == "visit" else 12345
    assert f"step {step.index} result: claimed" in all_issues(verify_plan(bad))
    fixed, _ = repair(bad)
    assert fixed.model_dump() == good.model_dump()


def test_string_numbers_and_tuples_are_normalised():
    p = narrated("stack")
    p.steps[0].state = {"items": tuple(str(v) for v in p.steps[0].state["items"])}
    p.steps[0].args = [str(p.steps[0].args[0])]
    assert verify_plan(p).ok


# ---------- illegal ops ----------

def test_wrong_bfs_visit_order():
    good = narrated("bfs")
    bad = good.model_copy(deep=True)
    bad.steps[1].args, bad.steps[2].args = bad.steps[2].args, bad.steps[1].args
    report = verify_plan(bad)
    assert any("illegal op visit" in i for i in report.plan_issues)
    fixed, report = repair(bad)
    assert report.repaired > 0 and verify_plan(fixed).ok
    assert [s.args[0] for s in fixed.steps] == simulators.bfs_order(good.initial)


@pytest.mark.parametrize("structure,op", [("stack", "pop"), ("queue", "dequeue")])
def test_remove_from_empty_is_dropped(structure, op):
    good = narrated(structure)
    bad = good.model_copy(deep=True)
    bad.steps.insert(0, Step(index=0, op=op))
    for i, s in enumerate(bad.steps):
        s.index = i
    report = verify_plan(bad)
    assert any(f"illegal op {op}" in i for i in report.plan_issues)
    fixed, report = repair(bad)
    # dropped, indexes renumbered; narration of renumbered steps mentions old index -> blanked
    assert [s.op for s in fixed.steps] == [s.op for s in good.steps]
    assert [s.index for s in fixed.steps] == list(range(1, len(good.steps) + 1))
    assert verify_plan(fixed).ok


def test_too_few_legal_steps_are_topped_up():
    p = stack_plan([("push", [1])])
    p.steps += [Step(index=i, op="pop") for i in range(2, 6)]  # pops 2..5 on a 1-item stack
    fixed, report = repair(p)
    assert len(fixed.steps) >= config.MIN_STEPS and verify_plan(fixed).ok
    assert fixed.steps[:2] == [p.steps[0], fixed.steps[1]] and fixed.steps[1].op == "pop"


def test_bfs_without_start_falls_back_to_default():
    p = examples.example_plan("bfs")
    p.initial = {"nodes": ["A"], "edges": []}
    assert not verify_plan(p).ok
    fixed, _ = repair(p)
    assert verify_plan(fixed).ok and len(fixed.steps) >= config.MIN_STEPS


# ---------- narration rules ----------

def test_narration_wrong_value():
    p = narrated("stack")
    step = first(p, "push")
    step.narration = "We push 77 onto the stack."
    issues = check_narration(p, step)
    assert any("does not mention" in i for i in issues) and any("number 77" in i for i in issues)
    fixed, _ = repair(p)
    assert fixed.step(step.index).narration == "" and verify_plan(fixed).ok


def test_top_is_claims():
    p = stack_plan([("push", [3]), ("push", [4]), ("peek", []), ("pop", [])])
    s = p.steps[1]
    s.narration = "We push 4, so the top is 9."
    assert any("says top is 9" in i for i in check_narration(p, s))
    s.narration = "We push 4, so the top of the stack is now 4."
    assert check_narration(p, s) == []
    pop = p.steps[3]
    pop.narration = "The top was 4, so pop returns 4 and the top becomes 3."   # before and after both true
    assert check_narration(p, pop) == []


def test_queue_front_and_list_head_claims():
    q = examples.true_plan("q", "queue", "beginner", {}, [("enqueue", [5]), ("enqueue", [6])])
    q.steps[1].narration = "We enqueue 6; the front is 6."
    assert any("front is 6" in i for i in check_narration(q, q.steps[1]))
    q.steps[1].narration = "We enqueue 6; the front is still 5 and the rear is 6."
    assert check_narration(q, q.steps[1]) == []


@pytest.mark.parametrize("structure", ["linked_list", "bst"])
def test_found_claim_must_match(structure):
    p = narrated(structure)
    s = first(p, "search")
    s.args, s.result = [1000], False
    s.narration = "We search for 1000 and it is found."
    assert any("says found" in i for i in check_narration(p, s))
    s.narration = "We search for 1000 but it is not found."
    assert check_narration(p, s) == []


def test_bfs_current_node_and_article_a():
    p = narrated("bfs")
    s = p.steps[0]                                             # current node is A
    s.narration = "A queue keeps the frontier."
    assert any("does not mention 'A'" in i for i in check_narration(p, s))
    s.narration = "A queue keeps the frontier, and we visit A first."
    assert check_narration(p, s) == []
    p.steps[1].narration = "Now we visit Z."
    assert any("does not mention" in i for i in check_narration(p, p.steps[1]))


def test_number_words_big_o_and_step_index_allowed():
    p = narrated("stack")
    s = first(p, "push")
    s.narration = f"Step {s.index}: push {s.args[0]} costs O(1); three pushes take O(n)."
    assert check_narration(p, s) == []


def test_intro_and_summary_numbers():
    p = narrated("queue")
    p.intro = "We will enqueue 4242 today."
    p.summary = f"We did {len(p.steps)} steps."
    report = verify_plan(p)
    assert report.plan_issues == ["intro narration: number 4242 never appears in the lesson"]
    fixed, report = repair(p)
    assert fixed.intro == "" and fixed.summary == p.summary and verify_plan(fixed).ok


def test_repair_does_not_mutate_input():
    p = narrated("stack")
    p.steps[0].state = {"items": [0]}
    before = p.model_dump()
    repair(p)
    assert p.model_dump() == before


# ---------- property: repair always yields a verified plan ----------

def corrupt(p: LessonPlan, rng: random.Random) -> LessonPlan:
    p = p.model_copy(deep=True)
    vals = lambda: rng.choice([rng.randint(-5, 120), str(rng.randint(0, 99)), "A", "B", None, [1]])
    for _ in range(rng.randint(1, 6)):
        kind = rng.randrange(9)
        s = rng.choice(p.steps) if p.steps else None
        if kind == 0 and s:
            s.state = rng.choice([{}, {"items": [vals()]}, p.steps[0].state])
        elif kind == 1 and s:
            s.result = vals()
        elif kind == 2 and s:
            s.args = rng.choice([[], [vals()], [vals(), vals()]])
        elif kind == 3:
            op = rng.choice(sorted(ALLOWED_OPS[p.structure]) + ["fly"])
            p.steps.insert(rng.randint(0, len(p.steps)), Step(index=rng.randint(0, 9), op=op, args=[vals()]))
        elif kind == 4 and s:
            p.steps.remove(s)
        elif kind == 5 and s:
            s.narration = rng.choice(["The top is 9.", "It was found.", "A node.", f"Push {vals()} now.",
                                      "the front is 3 and head is 2", f"step {s.index} of 2.5"])
        elif kind == 6:
            p.intro = f"There are {rng.randint(0, 200)} items."
        elif kind == 7:
            rng.shuffle(p.steps)
        elif kind == 8 and s:
            s.index = rng.randint(-1, 20)
    return p


def test_repair_invariant_on_random_corruptions():
    rng = random.Random(1234)
    for trial in range(1500):
        structure = STRUCTURES[trial % 5]
        p = corrupt(narrated(structure, seed=rng.randint(0, 50)), rng)
        before = p.model_dump()
        fixed, report = repair(p)
        after = verify_plan(fixed)
        assert after.ok, (trial, all_issues(after))
        assert p.model_dump() == before                       # input untouched
        if report.ok:
            assert report.repaired == 0
