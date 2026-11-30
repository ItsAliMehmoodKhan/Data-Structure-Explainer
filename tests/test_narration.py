"""Narration tests. They never need Ollama: dsx.llm.chat / available are monkeypatched."""
import re

import pytest

from dsx import examples, llm, narration
from dsx.schema import Step

STRUCTS = ["linked_list", "stack", "queue", "bst", "bfs"]
LEVELS = ["beginner", "intermediate", "advanced"]


def check(plan, step):
    from dsx import verifier                      # the real rule-based checker
    return verifier.check_narration(plan, step)


def all_plans():
    """Every structure x level x a few seeds, plus edge cases (search miss, delete miss)."""
    for s in STRUCTS:
        for lv in LEVELS:
            for seed in range(4):
                yield examples.example_plan(s, lv, seed)
    for lv in LEVELS:
        yield examples.true_plan("t", "linked_list", lv, {}, [
            ("insert_head", [4]), ("search", [77]), ("delete", [77]), ("delete", [4]), ("insert_tail", [9])])
        yield examples.true_plan("t", "bst", lv, {}, [
            ("insert", [50]), ("insert", [30]), ("insert", [30]), ("search", [31]), ("inorder", [])])
        yield examples.true_plan("t", "stack", lv, {}, [("push", [3]), ("pop", []), ("push", [8]), ("peek", [])])
        yield examples.true_plan("t", "queue", lv, {}, [("enqueue", [3]), ("dequeue", []), ("enqueue", [6]),
                                                        ("peek", [])])


def test_templates_pass_verifier_everywhere():
    for plan in all_plans():
        for st in plan.steps:
            text = narration.template_step(plan, st)
            issues = check(plan, st.model_copy(update={"narration": text}))
            assert issues == [], (plan.structure, plan.level, st.op, text, issues)
            assert 1 <= len(re.findall(r"[.!?](\s|$)", text)) <= 4


def test_intro_summary_templates():
    for s in STRUCTS:
        for lv in LEVELS:
            plan = examples.example_plan(s, lv)
            assert not re.search(r"\d", narration.template_intro(plan))
            final_values = {str(v) for v in narration._values(plan, plan.steps[-1].state)}
            assert set(re.findall(r"\d+", narration.template_summary(plan))) <= final_values


def _fake_llm(monkeypatch, reply):
    monkeypatch.setattr(narration, "LLM_NARRATION", True)
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat", lambda prompt, **kw: reply(prompt) if callable(reply) else reply)


def test_wrong_llm_value_falls_back_to_template(monkeypatch):
    _fake_llm(monkeypatch, "We push 999 onto the stack. The top is 999. There are 12 plates.")
    plan = examples.example_plan("stack", "beginner")
    out = narration.write_narration(plan)
    for st in out.steps:
        assert st.narration == narration.template_step(out, st)
    assert out.intro == narration.template_intro(out)          # digits are not allowed in intros
    assert out.summary == narration.template_summary(out)


def test_good_llm_text_is_cleaned_and_accepted(monkeypatch):
    plan = examples.true_plan("t", "stack", "intermediate", {}, [("push", [5]), ("push", [7]), ("pop", [])])
    step = plan.steps[2]
    _fake_llm(monkeypatch, '**Narration:** "We pop 7 off the top of the stack. Now 5 is on top. '
                           'Last in, first out. Extra sentence."')
    text = narration.narrate_step(plan, step)
    assert text == "We pop 7 off the top of the stack. Now 5 is on top. Last in, first out."


@pytest.mark.parametrize("reply", [
    "We pop 7. The stack is now [5].",                        # code residue
    "We pop 7 off the top of the stack.",                    # dropped a fact (5 is the new top)
    "We pop 7 from the top. " + "It is gone now. " * 20,     # far too long to speak in ~15 s
])
def test_bad_rephrasing_is_rejected(monkeypatch, reply):
    plan = examples.true_plan("t", "stack", "intermediate", {}, [("push", [5]), ("push", [7]), ("pop", [])])
    _fake_llm(monkeypatch, reply)
    assert narration.narrate_step(plan, plan.steps[2]) == narration.template_step(plan, plan.steps[2])


def test_llm_off_by_default_uses_template(monkeypatch):
    monkeypatch.setattr(narration, "LLM_NARRATION", False)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("LLM must not be called"))
    plan = examples.example_plan("stack")
    assert narration.narrate_step(plan, plan.steps[0]) == narration.template_step(plan, plan.steps[0])


def test_llm_error_uses_template(monkeypatch):
    def boom(prompt, **kw):
        raise llm.LLMError("down")
    monkeypatch.setattr(narration, "LLM_NARRATION", True)
    monkeypatch.setattr(llm, "chat", boom)
    plan = examples.example_plan("queue")
    assert narration.narrate_step(plan, plan.steps[0]) == narration.template_step(plan, plan.steps[0])


def test_write_narration_fills_only_empty_fields(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda: False)
    plan = examples.example_plan("bfs", "intermediate")
    plan.intro = "keep intro"
    plan.steps[1].narration = "keep step"
    plan.steps[2].level = "advanced"
    out = narration.write_narration(plan)
    assert out is not plan and plan.steps[0].narration == ""     # input not mutated
    assert out.intro == "keep intro" and out.steps[1].narration == "keep step"
    assert out.steps[2].level == "advanced"
    assert out.steps[2].narration == narration.template_step(out, out.steps[2])
    assert "O of V plus E" in out.steps[2].narration                   # per-step level used
    assert all(s.narration for s in out.steps) and out.summary


def test_explain_again_differs_and_passes_verifier(monkeypatch):
    monkeypatch.setattr(narration, "LLM_NARRATION", False)
    for plan in all_plans():
        for st in plan.steps:
            first = narration.template_step(plan, st)
            again = narration.explain_again(plan, st, first)
            third = narration.explain_again(plan, st, again)
            assert again != first and third != again
            assert len(again.split()) <= 70
            for text in (again, third):
                assert check(plan, st.model_copy(update={"narration": text})) == [], (plan.structure, text)


def test_clean_strips_markdown_and_limits_sentences():
    assert narration.clean('Here is the narration: *A* "b". C. D. E.', 2) == "A b. C."


def test_say_lists():
    assert narration._say([1, 2, 3]) == "1, 2 and 3" and narration._say([]) == "nothing"
