"""Revision parsing and application. Narration is monkeypatched, so no Ollama is needed."""
import pytest

from dsx import examples, llm, revision
from dsx.revision import Edit, apply_revision, parse_revision


@pytest.fixture
def plan():
    p = examples.example_plan("stack", "intermediate", seed=1)      # 7 steps
    p.intro, p.summary = "intro text", "summary text"
    for s in p.steps:
        s.narration = f"old narration {s.index}"
    return p


@pytest.fixture(autouse=True)
def fake_narration(monkeypatch):
    """Deterministic stand-ins that show which level was used; LLM fallback says 'no edits'."""
    from dsx import narration

    def narrate_step(plan, step):
        return f"new {plan.level_for(step)} narration {step.index}"

    def write_narration(plan):
        plan.intro = plan.intro or f"{plan.level} intro"
        plan.summary = plan.summary or f"{plan.level} summary"
        for s in plan.steps:
            s.narration = s.narration or narrate_step(plan, s)
        return plan

    def explain_again(plan, step, previous):
        return f"more detailed than [{previous}]"

    monkeypatch.setattr(narration, "narrate_step", narrate_step)
    monkeypatch.setattr(narration, "explain_again", explain_again, raising=False)  # may not exist yet
    monkeypatch.setattr(narration, "write_narration", write_narration)
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"edits": []})


E = Edit
PHRASES = [
    ("slow down step 4", [E(action="slow_down", step=4)]),
    ("Please go SLOWER on step two", [E(action="slow_down", step=2)]),
    ("explain the 4th step more slowly", [E(action="slow_down", step=4), E(action="re_explain", step=4)]),
    ("speed up step #3", [E(action="speed_up", step=3)]),
    ("faster", [E(action="speed_up")]),
    ("explain step 3 again", [E(action="re_explain", step=3)]),
    ("re-explain the fifth step", [E(action="re_explain", step=5)]),
    ("more detail for step five", [E(action="re_explain", step=5)]),
    ("explain it for a beginner", [E(action="set_level", level="beginner")]),
    ("like I'm new to this", [E(action="set_level", level="beginner")]),
    ("make step 5 advanced", [E(action="set_level", step=5, level="advanced")]),
    ("go more technical, in depth", [E(action="set_level", level="advanced")]),
    ("intermediate level please", [E(action="set_level", level="intermediate")]),
    ("make step six simpler", [E(action="set_level", step=6, level="beginner")]),
    ("slow down step 2 and explain step 3 for a beginner",
     [E(action="slow_down", step=2), E(action="set_level", step=3, level="beginner")]),
    ("speed up steps 2 and 3", [E(action="speed_up", step=2), E(action="speed_up", step=3)]),
    ("slow down the last step", [E(action="slow_down", step=7)]),
]


@pytest.mark.parametrize("text,expected", PHRASES)
def test_parse_table(plan, text, expected):
    assert parse_revision(text, plan) == expected


@pytest.mark.parametrize("text", ["slow down step 12", "explain step ten again"])
def test_missing_step_is_rejected(plan, text):
    with pytest.raises(ValueError, match="this lesson has 7 steps"):
        parse_revision(text, plan)


@pytest.mark.parametrize("text", ["explain it again", "can you repeat that"])
def test_re_explain_needs_a_step(plan, text):
    with pytest.raises(ValueError, match=r"Which step should I explain again\? This lesson has 7 steps"):
        parse_revision(text, plan)


def test_gibberish_is_rejected(plan):
    with pytest.raises(ValueError, match="slow down step 4"):       # message shows an example
        parse_revision("purple monkey dishwasher", plan)


def test_llm_fallback_is_validated(plan, monkeypatch):
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"edits": [{"action": "slow_down", "step": 2}]})
    assert parse_revision("could you take it easy on the second bit", plan) == [E(action="slow_down", step=2)]
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"edits": [{"action": "dance", "step": 2}]})
    with pytest.raises(ValueError):
        parse_revision("could you take it easy on the second bit", plan)


def test_slow_down_and_speed_up(plan):
    new, changed, msg = apply_revision(plan, "slow down step 4")
    assert new.step(4).pace == 1.4 and plan.step(4).pace == 1.0          # old version untouched
    assert changed == ["step-4"] and new.version == 2 and plan.version == 1
    assert new.history == ["v2: slow down step 4"] and "step-4" in msg
    for _ in range(5):
        new, _, _ = apply_revision(new, "slow down step 4")
    assert new.step(4).pace == 2.5                                       # capped
    new, changed, _ = apply_revision(new, "slow down step 4")
    assert changed == []
    for _ in range(10):
        new, _, _ = apply_revision(new, "speed up step 4")
    assert new.step(4).pace == 0.6                                       # floored


def test_re_explain(plan):
    new, changed, _ = apply_revision(plan, "explain step 3 again")
    assert changed == ["step-3"]
    assert new.step(3).narration == "more detailed than [old narration 3]"   # explain_again got the old text
    assert new.step(2).narration == plan.step(2).narration


def test_set_level_one_step(plan):
    new, changed, _ = apply_revision(plan, "make step 5 advanced")
    assert changed == ["step-5"]
    assert new.step(5).level == "advanced" and new.step(5).narration == "new advanced narration 5"
    assert new.level == "intermediate"


def test_set_level_whole_lesson(plan):
    new, changed, _ = apply_revision(plan, "explain it for a beginner")
    assert new.level == "beginner" and plan.level == "intermediate"
    assert changed == ["intro"] + [f"step-{s.index}" for s in plan.steps] + ["summary"]
    assert new.intro == "beginner intro" and new.step(1).narration == "new beginner narration 1"


def test_multi_edit_history(plan):
    new, changed, _ = apply_revision(plan, "slow down step 2 and explain step 3 for a beginner")
    assert changed == ["step-2", "step-3"]
    assert new.history == ["v2: slow down step 2; beginner level for step 3"]


def test_untouched_scenes_keep_their_cache_key(plan):
    """Only the revised scenes get new keys, so only they are re-rendered by the pipeline."""
    pipeline = pytest.importorskip("dsx.pipeline", reason="pipeline imports modules still in progress")

    def keys(p):
        out = {}
        for sid in ["intro", "summary"] + [f"step-{s.index}" for s in p.steps]:
            text, pace = pipeline._scene_text(p, sid)
            out[sid] = pipeline._scene_key(p, sid, text, pace)
        return out

    new, changed, _ = apply_revision(plan, "slow down step 2 and explain step 4 again")
    before, after = keys(plan), keys(new)
    assert {sid for sid in before if before[sid] != after[sid]} == set(changed) == {"step-2", "step-4"}
