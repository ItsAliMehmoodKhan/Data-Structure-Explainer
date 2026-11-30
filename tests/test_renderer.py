"""Render real scenes (slow: ~2-5 s each) and check the MP4 exists with the right length."""
import imageio_ffmpeg
import pytest

from dsx import config, renderer
from dsx.examples import example_plan
from dsx.schema import QuizQuestion

OUT = config.OUTPUT_DIR / "_renderer_check"


def seconds(path) -> float:
    return imageio_ffmpeg.count_frames_and_secs(str(path))[1]


def check(plan, scene_id, duration):
    out = renderer.render_scene(plan, scene_id, duration, OUT / f"{plan.structure}_{scene_id}.mp4")
    assert out.exists() and out.stat().st_size > 0
    assert abs(seconds(out) - duration) <= 0.3


@pytest.mark.parametrize("structure,scene_id", [
    ("linked_list", "step-4"),      # search
    ("stack", "step-5"),            # pop
    ("queue", "step-5"),            # dequeue
    ("bst", "step-7"),              # search
    ("bfs", "step-2"),              # visit
])
def test_step_scenes(structure, scene_id):
    check(example_plan(structure), scene_id, 3.0)


def test_intro_and_summary():
    plan = example_plan("bst")
    check(plan, "intro", 4.0)
    check(plan, "summary", 2.5)


def test_quiz_scene():
    plan = example_plan("stack")
    plan.quiz = [QuizQuestion(question="After push 1, push 2, pop, which value is on top of the stack?",
                              options=["1", "2", "The stack is empty", "Both 1 and 2"],
                              answer_index=0, verified=True)]
    check(plan, "quiz-1", 5.0)


def test_captions_come_from_plan_data():
    plan = example_plan("stack")
    pop = next(s for s in plan.steps if s.op == "pop")
    assert renderer.op_text(pop) == f"Step {pop.index}: pop()"
    assert renderer.result_text(plan, pop) == f"returns {pop.result}"
