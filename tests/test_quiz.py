import pytest

from dsx import examples, llm, quiz

STRUCTURES = ["linked_list", "stack", "queue", "bst", "bfs"]


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    """Ollama is never needed: the LLM 'fails', so the original stems are used."""
    def down(*a, **k):
        raise llm.LLMError("offline")
    monkeypatch.setattr(llm, "chat", down)


@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("seed", [0, 1, 2, 7, 42])
def test_three_verified_questions(structure, seed):
    plan = examples.example_plan(structure, seed=seed)
    qs = quiz.make_quiz(plan, 3)
    assert len(qs) == 3
    for q in qs:
        assert q.verified and quiz.verify_question(plan, q)
        assert 2 <= len(q.options) <= 4
        assert len(set(q.options)) == len(q.options)
        assert 0 <= q.answer_index < len(q.options)
        assert q.explanation


def test_reproducible_and_lesson_specific():
    a = quiz.make_quiz(examples.example_plan("stack", seed=1))
    b = quiz.make_quiz(examples.example_plan("stack", seed=1))
    c = quiz.make_quiz(examples.example_plan("stack", seed=2))
    assert [q.model_dump() for q in a] == [q.model_dump() for q in b]
    assert [q.model_dump() for q in a] != [q.model_dump() for q in c]


@pytest.mark.parametrize("structure", STRUCTURES)
def test_corrupted_answer_fails(structure):
    plan = examples.example_plan(structure, seed=3)
    for q in quiz.make_quiz(plan, 3):
        bad = q.model_copy(update={"answer_index": (q.answer_index + 1) % len(q.options)})
        assert not quiz.verify_question(plan, bad)


def test_wrong_claimed_state_is_caught():
    """Verification replays the simulators, so a quiz built from a wrong state is rejected."""
    plan = examples.example_plan("stack", seed=0)
    good = {q.question: q for q in quiz.make_quiz(plan, 3)}
    q = good.get("After all the steps, which value is at the top of the stack?")
    if q is None:   # make that question directly if the shuffle did not pick it
        stem, ans, wrong, why = quiz._end(plan, [(s.state, s.result) for s in plan.steps], None)
        quiz._RECIPES[stem] = ("end", None)
        q = quiz.QuizQuestion(question=stem, options=[ans, wrong[0]], answer_index=0, explanation=why)
    assert quiz.verify_question(plan, q)
    broken = plan.model_copy(deep=True)
    broken.steps[-1].args = [12345]               # the true final top is now 12345
    assert not quiz.verify_question(broken, q)


def test_unknown_question_not_verified():
    plan = examples.example_plan("queue")
    q = quiz.QuizQuestion(question="Made up?", options=["1", "2"], answer_index=0)
    assert not quiz.verify_question(plan, q)


def test_no_rephrase_when_env_off(monkeypatch):
    monkeypatch.delenv("DSX_LLM_NARRATION", raising=False)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "Which item did step 5's pop return?")
    stem = "What did step 5, pop, return?"
    assert quiz._rephrase(stem, "beginner") == stem
    plan = examples.example_plan("stack", seed=0)
    trace = [(s.state, s.result) for s in plan.steps]
    for q in quiz.make_quiz(plan, 3):           # every stem is exactly the code-written template
        kind, param = quiz._RECIPES[q.question]
        assert q.question == quiz.KINDS[kind](plan, trace, param)[0]


def test_rephrase_checks_when_env_on(monkeypatch):
    monkeypatch.setenv("DSX_LLM_NARRATION", "1")
    stem = "If we pushed 7 now and then popped once, which value would come out?"
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "How many times would we pop the 7?")
    assert quiz._rephrase(stem, "beginner") == stem          # dropped "push": meaning destroyed
    good = "If we pushed 7 and then popped once, what comes out?"
    monkeypatch.setattr(llm, "chat", lambda *a, **k: good)
    assert quiz._rephrase(stem, "beginner") == good
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "Which item came out at step 4, pop?")
    assert quiz._rephrase("What did step 5, pop, return?", "beginner") == "What did step 5, pop, return?"
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "If we pushed 7 now and then popped once, "
                        "which value would come out of the stack after all of this happens?")
    assert quiz._rephrase(stem, "beginner") == stem          # more than 1.5x the words


def test_rephrased_quiz_still_verified(monkeypatch):
    monkeypatch.setenv("DSX_LLM_NARRATION", "1")
    monkeypatch.setattr(llm, "chat", lambda prompt, **k: prompt.split("\n\n")[-1].replace("What", "Tell me what"))
    plan = examples.example_plan("queue", seed=5)
    qs = quiz.make_quiz(plan, 3)
    assert len(qs) == 3 and all(quiz.verify_question(plan, q) for q in qs)


def test_quiz_narration():
    q = quiz.QuizQuestion(question="Which rule does a stack follow?", options=["FIFO", "LIFO", "Random"],
                          answer_index=1, explanation="The newest item leaves first.")
    text = quiz.quiz_narration(q, 1)
    assert text.startswith("Question 1. Which rule does a stack follow?")
    assert "A: FIFO, B: LIFO, or C: Random?" in text
    assert "The answer is B: LIFO." in text and text.endswith("The newest item leaves first.")
