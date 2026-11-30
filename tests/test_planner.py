"""Planner tests. No Ollama needed: dsx.llm.chat is monkeypatched."""
import json

import pytest

from dsx import config, examples, llm, planner, simulators


def llm_down(*a, **k):
    raise llm.LLMError("ollama is down")


def replies(answer):
    """A fake llm.chat that always answers with this JSON."""
    return lambda *a, **k: json.dumps(answer)


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setattr(llm, "chat", llm_down)


def as_dict(plan):
    return plan.model_dump()


# ---- detect_structure ----

@pytest.mark.parametrize("topic, expected", [
    ("how does a linked list work", "linked_list"),
    ("explain pointers between nodes", "linked_list"),
    ("push 3, 7, 9 then pop", "stack"),
    ("what is LIFO", "stack"),
    ("how does a queue work", "queue"),
    ("enqueue 4 and 8", "queue"),
    ("insert 50, 30, 70 into a BST", "bst"),
    ("binary search tree insertion", "bst"),
    ("show BFS on this graph: A-B, A-C", "bfs"),
    ("breadth-first search from node A", "bfs"),
])
def test_detect_keywords(topic, expected):
    assert planner.detect_structure(topic) == expected


def test_detect_llm_fallback(monkeypatch):
    monkeypatch.setattr(llm, "chat", replies({"structure": "stack"}))
    assert planner.detect_structure("undo history in an editor") == "stack"


@pytest.mark.parametrize("answer", [{"structure": "none"}, {"structure": "heap"}, ["stack"]])
def test_detect_unsupported(monkeypatch, answer):
    monkeypatch.setattr(llm, "chat", replies(answer))
    with pytest.raises(planner.UnsupportedTopic, match="linked list"):
        planner.detect_structure("how do hash maps work")


def test_detect_unsupported_when_llm_down():
    with pytest.raises(planner.UnsupportedTopic):
        planner.detect_structure("cook pasta")


# ---- extract_data ----

def test_extract_bst():
    initial, ops = planner.extract_data("insert 50, 30, 70 into a bst", "bst")
    assert initial == {}
    assert ops[:3] == [("insert", [50]), ("insert", [30]), ("insert", [70])]
    assert ops[-1] == ("inorder", [])


def test_extract_stack_and_queue_use_values_then_remove():
    _, ops = planner.extract_data("push 3, 7, 9", "stack")
    assert ops[:3] == [("push", [3]), ("push", [7]), ("push", [9])]
    assert ("pop", []) in ops and len(ops) >= config.MIN_STEPS
    _, ops = planner.extract_data("enqueue 4 and 8", "queue")
    assert ops[:2] == [("enqueue", [4]), ("enqueue", [8])]
    assert ("dequeue", []) in ops and len(ops) >= config.MIN_STEPS
    simulators.run("queue", {}, ops)                   # legal: never dequeues an empty queue


def test_extract_linked_list():
    _, ops = planner.extract_data("linked list with 5, 3, 8", "linked_list")
    assert ops[:3] == [("insert_tail", [5]), ("insert_tail", [3]), ("insert_tail", [8])]


@pytest.mark.parametrize("text", ["BFS on A-B, A-C, B-D starting at A",
                                  "bfs A->B, A->C, B->D start A",
                                  "graph edges: (A,B), (A,C), (B,D)"])
def test_extract_bfs_formats(text):
    initial, ops = planner.extract_data(text, "bfs")
    assert initial["start"] == "A"
    assert sorted(map(tuple, initial["edges"])) == [("A", "B"), ("A", "C"), ("B", "D")]
    assert set(initial["nodes"]) == {"A", "B", "C", "D"}
    assert ops == [("visit", [n]) for n in simulators.bfs_order(initial)]


def test_extract_bfs_start_and_no_false_edges():
    initial, _ = planner.extract_data("breadth-first search on A-B, B-C, C-D, D-E starting at C", "bfs")
    assert initial["start"] == "C" and "BR" not in initial["nodes"]


def test_extract_nothing():
    assert planner.extract_data("how does a queue work", "queue") is None
    assert planner.extract_data("show me BFS", "bfs") is None
    assert planner.extract_data("push 5", "stack") is None          # one value is not a lesson
    assert planner.extract_data("bfs on A-B", "bfs") is None        # too few visits


def test_extract_caps_long_input():
    _, ops = planner.extract_data("push " + ", ".join(map(str, range(20))), "stack")
    assert len(ops) <= config.MAX_STEPS


# ---- validate_plan ----

@pytest.mark.parametrize("structure", list(examples.TITLES))
def test_validate_accepts_examples(structure):
    assert planner.validate_plan(as_dict(examples.example_plan(structure))) == []


def test_validate_rejects_bad_op_and_arity():
    d = as_dict(examples.example_plan("stack"))
    d["steps"][0]["op"] = "enqueue"
    d["steps"][1]["args"] = []
    problems = planner.validate_plan(d)
    assert any("not a stack operation" in p for p in problems)
    assert any("argument" in p for p in problems)


def test_validate_rejects_illegal_pop():
    d = as_dict(examples.example_plan("stack"))
    d["steps"][0] = {**d["steps"][0], "op": "pop", "args": []}   # pop on an empty stack
    assert any("illegal" in p for p in planner.validate_plan(d))


def test_validate_rejects_step_counts_and_indexes():
    d = as_dict(examples.example_plan("queue"))
    short = {**d, "steps": d["steps"][:3]}
    assert any("steps" in p for p in planner.validate_plan(short))
    long = {**d, "steps": (d["steps"] * 2)}
    assert planner.validate_plan(long)
    d["steps"][0]["index"] = 5
    assert any("indexes" in p for p in planner.validate_plan(d))


def test_validate_rejects_schema_and_state_shape():
    assert planner.validate_plan({"topic": "x"})                      # missing fields
    d = as_dict(examples.example_plan("bst"))
    d["steps"][0]["state"] = {"items": [1]}
    assert any("state" in p for p in planner.validate_plan(d))


def test_validate_rejects_bad_bfs_graph():
    d = as_dict(examples.example_plan("bfs"))
    d["initial"]["start"] = "Z"
    assert planner.validate_plan(d)
    d = as_dict(examples.example_plan("bfs"))
    d["steps"][0]["args"] = ["F"]                                     # must visit start first
    assert any("illegal" in p for p in planner.validate_plan(d))


# ---- plan_lesson ----

@pytest.mark.parametrize("topic", ["how does a linked list work", "how does a stack work",
                                   "how does a queue work", "explain binary search trees",
                                   "show BFS on a graph"])
def test_plan_fallback_all_structures(topic):
    plan = planner.plan_lesson(topic, "beginner", seed=1)          # LLM is down (autouse fixture)
    assert plan.level == "beginner" and plan.topic == topic
    assert config.MIN_STEPS <= len(plan.steps) <= config.MAX_STEPS
    assert planner.validate_plan(as_dict(plan)) == []


def test_plan_fallback_keeps_learner_data():
    plan = planner.plan_lesson("show BFS on this graph: A-B, A-C, B-D, C-E", "advanced")
    assert plan.initial["start"] == "A"
    assert [s.args[0] for s in plan.steps] == ["A", "B", "C", "D", "E"]


def fake_llm(state):
    """An LLM that returns well-shaped but WRONG claims, and counts its calls."""
    calls = []

    def chat(prompt, **kwargs):
        calls.append(kwargs["timeout"])
        return json.dumps({"title": "My Stack Lesson",
                           "steps": [{"op": "x", "args": [], "state": state, "result": 99}] * 6})
    return chat, calls


def test_plan_keeps_llm_claims_for_fixed_ops(monkeypatch):
    chat, calls = fake_llm({"items": [0]})
    monkeypatch.setattr(llm, "chat", chat)
    plan = planner.plan_lesson("push 3, 7, 9", "intermediate")
    assert plan.title == "My Stack Lesson" and len(calls) == 1
    assert [(s.op, s.args) for s in plan.steps][:3] == [("push", [3]), ("push", [7]), ("push", [9])]
    assert plan.steps[0].state == {"items": [0]} and plan.steps[0].result == 99  # verifier's job


def test_plan_retries_then_falls_back_on_invalid_llm(monkeypatch):
    chat, calls = fake_llm({"wrong": 1})                         # bad state shape every time
    monkeypatch.setattr(llm, "chat", chat)
    plan = planner.plan_lesson("push 3, 7, 9", "intermediate")
    assert len(calls) == 2 and plan.title == "Stacks"
    assert plan.steps[2].state == {"items": [3, 7, 9]}               # simulator truth


def test_plan_llm_chooses_ops_without_data(monkeypatch):
    truth = examples.example_plan("queue", seed=3)
    reply = {"title": "Queues!", "initial": {},
             "steps": [{"op": s.op, "args": s.args, "state": s.state, "result": s.result}
                       for s in truth.steps]}
    monkeypatch.setattr(llm, "chat", replies(reply))
    plan = planner.plan_lesson("how does a queue work", "advanced")
    assert plan.title == "Queues!" and [s.op for s in plan.steps] == [s.op for s in truth.steps]


def test_plan_unsupported_topic():
    with pytest.raises(planner.UnsupportedTopic):
        planner.plan_lesson("teach me about hash maps", "beginner")


# ---- other DSA topics are refused, not mapped onto a structure we teach ----

@pytest.mark.parametrize("topic", ["what is a heap", "how does a priority queue work", "explain DFS",
                                   "depth-first search on A-B, B-C", "how does quicksort work",
                                   "sorting algorithms", "hash tables", "AVL tree rotations",
                                   "dijkstra on a graph", "binary search on an array"])
def test_detect_other_dsa_topics_unsupported(monkeypatch, topic):
    monkeypatch.setattr(llm, "chat", replies({"structure": "stack"}))   # LLM must not be asked
    with pytest.raises(planner.UnsupportedTopic, match="I can teach"):
        planner.detect_structure(topic)


@pytest.mark.parametrize("topic, expected", [
    ("how does a queue work", "queue"), ("stack implemented with an array", "stack"),
    ("compare BFS and DFS on A-B, A-C", "bfs"), ("BFS uses a queue", "bfs"),
    ("binary search tree search", "bst"), ("how do linked lists work", "linked_list"),
    ("dequeue from a FIFO", "queue")])
def test_detect_still_finds_supported(topic, expected):
    assert planner.detect_structure(topic) == expected


def test_detect_off_topic(monkeypatch):
    monkeypatch.setattr(llm, "chat", replies({"structure": "none"}))
    with pytest.raises(planner.UnsupportedTopic):
        planner.detect_structure("what's the weather")


def test_unsupported_message_names_topic():
    with pytest.raises(planner.UnsupportedTopic, match="heap"):
        planner.detect_structure("what is a heap")


# ---- LLM time budget ----

def test_llm_calls_have_timeout(monkeypatch):
    chat, timeouts = fake_llm({"wrong": 1})
    monkeypatch.setattr(llm, "chat", chat)
    planner.plan_lesson("push 3, 7, 9", "beginner")
    assert len(timeouts) == 2 and all(t <= planner.LLM_TIMEOUT for t in timeouts)


def test_llm_budget_skips_retry(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(planner.time, "monotonic", lambda: clock[0])
    calls = []

    def slow_chat(prompt, **kwargs):          # each call "takes" 38 s of the 40 s budget
        calls.append(kwargs["timeout"])
        clock[0] += 38
        return "{}"
    monkeypatch.setattr(llm, "chat", slow_chat)
    plan = planner.plan_lesson("push 3, 7, 9", "beginner")
    assert len(calls) == 1 and plan.title == "Stacks"          # second try skipped -> fallback
