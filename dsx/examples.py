"""Randomised default scenarios + a builder for plans whose states are ground truth.

Used as the planner's fallback when the learner gives no data, and as test fixtures.
"""
import random

from . import simulators
from .schema import Level, LessonPlan, Step

TITLES = {"linked_list": "Linked Lists", "stack": "Stacks", "queue": "Queues",
          "bst": "Binary Search Trees", "bfs": "Breadth-First Search"}


def default_scenario(structure: str, seed: int | None = None) -> tuple[dict, list[tuple[str, list]]]:
    """(initial, ops) with random values so demos are not hand-picked."""
    rng = random.Random(seed)
    v = rng.sample(range(1, 100), 6)
    if structure == "linked_list":
        return {}, [("insert_tail", [v[0]]), ("insert_tail", [v[1]]), ("insert_head", [v[2]]),
                    ("search", [v[1]]), ("delete", [v[0]]), ("insert_tail", [v[3]])]
    if structure == "stack":
        return {}, [("push", [v[0]]), ("push", [v[1]]), ("push", [v[2]]), ("peek", []),
                    ("pop", []), ("pop", []), ("push", [v[3]])]
    if structure == "queue":
        return {}, [("enqueue", [v[0]]), ("enqueue", [v[1]]), ("enqueue", [v[2]]), ("peek", []),
                    ("dequeue", []), ("enqueue", [v[3]]), ("dequeue", [])]
    if structure == "bst":
        return {}, [("insert", [x]) for x in v] + [("search", [v[rng.randrange(6)]]), ("inorder", [])]
    if structure == "bfs":
        names = list("ABCDEF")
        edges = [[names[i], names[rng.randrange(i)]] for i in range(1, 6)]   # random spanning tree
        for _ in range(2):                                                   # plus two extra edges
            a, b = rng.sample(names, 2)
            if [a, b] not in edges and [b, a] not in edges:
                edges.append([a, b])
        initial = {"nodes": names, "edges": edges, "start": "A"}
        return initial, [("visit", [n]) for n in simulators.bfs_order(initial)]
    raise ValueError(structure)


def true_plan(topic: str, structure: str, level: Level, initial: dict,
              ops: list[tuple[str, list]]) -> LessonPlan:
    """A plan whose states/results are computed by the simulators (narration left empty)."""
    trace = simulators.run(structure, initial, ops)
    steps = [Step(index=i + 1, op=op, args=args, state=st, result=res)
             for i, ((op, args), (st, res)) in enumerate(zip(ops, trace))]
    return LessonPlan(topic=topic, structure=structure, level=level,
                      title=TITLES[structure], initial=initial, steps=steps)


def example_plan(structure: str, level: Level = "intermediate", seed: int = 0) -> LessonPlan:
    initial, ops = default_scenario(structure, seed)
    return true_plan(f"how does a {TITLES[structure].lower()} work", structure, level, initial, ops)
