"""Ground truth must itself be right: every op checked against hand-computed answers."""
import pytest

from dsx import simulators as sim
from dsx.simulators import OpError

GRAPH = {"nodes": list("ABCDE"), "edges": [["A", "C"], ["A", "B"], ["B", "D"], ["C", "D"], ["D", "E"]],
         "start": "A"}


def ap(structure, state, op, args=(), initial=None):
    return sim.apply(structure, state, op, list(args), initial or {})


def test_linked_list_ops():
    s = sim.initial_state("linked_list", {"nodes": [2]})
    s, r = ap("linked_list", s, "insert_head", [1]); assert (s, r) == ({"nodes": [1, 2]}, None)
    s, r = ap("linked_list", s, "insert_tail", [3]); assert s == {"nodes": [1, 2, 3]}
    assert ap("linked_list", s, "search", [2])[1] is True
    assert ap("linked_list", s, "search", [9])[1] is False
    s, r = ap("linked_list", s, "delete", [2]); assert (s, r) == ({"nodes": [1, 3]}, True)
    s, r = ap("linked_list", s, "delete", [7]); assert (s, r) == ({"nodes": [1, 3]}, False)


def test_stack_ops_and_empty_pop():
    s = sim.initial_state("stack", {})
    s, _ = ap("stack", s, "push", [4]); s, _ = ap("stack", s, "push", [9])
    assert s == {"items": [4, 9]}
    assert ap("stack", s, "peek") == (s, 9)
    s, r = ap("stack", s, "pop"); assert (s, r) == ({"items": [4]}, 9)
    s, r = ap("stack", s, "pop"); assert (s, r) == ({"items": []}, 4)
    for op in ("pop", "peek"):
        with pytest.raises(OpError):
            ap("stack", s, op)


def test_queue_ops_and_empty_dequeue():
    s = sim.initial_state("queue", {"items": [1]})
    s, _ = ap("queue", s, "enqueue", [2])
    assert ap("queue", s, "peek")[1] == 1
    s, r = ap("queue", s, "dequeue"); assert (s, r) == ({"items": [2]}, 1)
    s, r = ap("queue", s, "dequeue"); assert (s, r) == ({"items": []}, 2)
    with pytest.raises(OpError):
        ap("queue", s, "dequeue")


def test_apply_does_not_mutate_input_and_rejects_bad_ops():
    s = {"items": [1]}
    ap("stack", s, "push", [2])
    assert s == {"items": [1]}
    with pytest.raises(OpError):
        ap("stack", s, "enqueue", [2])                      # wrong structure's op
    with pytest.raises(OpError):
        ap("stack", s, "push", [])                          # missing value


def test_bst_insert_search_inorder_and_duplicate():
    s = sim.initial_state("bst", {"values": [5, 3, 8]})
    s, _ = ap("bst", s, "insert", [4])
    s2, _ = ap("bst", s, "insert", [5])                     # duplicate ignored
    assert s2 == s
    t = s["tree"]
    assert (t["value"], t["left"]["value"], t["right"]["value"], t["left"]["right"]["value"]) == (5, 3, 8, 4)
    assert ap("bst", s, "search", [4])[1] is True
    assert ap("bst", s, "search", [7])[1] is False
    assert ap("bst", s, "inorder")[1] == [3, 4, 5, 8]
    assert sim.bst_path(t, 4) == [5, 3, 4]
    assert sim.bst_path(t, 7) == [5, 8]
    assert ap("bst", sim.initial_state("bst", {}), "search", [1])[1] is False   # empty tree


def test_bst_mixed_types_is_an_op_error():
    s = sim.initial_state("bst", {"values": [5]})
    with pytest.raises(OpError):
        ap("bst", s, "insert", ["x"])
    with pytest.raises(OpError):
        ap("bst", s, "search", ["x"])


def test_bfs_neighbours_sorted_and_order():
    assert sim.neighbours(GRAPH, "A") == ["B", "C"]          # edge list had C first
    assert sim.neighbours(GRAPH, "D") == ["B", "C", "E"]
    s = sim.initial_state("bfs", GRAPH)
    assert s == {"current": None, "queue": ["A"], "visited": []}
    s, r = ap("bfs", s, "visit", ["A"], GRAPH)
    assert (s, r) == ({"current": "A", "queue": ["B", "C"], "visited": ["A"]}, ["B", "C"])
    s, r = ap("bfs", s, "visit", ["B"], GRAPH)
    assert (s["queue"], r) == (["C", "D"], ["D"])
    s, r = ap("bfs", s, "visit", ["C"], GRAPH)
    assert r == []                                           # D already queued
    assert sim.bfs_order(GRAPH) == ["A", "B", "C", "D", "E"]


def test_bfs_wrong_node_and_finished_raise():
    s = sim.initial_state("bfs", GRAPH)
    with pytest.raises(OpError):
        ap("bfs", s, "visit", ["B"], GRAPH)                  # front is A
    g = {"nodes": ["A"], "edges": [], "start": "A"}
    s, _ = ap("bfs", sim.initial_state("bfs", g), "visit", ["A"], g)
    with pytest.raises(OpError):
        ap("bfs", s, "visit", ["A"], g)                      # queue empty
    with pytest.raises(OpError):
        sim.initial_state("bfs", {})                         # no start node


def test_run_matches_step_by_step():
    out = sim.run("stack", {}, [("push", [1]), ("push", [2]), ("pop", [])])
    assert out == [({"items": [1]}, None), ({"items": [1, 2]}, None), ({"items": [1]}, 2)]
