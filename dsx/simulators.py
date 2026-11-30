"""Ground truth: real data-structure implementations. The verifier trusts only these.

apply(structure, state, op, args, initial) -> (new_state, result)
run(structure, initial, ops) -> [(state_after, result), ...]   one entry per op
"""
from copy import deepcopy
from typing import Any

from .schema import ALLOWED_OPS


class OpError(ValueError):
    """An operation that is illegal in the current state (pop on empty, wrong BFS node...)."""


def initial_state(structure: str, initial: dict) -> dict:
    if structure == "linked_list":
        return {"nodes": list(initial.get("nodes", []))}
    if structure in ("stack", "queue"):
        return {"items": list(initial.get("items", []))}
    if structure == "bst":
        tree = None
        for v in initial.get("values", []):
            tree = _bst_insert(tree, v)
        return {"tree": tree}
    if structure == "bfs":
        if initial.get("start") is None:
            raise OpError("BFS needs a start node")
        return {"current": None, "queue": [initial["start"]], "visited": []}
    raise OpError(f"unknown structure {structure!r}")


def apply(structure: str, state: dict, op: str, args: list, initial: dict) -> tuple[dict, Any]:
    if op not in ALLOWED_OPS.get(structure, set()):
        raise OpError(f"{op!r} is not a {structure} operation")
    s = deepcopy(state)
    arg = args[0] if args else None
    need_arg = op not in ("pop", "dequeue", "peek", "inorder")
    if need_arg and arg is None:
        raise OpError(f"{op} needs a value")

    if structure == "linked_list":
        nodes = s["nodes"]
        if op == "insert_head":
            nodes.insert(0, arg)
            return s, None
        if op == "insert_tail":
            nodes.append(arg)
            return s, None
        if op == "delete":
            if arg in nodes:
                nodes.remove(arg)
                return s, True
            return s, False
        return s, arg in nodes                                  # search

    if structure in ("stack", "queue"):
        items = s["items"]
        if op in ("push", "enqueue"):
            items.append(arg)
            return s, None
        if not items:
            raise OpError(f"{op} on an empty {structure}")
        if op == "pop":
            return s, items.pop()
        if op == "dequeue":
            return s, items.pop(0)
        return s, items[-1] if structure == "stack" else items[0]  # peek

    if structure == "bst":
        if op == "insert":
            s["tree"] = _bst_insert(s["tree"], arg)
            return s, None
        if op == "search":
            return s, arg in bst_path(s["tree"], arg)[-1:]
        return s, bst_inorder(s["tree"])                         # inorder

    # bfs: "visit u" dequeues u (must be the queue front) and enqueues undiscovered neighbours
    if not s["queue"]:
        raise OpError("BFS queue is empty; traversal already finished")
    if arg != s["queue"][0]:
        raise OpError(f"BFS must visit queue front {s['queue'][0]!r}, not {arg!r}")
    u = s["queue"].pop(0)
    discovered = set(s["visited"]) | set(s["queue"]) | {u}
    new = [n for n in neighbours(initial, u) if n not in discovered]
    s["queue"] += new
    s["visited"].append(u)
    s["current"] = u
    return s, new


def run(structure: str, initial: dict, ops: list[tuple[str, list]]) -> list[tuple[dict, Any]]:
    state, out = initial_state(structure, initial), []
    for op, args in ops:
        state, result = apply(structure, state, op, args, initial)
        out.append((state, result))
    return out


# ---- helpers (also used by renderer / quiz) ----

def neighbours(initial: dict, u) -> list:
    """Sorted neighbours of u in the undirected BFS graph."""
    adj = {v for a, b in initial.get("edges", []) for x, v in ((a, b), (b, a)) if x == u}
    return sorted(adj, key=str)


def bfs_order(initial: dict) -> list:
    """Full BFS visit order from initial['start']."""
    state, order = initial_state("bfs", initial), []
    while state["queue"]:
        state, _ = apply("bfs", state, "visit", [state["queue"][0]], initial)
        order.append(state["current"])
    return order


def _bst_insert(tree, v):
    if tree is None:
        return {"value": v, "left": None, "right": None}
    _check_comparable(v, tree["value"])
    if v < tree["value"]:
        tree["left"] = _bst_insert(tree["left"], v)
    elif v > tree["value"]:
        tree["right"] = _bst_insert(tree["right"], v)
    return tree                                                  # duplicates ignored


def _check_comparable(a, b):
    """A BST needs one ordered type (numbers or strings); mixing them is an illegal op, not a crash."""
    num = (int, float)
    if not ((isinstance(a, num) and isinstance(b, num)) or (isinstance(a, str) and isinstance(b, str))):
        raise OpError(f"cannot compare {a!r} with {b!r} in a BST")


def bst_path(tree, v) -> list:
    """Values compared while searching for v (ends at v if found)."""
    path = []
    while tree is not None:
        _check_comparable(v, tree["value"])
        path.append(tree["value"])
        if v == tree["value"]:
            break
        tree = tree["left"] if v < tree["value"] else tree["right"]
    return path


def bst_inorder(tree) -> list:
    return [] if tree is None else bst_inorder(tree["left"]) + [tree["value"]] + bst_inorder(tree["right"])
