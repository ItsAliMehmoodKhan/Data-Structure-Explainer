"""Draw one scene of a LessonPlan as a silent MP4 with Manim (Text and shapes only, no LaTeX).

Every picture is built from plan data (states, ops, args, results), never from narration.
Each structure has a `draw_*` function that returns a Pic: `cells` (key -> mobject, one per
value or node) plus `deco` (arrows, labels). An operation is animated by morphing the
previous Pic into the new one: cells with matching keys slide, new cells fade in, removed
cells fade out. The op takes about 1.5 s; the rest of the clip holds the new state.
"""
import shutil
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, BLUE, GREEN, GREY, ORANGE, RED, WHITE, YELLOW,
                   Arrow, Circle, FadeIn, FadeOut, Indicate,
                   Line, Mobject, ReplacementTransform, RoundedRectangle, Scene, Text, VGroup,
                   ManimColor, tempconfig)
from manim.constants import QUALITIES

from . import config, simulators
from .schema import LessonPlan, Step

BG = ManimColor("#1e1e2e")
FPS = QUALITIES[config.MANIM_QUALITY]["frame_rate"]
CAPTION_Y, RESULT_Y = 3.35, -3.45            # top caption and bottom result line (frame is 8 units tall)

INTRO_LINE = {
    "linked_list": "A linked list: nodes joined by pointers",
    "stack": "A stack: last in, first out",
    "queue": "A queue: first in, first out",
    "bst": "A binary search tree: left < node < right",
    "bfs": "Breadth-first search: explore a graph level by level",
}
KEY_POINTS = {
    "linked_list": ["Each node points to the next one", "Insert at head: O(1)",
                    "Search and delete: O(n), walk from the head"],
    "stack": ["LIFO: last in, first out", "push / pop / peek: O(1)", "Only the top is reachable"],
    "queue": ["FIFO: first in, first out", "Enqueue at the rear, dequeue at the front",
              "All operations O(1)"],
    "bst": ["Left < node < right", "Search / insert: O(height)", "In-order walk gives sorted values"],
    "bfs": ["Visit nodes level by level", "A FIFO queue holds the frontier", "Time O(V + E)"],
}


# ---------- small drawing helpers ----------

def label(text, size=32, color=WHITE) -> Text:
    return Text(str(text), font_size=size, color=color)


def cell(value, w=1.0, h=0.8, round_=False) -> VGroup:
    """A box (or circle) with a value inside; the value shrinks to fit long text."""
    shape = Circle(radius=h / 2) if round_ else RoundedRectangle(width=w, height=h, corner_radius=0.1)
    shape.set_stroke(WHITE, 3).set_fill(tint(BLUE), 1)
    txt = label(value, 36)
    if txt.width > 0.8 * shape.width:
        txt.scale_to_fit_width(0.8 * shape.width)
    return VGroup(shape, txt)


def tint(c, amount=0.35):
    """Opaque mix of colour and background, so edges behind a node never show through it."""
    return BG.interpolate(ManimColor(c), amount)


def colour(m: VGroup, c):
    """Colour a cell's outline and fill (works directly or via `.animate`)."""
    return m[0].set_stroke(c, 4).set_fill(tint(c), 1)


def wrap(text, width, size, max_w=12.5) -> Text:
    t = label(textwrap.fill(str(text), width), size)
    return t.scale_to_fit_width(max_w) if t.width > max_w else t


def fit(group: Mobject, max_w=13.0, max_h=5.6) -> Mobject:
    """Shrink (never grow) a picture so it stays on screen."""
    if group.width > max_w:
        group.scale_to_fit_width(max_w)
    if group.height > max_h:
        group.scale_to_fit_height(max_h)
    return group


@dataclass
class Pic:
    cells: dict = field(default_factory=dict)    # key -> cell mobject
    deco: VGroup = field(default_factory=VGroup)  # arrows, labels, edges

    def group(self) -> VGroup:
        return VGroup(self.deco, *self.cells.values())


def row(values, y=0.0) -> tuple[dict, list]:
    """Horizontal boxes centred on x=0 with gaps for arrows."""
    cells = {i: cell(v).move_to([(i - (len(values) - 1) / 2) * 1.7, y, 0]) for i, v in enumerate(values)}
    return cells, list(cells.values())


def scaled(pic: Pic, **kw) -> Pic:
    fit(pic.group(), **kw)
    return pic


# ---------- one draw function per structure: state -> Pic ----------

def draw_linked_list(state, plan) -> Pic:
    cells, boxes = row(state["nodes"], y=0.3)
    deco = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, stroke_width=4) for a, b in zip(boxes, boxes[1:])])
    if boxes:
        deco.add(label("head", 28, YELLOW).next_to(boxes[0], UP, 0.3))
        deco.add(label("None", 26, GREY).next_to(boxes[-1], RIGHT, 0.3))
    else:
        deco.add(label("head → None (empty list)", 32, GREY).move_to([0, 0.3, 0]))
    return scaled(Pic(cells, deco))


def draw_stack(state, plan) -> Pic:
    items = state["items"]
    h = min(0.8, 5.0 / max(len(items), 1))
    cells = {i: cell(v, w=2.0, h=h).move_to([0, -2.4 + h / 2 + i * h, 0]) for i, v in enumerate(items)}
    deco = VGroup(Line([-1.3, -2.45, 0], [1.3, -2.45, 0], stroke_width=6, color=GREY))
    if items:
        top = cells[len(items) - 1]
        arrow = Arrow(top.get_right() + RIGHT * 1.3, top.get_right(), buff=0.1, color=YELLOW)
        deco.add(arrow, label("top", 28, YELLOW).next_to(arrow, RIGHT, 0.15))
    else:
        deco.add(label("empty stack", 30, GREY).move_to([0, -1.9, 0]))
    return Pic(cells, deco)


def draw_queue(state, plan) -> Pic:
    cells, boxes = row(state["items"], y=0.3)
    deco = VGroup()
    if boxes:
        deco.add(label("front", 28, YELLOW).next_to(boxes[0], UP, 0.3),
                 label("rear", 28, ORANGE).next_to(boxes[-1], DOWN, 0.3))
    else:
        deco.add(label("empty queue", 30, GREY).move_to([0, 0.3, 0]))
    return scaled(Pic(cells, deco))


def bst_layout(tree) -> dict:
    """value -> (in-order index, depth, parent value)."""
    out = {}

    def walk(node, depth, parent):
        if node:
            walk(node["left"], depth + 1, node["value"])
            out[node["value"]] = (len(out), depth, parent)
            walk(node["right"], depth + 1, node["value"])
    walk(tree, 0, None)
    return out


def draw_bst(state, plan) -> Pic:
    lay = bst_layout(state["tree"])
    if not lay:
        return Pic({}, VGroup(label("empty tree (root = None)", 32, GREY)))
    n, depth = len(lay), max(d for _, d, _ in lay.values())
    dx, dy = min(1.3, 12.0 / n), min(1.2, 4.6 / max(depth, 1))
    pos = {v: np.array([(i - (n - 1) / 2) * dx, 2.3 - d * dy, 0]) for v, (i, d, _) in lay.items()}
    cells = {v: cell(v, h=min(0.8, dx * 0.85), round_=True).move_to(pos[v]) for v in lay}
    edges = VGroup(*[Line(pos[p], pos[v], stroke_width=3, color=GREY) for v, (_, _, p) in lay.items() if p is not None])
    edges.set_z_index(-1)
    return Pic(cells, edges)


def draw_bfs(state, plan) -> Pic:
    init = plan.initial
    names = init["nodes"]
    angles = [np.pi / 2 - 2 * np.pi * i / len(names) for i in range(len(names))]
    pos = {n: np.array([1.9 * np.cos(a), 0.55 + 1.9 * np.sin(a), 0]) for n, a in zip(names, angles)}
    cells = {}
    for n in names:
        c = cell(n, h=0.75, round_=True).move_to(pos[n])
        c[0].set_fill(tint(GREY, 0.15), 1)
        c[0].set_stroke(GREY, 3)
        if n == state["current"]:
            colour(c, YELLOW)
        elif n in state["visited"]:
            colour(c, GREEN)
        elif n in state["queue"]:
            colour(c, BLUE)
        cells[n] = c
    edges = VGroup(*[Line(pos[a], pos[b], stroke_width=3, color=GREY) for a, b in init["edges"]]).set_z_index(-1)
    # queue strip under the graph: keys "q:<node>" so queued nodes slide along it
    q = state["queue"]
    for i, n in enumerate(q):
        cells["q:" + n] = cell(n, w=0.8, h=0.7).move_to([-2.0 + i * 0.95, -2.45, 0])
    strip = label("queue:", 28).move_to([-3.4, -2.45, 0])
    if not q:
        strip.add(label("(empty)", 26, GREY).next_to(strip, RIGHT, 0.3))
    legend = VGroup(*[VGroup(Circle(0.15).set_fill(c, 0.8).set_stroke(c), label(t, 24)).arrange(RIGHT, buff=0.2)
                      for c, t in [(YELLOW, "current"), (BLUE, "queued"), (GREEN, "visited")]])
    legend.arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-5.4, 1.6, 0])
    return Pic(cells, VGroup(edges, strip, legend))


DRAW = {"linked_list": draw_linked_list, "stack": draw_stack, "queue": draw_queue,
        "bst": draw_bst, "bfs": draw_bfs}


# ---------- the scene ----------

def op_text(step: Step) -> str:
    return f"Step {step.index}: {step.op}({', '.join(str(a) for a in step.args)})"


def result_text(plan: LessonPlan, step: Step) -> str:
    r = step.result
    if plan.structure == "bfs":
        return f"enqueue {', '.join(map(str, r))}" if r else "no new neighbours"
    if r is None:
        return ""
    if isinstance(r, bool):
        return f"{'deleted' if step.op == 'delete' else 'found'}: {str(r).lower()}"
    return f"returns {r}"


class LessonScene(Scene):
    """One scene; `plan`, `scene_id`, `clip_seconds` are set by render_scene before render()."""

    def snap(self, t):
        """Round a time to whole frames (at least one) so the clip length adds up exactly."""
        return max(1, round(t * FPS)) / FPS

    def run(self, *anims, t=0.5):
        t = self.snap(t)
        self.play(*anims, run_time=t)
        self.elapsed += t

    def construct(self):
        self.elapsed = 0.0
        self.budget = min(1.5, 0.5 * self.clip_seconds)      # time for the animation part
        kind = self.scene_id.split("-")[0]
        getattr(self, "scene_" + kind)()
        rest = self.clip_seconds - self.elapsed
        if rest >= 1 / FPS:
            self.wait(self.snap(rest))

    def draw(self, state) -> Pic:
        return DRAW[self.plan.structure](state, self.plan)

    def state_before(self, k):
        p = self.plan
        return p.step(k - 1).state if k > 1 else simulators.initial_state(p.structure, p.initial)

    # ----- intro / summary / quiz -----

    def scene_intro(self):
        p = self.plan
        title = wrap(p.title, 40, 56).move_to([0, 3.1, 0])
        level = label(f"Level: {p.level}", 30, YELLOW).next_to(title, DOWN, 0.25)
        line = wrap(INTRO_LINE[p.structure], 60, 32).next_to(level, DOWN, 0.3)
        pic = fit(self.draw(simulators.initial_state(p.structure, p.initial)).group(), 12, 3.8)
        pic.move_to([0, -1.35, 0])
        self.run(FadeIn(VGroup(title, level, line), shift=DOWN * 0.3), t=self.budget / 2)
        self.run(FadeIn(pic), t=self.budget / 2)

    def scene_summary(self):
        p = self.plan
        head = label("Summary", 48).move_to([0, 3.3, 0])
        pic = fit(self.draw(p.steps[-1].state).group(), 12, 3.6).move_to([0, 0.9, 0])
        points = VGroup(*[wrap("• " + s, 60, 30) for s in KEY_POINTS[p.structure]])
        points.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, -2.6, 0])
        self.run(FadeIn(head), FadeIn(pic), t=self.budget / 2)
        self.run(FadeIn(points, shift=UP * 0.3), t=self.budget / 2)

    def scene_quiz(self):
        i = int(self.scene_id.split("-")[1])
        q = self.plan.quiz[i - 1]
        head = label(f"Quiz {i}", 40, YELLOW).move_to([0, 3.3, 0])
        question = wrap(q.question, 48, 36).next_to(head, DOWN, 0.4)
        boxes = VGroup()
        for j, opt in enumerate(q.options):
            t = wrap(f"{chr(65 + j)}.  {opt}", 52, 30, max_w=11.5)
            box = RoundedRectangle(width=12.2, height=t.height + 0.35, corner_radius=0.12).set_stroke(GREY, 2)
            boxes.add(VGroup(box, t.move_to(box).align_to(box, LEFT).shift(RIGHT * 0.3)))
        boxes.arrange(DOWN, buff=0.2).next_to(question, DOWN, 0.5)
        fit(VGroup(question, boxes), 13, 6.2).next_to(head, DOWN, 0.35)
        self.run(FadeIn(head), FadeIn(question), FadeIn(boxes), t=min(0.6, 0.3 * self.clip_seconds))
        hold = 0.65 * self.clip_seconds - self.elapsed           # reveal the answer for the last 35 %
        if hold >= 1 / FPS:
            self.wait(self.snap(hold))
            self.elapsed += self.snap(hold)
        right = boxes[q.answer_index][0]
        self.run(right.animate.set_stroke(GREEN, 6).set_fill(GREEN, 0.35), t=0.3)

    # ----- steps -----

    def scene_step(self):
        p = self.plan
        k = int(self.scene_id.split("-")[1])
        step = p.step(k)
        old = self.draw(self.state_before(k))
        caption = label(op_text(step), 40).move_to([0, CAPTION_Y, 0])
        fit(caption, 13, 1)
        self.add(caption, old.deco, *old.cells.values())
        getattr(self, "op_" + p.structure)(step, old, self.draw(step.state))
        res = result_text(p, step)
        if res:
            self.run(FadeIn(label(res, 32, YELLOW).move_to([0, RESULT_Y, 0])), t=0.2)

    def morph(self, old: Pic, new: Pic, mapping: dict, t, shift_in=DOWN, shift_out=UP):
        """Slide matched cells (old key -> new key), fade in new ones, fade out removed ones."""
        drawn = lambda m: bool(m.family_members_with_points())
        if drawn(old.deco) and drawn(new.deco):
            anims = [ReplacementTransform(old.deco, new.deco)]
        else:                                     # e.g. "empty tree" text -> no edges yet
            anims = [FadeOut(old.deco)] if drawn(old.deco) else []
            anims += [FadeIn(new.deco)] if drawn(new.deco) else []
        for k, m in old.cells.items():
            anims.append(ReplacementTransform(m, new.cells[mapping[k]]) if k in mapping
                         else FadeOut(m, shift=shift_out))
        hit = set(mapping.values())
        anims += [FadeIn(m, shift=shift_in) for k, m in new.cells.items() if k not in hit]
        self.run(*anims, t=t)

    def walk(self, cells, colours, t):
        """Highlight cells one after another (search paths, in-order walks)."""
        for m, c in zip(cells, colours):
            self.run(m[0].animate.set_stroke(c, 5).set_fill(tint(c), 1), t=t / max(len(cells), 1))

    def op_linked_list(self, step, old, new):
        n, v, b = len(old.cells), (step.args or [None])[0], self.budget
        if step.op == "insert_head":
            self.morph(old, new, {i: i + 1 for i in range(n)}, b, shift_in=RIGHT * 1.5)
        elif step.op == "insert_tail":
            self.morph(old, new, {i: i for i in range(n)}, b, shift_in=LEFT * 1.5)
        else:                                    # search / delete: walk from the head
            nodes = self.state_before(step.index)["nodes"]
            stop = nodes.index(v) if v in nodes else n - 1
            path = [old.cells[i] for i in range(stop + 1)]
            cols = [ORANGE] * stop + [GREEN if v in nodes else RED]
            self.walk(path, cols if n else [], b * 0.6)
            if step.op == "delete" and v in nodes:
                self.morph(old, new, {i: i - (i > stop) for i in range(n) if i != stop}, b * 0.4,
                           shift_out=DOWN * 1.2)

    def op_stack(self, step, old, new):
        n = len(old.cells)
        if step.op == "push":
            self.morph(old, new, {i: i for i in range(n)}, self.budget, shift_in=DOWN * 2)
        else:
            self.run(Indicate(old.cells[n - 1], color=YELLOW, scale_factor=1.15), t=self.budget * 0.5)
            if step.op == "pop":
                self.morph(old, new, {i: i for i in range(n - 1)}, self.budget * 0.5, shift_out=UP * 2)

    def op_queue(self, step, old, new):
        n = len(old.cells)
        if step.op == "enqueue":
            self.morph(old, new, {i: i for i in range(n)}, self.budget, shift_in=LEFT * 2)
        else:
            self.run(Indicate(old.cells[0], color=YELLOW, scale_factor=1.15), t=self.budget * 0.5)
            if step.op == "dequeue":
                self.morph(old, new, {i: i - 1 for i in range(1, n)}, self.budget * 0.5, shift_out=LEFT * 2)

    def op_bst(self, step, old, new):
        tree, b = self.state_before(step.index)["tree"], self.budget
        if step.op == "inorder":
            order = simulators.bst_inorder(tree)
            self.walk([old.cells[v] for v in order], [ORANGE] * len(order), b)
            return
        v = step.args[0]
        path = simulators.bst_path(tree, v)
        found = bool(path) and path[-1] == v
        cols = [ORANGE] * len(path)
        if found:
            cols[-1] = GREEN
        self.walk([old.cells[x] for x in path], cols, b * 0.6)
        if step.op == "insert" and not found:
            self.morph(old, new, {x: x for x in old.cells}, b * 0.4, shift_in=DOWN * 0.5)
            self.run(Indicate(new.cells[v], color=GREEN), t=0.3)
        elif step.op == "search" and not found:
            self.run(FadeIn(label(f"{v} not in tree", 30, RED).move_to([4.5, 2.6, 0])), t=0.2)

    def op_bfs(self, step, old, new):
        self.morph(old, new, {k: k for k in old.cells if k in new.cells}, self.budget * 0.7,
                   shift_out=LEFT, shift_in=LEFT)
        self.run(Indicate(new.cells[step.args[0]], color=YELLOW), t=self.budget * 0.3)


def render_scene(plan: LessonPlan, scene_id: str, duration: float, out_path: Path) -> Path:
    """Render one scene to a silent MP4 of about `duration` seconds and move it to out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="dsx_manim_"))
    q = QUALITIES[config.MANIM_QUALITY]
    opts = {"media_dir": str(tmp), "pixel_width": q["pixel_width"], "pixel_height": q["pixel_height"],
            "frame_rate": q["frame_rate"], "background_color": BG, "disable_caching": True,
            "progress_bar": "none", "verbosity": "ERROR", "output_file": "scene", "preview": False}
    try:
        with tempconfig(opts):
            scene = LessonScene()
            scene.plan, scene.scene_id, scene.clip_seconds = plan, scene_id, float(duration)
            scene.render()
            produced = Path(scene.renderer.file_writer.movie_file_path)
        shutil.move(str(produced), out_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
