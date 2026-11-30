"""Gradio web UI. Run: .venv/Scripts/python app.py  -> http://127.0.0.1:7860"""
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # keep everything local
import gradio as gr  # noqa: E402

from dsx import llm, pipeline, revision, stt
from dsx.schema import LessonPlan

EXAMPLES = ["how does a queue work", "explain stacks with push and pop",
            "insert 50, 30, 70, 20, 40 into a binary search tree",
            "show BFS on this graph: A-B, A-C, B-D, C-E, D-F starting at A",
            "how do linked lists work"]


def _status(report_line: str, rendered: list[str], timings: dict) -> str:
    tm = ", ".join(f"{k} {v:.1f}s" for k, v in timings.items())
    return (f"**Verifier:** {report_line}\n\n**Re-rendered scenes:** {', '.join(rendered) or 'none (all cached)'}"
            f"\n\n**Timings:** {tm}")


def _quiz_updates(plan: LessonPlan):
    ups = []
    for i in range(3):
        if i < len(plan.quiz):
            q = plan.quiz[i]
            ups.append(gr.update(visible=True, label=f"Q{i + 1}. {q.question}", choices=q.options, value=None))
        else:
            ups.append(gr.update(visible=False))
    return ups


def generate(topic, level, progress=gr.Progress()):
    if not topic.strip():
        raise gr.Error("Type a topic first.")
    if not llm.available():
        gr.Warning("Ollama is not running: the lesson will use template narration only.")
    try:
        progress(0.1, desc="Planning and verifying")
        plan, report, t1 = pipeline.create_plan(topic, level)
        progress(0.4, desc="Voicing and rendering scenes")
        d = pipeline.new_lesson_dir(plan)
        video, rendered, t2 = pipeline.build_video(plan, d)
    except ValueError as e:                              # UnsupportedTopic and bad input
        raise gr.Error(str(e))
    status = _status(report.summary(), rendered, {**t1, **t2})
    return (str(video), status, plan.model_dump(), str(d), "\n".join(plan.history) or "v1 created",
            *_quiz_updates(plan), "")


def revise(text, audio, plan_dict, lesson_dir):
    if not plan_dict:
        raise gr.Error("Generate a lesson first.")
    if audio:
        text = stt.transcribe(audio)
        gr.Info(f'Heard: "{text}"')
    if not (text or "").strip():
        raise gr.Error("Type or record a revision, e.g. 'slow down step 4'.")
    plan = LessonPlan.model_validate(plan_dict)
    try:
        new, changed, msg = revision.apply_revision(plan, text)
    except ValueError as e:
        raise gr.Error(str(e))
    video, rendered, t = pipeline.build_video(new, Path(lesson_dir))
    status = f"**Revision:** {msg} (changed: {', '.join(changed)})\n\n" + _status("unchanged", rendered, t)
    return str(video), status, new.model_dump(), "\n".join(new.history), None


def check_quiz(plan_dict, *answers):
    if not plan_dict:
        return ""
    plan = LessonPlan.model_validate(plan_dict)
    lines = []
    for i, (q, a) in enumerate(zip(plan.quiz, answers)):
        ok = a == q.options[q.answer_index]
        lines.append(f"**Q{i + 1}:** {'Correct' if ok else 'Not quite'} — answer: "
                     f"{q.options[q.answer_index]}. {q.explanation}")
    return "\n\n".join(lines)


with gr.Blocks(title="Data Structure Explainer") as demo:
    gr.Markdown("# Data Structure Explainer\nType a topic, get a verified, narrated video lesson with a quiz.")
    plan_st, dir_st = gr.State(None), gr.State("")
    with gr.Row():
        topic = gr.Textbox(label="Topic", placeholder="e.g. how does a queue work", scale=4)
        level = gr.Dropdown(["beginner", "intermediate", "advanced"], value="intermediate", label="Level")
        go = gr.Button("Generate lesson", variant="primary")
    gr.Examples(EXAMPLES, inputs=topic)
    with gr.Row():
        video = gr.Video(label="Lesson", scale=3)
        with gr.Column(scale=2):
            status = gr.Markdown()
            history = gr.Textbox(label="Revision history", lines=4, interactive=False)
    with gr.Accordion("Revise the video", open=True):
        gr.Markdown('Examples: "slow down step 4", "explain step 2 again", "explain it for a beginner".')
        with gr.Row():
            rev_text = gr.Textbox(label="Type a revision", scale=3)
            rev_audio = gr.Audio(sources=["microphone"], type="filepath", label="...or say it")
        rev_btn = gr.Button("Apply revision")
    with gr.Accordion("Quiz", open=True):
        radios = [gr.Radio(visible=False, interactive=True) for _ in range(3)]
        quiz_btn = gr.Button("Check answers")
        quiz_out = gr.Markdown()
    with gr.Accordion("Scene plan (JSON)", open=False):
        plan_view = gr.JSON()

    go.click(generate, [topic, level], [video, status, plan_st, dir_st, history, *radios, quiz_out]
             ).then(lambda p: p, plan_st, plan_view)
    rev_btn.click(revise, [rev_text, rev_audio, plan_st, dir_st], [video, status, plan_st, history, rev_audio]
                  ).then(lambda p: p, plan_st, plan_view)
    quiz_btn.click(check_quiz, [plan_st, *radios], quiz_out)

if __name__ == "__main__":
    demo.launch()
