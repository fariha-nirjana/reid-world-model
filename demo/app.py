"""Web demo: upload videos in pairs; the same person gets the same name and colour in both videos of a pair.

    .venv/bin/python demo/app.py          # then open http://127.0.0.1:7860 in a browser

Matching = 'best match' (demo/pipeline.py best_match): within each pair, two people who are each other's most similar
person share a name. No yes/no cutoff. The older naming rules (original, safe) are still in pipeline.run / run_demo.py.
"""
import os
import sys
import tempfile

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from pipeline import run  # noqa: E402

CKPT = os.environ.get("MWM3_CKPT", os.path.join(ROOT, "checkpoints", "mwm3_dv3.pt"))

TITLE = '<h1 class="title">Find the same person in two videos, even after a change of clothes (unsupervised)</h1>'
INTRO = """
Upload two videos of the same people (for example before and after they changed clothes).

**What the model does:** it finds every person in both videos and describes how each one looks, trying to ignore their
clothes and the background. It was built without ever being told who anyone is. For each person in the first video it
finds the most similar person in the second video. Two people who are each other's most similar get the **same name and
colour**.
"""

FOOTNOTE = """
**Difference** = how different the two people look to the model, from **0 (look identical)** to **1 (look completely
different)**. It is not an accuracy or a percentage.

The model always picks the most similar person, so if the two videos have nobody in common, its pairs are wrong.
Check the snapshots below.
"""


def table(rows):
    """Best-match table, one row per person."""
    out = ["| | Person | In first video | In second video | Difference |", "|---|---|---|---|---|"]
    for pair in sorted({r["vid"] // 2 for r in rows}):
        mine = [r for r in rows if r["vid"] // 2 == pair]
        for g in sorted({r["global_id"] for r in mine}):
            rs = [r for r in mine if r["global_id"] == g]
            first, second = any(r["vid"] % 2 == 0 for r in rs), any(r["vid"] % 2 == 1 for r in rs)
            if first and second:
                d = f"**{rs[0]['best']['distance']:.2f}**"
            else:
                d = "no match"
            out.append(f"| Pair {pair + 1} | **Person {g}** | {'yes' if first else '–'} | {'yes' if second else '–'} | {d} |")
    return "\n".join(out)


def identify(p1a, p1b, p2a, p2b, progress=gr.Progress()):
    path = lambda f: None if f is None else (f if isinstance(f, str) else f.name)
    pairs = [(path(p1a), path(p1b)), (path(p2a), path(p2b))]
    if not all(pairs[0]):
        raise gr.Error("Pair 1 needs two videos.")
    if any(pairs[1]) and not all(pairs[1]):
        raise gr.Error("Pair 2 needs two videos (or none).")
    paths = [p for pr in pairs for p in pr if p]
    progress(0.1, desc="finding people and comparing them (4K videos take a few minutes)...")
    out = tempfile.mkdtemp(prefix="mwm3_")
    outs, tracks = run(paths, CKPT, out, rule="best")
    vids = [p for p in outs if p.endswith(".mp4")]
    gal = next((p for p in outs if p.endswith(".jpg")), None)
    vid_of = {os.path.basename(p): i for i, p in enumerate(paths)}
    rows = [dict(r, vid=vid_of[r["video"]]) for r in tracks if r["global_id"] is not None]
    vids += [None] * (4 - len(vids))
    return (*vids[:4], table(rows) + "\n" + FOOTNOTE, gal, gr.update(visible=len(paths) == 4))


CSS = """
.title { font-size: 2.3em !important; font-weight: 700; margin: 0.3em 0 0.2em 0; }
"""
THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="blue", neutral_hue="slate")

with gr.Blocks(title="Same person, different clothes (unsupervised)") as ui:
    gr.HTML(TITLE)
    gr.Markdown(INTRO)
    with gr.Row():
        p1a = gr.File(file_types=["video"], label="Pair 1: first video")
        p1b = gr.File(file_types=["video"], label="Pair 1: second video")
    with gr.Accordion("+ Add another pair", open=False):
        with gr.Row():
            p2a = gr.File(file_types=["video"], label="Pair 2: first video")
            p2b = gr.File(file_types=["video"], label="Pair 2: second video")
    btn = gr.Button("Find the same people", variant="primary")
    result = gr.Markdown()
    with gr.Row():
        v = [gr.Video(label="Pair 1: first video", autoplay=True), gr.Video(label="Pair 1: second video", autoplay=True)]
    with gr.Column(visible=False) as pair2_out:
        with gr.Row():
            v += [gr.Video(label="Pair 2: first video", autoplay=True), gr.Video(label="Pair 2: second video", autoplay=True)]
    gal = gr.Image(label="Snapshots of each person (one row per name)")
    btn.click(identify, [p1a, p1b, p2a, p2b], [*v, result, gal, pair2_out])

if __name__ == "__main__":
    ui.launch(inbrowser=True, theme=THEME, css=CSS)
