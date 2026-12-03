"""MWM-v3 web demo: upload clips, watch every person get an ID that survives a change of clothes.

    .venv/bin/python demo/app.py          # then open http://127.0.0.1:7860 in a browser
"""
import os
import sys
import tempfile

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from pipeline import run  # noqa: E402

CKPT = os.environ.get("MWM3_CKPT", os.path.join(ROOT, "checkpoints", "mwm3.pt"))
TV = os.path.join(ROOT, "test_videos")
EXAMPLES = {
    "Coat taken off": "coat_off",
    "Jacket put on": "jacket_on",
    "Hat and bag gone": "hat_and_bag",
}
MAX_VIDEOS = 4

INTRO = """
## MWM-v3: who is who, even after a change of clothes

Upload one or more video clips (or pick an example below) and press **Identify**. Every person gets a box and an ID.
The same person keeps the same ID across clips, even in different clothes; a new person gets a new ID.

**No labels were used to build the identity model**: it was never told who anyone is. It learned what clothes look
like by dressing people in each other's clothes, and then learned to ignore exactly that.
Faces are pixelated in the outputs.
"""


def identify(files, detector, threshold, progress=gr.Progress()):
    paths = [f if isinstance(f, str) else f.name for f in (files or [])][:MAX_VIDEOS]
    if not paths:
        raise gr.Error("Upload at least one video, or click an example.")
    progress(0.1, desc="finding and following people, then identifying them...")
    out = tempfile.mkdtemp(prefix="mwm3_")
    outs, table = run(paths, CKPT, out, threshold if threshold > 0 else None, detector)
    vids = [p for p in outs if p.endswith(".mp4")]
    gal = next((p for p in outs if p.endswith(".jpg")), None)
    rows = [r for r in table if r["global_id"] is not None]
    ids = sorted({r["global_id"] for r in rows})
    lines = [f"**{len(ids)} different people found** in {len(paths)} clip(s).", "",
             "| clip | person track | frames | ID given | closest earlier person | distance |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        near = "" if r["closest_earlier_id"] is None else f"ID {r['closest_earlier_id']}"
        dist = "" if r["distance_to_match"] is None else f"{r['distance_to_match']:.3f}"
        lines.append(f"| {r['video']} | {r['track']} | {r['frames']} | **ID {r['global_id']}** | {near} | {dist} |")
    lines += ["", "Distance: 0 = identical, 1 = unrelated. A track takes the ID of the closest earlier person when the "
              "distance is under the cutoff; otherwise it gets a new ID."]
    vids += [None] * (MAX_VIDEOS - len(vids))
    return (*vids[:MAX_VIDEOS], gal, "\n".join(lines))


def example(name):
    d = os.path.join(TV, EXAMPLES[name])
    return [os.path.join(d, "camera_a.mp4"), os.path.join(d, "camera_b.mp4")]


with gr.Blocks(title="MWM-v3 person identification") as ui:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=2):
            files = gr.File(file_count="multiple", file_types=["video"], label="video clips (up to 4)")
            with gr.Row():
                ex = [gr.Button(f"Example: {k}", size="sm") for k in EXAMPLES]
        with gr.Column(scale=1):
            det = gr.Radio(["yolo", "motion"], value="yolo",
                           label="person finder", info="motion = fully label-free, needs a fixed camera")
            thr = gr.Slider(0, 1, value=0, step=0.01, label="same-person cutoff",
                            info="0 = model default (0.54, set without labels)")
            btn = gr.Button("Identify", variant="primary")
    table = gr.Markdown()
    with gr.Row():
        v = [gr.Video(label=f"clip {i + 1} with IDs", visible=True, autoplay=True) for i in range(2)]
    with gr.Row():
        v += [gr.Video(label=f"clip {i + 3} with IDs") for i in range(2)]
    gal = gr.Image(label="one row per person: crops from every track that got that ID")
    for b, name in zip(ex, EXAMPLES):
        b.click(lambda n=name: example(n), None, files)
    btn.click(identify, [files, det, thr], [*v, gal, table])

if __name__ == "__main__":
    ui.launch(inbrowser=True)
