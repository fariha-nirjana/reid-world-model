# KHOJ: recognizing people after they change clothes, without names

CSE 465 project, North South University. KHOJ = Knowing Humans Over Jackets.

The goal: you see someone in one video, then again in another video, maybe in different clothes, and the
system should still know it's the same person. We do this **without any labels**: nobody ever tells the
model who anyone is or what they are wearing.

## The idea in plain words

We dress every person in someone else's clothes and background, watch how the description of that person
changes, and then remove exactly that change from every description. The head, body shape and pose stay the
same in the edited copy, so whatever changes must come from the clothes and the background. We do the same
for the camera. What is left is the body and the head, and that is the person's identity code.

1. **Find the person inside the box and split them into body parts** (head, upper body, lower body), with no labels.
2. **Remove the clothes and the background** (the directions learned from the fake outfit swaps).
3. **Remove the camera** (for footage from many cameras).
4. **Compare identity codes.** A smaller distance means more likely the same person.
5. **Version B only: train the last 4 of the image reader's 24 blocks** with our own re-dressing task, still without names.

**The ready-made image reader (not ours).** Something has to turn a picture into numbers first. For this we use
DINOv3 (Meta, 2025), a public network that learned from pictures without labels. Version A never changes it. On
its own it is weak at this task: on MEVID its whole-picture description finds the right person first only 7.3% of
the time. Our steps take that to 62.7%. Our steps also work with other readers (DINO, DINOv2, PASS).

## Results

"First guess right" (rank-1) = out of all test searches, how often the top match is the correct person.

| Dataset | Image reader alone | KHOJ, version A | KHOJ, version B |
|---|---|---|---|
| CCVID (people change clothes between videos) | 57.9% (with our body parts, no removal) | **86.2%** | 84.4% |
| MEVID (surveillance cameras, many people) | 7.3% | **62.7%** | **63.0%** |

Version A keeps the image reader as it is. Version B also trains the last 4 of its 24 blocks with our own
re-dressing task, still without names (see `notebooks/`); when the person wears a completely different outfit on
MEVID, it finds them first half again as often (9.5% to 14.4%). No names were used to train either version.

**Still hard:** a full change of outfit in a different place.

## What's in this repo

```
mwm3/                    the model (the folder name is old; it is the current model)
  dv3.py                 the current model: image reader + body parts + removal
  model.py               body outline, body parts, the fake outfit swap
  linking.py             matching people across videos
  inference.py           turns the person crops of a track into an identity code
  core.py                shared pieces
demo/
  app.py                 the web page
  run_demo.py            the same from the command line
  pipeline.py            finding and following people in the videos, drawing the names
checkpoints/
  mwm3_dv3.pt            the learned averages and directions (34 MB)
notebooks/
  version_B_training.ipynb   version B: training the last 4 blocks without names (Colab, T4, with our outputs)
  names_comparison.ipynb     for comparison only: the same reader trained WITH names (Colab, T4, with our outputs)
  mevid_data_prep.ipynb      the MEVID copy every MEVID number uses (Kaggle, CPU)
earlier/
  skeleton_world_model/  our first version (first report): recognizing people by their skeleton movement
```

## Notebooks

Open them in Colab straight from this repo (no account of ours needed):

- Version B training: https://colab.research.google.com/github/fariha-nirjana/reid-world-model/blob/main/notebooks/version_B_training.ipynb
- Trained with names (comparison only): https://colab.research.google.com/github/fariha-nirjana/reid-world-model/blob/main/notebooks/names_comparison.ipynb
- MEVID data preparation (ran on Kaggle): https://github.com/fariha-nirjana/reid-world-model/blob/main/notebooks/mevid_data_prep.ipynb

Version A (both datasets) and the demo run from the code in `mwm3/` and `demo/` (we ran them on a laptop).

## Running it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
python demo/app.py
```

Then open the link it prints (http://127.0.0.1:7860). Upload two videos of the same people ("Pair 1"), and
optionally a second pair under "+ Add another pair", then press **Find the same people**.

The first run downloads the image reader (DINOv3, about 1.2 GB) and a small person detector (YOLO)
automatically. No login is needed. A GPU (NVIDIA, or an Apple M-series Mac) makes it much faster; on a plain
CPU it works but is slow. 4K videos take a few minutes.

From the command line (videos are paired: 1 with 2, 3 with 4):

```
python demo/run_demo.py --videos before.mp4 after.mp4
```

Results go into `outputs/`: each video with a box and a name on every person, and `id_gallery.jpg`
(one row per name, so you can check the matches by eye).

**How to read the results:** within each pair, two people who are each other's closest match get the same
name and color. The table shows the **difference** between them, from 0 (look identical) to 1 (look completely
different). It is not an accuracy or a percentage. The demo always shows the closest person, so if the two videos
have nobody in common, its pairs are wrong.

Notes:
- The person detector (YOLO) only finds where people are. It plays no part in deciding who is who.
- Faces are blurred in everything the demo shows.

## Privacy

Body shape and appearance can identify people. Only use this on videos of people who agreed to it.
