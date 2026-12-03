# Recognizing people by how they move

This is our CSE 465 project at North South University.

The goal is person re-identification: you see someone in a video, they walk out of
the frame or show up in a different video, and the system should still know it's the
same person. The tricky part is that people change clothes, and most systems
recognize people mostly by their clothes.

So we don't use clothes, faces or colors at all. We only use the skeleton: the
positions of 17 body joints (shoulders, elbows, hips, knees and so on) in every frame.

## The idea in plain words

We train a small model that watches stick-figure versions of people walking. Its job
during training is to predict how a body will move next. Nobody ever tells it who
anyone is.

The trick: we show it one part of a person's clip and ask it to predict a different
part of the same clip. To do that well, it has to remember what's special about that
body, like its proportions and the way it walks. That memory is a list of 64 numbers,
and that list becomes the person's "ID card".

To check if two clips show the same person, we compare their ID cards. If they're
close enough, it's the same person.

This kind of model, one that learns how something behaves by predicting what happens
next, is called a world model. Here, the "world" is a person's body and movement.

## What's in this repo

```
reid/                    the model code
  features.py            turns joint positions into the numbers the model reads
  model.py               the neural networks
  inference.py           loads a trained model and makes ID cards
demo/
  pipeline.py            video in, boxes with person IDs out
  run_demo.py            runs the pipeline from the command line
training/
  extract_poses.py       gets the joint positions for every clip in the dataset
  train.py               trains the model and saves it to checkpoints/
scripts/
  check_install.py       checks that the trained model loads and works
checkpoints/             the trained model files
```

## Getting started

You need Python 3.10 or newer. Then:

```
pip install -r requirements.txt
```

The trained model lives in `checkpoints/`. It should have these files:
`context_encoder.pt`, `world_model_full.pt`, `norm_stats.npz`, `config.json`, `golden.npz`.

To check everything works:

```
python scripts/check_install.py
```

It runs the model on a few saved test clips and compares the result with what we got
during training. If it says PASS, you're good. It works on a normal laptop, no GPU needed.

## Running the demo

```
python demo/run_demo.py --videos camera_a.mp4 camera_b.mp4
```

You can give it one video or several. It saves a copy of each video with a box and an
ID drawn on every person, in the `outputs/` folder. It also prints a table of every
person track it found and which ID it got.

What happens inside, step by step:

1. A pose model (YOLO11s-pose) finds every person in each frame, gives each of them a
   box and 17 joint positions, and follows them from frame to frame. The pose model
   downloads itself the first time.
2. For each person who's on screen long enough (25 frames, a bit under 2 seconds), our model
   makes an ID card.
3. Each new person gets compared with everyone seen before. If they're close enough
   to someone, they get that person's ID. If not, they get a new ID. Two people on
   screen at the same time never get the same ID.
4. People who weren't on screen long enough get "ID ?".

Tips for filming demo videos:

- The model learned from people walking toward the camera, so that works best.
- The whole body should be visible, head to feet.
- Walking works better than standing still. The model needs movement.
- For the interesting part, have someone walk out of the frame and come back, or film
  the same people in two separate videos ("camera A" and "camera B").

If people keep getting merged into one ID, make the cutoff smaller with
`--threshold`. If the same person keeps getting new IDs, make it bigger. The default
is in `checkpoints/config.json`.

## Using the model in your own code

```python
from reid import ReID, to_box_coords

reid = ReID("checkpoints")
card_1 = reid.embed(to_box_coords(keypoints_1, boxes_1))
card_2 = reid.embed(to_box_coords(keypoints_2, boxes_2))

print(reid.distance(card_1, card_2))     # 0 means identical, bigger means more different
print(reid.same_person(card_1, card_2))  # True or False
```

`keypoints` is an array of shape `[frames, 17, 3]` (x, y, confidence for each joint),
straight from a YOLO pose model. `boxes` is the person's box in each frame,
`[frames, 4]` as x1, y1, x2, y2. The clip should be about 15 frames per second, since
that's what the model was trained on. `demo/pipeline.py` already handles all of this.

## How we trained it

We used CCVID, a public dataset made for this exact problem: 226 people, each filmed several
times in different clothes. 75 people are used for training and 151 for
testing, so the test people are never seen during training. We don't include the
dataset here. You have to request it from its authors.

1. Get the joint positions for every clip (takes about an hour on a GPU):

   ```
   python training/extract_poses.py --ccvid /path/to/CCVID --out ccvid_poses.pkl
   ```

2. Train the model and save it:

   ```
   python training/train.py --ccvid /path/to/CCVID --poses ccvid_poses.pkl --out checkpoints
   ```

   This trains our world model three times (with different random seeds) and also
   trains a simpler comparison model three times, then prints how well each one does.
   It takes about 40 minutes on a free Kaggle GPU (T4).

The comparison model, called "contrastive" in the code, uses the same network but
learns in a more common way: it's shown two pieces of the same clip and learns to
make their ID cards match. If our world model can't beat that, the world model isn't
adding anything. That's why we always train both.

## Results

These are scores on the CCVID test set, which has 151 people the model never saw
during training. Each model was trained 3 times with different random seeds. The
table shows the average, and the number after ± shows how much it moved between runs.

| Model | Clothes change mAP | Clothes change rank-1 | Same clothes mAP | Same clothes rank-1 |
|---|---|---|---|---|
| World model (ours) | 16.6 ± 0.8 | 25.1 ± 1.8 | 35.1 ± 0.3 | 83.7 ± 0.6 |
| Contrastive (comparison) | 16.4 ± 0.4 | 23.1 ± 0.5 | 35.0 ± 0.3 | 85.4 ± 0.8 |

Honestly, right now the two are about even. Our model is a bit ahead when people
change clothes and a bit behind on same-clothes rank-1, but the gaps are about the
same size as the run-to-run wobble, so we can't call either one better yet. What this
does show is that a model that only learns by predicting movement, without ever
comparing one person against other people, does as well as one trained directly to
tell people apart.

The model saved in `checkpoints/` is from the first run (seed 0). On its own it scores
15.4 / 22.5 / 34.9 / 83.7 in the same order as the table.

We report two scores for two situations:

- **Clothes change**: the correct match is the same person wearing different clothes.
  This is the hard one.
- **Same clothes**: the correct match is the same person in the same clothes.

For each, mAP and rank-1 accuracy (rank-1 means: is the closest match the right person?).

## What it can't do yet

- It makes mistakes. When people change clothes, the closest match is often the wrong
  person. Recognizing someone only from their skeleton is hard, and the model has
  seen just 75 people.
- It needs full bodies, walking, and at least about 2 seconds of each person.
- The same-person cutoff was tuned on CCVID. Different cameras or angles might need a
  different cutoff.

## A note on privacy

The way someone walks can identify them, a bit like a fingerprint. Only use this on
videos of people who agreed to be filmed for it.

## Team

- Name, student ID
- Name, student ID
- Name, student ID
