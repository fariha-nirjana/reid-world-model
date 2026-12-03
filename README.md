# MWM-v3: recognising people after they change clothes

CSE 465 project, North South University.

The goal: you see someone in one video, then again in another video, maybe in different clothes, and the
system should still know it's the same person. We do this **without any labels**: nobody ever tells the
model who anyone is or what they are wearing.

## The idea in plain words

A normal network mostly recognises people by their clothes. So we teach ours what clothes look like,
and then make it ignore exactly that:

1. **Cut out the person** from each video frame.
2. **Find the body without labels.** The model splits each picture into "person" and "background" on its own.
3. **Split the body into parts:** head, upper body, lower body, plus one summary of the whole picture.
4. **Dress people in each other's clothes.** For each training clip we paint another person's top and
   trousers onto the person and put them in another clip's background. The face, body shape and pose stay
   exactly the same, so anything that changes inside the network must be "clothes" or "background".
5. **Remove exactly those changes** from each body part. What's left is used to match people.

The network that "looks" at the pictures is DINO, a publicly available network that was trained without
labels. We don't change it. Everything after it (steps 2 to 5) is ours.

## Results so far

"First guess right" = out of all test people, how often the model's top match is the correct person.

| Dataset | Before (plain DINO) | MWM-v3 |
|---|---|---|
| CCVID (people change clothes between videos), first guess right | 54% | **76%** |
| MEVID (far-away surveillance cameras), first guess right | 9% | **22%** |

On CCVID, removing more of the clothes signal (chosen using people kept aside, not the test set) gives
**80%** first guess right.

**Not solved yet:** when someone changes their top *and* their trousers, the model usually fails. On MEVID,
people are tiny and far away, so all numbers are low. We are working on both.

## What's in this repo

```
mwm3/                    the model
  model.py               body outline, body parts, clothes swap, removing the clothes signal
  inference.py           turns a list of person crops into an "ID vector"
  core.py                shared pieces (the DINO network, helper functions)
demo/
  run_demo.py            videos in, videos with person IDs out (command line)
  app.py                 the same as a web page
  pipeline.py            finding and following people, giving them IDs
  make_test_videos.py    builds test videos from the CCVID dataset
checkpoints/
  mwm3.pt                the fitted model (what to remove for each body part)
earlier/
  skeleton_world_model/  our first version (first report): recognising people by their skeleton movement
```

## Running it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
python demo/run_demo.py --videos video1.mp4 video2.mp4
```

or open the web page with `python demo/app.py` and click the link it prints.

The first run downloads the DINO network and a small person detector automatically. Results go into
`outputs/`: each video with a box and an ID on every person, a table of all people found, and
`id_gallery.jpg` (one row per ID, so you can check the matches by eye). Faces are blurred in the outputs.

Notes:
- The person detector (YOLO) only finds where people are. It plays no part in deciding who is who.
- `--threshold` changes how similar two people must be to get the same ID (default 0.54).

## Privacy

Body shape and appearance can identify people. Only use this on videos of people who agreed to it.
