"""Checks that the trained model loads and gives the same numbers as during training.

    python scripts/check_install.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reid import ReID  # noqa: E402


def main(checkpoint_dir="checkpoints"):
    reid = ReID(checkpoint_dir)
    g = np.load(os.path.join(checkpoint_dir, "golden.npz"))
    expected, pids = g["embeddings"], g["pids"]
    got = np.stack([reid.embed(g[f"kp_{i}"]) for i in range(len(expected))])
    err = float(np.abs(got - expected).max())
    print(f"model on {reid.device}, max difference from the saved results: {err:.2e}")

    print("\ndistances between the test tracks (same number = same person):")
    print("        " + " ".join(f"{p:>6s}" for p in pids))
    for i, p in enumerate(pids):
        print(f"{p:>6s}  " + " ".join(f"{reid.distance(got[i], got[j]):6.3f}" for j in range(len(pids))))
    right = sum(reid.same_person(got[i], got[j]) == (pids[i] == pids[j])
                for i in range(len(pids)) for j in range(i + 1, len(pids)))
    total = len(pids) * (len(pids) - 1) // 2
    print(f"\nsame/different decisions correct on {right} of {total} pairs (threshold {reid.threshold:.3f})")

    if err < 1e-3:
        print("\nPASS: the setup matches training.")
    else:
        print("\nFAIL: numbers do not match training. Check that the checkpoint files are the right ones.")
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
