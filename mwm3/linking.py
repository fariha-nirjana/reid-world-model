"""Order-free naming of people across videos (the demo's 'safe' rule, demo/pipeline.py).

Input: a distance matrix between tracks, the video of each track, and a canonical id per track (independent of the
upload order). Rule:
  1. a 'candidate link' is a pair of tracks from two different videos that are each other's closest track between
     those two videos (mutual nearest) AND closer than t_hi;
  2. tracks are grouped by complete linkage over candidate links only: two groups merge only if EVERY cross pair is a
     candidate link and no video appears twice in the merged group; the closest groups merge first (ties: smallest
     canonical id), until nothing can merge;
  3. 'possible match' = a mutual-nearest cross-video pair in different groups closer than t_lo (shown, never merged).
The result does not depend on the order of the videos or tracks."""
import numpy as np


def mutual_nn(D, vid):
    n = len(vid); ok = np.zeros((n, n), bool)
    for a in sorted(set(vid.tolist())):
        for b in sorted(set(vid.tolist())):
            if a >= b:
                continue
            ia, ib = np.where(vid == a)[0], np.where(vid == b)[0]; sub = D[np.ix_(ia, ib)]
            for x, i in enumerate(ia):
                y = int(np.argmin(sub[x])); j = ib[y]
                if ia[int(np.argmin(sub[:, y]))] == i:
                    ok[i, j] = ok[j, i] = True
    return ok


def link(D, vid, t_hi, t_lo, cid, nn=None):
    """-> (group label per track, list of 'possible match' pairs (i, j))."""
    vid = np.asarray(vid); cid = np.asarray(cid); n = len(vid)
    nn = mutual_nn(D, vid) if nn is None else nn
    edge = nn & (D <= t_hi); groups = [[i] for i in range(n)]
    while True:
        best = None
        for x in range(len(groups)):
            for y in range(x + 1, len(groups)):
                A, B = groups[x], groups[y]
                if set(vid[A].tolist()) & set(vid[B].tolist()) or not edge[np.ix_(A, B)].all():
                    continue
                key = (float(D[np.ix_(A, B)].max()), int(min(cid[A + B])))
                if best is None or key < best[0]:
                    best = (key, x, y)
        if best is None:
            break
        _, x, y = best; groups[x] = groups[x] + groups[y]; del groups[y]
    lab = np.zeros(n, int)
    for k, g in enumerate(sorted(groups, key=lambda g: int(min(cid[g])))):
        lab[g] = k
    poss = [(i, j) for i in range(n) for j in range(i + 1, n) if vid[i] != vid[j] and lab[i] != lab[j] and nn[i, j] and D[i, j] <= t_lo]
    return lab, poss


def as_norm_distance(X, cohort, k=50):
    """adaptive symmetric score normalisation against a FIXED cohort; returns a distance (= minus the normalised score)."""
    S = X @ X.T; top = -np.sort(-(X @ cohort.T), 1)[:, :k]; mu, sd = top.mean(1), top.std(1) + 1e-6
    return -0.5 * ((S - mu[:, None]) / sd[:, None] + (S - mu[None]) / sd[None])
