"""Reproduce the worked decisions and test the saved report's pickup tree.

Run from the project root with the original six-generation results.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .agents import BASE, NAMES, policy
from .search import terminal
from .sim import cards, run, seeds


def collect(start, n, w):
    views = []

    def record(spec):
        bot = policy(spec)

        def act(v, rng):
            if len(v.legal()) > 1:
                views.append(v)
            return bot(v, rng)

        return act

    for seed in seeds("validation", n, start):
        run(seed, [record(w), record("adaptive")])
    return views


def compare(v, acts, worlds, seed, objective, own, opp=BASE["greedy"]):
    rng = random.Random(seed)
    vals = []
    for n in range(worlds):
        u = rng.getrandbits(60)
        row = []
        for a in acts:
            s = v.sample(u)
            s.step(a)
            row.append(terminal(s, v.p, [own, opp][:: 1 - 2 * v.p], u + 1, objective))
        vals.append(row)
    a = np.array(vals)
    diff = a[:, 0, None] - a
    scale = 50 if objective == "match" else 1
    return {
        "mean": ((a.mean(0) + (objective == "match")) * scale).tolist(),
        "se": (diff.std(0, ddof=1) * scale / np.sqrt(worlds)).tolist(),
    }


def branch(v, a):
    """The six distinct paths after merging sibling leaves with the same prediction."""
    return (
        (0 if v.n <= 17 else 1 if v.n <= 24 else 2)
        if v.count[v.p] <= 2
        else 3
        if v.total[v.p] - v.total[1 - v.p] <= 102
        else 4
        if a[2] <= 2
        else 5
    )


if __name__ == "__main__":
    w = json.loads(Path("results/weights.json").read_text())["optimized"]
    views = collect(10000, 4, w)
    if len(views) != 861 or views[417].pile != [12, 13, 51, 27, 24, 30, 36, 26, 8, 39]:
        raise RuntimeError(
            "This study uses the original report's positions and weights."
        )
    checks = []
    for i in [582, 290, 784, 301, 579, 206, 391, 50, 742, 631, 304, 417]:
        v = views[i]
        fs = np.array(v.features()) * w
        order = np.argsort(-fs.sum(1), kind="stable")
        acts = [v.legal()[j] for j in order]
        assert acts[0] == v.choose(w, 0)
        obj = dict(
            i=i,
            actions=acts,
            contributions=fs[order].tolist(),
            hand=cards(v.hand),
            pile=[cards(1 << x) for x in v.pile],
            opp=v.count[1 - v.p],
            known=cards(v.known[1 - v.p]),
            stock=v.n,
            board=[cards(m) for m, _ in v.board],
            total=v.total[:: 1 - 2 * v.p],
            score=v.score[:: 1 - 2 * v.p],
        )
        for objective in ["round", "match"]:
            obj[objective] = compare(v, acts, 1024, 890001 + i, objective, w)

        checks.append(obj)
    Path("results/spots.json").write_text(json.dumps(checks))
    seen = []
    for i, v in enumerate(collect(40000, 24, w)):
        if not v.draw or not v.n:
            continue
        acts = v.legal()
        est = compare(
            v, acts, 64, 920003 + i, "round", BASE["greedy"], BASE["adaptive"]
        )["mean"]
        for j, a in enumerate(acts[1:], 1):
            seen.append([i, branch(v, a), int(est[j] > est[0]), est[j] - est[0]])
    df = pd.DataFrame(seen, columns=["view", "branch", "yes", "diff"])
    print(
        df.groupby("branch").agg({"yes": ["sum", "size"], "diff": "mean"}),
        df["view"].nunique(),
    )
    df.to_csv("results/treecheck.csv", index=False)

    rows = []
    for i, v in enumerate(views):
        best = v.choose(w, 0)
        alt = {}
        for j, feature in enumerate(NAMES):
            reduced = w.copy()
            reduced[j] = 0
            a = v.choose(reduced, 0)
            if a != best:
                alt.setdefault(a, []).append(feature)
        if not alt:
            continue
        acts = [best, *alt.keys()]
        result = compare(v, acts, 128, 1080291 + i, "round", w)["mean"]
        for idx, (a, features) in enumerate(alt.items(), 1):
            for feature in features:
                rows.append(
                    (i, feature, acts[0][0], acts[idx][0], result[0] - result[idx])
                )
    df = pd.DataFrame(rows, columns=["state", "off", "choice", "alternative", "gain"])
    print(
        df.groupby(["off", "choice", "alternative"])
        .gain.agg(["size", "mean"])
        .query("size>=4")
    )
    df.to_csv("results/changes.csv", index=False)
