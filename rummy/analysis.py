"""Decision studies with paired hidden worlds. No simulator secrets in the covariates."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from .agents import BASE, DISCARD, LAY, MELD, NAMES, PICKUP
from .evaluation import paired, summarize
from .native import melds, points
from .search import compare
from .sim import seeds

ACES = sum(1 << i for i in range(0, 52, 13))


def study(views, worlds=16, objective="round", seed=0, **kwargs):
    rows = []
    for i, v in enumerate(views):
        actions = v.legal()
        if len(actions) < 2:
            continue
        estimated = compare(
            v, worlds * len(actions), seed + i, objective=objective, **kwargs
        )
        completed = melds(v.hand)
        for a, x, f in zip(actions, estimated.itertuples(), v.features()):
            k, m, j = a
            held = v.hand if k == 0 else v.hand | m if k == 1 else v.hand & ~m
            rows.append(
                dict(
                    state=i,
                    seat=v.p,
                    stock=v.n,
                    opponent=v.count[1 - v.p],
                    hand=v.hand.bit_count(),
                    hand_mask=v.hand,
                    known=v.known[1 - v.p],
                    pile=v.pile,
                    board=v.board,
                    turn=v.turns,
                    totals=v.total,
                    scores=v.score,
                    liability=points(v.hand),
                    lead=v.total[v.p] - v.total[1 - v.p],
                    distance=v.rules.target - max(v.total),
                    kind=k,
                    mask=m,
                    arg=j,
                    depth=j if k == PICKUP else 0,
                    retains_ace=bool(held & ACES),
                    unmatched_ace=bool(v.hand & ACES)
                    and not any(b & ACES for b in completed),
                    set_meld=k == MELD
                    and len({c % 13 for c in range(52) if m >> c & 1}) == 1,
                    hides=k == DISCARD and bool(melds(held)),
                    goes_out=(k == DISCARD and not held)
                    or (k in (MELD, LAY) and held.bit_count() == 1),
                    value=x.mean,
                    se=x.se,
                    difference=x.difference,
                    paired_se=x.paired_se,
                    worlds=worlds,
                    **{f"f_{name}": val for name, val in zip(NAMES, f)},
                )
            )
    return pd.DataFrame(rows)


def boundary(data):
    subset = data.query("kind == 1 and stock > 0")
    cols = [
        "depth",
        "stock",
        "opponent",
        "hand",
        "liability",
        "distance",
        "lead",
        "f_outs",
        "f_delta",
    ]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0)
    tree.fit(subset[cols], subset.difference > 0)
    return tree, export_text(tree, feature_names=cols)


def ablate(w, opponent="greedy", n=20, threads=1, r=None):
    decks = seeds("validation", n)
    rival = BASE[opponent] if isinstance(opponent, str) else opponent
    baseline = paired(w, rival, decks, r, threads)
    rows = []
    for j, name in enumerate(NAMES):
        if not w[j]:
            continue
        alt = list(w)
        alt[j] = 0
        df = paired(alt, rival, decks, r, threads)
        effect = (baseline.points - df.points).groupby(df.seed).mean()
        rows.append(
            dict(feature=name, effect=effect.mean(), se=effect.sem(), **summarize(df))
        )
    return pd.DataFrame(rows)
