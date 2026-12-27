import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import t

from .agents import rules
from .native import batch
from .sim import run, seeds


def paired(a, b, decks, r=None, threads=1):
    r = r or rules()
    rows = []
    for i, players in enumerate(((a, b), (b, a))):
        records = (
            [run(s, players, r) for s in decks]
            if any(map(callable, players))
            else batch(decks, r, players, threads)
        )
        for seed, (
            win,
            total,
            n,
            turns,
            empty,
            went,
            liability,
            depth,
            buys,
            secs,
            count,
        ) in zip(decks, records):
            rows.append(
                dict(
                    seed=seed,
                    seat=i,
                    win=float(win == i),
                    tie=float(win == 2),
                    points=float(win == i) + 0.5 * (win == 2),
                    margin=total[i] - total[1 - i],
                    rounds=n,
                    turns=turns,
                    empty=empty,
                    went=went[i],
                    liability=liability[i],
                    depth=depth[i],
                    buys=buys[i],
                    seconds=secs[i],
                    decisions=count[i],
                    other_went=went[1 - i],
                    other_liability=liability[1 - i],
                    other_depth=depth[1 - i],
                    other_buys=buys[1 - i],
                    other_seconds=secs[1 - i],
                    other_decisions=count[1 - i],
                )
            )
    return pd.DataFrame(rows)


def interval(xs):
    n = len(xs)
    if n < 2 or np.std(xs) == 0:
        radius = np.sqrt(np.log(40) / (2 * n))
    else:
        radius = t.ppf(0.975, n - 1) * np.std(xs, ddof=1) / np.sqrt(n)
    return max(0, xs.mean() - radius), min(1, xs.mean() + radius)


def summarize(df):
    lo, hi = interval(df.groupby("seed").win.mean())
    n = df.rounds.sum()
    return dict(
        matches=len(df),
        win=df.win.mean(),
        low=lo,
        high=hi,
        tie=df.tie.mean(),
        points=df.points.mean(),
        margin=df.margin.mean(),
        variance=df.margin.var(),
        round_margin=df.margin.sum() / n,
        rounds=df.rounds.mean(),
        turns=df.turns.sum() / n,
        out=df.went.sum() / n,
        exhaustion=df["empty"].sum() / n,
        liability=df.liability.sum() / n,
        depth=df.depth.sum() / max(1, df.buys.sum()),
        microseconds=1e6 * df.seconds.sum() / df.decisions.sum(),
    )


def tournament(pool, n=50, threads=1, r=None, split="test"):
    rows = []
    for a, b in itertools.combinations(pool, 2):
        rows.append(
            paired(pool[a], pool[b], seeds(split, n), r, threads).assign(
                agent=a, opponent=b
            )
        )
    df = pd.concat(rows, ignore_index=True)
    summaries = []
    for (a, b), g in df.groupby(["agent", "opponent"]):
        summaries.append(dict(agent=a, opponent=b, **summarize(g)))
        reverse = g.assign(
            win=1 - g.win - g.tie,
            points=1 - g.points,
            margin=-g.margin,
            **{key[6:]: g[key] for key in g if key.startswith("other_")},
        )
        summaries.append(dict(agent=b, opponent=a, **summarize(reverse)))
    return df, pd.DataFrame(summaries)


def population(summary):
    names = sorted(set(summary.agent) | set(summary.opponent))
    m = pd.DataFrame(0.5, index=names, columns=names)
    for row in summary.itertuples():
        m.loc[row.agent, row.opponent] = row.points
        m.loc[row.opponent, row.agent] = 1 - row.points
    cycles = [
        (a, b, c)
        for a, b, c in itertools.permutations(names, 3)
        if min(a, b, c) == a and min(m.loc[a, b], m.loc[b, c], m.loc[c, a]) > 0.5
    ]
    k = len(m)
    # Symmetric zero-sum game. Allow a small numerical slack.
    result = linprog(
        np.zeros(k),
        A_ub=0.5 - m.values.T,
        b_ub=np.full(k, 1e-8),
        A_eq=[np.ones(k)],
        b_eq=[1],
    )
    if not result.success:
        raise RuntimeError(result.message)
    return m, cycles, dict(zip(names, result.x))
