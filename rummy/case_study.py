"""Revisit the selected pickup from the six-generation example report."""

import json
from pathlib import Path
import pandas as pd
from .sim import run, seeds
from .agents import policy
from .search import compare


def investigate(path, worlds=2048):
    weights = json.loads((path / "weights.json").read_text())["optimized"]
    matches = []

    def capture(spec):
        bot = policy(spec)

        def act(v, rng):
            if (
                v.hand == sum(1 << i for i in [6, 45, 48, 49])
                and v.draw
                and v.pile == [12, 13, 51, 27, 24, 30, 36, 26, 8, 39]
            ):
                matches.append(v)
            return bot(v, rng)

        return act

    for seed in seeds("validation", 4, 10000):
        run(seed, [capture(weights), capture("adaptive")])
    if len(matches) != 1:
        raise ValueError("expected the original report's weights and shuffle")
    v = matches[0]
    print("Seat", v.p, "scores", v.total, "known", v.known)
    rows = []
    for objective in ["round", "match"]:
        for own, opponent in [("greedy", "adaptive"), ("value", "greedy")]:
            df = compare(
                v,
                worlds * len(v.legal()),
                seed=749135,
                objective=objective,
                own=own,
                opponent=opponent,
            )
            rows.append(df.assign(objective=objective, own=own, opponent=opponent))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    path = Path("results")
    df = investigate(path)
    print(df.to_string(index=False))
    df.to_csv(path / "pickup-case.csv", index=False)
