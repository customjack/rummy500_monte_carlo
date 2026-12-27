"""Policies consume a View exclusively. Empty weights select uniformly."""

import numpy as np

from .native import Rules

STOCK, PICKUP, MELD, LAY, DISCARD = range(5)
NAMES = [
    "delta",
    "liability",
    "future",
    "outs",
    "connections",
    "exit",
    "exposure",
    "danger",
    "depth",
    "dead",
    "premium",
    "conceal",
    "reduction",
    "urgency",
    "bank",
    "lead",
]


def weights(**kwargs):
    if kwargs.keys() - set(NAMES):
        raise ValueError(kwargs.keys() - set(NAMES))
    return [kwargs.get(name, 0.0) for name in NAMES]


BASE = {
    "random": [],
    "greedy": weights(delta=1),
    "probability": weights(
        delta=1, future=0.65, outs=0.5, connections=0.25, dead=0.8, urgency=2
    ),
    "aggressive": weights(
        delta=0.85, future=0.6, depth=2, urgency=4, outs=0.4, bank=0.5
    ),
    "rush": weights(delta=0.4, reduction=6, exit=10, bank=0.2),
    "defensive": weights(delta=1, danger=2, exposure=1, urgency=1),
    "value": weights(delta=1, bank=1.4, premium=1, future=0.45),
    "conceal": weights(delta=0.8, conceal=4, exposure=0.5, exit=10, urgency=5),
    "adaptive": weights(
        delta=1,
        lead=0.5,
        urgency=3,
        danger=0.7,
        exit=4,
        depth=0.7,
        future=0.5,
        liability=0.3,
    ),
}


def rules(**options):
    r = Rules()
    for k, v in options.items():
        setattr(r, k, v)
    return r


def policy(spec):
    if callable(spec):
        return spec
    w = BASE[spec] if isinstance(spec, str) else list(spec)
    return lambda v, rng: v.choose(w, rng.getrandbits(64))


def explain(v, w):
    import pandas as pd

    contributions = np.array(v.features()) * w
    frame = pd.DataFrame(contributions, columns=NAMES)
    frame["total"] = contributions.sum(1)
    frame["action"] = v.legal()
    return frame
