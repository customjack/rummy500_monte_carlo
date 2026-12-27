"""Paired counterfactuals and single-observer information-set search."""

import math
import random

import numpy as np

from .agents import BASE
from .native import State


def terminal(s, p, w, seed, objective):
    if objective not in ("round", "match"):
        raise ValueError(objective)
    first = s.history[0][0]
    for i in range(2000):
        delta = s.finish(w, seed + i)
        if objective == "round":
            return delta[p] - delta[1 - p]
        total = [x + y for x, y in zip(s.total, delta)]
        winner = s.rules.winner(total)
        if winner >= 0:
            return 0 if winner == 2 else 1 if winner == p else -1
        first = 1 - first
        s = State(seed + i + 1, s.rules, first, total)
    raise RuntimeError("match exceeded 2000 rounds")


def error(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else math.inf


class Rollout:
    def __init__(
        self,
        budget=64,
        objective="round",
        own="greedy",
        opponent="adaptive",
        adaptive=True,
    ):
        self.budget = budget
        self.objective = objective
        self.w = [BASE[x] if isinstance(x, str) else x for x in (own, opponent)]
        self.adaptive = adaptive

    def evaluate(self, v, rng):
        actions = v.legal()
        if self.budget < len(actions):
            raise ValueError(f"need at least {len(actions)} simulations")
        data = {a: [] for a in actions}
        live = actions
        left = self.budget
        while left >= len(live):
            seed = rng.getrandbits(60)
            for a in live:
                s = v.sample(seed)
                s.step(a)
                data[a].append(
                    terminal(s, v.p, self.w[:: 1 - 2 * v.p], seed + 1, self.objective)
                )
                left -= 1
            if self.adaptive and len(data[live[0]]) >= 5:
                best = max(live, key=lambda a: np.mean(data[a]))

                def plausible(a):
                    diff = np.subtract(data[best], data[a])
                    return diff.mean() <= 2.5 * error(diff)

                live = list(filter(plausible, live))
        return data

    def __call__(self, v, rng):
        if len(v.legal()) == 1:
            return v.legal()[0]
        data = self.evaluate(v, rng)
        return max(data, key=lambda a: np.mean(data[a]))


def compare(v, budget=512, seed=0, **options):
    import pandas as pd

    data = Rollout(budget, adaptive=False, **options).evaluate(v, random.Random(seed))
    base = next(iter(data.values()))
    return pd.DataFrame(
        [
            dict(
                action=a,
                n=len(xs),
                mean=np.mean(xs),
                se=error(xs),
                difference=np.mean(np.subtract(xs, base)),
                paired_se=error(np.subtract(xs, base)),
            )
            for a, xs in data.items()
        ]
    )


class ISMCTS(Rollout):
    """Tree decisions only at the observer's information sets. Fixed opponent."""

    def __init__(self, *args, exploration=1.4, widen=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.exploration = exploration
        self.widen = widen

    def __call__(self, v, rng):
        if len(v.legal()) == 1:
            return v.legal()[0]
        tree = {}
        p = v.p
        root = (v.hand, tuple(v.history))
        for _ in range(self.budget):
            s = v.sample(rng.getrandbits(60))
            path = []
            while not s.done:
                obs = s.view()
                if s.p != p:
                    s.step(obs.choose(self.w[1], rng.getrandbits(60)))
                    continue
                key = (obs.hand, tuple(obs.history))
                if key not in tree:
                    choices = obs.legal()
                    rng.shuffle(choices)
                    tree[key] = {a: [0, 0.0] for a in choices}
                node = tree[key]
                n = sum(x[0] for x in node.values())
                width = max(1, int(self.widen * math.sqrt(n + 1)))

                def ucb(a):
                    visits, value = node[a]
                    return (
                        value / visits
                        + self.exploration * math.sqrt(math.log(n + 1) / visits)
                        if visits
                        else math.inf
                    )

                a = max(list(node)[:width], key=ucb)
                path.append(node[a])
                s.step(a)
                if not node[a][0]:
                    break
            reward = terminal(
                s, p, self.w[:: 1 - 2 * p], rng.getrandbits(60), self.objective
            )
            for edge in path:
                edge[0] += 1
                edge[1] += reward / (100 if self.objective == "round" else 1)
        return max(tree[root], key=lambda a: tree[root][a][0])
