"""Masked action scorer and full-match PPO with batched parallel environments."""

import random
from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

from .agents import policy, rules
from .native import State, points
from .sim import seeds


def bits(m):
    return [(m >> i) & 1 for i in range(52)]


def encode(v, omit=()):
    p = v.p
    q = 1 - p
    pile = [0.0] * 52
    board = [0.0] * 52
    history = [0.0] * 52
    for i, c in enumerate(reversed(v.pile)):
        pile[c] = 1 / (i + 1)
    for i, (mask, owner) in enumerate(v.board):
        for c in range(52):
            if mask >> c & 1:
                board[c] = (i + 1) / 17 * (1 if owner == p else -1)
    for i, (actor, (k, m, _)) in enumerate(v.history):
        if k == 4:
            history[m.bit_length() - 1] = (
                (i + 1) / len(v.history) * (1 if actor == p else -1)
            )
    channels = dict(
        hand=bits(v.hand),
        known=bits(v.known[q]),
        own=bits(v.played[p]),
        other=bits(v.played[q]),
        board=board,
        pile=pile,
        history=history,
        required=bits(v.must),
    )
    state = []
    for key, row in channels.items():
        state.extend([0.0] * 52 if key in omit else row)
    state.extend(
        [
            v.n / 52,
            v.count[q] / 20,
            v.draw,
            v.score[p] / 200,
            v.score[q] / 200,
            v.total[p] / v.rules.target,
            v.total[q] / v.rules.target,
        ]
    )
    actions = v.legal()
    x = []
    for k, m, j in actions:
        target = v.board[j % 16][0] if k == 3 else 0
        x.append(bits(m) + bits(target) + [k == i for i in range(5)] + [j / 52])
    return torch.tensor(state, dtype=torch.float32), torch.tensor(
        x, dtype=torch.float32
    )


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(52 * 8 + 7, 96), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(96 + 110, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic = nn.Linear(96, 1)

    def forward(self, inputs):
        states, actions = zip(*inputs)
        z = self.encoder(torch.stack(states))
        x = pad_sequence(actions, batch_first=True)
        logits = self.actor(
            torch.cat([z[:, None].expand(-1, x.size(1), -1), x], -1)
        ).squeeze(-1)
        invalid = (
            torch.arange(x.size(1))[None, :]
            >= torch.tensor(list(map(len, actions)))[:, None]
        )
        return Categorical(logits=logits.masked_fill(invalid, -torch.inf)), self.critic(
            z
        ).flatten()

    @torch.no_grad()
    def __call_policy(self, v, rng, omit):
        dist, _ = self([encode(v, omit)])
        return rng.choices(v.legal(), weights=dist.probs[0].tolist())[0]

    def bot(self, omit=()):
        return lambda v, rng: self.__call_policy(v, rng, omit)


def clone(net, views, teacher="greedy", epochs=2, seed=0):
    bot = policy(teacher)
    rng = random.Random(seed)
    labels = torch.tensor([v.legal().index(bot(v, rng)) for v in views])
    inputs = list(map(encode, views))
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for _ in range(epochs):
        for i in range(0, len(inputs), 128):
            dist, _ = net(inputs[i : i + 128])
            loss = -dist.log_prob(labels[i : i + 128]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def collect(net, decks, r, rivals, rng, shaping):
    # A None opponent plays the current policy. Both seats supply examples.
    games = []
    for i, seed in enumerate(decks):
        rival = rng.choice(rivals)
        games.append(
            dict(
                seed=seed,
                rnd=0,
                state=State(seed, r),
                seat=i % 2,
                rival=None if rival is None else policy(rival),
                trace=[],
            )
        )
    data = []
    outcomes = []
    while games:
        ready = []
        for g in games:
            s = g["state"]
            if s.turns > 5000:
                raise RuntimeError("nonterminating round")
            v = s.view()
            if g["rival"] is None or v.p == g["seat"]:
                ready.append((g, v, encode(v)))
            else:
                s.step(g["rival"](v, rng))
        if ready:
            dist, _ = net([x for _, _, x in ready])
            idx = dist.sample()
            logs = dist.log_prob(idx)
            for (g, v, x), i, lp in zip(ready, idx.tolist(), logs.tolist()):
                p = v.p
                potential = (
                    v.total[p]
                    - v.total[1 - p]
                    + v.score[p]
                    - v.score[1 - p]
                    - points(v.hand)
                ) / r.target
                g["trace"].append((x, i, lp, p, potential))
                g["state"].step(v.legal()[i])
        for g in games.copy():
            s = g["state"]
            if not s.done:
                continue
            total = [x + y for x, y in zip(s.total, s.result())]
            winner = r.winner(total)
            if winner < 0:
                g["rnd"] += 1
                if g["rnd"] >= 2000:
                    raise RuntimeError("match exceeded 2000 rounds")
                g["state"] = State(g["seed"] + g["rnd"], r, g["rnd"] % 2, total)
            else:
                games.remove(g)
                outcomes.append(0.5 if winner == 2 else float(winner == g["seat"]))
                for x, i, lp, p, phi in g["trace"]:
                    # Undiscounted potential differences telescope to -phi.
                    reward = 0 if winner == 2 else 1 if winner == p else -1
                    data.append((x, i, lp, reward - shaping * phi))
    return data, outcomes


def train(
    updates=2,
    envs=4,
    r=None,
    seed=0,
    shaping=0.0,
    rivals=(None, "greedy", "adaptive"),
    net=None,
    archive=True,
    directory=None,
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    r = r or rules()
    if net is None:
        net = Network()
    pool = list(rivals)
    opt = torch.optim.Adam(net.parameters(), lr=0.0003)
    curve = []
    for step in range(updates):
        records, wins = collect(
            net, seeds("train", envs, step * envs), r, pool, rng, shaping
        )
        inputs, actions, old, returns = zip(*records)
        actions, old, returns = map(lambda x: torch.tensor(x), (actions, old, returns))
        with torch.no_grad():
            values = torch.cat(
                [net(inputs[i : i + 128])[1] for i in range(0, len(inputs), 128)]
            )
            advantage = returns - values
        for _ in range(3):
            for ids in torch.randperm(len(inputs)).split(128):
                dist, value = net([inputs[i] for i in ids.tolist()])
                ratio = (dist.log_prob(actions[ids]) - old[ids]).exp()
                adv = advantage[ids]
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.5 * (value - returns[ids]).square().mean()
                    - 0.01 * dist.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        curve.append(
            dict(
                update=step,
                examples=len(records),
                score=sum(wins) / envs,
                loss=loss.item(),
            )
        )
        if archive:
            pool.append(deepcopy(net).bot())
        if directory is not None:
            torch.save(net.state_dict(), directory / f"policy-{step}.pt")
    return net, curve


def compare_training(directory, updates=2, pairs=4, seed=0, r=None):
    """Small controlled comparisons using identical match seeds across variants."""
    import pandas as pd
    from .sim import run
    from .evaluation import paired, summarize
    from .agents import BASE

    torch.set_num_threads(1)
    r = r or rules()
    teacher = policy("adaptive")
    examples = []

    def record(v, rng):
        examples.append(v)
        return teacher(v, rng)

    for deck in seeds("train", 4, 100000):
        run(deck, [record, record], r)
    variants = {
        "population": {},
        "shaped": dict(shaping=0.25),
        "cloned": {},
        "heuristics": dict(rivals=("greedy", "adaptive"), archive=False),
        "self": dict(rivals=(None,), archive=False),
    }
    rows = []
    curves = []
    for name, kwargs in variants.items():
        torch.manual_seed(seed)
        net = Network()
        if name == "cloned":
            clone(net, examples, "adaptive")
        net, curve = train(updates, r=r, seed=seed, net=net, **kwargs)
        torch.save(net.state_dict(), directory / f"{name}.pt")
        curves.extend(dict(variant=name, **row) for row in curve)
        for opponent in ["greedy", "value"]:
            for omit in (
                [(), ("known",), ("history",), ("board",)]
                if name == "population"
                else [()]
            ):
                results = paired(net.bot(omit), BASE[opponent], seeds("test", pairs), r)
                rows.append(
                    dict(
                        variant=name,
                        omit=",".join(omit),
                        opponent=opponent,
                        **summarize(results),
                    )
                )
    pd.DataFrame(curves).to_csv(directory / "training-curves.csv", index=False)
    return pd.DataFrame(rows)
