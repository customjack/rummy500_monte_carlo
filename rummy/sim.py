"""Detailed Python runner for arbitrary policies and replay. Native batch skips logging."""

import random
import time

from .agents import policy, rules
from .native import State


def seeds(split, n, start=0):
    # Reserve a block of 2048 consecutive round seeds per match.
    base = {"train": 0, "validation": 1 << 60, "test": 2 << 60}[split]
    if start < 0 or start + n >= 1 << 49:
        raise ValueError("seed range")
    return [base + 2048 * i for i in range(start, start + n)]


def run(seed, agents, r=None, log=None, one_round=False):
    r = r or rules()
    bots = list(map(policy, agents))
    rng = random.Random(seed)
    total = [0, 0]
    went, liability, depth, buys, seconds, decisions = ([0, 0] for _ in range(6))
    turns = empty = 0
    for rnd in range(2000):
        s = State(seed + rnd, r, rnd % 2, total)
        while not s.done:
            if s.turns > 5000:
                raise RuntimeError("nonterminating round")
            p = s.p
            v = s.view()
            start = time.perf_counter()
            a = bots[p](v, rng)
            seconds[p] += time.perf_counter() - start
            decisions[p] += 1
            if a[0] == 1:
                buys[p] += 1
                depth[p] += a[2]
            if log is not None:
                log.append(
                    dict(
                        seed=seed,
                        round=rnd,
                        step=len(v.history),
                        seat=p,
                        hand=v.hand,
                        known=v.known[1 - p],
                        pile=v.pile,
                        board=v.board,
                        stock=v.n,
                        opponent=v.count[1 - p],
                        lead=total[p] - total[1 - p],
                        scores=v.score,
                        total=total,
                        kind=a[0],
                        mask=a[1],
                        arg=a[2],
                        options=len(v.legal()),
                    )
                )
            s.step(a)
        if s.out == -1:
            empty += 1
        else:
            went[s.out] += 1
        turns += s.turns
        total = [x + y for x, y in zip(total, s.result())]
        for i in range(2):
            liability[i] += s.score[i] + (s.out == i) * r.bonus - s.result()[i]
        winner = r.winner(total)
        if one_round or winner >= 0:
            return (
                winner,
                total,
                rnd + 1,
                turns,
                empty,
                went,
                liability,
                depth,
                buys,
                seconds,
                decisions,
            )
    raise RuntimeError("match exceeded 2000 rounds")


def replay(rows, r=None):
    first = rows.iloc[0]
    s = State(
        int(first.seed) + int(first["round"]),
        r or rules(),
        int(first["round"]) % 2,
        list(first.total),
    )
    for row in rows.itertuples():
        if s.p != row.seat or s.view().hand != row.hand:
            raise ValueError("replay mismatch")
        s.step((row.kind, row.mask, row.arg))
    return s


def cards(mask):
    return " ".join(
        "A23456789TJQK"[c % 13] + "CDHS"[c // 13] for c in range(52) if mask >> c & 1
    )


def transcript(df, r=None):
    """Human-readable public record. The stock draw identity stays private."""
    for rnd, rows in df.groupby("round"):
        first = rows.iloc[0]
        yield f"Round {rnd + 1}   Scores {list(first.total)}   Upcard {cards(1 << int(first.pile[0]))}"
        for row in rows.itertuples():
            action = ["draw stock", "pick up", "meld", "lay off", "discard"][row.kind]
            detail = cards(row.mask)
            if row.kind == 1:
                detail = " ".join(cards(1 << int(c)) for c in row.pile[-row.arg :])
            if row.kind == 3:
                detail += f" on meld {row.arg % 16 + 1}"
            yield f"  P{row.seat + 1}  {action} {detail}".rstrip()
        state = replay(rows, r)
        yield f"Round points {state.result()}   Totals {[x + y for x, y in zip(state.total, state.result())]}\n"
