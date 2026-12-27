"""Slow, set-based rules oracle for differential testing."""

from itertools import combinations


def cards(m):
    return {i for i in range(52) if m >> i & 1}


def mask(xs):
    return sum(1 << i for i in xs)


def value(xs):
    return sum(15 if i % 13 == 0 else 5 if i % 13 < 9 else 10 for i in xs)


def valid(xs):
    if len(xs) < 3:
        return False
    ranks = {i % 13 for i in xs}
    if len(ranks) == 1:
        return True
    if len({i // 13 for i in xs}) != 1:
        return False
    return any(
        max(r) - min(r) + 1 == len(xs) for r in [ranks, {i or 13 for i in ranks}]
    )


def plays(v, h):
    for r in range(13):
        for size in (3, 4):
            for xs in combinations(sorted(h & set(range(r, 52, 13))), size):
                yield 2, mask(xs), 0
    for s in range(0, 52, 13):
        order = list(range(s, s + 13)) + [s]
        for start in range(12):
            for end in range(start + 3, min(start + 13, 14) + 1):
                part = set(order[start:end])
                if not part <= h:
                    break
                yield 2, mask(part), int(len(part) == 13 and start == 1)
    for j, (m, owner) in enumerate(v.board):
        if owner != v.p and not v.rules.both:
            continue
        for i in h:
            if valid(cards(m) | {i}):
                yield 3, 1 << i, j
                if m.bit_count() == 12 and i % 13 == 0:
                    yield 3, 1 << i, j + 16


def legal(v):
    if v.done:
        return set()
    hand = cards(v.hand)

    def allowed(h, required, blocked):
        for a in plays(v, h):
            rest = h - cards(a[1])
            if required and not required & a[1]:
                continue
            if not rest and v.rules.final_discard:
                continue
            if blocked and mask(rest) == blocked:
                continue
            yield a

    if not v.draw:
        acts = set(allowed(hand, v.must, v.blocked))
        if not v.must:
            acts.update((4, 1 << i, 0) for i in hand if 1 << i != v.blocked)
        return acts
    acts = {(0, 0, 0)} if v.n else set()
    for d, i in enumerate(reversed(v.pile), 1):
        pile = set(v.pile[-d:])
        force = (
            (v.rules.force_top or (not v.n and v.rules.force_empty))
            if d == 1
            else v.rules.force_deep
        )
        if not force or any(allowed(hand | pile, 1 << i, 0)):
            acts.add((1, mask(pile), d))
    return acts


def gain(v, a):
    k, m, j = a
    if k not in (2, 3):
        return 0
    xs = cards(m)
    ranks = {i % 13 for i in xs}
    if k == 3:
        ranks.update(i % 13 for i in cards(v.board[j % 16][0]))
    low = (
        any(i % 13 == 0 for i in xs)
        and 1 in ranks
        and (12 not in ranks or (j >= 16 if k == 3 else j == 0))
    )
    return value(xs) - 10 * low
