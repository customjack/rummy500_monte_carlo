import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rummy import native as n
from rummy import reference as ref
from rummy.agents import BASE, rules


def test_melds():
    for xs, valid in [
        ([0, 1, 2], True),
        ([11, 12, 0], True),
        ([12, 0, 1], False),
        ([0, 13, 26, 39], True),
        ([0, 1, 15], False),
    ]:
        m = ref.mask(xs)
        assert (m in n.melds(m)) == valid
    assert len(n.melds(ref.mask([0, 1, 2, 13, 26]))) == 2
    assert n.points(1) == 15


def test_stock():
    for immediate in [True, False]:
        s = n.State(12, rules(hand=25, continue_empty=False, immediate_empty=immediate))
        s.step((0, 0, 0))
        assert s.done == immediate
        if not immediate:
            s.step(s.view().legal()[-1])
        assert s.done and s.n == 0 and s.out == -1 and max(s.result()) < 0


def test_match():
    assert rules().winner([500, 510]) == 1
    assert rules().winner([510, 510]) == -1
    assert rules(ties=True).winner([500, 500]) == 2
    seeds = [42, 234, 1203]
    args = seeds, rules(), [BASE["greedy"], BASE["random"]]
    assert [x[:9] for x in n.batch(*args, 1)] == [x[:9] for x in n.batch(*args, 3)]


@given(st.integers(0, 2**32), st.booleans(), st.booleans(), st.booleans())
@settings(max_examples=30, deadline=None)
def test_round(seed, final, both, force):
    r = rules(final_discard=final, both=both, force_top=force, bonus=10)
    s = n.State(seed, r)
    rng = random.Random(seed)
    score = [0, 0]
    while not s.done:
        v = s.view()
        assert not any(hasattr(v, k) for k in ["hands", "stock", "audit", "result"])
        hands, stock = s.audit()
        groups = hands + [ref.mask(stock), ref.mask(v.pile)] + v.played
        assert sum(x.bit_count() for x in groups) == 52 and sum(groups) == 2**52 - 1
        assert v.hand == hands[v.p]
        sample = v.sample(27)
        sh, ss = sample.audit()
        assert len(ss) == v.n and sh[v.p] == v.hand
        assert all(
            v.known[i] & sh[i] == v.known[i] and sh[i].bit_count() == v.count[i]
            for i in range(2)
        )
        choices = v.legal()
        assert (
            choices
            and len(choices) == len(set(choices))
            and set(choices) == ref.legal(v)
        )
        a = rng.choice(choices)
        score[v.p] += ref.gain(v, a)
        s.step(a)
        assert score == s.score
        expected = ref.cards(hands[v.p])
        if a[0] == 0:
            expected.add(stock.pop())
        elif a[0] == 1:
            expected.update(v.pile[-a[2] :])
        else:
            expected.difference_update(ref.cards(a[1]))
        hands[v.p] = ref.mask(expected)
        assert s.audit() == (hands, stock)
        if a[0] == 1:
            assert s.pile == v.pile[: -a[2]]
        if a[0] == 4:
            assert s.pile == v.pile + [a[1].bit_length() - 1]
        if s.out != -1 and final:
            assert a[0] == 4
    assert not s.view().legal()
    assert s.result() == [
        score[i] - ref.value(ref.cards(h)) + 10 * (s.out == i)
        for i, h in enumerate(s.audit()[0])
    ]
    replay = n.State(seed, r)
    for p, a in s.history:
        assert p == replay.p
        replay.step(a)
    assert replay.result() == s.result() and replay.audit() == s.audit()
    with pytest.raises(ValueError):
        s.step((0, 0, 0))


def test_house_rules():
    s = n.State(0)
    assert s.count == [7, 7] and s.n == 37 and len(s.pile) == 1
    assert s.rules.force_top and s.rules.final_discard
    # One stock card. Choose a discard that gives the next seat a legal play.
    r = rules(hand=25)
    for seed in range(100):
        s = n.State(seed, r)
        s.step((0, 0, 0))
        for a in s.view().legal():
            if a[0] != 4:
                continue
            t = n.State(seed, r)
            t.step((0, 0, 0))
            t.step(a)
            if t.done:
                continue
            assert t.n == 0 and t.p == 1 and all(x[0] == 1 for x in t.view().legal())
            pickup = t.view().legal()[0]
            t.step(pickup)
            assert t.must and all(
                x[0] in (2, 3) and x[1] & t.must for x in t.view().legal()
            )
            return
    pytest.fail("missing post-stock continuation")


def test_stuck_player_ends_round():
    for seed in range(100):
        s = n.State(seed)
        while not s.done:
            v = s.view()
            a = (0, 0, 0) if v.draw and v.n else v.legal()[-1]
            s.step(a)
        if s.out < 0:
            assert s.n == 0 and s.draw and s.history[-1][0] != s.p
            from types import SimpleNamespace

            probe = SimpleNamespace(
                **{
                    k: getattr(s.view(), k)
                    for k in ("draw", "n", "pile", "board", "p", "rules", "hand")
                },
                done=False,
            )
            assert not ref.legal(probe)
            return
    pytest.fail("missing exhaustion")


@pytest.mark.parametrize(
    "xs,score", [([0, 1, 2], 15), ([11, 12, 0], 35), ([0, 13, 26], 45)]
)
def test_ace_play(xs, score):
    m = ref.mask(xs)
    for seed in range(300):
        s = n.State(seed, rules(hand=25))
        s.step((0, 0, 0))
        if m & s.view().hand == m:
            s.step((2, m, 0))
            assert s.score == [score, 0]
            return
    pytest.fail("failed to find deal")


def test_continuing_layoff_across_seats():
    for seed in range(500):
        s = n.State(seed, rules(hand=25))
        s.step((0, 0, 0))
        own, other = s.audit()[0]
        m = ref.mask([1, 2, 3])
        if m & own != m or other & 1 == 0:
            continue
        s.step((2, m, 0))
        s.step(s.view().legal()[-1])
        if s.done:
            continue
        for pickup in s.view().legal():
            t = n.State(seed, rules(hand=25))
            for _, a in s.history:
                t.step(a)
            t.step(pickup)
            for a in t.view().legal():
                if a[0] != 2 or a[1] & 1:
                    continue
                t.step(a)
                before = t.score[1]
                t.step((3, 1, 0))
                assert (
                    t.board[0] == (m | 1, 0)
                    and t.score[1] == before + 5
                    and t.score[0] == 15
                )
                return
    pytest.fail("missing cross-seat layoff")
