import random
import numpy as np
import pandas as pd
import pytest
from rummy.agents import BASE, explain, rules
from rummy.native import State, batch
from rummy.sim import seeds, run, replay
from rummy.evaluation import population, tournament
from rummy.search import compare, ISMCTS, Rollout
from rummy.optimize import evolve


def test_native_vs_logged(tmp_path):
    w = [BASE["greedy"], BASE["adaptive"]]
    for seed in seeds("test", 3):
        log = []
        python = run(seed, w, log=log)
        assert python[:9] == batch([seed], rules(), w, 1)[0][:9]
        pd.DataFrame(log).to_parquet(tmp_path / "history.parquet")
        for _, group in pd.read_parquet(tmp_path / "history.parquet").groupby("round"):
            assert replay(group).done


def test_view_and_search():
    s = State(9)
    s.step((0, 0, 0))
    v = s.view()
    assert v.history == [(0, (0, 0, 0))]
    a, b = v.sample(1), v.sample(2)
    assert a.audit() != b.audit()
    assert a.view().features() == b.view().features() == v.features()
    for w in list(BASE.values())[1:]:
        table = explain(v, w)
        assert table.action[table.total.idxmax()] == v.choose(w, 42)
    for bot in [Rollout(32), ISMCTS(12), Rollout(24, objective="match")]:
        assert bot(v, random.Random(0)) in v.legal()
    comparison = compare(v, 48)
    assert comparison.iloc[0].paired_se == 0 and comparison.n.sum() <= 48


def test_evaluation():
    pool = {k: BASE[k] for k in ["greedy", "adaptive", "rush"]}
    raw, summary = tournament(pool, 4)
    matrix, _, mix = population(summary)
    assert len(raw) == 24 and np.allclose(matrix + matrix.T, 1)
    assert np.isclose(sum(mix.values()), 1)
    history = evolve(pool, 1, 3, 1)
    assert len(history[0]["weights"]) == 16


def test_ppo():
    torch = pytest.importorskip("torch")
    from rummy.learn import train, encode, clone

    torch.set_num_threads(1)
    net, curve = train(1, 2, rules(target=50), rivals=(None,))
    assert np.isfinite(curve[0]["loss"])
    s = State(1)
    a = s.view()
    s.step((0, 0, 0))
    b = s.view()
    clone(net, [a, b], epochs=1)
    dist, _ = net([encode(a), encode(b)])
    assert dist.probs[0, len(a.legal()) :].sum() == 0
    assert net.bot()(a, random.Random(1)) in a.legal()
