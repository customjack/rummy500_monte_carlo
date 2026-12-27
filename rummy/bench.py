import random
import time

import pandas as pd

from .agents import BASE, rules
from .native import batch, benchmark
from .sim import seeds


def measure(n=200, threads=(1, 2, 4, 8), training=False):
    detect, legal, step, _ = benchmark(n * 500)
    rows = []
    decks = seeds("validation", n)
    for workers in threads:
        start = time.perf_counter()
        results = batch(decks, rules(), [BASE["greedy"], BASE["adaptive"]], workers)
        elapsed = time.perf_counter() - start
        rows.append(
            dict(
                threads=workers,
                matches=n / elapsed,
                rounds=sum(x[2] for x in results) / elapsed,
                decisions=sum(sum(x[-1]) for x in results) / elapsed,
            )
        )
    df = pd.DataFrame(rows)
    df.loc[0, ["meld_checks", "legal", "step"]] = detect, legal, step
    if training:
        from .learn import Network, collect, torch

        torch.set_num_threads(1)
        torch.manual_seed(0)
        net = Network()
        start = time.perf_counter()
        data, _ = collect(net, seeds("train", 8), rules(), [None], random.Random(0), 0)
        df.loc[0, "training_examples"] = len(data) / (time.perf_counter() - start)
    return df
