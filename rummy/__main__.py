"""Run from the project root with python -m rummy."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .agents import BASE, policy
from .bench import measure
from .evaluation import population, tournament
from .optimize import evolve
from .sim import transcript, run, seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=[
            "report",
            "bench",
            "train",
            "tournament",
            "optimize",
            "search",
            "league",
            "compare-ppo",
        ],
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    path = args.out
    path.mkdir(exist_ok=True, parents=True)
    task = args.task

    def save(name, data):
        (path / f"{name}.json").write_text(json.dumps(data, indent=2))

    save(f"{task}-config", {**vars(args), "out": str(path)})
    if task == "compare-ppo":
        from .learn import compare_training

        frame = compare_training(path, args.updates, args.pairs)
        frame.to_csv(path / "comparison.csv", index=False)
        print(frame)
        return
    if task == "train":
        from .learn import torch, train

        torch.set_num_threads(1)
        _, curve = train(args.updates, directory=path)
        save("training", curve)
        print(pd.DataFrame(curve))
        return
    if task in ("report", "bench"):
        bench = measure(max(200, args.pairs), training=args.training)
        bench.to_csv(path / "bench.csv", index=False)
        print(bench.to_string(index=False))
        if task == "bench":
            return
    pool = BASE.copy()
    if task in ("report", "optimize", "search"):
        history = evolve(generations=args.updates, threads=args.threads)
        save("evolution", history)
        pool["optimized"] = max(history, key=lambda x: x["validation"])["weights"]
        save("weights", pool)
        if task == "optimize":
            return
    if task == "league":
        from .optimize import league

        pool, archive = league(iterations=args.updates, threads=args.threads)
        save("league", archive)
        save("weights", pool)
    if task == "search":
        from .search import ISMCTS, Rollout

        pool = {
            "optimized": pool["optimized"],
            "greedy": BASE["greedy"],
            "rollout64": Rollout(64),
            "rollout128": Rollout(128),
            "tree64": ISMCTS(64),
        }
    matches, summary = tournament(pool, args.pairs, args.threads)
    matrix, cycles, mix = population(summary)
    matches.to_parquet(path / "matches.parquet")
    summary.to_csv(path / "summary.csv", index=False)
    matrix.to_csv(path / "payoff.csv")
    save("population", dict(cycles=cycles, mixture=mix))
    print(matrix.round(2))
    if task != "report":
        return
    from .analysis import ablate, boundary, study
    from .plots import render

    ablation = ablate(pool["optimized"], n=max(20, args.pairs), threads=args.threads)
    ablation.to_csv(path / "ablation.csv", index=False)
    views = []
    log = []

    def record(bot):
        def act(v, rng):
            if len(v.legal()) > 1:
                views.append(v)
            return bot(v, rng)

        return act

    bots = list(map(record, map(policy, (pool["optimized"], "adaptive"))))
    for i, seed in enumerate(seeds("validation", 4, 10000)):
        run(seed, bots, log=log if i == 0 else None)
    pd.DataFrame(log).to_parquet(path / "replay.parquet")
    (path / "replay.txt").write_text(
        "\n".join(transcript(pd.read_parquet(path / "replay.parquet")))
    )
    data = study(views, args.worlds)
    data.to_parquet(path / "actions.parquet")
    tree, description = boundary(data)
    (path / "pickup-tree.txt").write_text(description)
    render(path, matrix, matches, history, data, tree, ablation, bench)


if __name__ == "__main__":
    main()
