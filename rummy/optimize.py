import numpy as np

from .agents import BASE
from .evaluation import paired
from .sim import seeds


def evolve(pool=None, generations=5, size=12, n=6, threads=4, seed=0, r=None):
    """Diagonal cross-entropy method. Supply one opponent for a best response."""
    rng = np.random.default_rng(seed)
    mean = np.array(BASE["adaptive"])
    scale = np.ones(len(mean))
    history = []
    rivals = list((pool or BASE).values())
    if size < 2 or not n:
        raise ValueError("need >=2 candidates and >=1 seed")

    def fitness(w, decks, opponents):
        return np.mean(
            [paired(w, b, decks, r, threads).points.mean() for b in opponents]
        )

    for g in range(generations):
        candidates = rng.normal(mean, scale, (size, len(mean)))
        candidates[0] = mean
        sample = [
            rivals[i]
            for i in rng.choice(len(rivals), min(3, len(rivals)), replace=False)
        ]
        scores = [fitness(w, seeds("train", n, g * n), sample) for w in candidates]
        elite = candidates[np.argsort(scores)[-max(2, size // 4) :]]
        mean = elite.mean(0)
        scale = 0.1 + 0.9 * elite.std(0)
        best = candidates[np.argmax(scores)]
        history.append(
            dict(
                generation=g,
                fitness=max(scores),
                validation=fitness(best, seeds("validation", n), rivals),
                weights=best.tolist(),
                candidates=candidates.tolist(),
                scores=scores,
            )
        )
    return history


def league(pool=None, iterations=2, n=12, generations=3, threads=4, seed=0, r=None):
    """Approximate PSRO. Sample an empirical mixture, archive each response."""
    from .evaluation import population, tournament

    agents = dict(pool or BASE)
    rng = np.random.default_rng(seed)
    archive = []
    for i in range(iterations):
        _, summary = tournament(agents, n, threads, r, split="validation")
        _, cycles, mix = population(summary)
        names = list(mix)
        sample = rng.choice(
            names, 12, p=np.array(list(mix.values())) / sum(mix.values())
        )
        rivals = {j: agents[name] for j, name in enumerate(sample)}
        history = evolve(rivals, generations, n=n, threads=threads, seed=seed + i, r=r)
        best = max(history, key=lambda x: x["validation"])
        name = f"response-{i}"
        agents[name] = best["weights"]
        archive.append(dict(mixture=mix, cycles=cycles, response=name, history=history))
    return agents, archive
