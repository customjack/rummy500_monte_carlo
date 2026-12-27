# Rummy 500 strategy lab

**[Open the interactive report](Rummy-500-Report.html)** in a browser for a guided walkthrough of the first tournament. This offline snapshot includes all the data it needs. New simulation runs leave it unchanged.

The [move guide](Rummy-500-Report.html#moves) compares 12 selected hands under optimized continuation against greedy. The [pickup tree](Rummy-500-Report.html#tree) summarizes a different experiment under greedy continuation against adaptive. Run `python -m rummy.decision_study` with the original six-generation weights to reproduce `results/spots.json` (paired move estimates), `changes.csv` (one-factor interventions), and `treecheck.csv` (fresh pickup predictions). Action kinds use the IDs below. Cases in the same turn or match can be correlated. The script refreshes the underlying data, and the HTML is a standalone snapshot.

Run paired matches under the seven-card house rules, inspect an agent's reasons, and replay a decision across plausible hidden deals. Start with the [first experiment](FINDINGS.md), [payoff matrix](results/win-rate.png) and [sample match](results/replay.txt).

## Install and run

Use Python 3.10+ and a C++20 compiler. Tested on Linux with Python 3.12 and GCC 13. The editable install builds the pybind11 extension. Repeat it after changes to engine.cpp. The learn extra is optional outside neural experiments and the training benchmark.

```sh
python -m pip install -e '.[test,learn]'
python -m pytest -q
python -m rummy report --pairs 500 --updates 6 --worlds 32 --training --out results
```

The following commands run individual experiments. Use separate output directories to keep runs. Reusing a directory overwrites files with the same name.

```sh
python -m rummy bench --pairs 1000 --training --out results/speed
python -m rummy tournament --pairs 500 --threads 4 --out results/baselines
python -m rummy optimize --updates 6 --out results/fit
python -m rummy search --pairs 2 --updates 6 --out results/search
python -m rummy league --updates 2 --pairs 100 --out results/league
python -m rummy train --updates 2 --out results/ppo
python -m rummy compare-ppo --updates 2 --pairs 4 --out results/ppo-study
```

Each pair uses one deal sequence twice with reversed seats. Search and PPO experiments are much slower. Start with small samples to check runtime. The report uses 12 candidates per generation, six training deck pairs per sampled opponent and six validation pairs per opponent to select a checkpoint. Change these via `evolve` for serious optimization.

## House rules

Cards use IDs 0–51. Divide by 13 for suit (clubs, diamonds, hearts, spades) and take the remainder for rank (ace through king). Hands and melds are integer bitsets. T denotes ten.

* Deal seven to each seat and turn one card face up. Seat 0 opens the match and first play alternates each round. The stock is never reshuffled.
* Draw from stock or take any discard plus everything above it. Even a lone top discard must immediately enter a new meld or legal layoff. Cards above the chosen card can participate or stay in hand. The first play after pickup must contain the selected card.
* Make any number of sets of three or four, suited runs of at least three, or single-card extensions of either player's melds. Aces can be high or low without wrapping. Exposed melds stay intact. The player laying off earns those points. Meld and layoff choices may interleave.
* Keep a card for the mandatory discard. Discarding the last card ends the round. Going out earns no bonus. With empty stock, play continues through legal pickups until the current player cannot complete a turn. No passing.
* Played 2–9 score 5, ten through king 10, ace 15 or 5 when low. Deduct the same values for cards left, always deducting 15 for an ace. Negative totals persist. Both scores update before checking 500. Highest wins, another round on a tie.

Use `r = rules(hand=7, target=500)` and pass `r` to the simulation, tournament and training functions. All CLI commands use the house defaults.

| Setting | Default | Meaning |
|---|---|---|
| hand, target, bonus | 7, 500, 0 | Deal size, match threshold, going-out bonus |
| force_top, force_deep | True, True | Require immediate use at depth one or deeper |
| force_empty | True | Also enforce top use on empty stock if force_top is disabled |
| return_top | False | Permit immediate rediscard of a freely taken top card when True |
| both, final_discard | True, True | Allow opponent layoffs and require final discard |
| continue_empty | True | If False, finish the last stock turn and stop |
| immediate_empty | False | If True, stop on last stock draw, overriding continue_empty |
| ties | False | If True, equal qualifying scores draw the match |

Configurations allowing unlimited free pickups may cycle. Guards raise after 5,000 turns or 2,000 rounds. Extremely long matches also hit this guard. Weighted policies favor stock after prolonged free exchanges. The default rules require progress with every pickup.

## Inspect a decision

```python
import json
from pathlib import Path
import pandas as pd
from rummy.agents import explain, rules
from rummy.search import compare
from rummy.sim import replay

log = pd.read_parquet("results/replay.parquet")
group = log[log["round"] == 0]
# Reconstruct the position immediately before the first discard.
state = replay(group.iloc[:1], rules())
v = state.view()
w = json.loads(Path("results/weights.json").read_text())["optimized"]
print(explain(v, w).sort_values("total", ascending=False))
print(compare(v, budget=512, objective="round", seed=13))
print(compare(v, budget=512, objective="match", seed=13))
```

Actions are (kind, mask, argument). Kinds 0–4 mean stock, pickup, meld, layoff and discard. Pickup argument is depth from the top. Layoff argument is the zero-based meld index, plus 16 to choose low when adding an ace to 2–K. A full suited meld uses argument 0 for low or 1 for high. A stock draw has mask zero in public history. Piles are ordered bottom to top.

`compare` shares sampled deals across alternatives. It estimates round point margin or match utility (+1 win, 0 tie, −1 loss). Under the house rules, win probability is (1 + mean utility) / 2. Differences and paired standard errors use the first legal action as reference. A rollout needs at least one simulation per action, and two for a finite standard error. The budget is an upper bound. Complete paired batches can leave a remainder. The live rollout agent can prune using paired differences. Use the unpruned estimates for analysis.

## Extend the population

```python
from rummy.agents import BASE
from rummy.evaluation import tournament, population
from rummy.optimize import evolve
from rummy.search import ISMCTS

history = evolve({"target": BASE["aggressive"]}, generations=3)
response = max(history, key=lambda h: h["validation"])["weights"]
pool = {"counter": response, "target": BASE["aggressive"], "tree": ISMCTS(64)}
raw, summary = tournament(pool, n=2)
matrix, cycles, mixture = population(summary)
```

Agents are 16 weights in `agents.NAMES` order, an empty vector for uniform random play, or a callable receiving only a View and policy RNG. Use `Network.bot()` to include a PyTorch checkpoint. Supply any such rivals to `learn.train`, with None for current self-play. The optional archive adds frozen checkpoints. `learn.clone` accepts teacher callables including search policies. `optimize.league` retains earlier strategies and fits approximate responses to samples from the empirical equilibrium.

## Implementation and limits

* **Engine** — engine.cpp precomputes sets, runs, extensions, scoring, and three-card connections. Native batch releases the GIL, distributes independent matches over threads and omits event logs. It keeps ordered vectors for stock and discards and updates hands, ownership, knowledge and scores incrementally. The Python runner copies observations for custom agents and logging. The independent set-based oracle in reference.py checks legal moves and points. Property tests check transitions and conservation. Replays use the same shuffle implementation and build environment. C++ standard library shuffle sequences can vary across platforms. The native and Python random policies use different RNG streams.
* **Privacy** — View exposes hand, public board and history, stock count, scores, revealed ownership and hand sizes. Only the simulator and offline tests use State.audit. Replay files include private cards and seeds, so keep them out of agent inputs. Agents run as trusted in-process code. Sampling uniformly assigns unseen cards to the unknown opponent slots and stock. It ignores evidence from declined pickups and opponent preferences.
* **Heuristics** — all nine baselines use the same action interface. Weighted agents score immediate changes, hand costs, remaining opportunities, danger, exposure, pickup depth, concealment, urgency and related features. Future values use scaled counts of overlapping triples and remaining time. These are proxies, not calibrated probabilities. A stock draw has an estimated eight-point cost. Pickup scoring anticipates the best single required play. The reduction feature estimates the fewest cards left after that play. The adaptive policy uses score, proximity, pickup frequency and hand pressure. Feature contributions can be inspected with explain.
* **Search** — search.py implements paired rollouts and single-observer ISMCTS with UCB and progressive widening. Tree keys contain only observer hand and public action history within one decision. A fixed opponent acts from its own observation. Uniform samples, a fixed continuation policy and sparse private-hand branches can bias estimates. Sharing observable decisions reduces strategy fusion. There is no persistent tree or learned opponent belief model. Equal simulation counts do not imply equal wall time.
* **Learning** — learn.py batches legal candidates across active matches, masks padding and runs CPU PPO with undiscounted terminal returns. The network uses suit-major card channels, meld identity, discard order, last discard times, score and phase. History is compressed. Optional shaping uses the telescoping potential difference to a zero terminal potential. compare-ppo tests scratch population training, shaping, cloning, heuristics only, pure self-play and inference-time observation ablations. The archive is sampled uniformly. Recurrent models, explicit suit augmentation, prioritized sampling and long-run convergence studies remain open.
* **Analysis** — summary.csv has both perspectives. Match margin variance uses individual matches. Round margin is pooled over rounds. Depth is conditional on pickups. The intervals use a Student t approximation on independent seed-pair averages, with a bounded Hoeffding fallback for zero variance or a single pair. They are pointwise, with no multiple-testing correction. The payoff matrix assigns half a point to ties and sets the diagonal to 0.5 by symmetry. The linear program solves the finite empirical game. Cycles use raw estimates. Validate apparent edges on fresh seeds before making claims.
* **Outputs** — matches.parquet contains one row per match. replay.parquet logs one full match. actions.parquet holds alternatives, covariates and paired values from four validation matches. The pickup tree fits the sign of estimated pickup advantage over stock on those observations. It is an exploratory in-sample surrogate. ablation.csv removes one weight at a time against greedy. Results depend on the continuation policies and observations sampled. Training, validation and test match seeds occupy disjoint ranges. Reserve fresh test offsets via sim.seeds and evaluation.paired when adapting policies to published results.

## Publishing

See [PUBLISHING.md](PUBLISHING.md) for repository setup and optional GitHub Pages deployment.
