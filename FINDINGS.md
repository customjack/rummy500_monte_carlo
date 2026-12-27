# First experiment under the seven-card rules

**Going out often can coexist with losing most matches.** Against greedy, rush went out in 63.3% of rounds and averaged just 4.34 points left in hand. Yet it lost 33.1 points per round on average and won 6.4% of matches (95% interval 4.9–7.9%). Rush's particular mix of shallow pickups and early exits is worth examining. This comparison alone cannot separate those choices.

## Paired tournament

The [full table](results/summary.csv) covers 45,000 matches. Each of 45 matchups used 500 independent deck seeds played from both seats. The weighted policy chosen on validation seeds beat every other policy in this field. Its toughest opponent was the high-value strategy. Search and neural policies were evaluated separately.

| Opponent | Optimized win rate | Approximate 95% interval |
|---|---:|---:|
| High value | 66.3% | 63.7–68.9% |
| Meld probability | 68.3% | 65.6–71.0% |
| Adaptive | 70.7% | 68.0–73.4% |
| Aggressive | 72.5% | 70.0–75.0% |
| Greedy | 90.8% | 89.1–92.5% |

![Match points for each ordered matchup](results/win-rate.png)

The [finite-game mixture](results/population.json) puts all weight on the optimized policy. No three-way cycle appeared among these point estimates. New opponents or new draws could change the result. The [separate response league](results/league/summary.csv) trained two successive responses, with the second winning 65.5% of 200 games against the first. That league started from the handwritten field and did not include the main optimized policy.

### What mattered against greedy?

Removing the discard-danger term from the optimized policy lowered the validation win rate from 91.7% to 83.0% on the same 500 paired seeds. The estimated loss was 8.7 percentage points with paired standard error 1.18 points. Removing immediate score improvement cost 6.4 percentage points. These are one-weight interventions with the other weights held fixed. They do not measure what retraining could recover. See [all ablations](results/ablation.csv).

## When nine cards beat drawing one

The [decision scan](results/actions.parquet) covered 4,452 alternatives across 861 observations in four validation matches. State 417 stood out in the scan. Seat 1 led 425–295, had 20 points down against 15 and held 7♣ 7♠ 10♠ J♠. Its opponent had four cards. There were 28 stock cards left.

The alternative to stock was to take A♦ K♠ 2♥ Q♦ 5♥ J♥ A♥ 9♣ A♠, listed deepest first. The three aces immediately score 45 points. Drawing stock would leave those aces available to the opponent. I repeated the comparison on 2,048 fresh uniform determinizations per action, sharing the sampled deals across alternatives.

| Continuation policies, own vs opponent | Round margin change from pickup | Match win chance with stock | Match win chance with pickup |
|---|---:|---:|---:|
| Greedy vs adaptive | +111.0 ± 1.8 | 79.1% | 99.0% |
| High value vs greedy | +79.9 ± 2.0 | 94.3% | 99.6% |

Uncertainty shown is one paired standard error. Both models favored taking the pile. Their estimated benefits differed substantially. This deliberately selected example supports a decision in one position under the stated continuation models. It gives no general threshold for taking nine cards. Run `python -m rummy.case_study` after the documented report command to regenerate [the estimates](results/pickup-case.csv).

## Cost and evidence

The [local benchmark](results/bench.csv) measured roughly 2,812 complete greedy vs adaptive matches per second on one thread and 19,499 on eight. Batched CPU self-play collected about 4,975 training decisions per second before optimization. Kernel rates include timer overhead. These are single-run measurements.

In the [search pilot](results/search/summary.csv), weighted decisions averaged about 2 µs in the Python runner, 64-simulation rollouts 1.65 ms, 128-simulation rollouts 3.57 ms and 64-iteration tree search 2.09 ms. Four matches per pairing are insufficient for ranking search policies. The [five PPO variants](results/ppo-study/comparison.csv) each received only two updates and eight evaluation matches per opponent. Their checkpoints demonstrate the pipeline. No claim of learned superiority, convergence or global optimality follows.

[Installation and methods](README.md) · [Public replay](results/replay.txt) · [Pickup decision tree](results/pickup-boundary.png) · [Parameter distributions](results/weights.png) · [Counterstrategies](results/counterstrategies.png)
