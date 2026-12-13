# Data dictionary

[Study results](../report/README.md) · [Reproduction and checks](verification.md) · [Trial data](data/) · [Figures](figures/) · [Run metadata](metadata/)

The default results use `config.json`, seed 2018, and 300 independent trials per bandit experiment. Environment and software details are recorded in each `metadata/*_metadata.json`. Run `python -m experiments.run_all` from the repository root to regenerate simulations; run `python -m tools.build_report` to regenerate the paired contrasts and documentation tables.

| File | One row represents | Important columns |
| --- | --- | --- |
| `data/*_curves.csv` | A policy, round, and metric aggregated over trials | `mean`, `se`, `ci_low`, `ci_high`, `trials` |
| `data/*_trials.csv` | A trial and policy at a checkpoint | `reward`, `pseudo_regret`, `optimal_fraction`, `recent_optimal_fraction` |
| `data/*_counts.csv` | An arm, trial, and policy at the final horizon | `pulls`, true arm `mean` |
| `data/hoeffding.csv` | A mean, sample size, and deviation threshold | Event count, estimate, Wilson interval, exact binomial probability, raw and capped bounds |
| `data/paired_differences.csv` | A paired UCB1 minus ε = 0.1 contrast | Mean difference, standard error, pointwise confidence interval |

Rewards are cumulative observed Bernoulli rewards. Pseudo-regret is the cumulative sum of true arm gaps, not the realized reward shortfall. Frequencies include any optimal arm if there are ties; `recent_optimal_fraction` uses the last min(t,1000) rounds. Trial indices start at zero. The policy decision round starts at one. Counts in `*_counts.csv` include initialization.

Curves are retained at 250 logarithmically spaced candidate rounds, the first 100 rounds, and all relevant checkpoints, with duplicates removed. Trial checkpoint records include 100, 500, 1,000, 2,000, and 5,000 when within the horizon, plus scaling horizons and the terminal round. Full action/reward traces are not retained; the seeds and named streams regenerate them.

Intervals for means and paired differences use independent trial-level values and 1.96 standard errors on either side of the estimate. Loss exceedance probabilities use Wilson intervals. Hoeffding cells use 100,000 replications each, with Wilson probability intervals. These are pointwise intervals, not simultaneous bands. Shared reward sequences pair policies within each trial; separate experiments use separate streams. Scaling checkpoints are prefixes of the same trials.

`followup_main_*` holds the seven-policy scaling comparison. The `followup_gap*` files use two arms with midpoint 0.50 and gaps 0.02, 0.10, 0.30, and 0.60. The `followup_low002_*` files use means 0.04 and 0.06. Names of the form `decay_c_p` denote ε = min(1, c/t^p), where t is the upcoming one-based round. The follow-up can be regenerated with `python -m experiments.followup`.

`mechanism_wide_*` and `mechanism_clustered_*` compare eight coefficients of the inverse-time schedule, three fixed rates, inverse-square-root exploration, and UCB1. Checkpoint trials record whether all optimal arms are strictly outranked (`optimal_outranked`), the conditional probability of recommending a suboptimal arm (`recommendation_error`), and the conditional expected reward gap of a recommendation (`recommendation_regret`). Both recommendation metrics average over uniform tie-breaking among empirical-mean maximizers. The fields `exploration_regret` and `exploitation_regret` separate the two ε-greedy branches after initialization. They are blank for UCB1 and balanced allocation. Generate these experiments with `python -m experiments.exploration_mechanism` and the report tables with `python -m tools.build_submission`.

The clustered mechanism experiment also includes balanced allocation, which cycles through the arms. The main recommendation uses the largest empirical mean. The supplementary most-played UCB1 recommendation uses final counts with uniform tie-breaking. `mechanism_validation_*` is a fresh wide-instance batch for `decay_25_1`, `decay_50_1`, and `ucb1` after those policies were selected from the original grid. The separate `mechanism_clustered_validation_*` batch compares c = 50, 100, 200, and 400 against UCB1 on fresh clustered trials. Each experiment name keys independent reward and policy streams.

`manifest.json` stores SHA-256 checksums of all 47 default numerical CSV files. The saved-data audit verifies them. Environment metadata and rendered figures are excluded from the checksum set because software version, operating system, fonts, and PDF creation timestamps can vary across reproductions. After an intentional, verified change to the default study, refresh the checksums with `python -m tools.audit_results --write-manifest`.

`figures/` contains eight 300 dpi PNG figures and matching vector PDFs. All derive from saved CSV data. The deployment figure uses the clustered mechanism checkpoint and computes each trial's loss as pilot pseudo-regret plus the number of subsequent decisions times the recommendation gap. The full mechanism grid and paired deployment summaries are in [the generated LaTeX tables](../report/numerical_results.tex). `custom/` is ignored by Git and may be used for separate exploratory runs without replacing the default evidence.
