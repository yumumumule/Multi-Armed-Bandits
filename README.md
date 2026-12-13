# Exploration and Exploitation in Multi-Armed Bandits

*From Probabilistic Guarantees to Practical Decisions*

ESTR2018 Probability for Engineers · The Chinese University of Hong Kong

How much reward should a learner give up to explore? We compare fixed and diminishing ε-greedy with UCB1 in stationary Bernoulli bandits. The study separates cumulative regret, the risk of an unusually costly run, and the expected loss of the arm recommended at the end.

**[Results by experiment](report/README.md) · [Data dictionary](results/README.md) · [Verification](results/verification.md) · [Settings](config.json)**

## The three experiments

| Question | Evidence | Code |
| --- | --- | --- |
| 1. How does the horizon affect regret? | [Total and per-round regret](results/figures/exploration_schedules.pdf) from 100 to 20,000 pulls | [Horizon and gap experiments](experiments/followup.py) |
| 2. How do gaps and Bernoulli variance affect learning? | [Two-arm results](report/README.md#experiment-2) at four gaps and two reward levels | [Gap experiments](experiments/followup.py) and [concentration check](experiments/hoeffding_verification.py) |
| 3. When is more exploration worth its cost? | [Loss components](results/figures/exploration_mechanism.pdf), [validation trials](results/data/mechanism_validation_trials.csv) and [deployment](results/figures/deployment_tradeoff.pdf) | [Exploration and recommendation](experiments/exploration_mechanism.py) |

![Trade-off between pilot regret, error probability, and expected loss during deployment](results/figures/deployment_tradeoff.png)

In the clustered pilot, c = 100 had the lowest mean regret on the expanded grid (left). In [300 independent validation trials](report/README.md#experiment-3), c = 200 and 400 both reduced mean loss relative to UCB1 at 10,000 deployment rounds. At 50,000 rounds, both paired intervals included zero. Shaded bands on the right are pointwise 95% intervals for each schedule minus UCB1.

## Run and verify

Use Python 3.10 or later. The saved run used Python 3.12.9, NumPy 2.2.6 and Matplotlib 3.10.3. The [lock file](requirements-lock.txt) records the full environment.

```bash
git clone https://github.com/yumumumule/Multi-Armed-Bandits.git
cd Multi-Armed-Bandits
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tools.audit_results
```

To reproduce the full study in a separate directory and check the published LaTeX tables against that run, use

```bash
python -m experiments.run_all --output results/custom
python -m tools.build_submission --results results/custom --check
```

For a complete refresh of the default files, run the following in order. These commands replace the saved simulation outputs and regenerate both Markdown and LaTeX tables.

```bash
python -m experiments.run_all
python -m tools.build_report
python -m tools.build_submission
python -m tools.audit_results
```

## Repository guide

| Location | Contents |
| --- | --- |
| [src](src/) | [Policies](src/algorithms.py), [Bernoulli rewards](src/bandit.py), [simulation](src/simulation.py) and [plotting](src/plotting.py) |
| [experiments](experiments/) | Study settings and command-line entry points, including the [full run](experiments/run_all.py) |
| [report](report/README.md) | Current study tables, [LaTeX data](report/numerical_results.tex) and [earlier baseline study](report/baseline.md) |
| [results](results/README.md) | [CSV files](results/data/), [figures](results/figures/), [run metadata](results/metadata/) and [checksums](results/manifest.json) |
| [tools](tools/) and [tests](tests/) | Regeneration scripts, data checks and unit tests |

The earlier baseline study has separate trial streams and experiment numbers. Use the current [results tables](report/README.md) for comparisons with the course report.

## Theory

- W. Hoeffding (1963). [Probability inequalities for sums of bounded random variables](https://doi.org/10.1080/01621459.1963.10500830).
- P. Auer, N. Cesa-Bianchi and P. Fischer (2002). [Finite-time analysis of the multiarmed bandit problem](https://doi.org/10.1023/A:1013689704352).

The discussion of low reward probabilities also points to two alternatives for future comparison. The experiments here do not evaluate either method.

- J.-Y. Audibert, R. Munos and C. Szepesvári (2009). [Exploration–exploitation tradeoff using variance estimates in multi-armed bandits](https://doi.org/10.1016/j.tcs.2009.01.016).
- A. Garivier and O. Cappé (2011). [The KL-UCB algorithm for bounded stochastic bandits and beyond](https://proceedings.mlr.press/v19/garivier11a.html).

[MIT license](LICENSE)
