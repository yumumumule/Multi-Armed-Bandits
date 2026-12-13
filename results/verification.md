# Verification

[Project overview](../README.md) · [Results by experiment](../report/README.md) · [Data dictionary](README.md)

The default environment used Python 3.12.9, NumPy 2.2.6 and Matplotlib 3.10.3 on Windows. The [configuration](../config.json) sets seed 2018 and 300 trials per bandit setting.

## Check the saved study

Run these commands from the repository root after [installation](../README.md#run-and-verify).

```bash
python -m unittest discover -s tests -v
python -m tools.audit_results
```

The audit checks the trial-level regret and optimal-arm identities against final pull counts, the allocation of regret to the two ε-greedy branches, recommendation diagnostics, and the consistency of each run's configuration. It independently recomputes 2,000 checkpoint summaries and the 42 exact binomial tail probabilities. It also checks paired contrasts, 16 figure files, local links, generated tables and all 47 CSV checksums.

## Replay without overwriting published results

```bash
python -m experiments.run_all --output results/custom
python -m tools.replot --results results/custom
python -m tools.build_report --results results/custom --check
python -m tools.build_submission --results results/custom --check
```

A full replay with the pinned environment reproduced all 46 simulation CSVs, 16 metadata records and eight PNGs byte for byte. The remaining CSV, [paired differences](data/paired_differences.csv), is derived by the documentation builder and independently checked by the audit. The [manifest](manifest.json) covers only numerical CSVs. PDF creation times, fonts and platform details can vary across machines.

For a quick test of a different seed or trial count, run `python -m experiments.compare_algorithms --seed 42 --trials 20 --output results/custom/example`. Custom studies can use `--config` with a separate configuration file. The published tables assume the default study design.
