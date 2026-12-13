# Results by experiment

[Project overview](../README.md) · [CSV definitions](../results/README.md) · [Generated LaTeX tables](numerical_results.tex)

The tables below use 300 independent trials per setting and seed 2018. Run `python -m tools.build_report --check` at the repository root to verify the numbers against the trial CSVs. Mean loss estimates expected cumulative regret by averaging the sum of reward gaps over trials.

## Experiment 1

**Time horizon.** Five arms have means 0.20, 0.35, 0.50, 0.65 and 0.80. Columns report cumulative regret at three checkpoints and the loss per 100 rounds at the last checkpoint. Each run contributes to all checkpoints.

<!-- BEGIN horizon -->
| Policy | T = 100 | T = 5,000 | T = 20,000 | Per 100 at 20,000 |
| --- | --- | --- | --- | --- |
| Uniform random | 30.2 | 1501.7 | 6001.9 | 30.01 |
| ε-greedy (0.05) | 8.8 | 109.5 | 333.9 | 1.67 |
| ε-greedy (0.1) | 9.8 | 169.3 | 619.4 | 3.10 |
| 1/t | 8.6 | 185.5 | 660.8 | 3.30 |
| min(1, 50/t) | 25.7 | 86.1 | 106.8 | 0.53 |
| 1/√t | 10.7 | 75.7 | 118.9 | 0.59 |
| UCB1 | 18.5 | 149.5 | 214.4 | 1.07 |
<!-- END horizon -->

![Cumulative regret and regret per round across horizons](../results/figures/exploration_schedules.png)

[Trial checkpoints](../results/data/followup_main_trials.csv) · [All plotted means and intervals](../results/data/followup_main_curves.csv)

## Experiment 2

**Gaps and variance.** Each cell gives mean cumulative regret over 5,000 rounds and the fraction of optimal pulls in the last 1,000. Compare the first and last rows to hold the gap fixed at 0.02.

<!-- BEGIN gaps -->
| Means | Fixed 0.10 | min(1, 50/t) | 1/√t | UCB1 |
| --- | --- | --- | --- | --- |
| (0.49, 0.51) | 30.0 / 78.2% | 26.5 / 77.7% | 32.2 / 70.2% | 38.0 / 67.1% |
| (0.45, 0.55) | 36.7 / 95.0% | 22.0 / 99.4% | 32.1 / 97.0% | 65.4 / 93.3% |
| (0.35, 0.65) | 79.3 / 95.0% | 42.0 / 99.4% | 23.0 / 99.3% | 39.6 / 99.3% |
| (0.20, 0.80) | 152.4 / 95.0% | 84.4 / 99.4% | 42.8 / 99.2% | 23.6 / 99.8% |
| (0.04, 0.06) | 17.1 / 91.3% | 15.5 / 90.1% | 23.0 / 83.0% | 38.3 / 65.5% |
<!-- END gaps -->

[Gap 0.02](../results/data/followup_gap002_trials.csv) · [0.10](../results/data/followup_gap010_trials.csv) · [0.30](../results/data/followup_gap030_trials.csv) · [0.60](../results/data/followup_gap060_trials.csv) · [Low means](../results/data/followup_low002_trials.csv) · [Exact binomial tails](../results/data/hoeffding.csv)

## Experiment 3

**Exploration cost and risk.** The [wide instance](../results/data/mechanism_wide_trials.csv) uses the same means as Experiment 1 with independent reward streams. Each run lasts 5,000 rounds. The loss threshold is 200. We added c = 200 and 400 to both grids after the lowest clustered pilot loss occurred at the original maximum of 100. Confidence intervals apply to individual estimates.

![Regret from random exploration and greedy choices](../results/figures/exploration_mechanism.png)

<!-- BEGIN wide -->
| Policy | Mean loss [95% CI] | G > 200 | Wilson 95% CI |
| --- | --- | --- | --- |
| 1/t | 194.1 [151.0, 237.1] | 64/300 | [17.1%, 26.3%] |
| min(1, 5/t) | 101.9 [75.8, 128.1] | 35/300 | [8.5%, 15.8%] |
| min(1, 10/t) | 76.9 [55.9, 98.0] | 23/300 | [5.2%, 11.2%] |
| min(1, 25/t) | 66.2 [54.8, 77.7] | 8/300 | [1.4%, 5.2%] |
| min(1, 50/t) | 87.1 [85.5, 88.8] | 1/300 | [0.1%, 1.9%] |
| min(1, 100/t) | 148.2 [147.3, 149.0] | 0/300 | [0.0%, 1.3%] |
| min(1, 200/t) | 253.2 [252.1, 254.3] | 300/300 | [98.7%, 100.0%] |
| min(1, 400/t) | 422.9 [421.6, 424.2] | 300/300 | [98.7%, 100.0%] |
| ε-greedy (0.01) | 118.4 [93.4, 143.4] | 52/300 | [13.5%, 22.0%] |
| ε-greedy (0.05) | 111.0 [100.4, 121.7] | 20/300 | [4.4%, 10.1%] |
| ε-greedy (0.1) | 167.8 [163.2, 172.5] | 30/300 | [7.1%, 13.9%] |
| 1/√t | 78.5 [64.7, 92.3] | 16/300 | [3.3%, 8.5%] |
| UCB1 | 148.9 [146.7, 151.1] | 1/300 | [0.1%, 1.9%] |
<!-- END wide -->

**Independent validation.** After inspecting the grid, we retested three policies on [fresh wide-instance trials](../results/data/mechanism_validation_trials.csv). The risk screen requires the upper end of the Wilson interval to be at most 5%.

<!-- BEGIN validation -->
| Policy | Mean loss [95% CI] | G > 200 | Wilson 95% CI |
| --- | --- | --- | --- |
| min(1, 25/t) | 65.3 [54.8, 75.8] | 8/300 | [1.4%, 5.2%] |
| min(1, 50/t) | 89.7 [84.3, 95.2] | 3/300 | [0.3%, 2.9%] |
| UCB1 | 147.8 [145.7, 149.9] | 3/300 | [0.3%, 2.9%] |
<!-- END validation -->

**Final recommendation.** The [clustered instance](../results/data/mechanism_clustered_trials.csv) has means 0.62, 0.64, 0.66, 0.68 and 0.70. Each policy recommends an empirical-mean maximizer after 5,000 pulls. Error rate counts incorrect recommendations. Simple regret measures the expected gap of the recommended arm. Ties are averaged uniformly.

<!-- BEGIN clustered -->
| Policy | Mean loss [95% CI] | Error rate | Simple regret |
| --- | --- | --- | --- |
| 1/t | 130.2 [116.0, 144.4] | 62.3% | 0.02547 |
| min(1, 5/t) | 111.5 [98.7, 124.2] | 58.0% | 0.02067 |
| min(1, 10/t) | 92.1 [81.3, 103.0] | 52.0% | 0.01613 |
| min(1, 25/t) | 81.5 [72.3, 90.7] | 46.7% | 0.01293 |
| min(1, 50/t) | 73.1 [65.2, 81.1] | 40.7% | 0.01087 |
| min(1, 100/t) | 66.8 [60.5, 73.2] | 33.3% | 0.00800 |
| min(1, 200/t) | 71.0 [65.7, 76.3] | 29.7% | 0.00693 |
| min(1, 400/t) | 84.5 [80.3, 88.8] | 25.0% | 0.00567 |
| ε-greedy (0.01) | 109.4 [98.1, 120.6] | 51.0% | 0.01620 |
| ε-greedy (0.05) | 79.4 [71.9, 86.9] | 38.3% | 0.00960 |
| ε-greedy (0.1) | 77.1 [70.9, 83.4] | 32.3% | 0.00833 |
| 1/√t | 83.4 [74.3, 92.4] | 45.0% | 0.01240 |
| UCB1 | 142.1 [140.7, 143.6] | 17.0% | 0.00373 |
| Balanced | 200.0 [200.0, 200.0] | 19.3% | 0.00447 |
<!-- END clustered -->

[Deployment figure](../results/figures/deployment_tradeoff.pdf) · [Paired comparisons](numerical_results.tex) · [Calculation code](../tools/build_submission.py)

**Independent clustered validation.** We used 300 [fresh trials](../results/data/mechanism_clustered_validation_trials.csv) to compare UCB1 and four schedules around the initial grid boundary. The mean pilot losses for c = 100 and 200 were close.

<!-- BEGIN clustered_validation -->
| Policy | Mean loss [95% CI] | Error rate | Simple regret |
| --- | --- | --- | --- |
| min(1, 50/t) | 70.1 [61.9, 78.3] | 37.7% | 0.01033 |
| min(1, 100/t) | 66.6 [60.0, 73.2] | 31.7% | 0.00787 |
| min(1, 200/t) | 66.5 [61.5, 71.4] | 22.0% | 0.00513 |
| min(1, 400/t) | 79.9 [76.0, 83.7] | 18.3% | 0.00407 |
| UCB1 | 141.3 [139.7, 142.9] | 13.0% | 0.00273 |
<!-- END clustered_validation -->

<!-- BEGIN pilot_contrast -->
The paired difference in pilot loss (c = 200 minus c = 100) with its 95% CI is -0.16 [-3.71, 3.40].
<!-- END pilot_contrast -->

**Deployment.** For a recommendation used for H additional rounds, expected loss is pilot regret plus H times simple regret. The original pilot grid gave an estimated crossover near 17,600 rounds for c = 100 versus UCB1. That estimate is specific to the pair and sample. The following table uses only the independent validation trials. Negative differences favor the schedule. Each interval is a pointwise paired 95% CI.

<!-- BEGIN deploy -->
| Schedule minus UCB1 | H = 10,000 | H = 20,000 | H = 50,000 |
| --- | --- | --- | --- |
| min(1, 50/t) | 4.8 [-21.1, 30.7] | 80.8 [36.4, 125.2] | 308.8 [208.6, 409.0] |
| min(1, 100/t) | -23.3 [-43.8, -2.8] | 28.0 [-7.2, 63.2] | 182.0 [102.2, 261.8] |
| min(1, 200/t) | -50.8 [-65.3, -36.4] | -26.8 [-51.9, -1.8] | 45.2 [-12.0, 102.4] |
| min(1, 400/t) | -48.1 [-60.2, -36.0] | -34.8 [-56.5, -13.0] | 5.2 [-45.9, 56.4] |
<!-- END deploy -->

The right panel of the [figure](../results/figures/deployment_tradeoff.pdf) shows the three largest coefficients. At H = 50,000 the difference from UCB1 remains uncertain for both c = 200 and 400.

## Earlier experiments

The [baseline study](baseline.md) documents the original fixed-ε experiments, exact binomial checks and scaling comparisons. Its numbering and estimates belong to those runs.
