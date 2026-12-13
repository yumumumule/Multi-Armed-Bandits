"""Generate the final report's numerical tables from the saved trial CSVs."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.plotting import label
from src.simulation import mean_ci, read_csv, wilson_interval


def groups(path):
    result = defaultdict(list)
    for row in read_csv(path):
        result[row['policy'], int(row['t'])].append(row)
    return result


def metric(rows, key):
    return np.array([float(r[key]) for r in rows])


def row(*cells):
    return ' & '.join(cells) + r' \\'


def percentage(value):
    return f'{100 * value:.1f}' + r'\%'


def command(name, rows):
    return '\\newcommand{\\' + name + '}{%\n' + '\n'.join(rows) + '\n}\n'


def risk_rows(wide, policies):
    for policy in policies:
        regrets = metric(wide[policy, 5000], 'pseudo_regret')
        ci = mean_ci(regrets)
        exceedances = int((regrets > 200).sum())
        lo, hi = wilson_interval(exceedances, len(regrets))
        mean = f"{ci['mean']:.1f} [{ci['ci_low']:.1f}, {ci['ci_high']:.1f}]"
        yield row(label(policy), mean, f'{np.quantile(regrets, .95):.1f}',
                  f'{exceedances}/{len(regrets)}', f'[{percentage(lo)}, {percentage(hi)}]')


def gap_rows(data):
    for name, gap, means in [('gap002', '0.02', '0.49,0.51'), ('gap010', '0.10', '0.45,0.55'),
                             ('gap030', '0.30', '0.35,0.65'), ('gap060', '0.60', '0.20,0.80'),
                             ('low002', '0.02', '0.04,0.06')]:
        results = groups(data / f'followup_{name}_trials.csv')
        cells = []
        for p in ('epsilon_0.1', 'decay_50_1', 'decay_1_0.5', 'ucb1'):
            rows = results[p, 5000]
            regret = metric(rows, 'pseudo_regret').mean()
            frequency = metric(rows, 'recent_optimal_fraction').mean()
            cells.append(f'{regret:.1f} / {percentage(frequency)}')
        yield row(f'$({means})$', gap, *cells)


def terminal_rows(clustered):
    for p in ('epsilon_0.05', 'epsilon_0.1', 'decay_25_1', 'decay_100_1', 'ucb1', 'balanced'):
        rows = clustered[p, 5000]
        error = metric(rows, 'recommendation_error').mean()
        yield row(label(p), f"{metric(rows, 'pseudo_regret').mean():.1f}",
                  percentage(metric(rows, 'recent_optimal_fraction').mean()), percentage(error),
                  f"{metric(rows, 'recommendation_regret').mean():.4f}")


def paired_pilot(clustered, policy):
    """Match each clustered pilot to UCB1 on the same reward streams."""
    def indexed(name):
        rows = clustered[name, 5000]
        trials = {int(r['trial']): r for r in rows}
        if not rows or len(trials) != len(rows):
            raise ValueError(f'Missing or duplicate trials for {name}')
        return trials

    left, right = indexed(policy), indexed('ucb1')
    if left.keys() != right.keys():
        raise ValueError(f'Unmatched clustered trials for {policy} and UCB1')
    return {key: np.array([float(left[i][key]) - float(right[i][key]) for i in sorted(left)])
            for key in ('pseudo_regret', 'recommendation_regret', 'recommendation_error')}


def paired_interval(values, digits):
    ci = mean_ci(values)
    return (f"{ci['mean']:.{digits}f} "
            f"\\;[{ci['ci_low']:.{digits}f},{ci['ci_high']:.{digits}f}]")


def deployment_rows(clustered):
    for policy in ('decay_100_1', 'balanced'):
        paired = paired_pilot(clustered, policy)
        for horizon in (10000, 20000, 50000):
            ci = mean_ci(paired['pseudo_regret'] + horizon * paired['recommendation_regret'])
            yield row(label(policy), f'{horizon:,}', '$' + f"{ci['mean']:.1f}$",
                      f"$[{ci['ci_low']:.1f}, {ci['ci_high']:.1f}]$")


def most_played_rows(data, clustered):
    counts = defaultdict(list)
    for row_counts in read_csv(data / 'mechanism_clustered_counts.csv'):
        if row_counts['policy'] == 'ucb1':
            counts[int(row_counts['trial'])].append(row_counts)
    errors = {}
    for trial, arms in counts.items():
        maximum_pulls = max(int(a['pulls']) for a in arms)
        best_mean = max(float(a['mean']) for a in arms)
        errors[trial] = np.mean([float(a['mean']) < best_mean for a in arms if int(a['pulls']) == maximum_pulls])
    same_trial_errors = [float(r['recommendation_error']) for r in sorted(
        clustered['ucb1', 5000], key=lambda r: int(r['trial']))]
    most_played = np.array([errors[j] for j in sorted(errors)])
    difference = mean_ci(most_played - same_trial_errors)
    yield row(percentage(most_played.mean()), percentage(difference['mean']),
              f"[{percentage(difference['ci_low'])}, {percentage(difference['ci_high'])}]")


def appendix_rows(wide, clustered):
    for policy, t in wide:
        if t != 5000:
            continue
        cells = []
        for results in (wide, clustered):
            rows = results[policy, t]
            regrets = metric(rows, 'pseudo_regret')
            cells.extend([
                f"{metric(results[policy, 100], 'pseudo_regret').mean():.1f}",
                f'{regrets.mean():.1f}', f'{np.quantile(regrets, .95):.1f}',
                percentage(metric(rows, 'recommendation_error').mean()),
            ])
        yield row(label(policy), *cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, default=Path('report/numerical_results.tex'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = args.results / 'data'
    wide = groups(data / 'mechanism_wide_trials.csv')
    clustered = groups(data / 'mechanism_clustered_trials.csv')
    validation = groups(data / 'mechanism_validation_trials.csv')
    balanced = paired_pilot(clustered, 'balanced')
    content = ('% Generated by python -m tools.build_submission\n'
               + command('RiskRows', risk_rows(wide, ('epsilon_0.05', 'decay_1_1', 'decay_25_1', 'decay_50_1',
                                                     'decay_100_1', 'decay_1_0.5', 'ucb1')))
               + command('ValidationRows', risk_rows(validation, ('decay_25_1', 'decay_50_1', 'ucb1')))
               + command('GapRows', gap_rows(data))
               + command('TerminalRows', terminal_rows(clustered))
               + command('DeploymentRows', deployment_rows(clustered))
               + command('BalancedErrorPP', [paired_interval(100 * balanced['recommendation_error'], 2)])
               + command('BalancedSimple', [paired_interval(balanced['recommendation_regret'], 5)])
               + command('MostPlayedRows', most_played_rows(data, clustered))
               + command('AppendixRows', appendix_rows(wide, clustered)))
    if args.check:
        if args.output.read_text(encoding='utf-8') != content:
            raise SystemExit(f'Stale numerical tables: {args.output}')
    else:
        args.output.write_text(content, encoding='utf-8')


if __name__ == '__main__':
    main()
