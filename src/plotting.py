"""Figures are drawn exclusively from saved CSV summaries."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .simulation import mean_ci, read_csv

COLORS = {"random":"#666666", "ucb1":"#0072B2", "epsilon_0.1":"#D55E00",
          "epsilon_0.01":"#009E73", "epsilon_0.05":"#CC79A7",
          "epsilon_0.2":"#E69F00", "epsilon_0.5":"#56B4E9", "decay_1_1":"#555555",
          "decay_50_1":"#009E73", "decay_1_0.5":"#7851A9"}
FOLLOWUP_LINESTYLES = {"epsilon_0.05":"--", "epsilon_0.1":"--", "decay_1_1":":",
                       "decay_50_1":"-."}


def label(name):
    labels = {"random":"Uniform random", "balanced":"Balanced", "ucb1":"UCB1", "decay_1_1":"$1/t$",
              "decay_50_1":"$\\min(1,50/t)$", "decay_1_0.5":"$1/\\sqrt{t}$"}
    if name.startswith("decay_") and name not in labels:
        _, scale, exponent = name.split("_")
        if float(exponent) == 1:
            return f"$\\min(1,{scale}/t)$"
        return f"$\\min(1,{scale}/t^{{{exponent}}})$"
    return labels.get(name, f"$\\epsilon$-greedy ({name.removeprefix('epsilon_')})")


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
        "axes.spines.top":False, "axes.spines.right":False, "axes.grid":True,
        "grid.alpha":0.2, "figure.dpi":120, "savefig.dpi":300,
        "axes.titlesize":11, "legend.frameon":False, "pdf.fonttype":42})


def save(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/f"{name}.png", bbox_inches="tight")
    fig.savefig(folder/f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def curve(ax, rows, metric, logx=False, normalize=False, linestyles=None):
    for policy in dict.fromkeys(r["policy"] for r in rows):
        selected = [r for r in rows if r["policy"] == policy and r["metric"] == metric]
        selected.sort(key=lambda r:int(r["t"]))
        t = np.array([int(r["t"]) for r in selected])
        scale = t if normalize else 1
        y = np.array([float(r["mean"]) for r in selected])/scale
        lo = np.array([float(r["ci_low"]) for r in selected])/scale
        hi = np.array([float(r["ci_high"]) for r in selected])/scale
        linestyle = (linestyles or {}).get(policy, '-')
        line, = ax.plot(t, y, color=COLORS.get(policy), label=label(policy), lw=1.7, ls=linestyle)
        ax.fill_between(t, lo, hi, color=line.get_color(), alpha=0.15, linewidth=0)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("Round, $t$")


def comparison(data, figures, name="comparison"):
    style()
    rows = read_csv(Path(data)/f"{name}_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    for ax, metric, ylabel in zip(axes, ["reward","pseudo_regret","recent_optimal_fraction"],
        ["Mean cumulative reward", "Mean cumulative pseudo-regret", "Optimal-arm selection frequency"]):
        curve(ax, rows, metric)
        ax.set_ylabel(ylabel)
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("Trailing window of up to 1,000 rounds")
    axes[0].legend(fontsize=9)
    save(fig, figures, name)


def epsilon(data, figures):
    style()
    rows = read_csv(Path(data)/"epsilon_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    curve(axes[0], rows, "pseudo_regret", logx=True)
    curve(axes[1], rows, "recent_optimal_fraction", logx=True)
    axes[0].set_ylabel("Mean cumulative pseudo-regret")
    axes[1].set_ylabel("Optimal-arm selection frequency (trailing 1,000)")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=8)
    save(fig, figures, "epsilon")


def gaps(data, figures):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for column, env in enumerate(["easy", "difficult"]):
        rows = read_csv(Path(data)/f"gap_{env}_curves.csv")
        curve(axes[0,column], rows, "pseudo_regret")
        curve(axes[1,column], rows, "recent_optimal_fraction")
        axes[0,column].set_title(f"{env.capitalize()} environment")
        axes[0,column].set_ylabel("Mean cumulative pseudo-regret")
        axes[1,column].set_ylabel("Optimal-arm selection frequency (trailing 1,000)")
        axes[1,column].set_ylim(0, 1.02)
    axes[0,0].legend(fontsize=9)
    save(fig, figures, "reward_gaps")


def hoeffding(data, figures):
    style()
    rows = read_csv(Path(data)/"hoeffding.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, mu in zip(axes, sorted({float(r['mu']) for r in rows})):
        for delta, color in zip(sorted({float(r['delta']) for r in rows}), ["#0072B2","#D55E00","#009E73"]):
            s = sorted([r for r in rows if float(r['mu']) == mu and float(r['delta']) == delta], key=lambda r:int(r['n']))
            n = [int(r['n']) for r in s]
            p = np.array([float(r['estimate']) for r in s])
            low = np.array([float(r['ci_low']) for r in s])
            high = np.array([float(r['ci_high']) for r in s])
            ax.plot(n, p, "o-", ms=4, color=color, label=f"Empirical, $\\delta={delta}$")
            ax.fill_between(n, low, high, color=color, alpha=.15)
            ax.plot(n, [float(r['bound']) for r in s], "--", color=color, lw=1.3)
        ax.set(xscale="log", xlabel="Sample size, $n$", ylabel="Deviation probability", title=f"Bernoulli mean $\\mu={mu}$", ylim=(-.02,1.03))
    axes[0].legend(fontsize=8)
    fig.suptitle("Solid: empirical probabilities (95% Wilson bands); dashed: min(1, Hoeffding bound)", fontsize=10)
    save(fig, figures, "hoeffding")


def scaling(data, figures, means):
    style()
    rows = read_csv(Path(data)/"scaling_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    curve(axes[0], rows, "pseudo_regret", logx=True)
    curve(axes[1], rows, "pseudo_regret", logx=True, normalize=True)
    ucb = [r for r in rows if r['policy']=="ucb1" and r['metric']=="pseudo_regret" and int(r['t']) >= len(means)]
    t = np.array([int(r['t']) for r in ucb])
    y = [float(r['mean']) for r in ucb]
    gaps = max(means)-np.array(means)
    positive = gaps[gaps>0]
    bound = 8*np.log(t)*np.sum(1/positive)+(1+np.pi**2/3)*positive.sum()
    axes[2].plot(t, y, color=COLORS['ucb1'], label="Observed UCB1")
    axes[2].plot(t, bound, color="#333333", ls="--", label="Gap-dependent upper bound")
    axes[2].set(xscale="log", xlabel="Horizon, $T$", ylabel="Cumulative pseudo-regret")
    axes[0].set_ylabel("Mean cumulative pseudo-regret")
    axes[1].set_ylabel("Mean pseudo-regret / $T$")
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    save(fig, figures, "regret_scaling")


def followup(data, figures):
    style()
    all_rows = read_csv(Path(data) / 'followup_main_curves.csv')
    rows = [r for r in all_rows if r['policy'] != 'random' and int(r['t']) >= 100]
    if not rows:
        rows = all_rows
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), layout='constrained')
    for ax, normalize, ylabel in zip(axes, (False, True),
                                    ('Mean cumulative pseudo-regret', 'Mean pseudo-regret per round')):
        curve(ax, rows, 'pseudo_regret', logx=True, normalize=normalize,
              linestyles=FOLLOWUP_LINESTYLES)
        ax.set_xlabel('Horizon, $T$')
        ax.set_ylabel(ylabel)
        ax.set_yscale('log')
    fig.legend(loc='outside lower center', ncol=3, fontsize=8.5,
               handles=axes[0].lines)
    save(fig, figures, 'exploration_schedules')


def exploration_mechanism(data, figures, config):
    style()
    scales = config['mechanism']['inverse_time_scales']
    horizon = config['horizon']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), layout='constrained', sharey=True)
    for ax, name, title in zip(axes, ('wide', 'clustered'), ('Widely spaced means', 'Clustered means')):
        rows = [r for r in read_csv(Path(data) / f'mechanism_{name}_trials.csv') if int(r['t']) == horizon]
        groups = [[r for r in rows if r['policy'] == f'decay_{c}_1'] for c in scales]
        direct = [np.mean([float(r['exploration_regret']) for r in group]) for group in groups]
        exploit = [np.mean([float(r['exploitation_regret']) for r in group]) for group in groups]
        total = [mean_ci([float(r['pseudo_regret']) for r in group]) for group in groups]
        x = np.arange(len(scales))
        ax.bar(x, direct, color='#0072B2', label='Direct exploration cost')
        ax.bar(x, exploit, bottom=direct, color='#E69F00', label='Exploitation error')
        ax.errorbar(x, [r['mean'] for r in total], yerr=[1.96*r['se'] for r in total],
                    fmt='o', ms=2.5, color='#222222', capsize=3, label='Total (95% CI)')
        ax.set(xticks=x, xticklabels=scales, title=title, xlabel='Coefficient $c$ in $\\min(1,c/t)$')
    axes[0].set_ylabel('Mean pseudo-regret')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=8.5)
    save(fig, figures, 'exploration_mechanism')


def deployment_tradeoff(data, figures, config):
    """Plot policy trade-offs using the saved clustered-bandit checkpoint."""
    style()
    horizon = config['horizon']
    groups = {}
    for row in read_csv(Path(data) / 'mechanism_clustered_trials.csv'):
        if int(row['t']) == horizon:
            groups.setdefault(row['policy'], []).append(row)
    names = list(groups)
    pilot = [np.array([float(r['pseudo_regret']) for r in groups[name]]) for name in names]
    recommendation = [np.array([float(r['recommendation_regret']) for r in groups[name]]) for name in names]
    means = np.array([values.mean() for values in pilot])
    errors = np.array([100*np.mean([float(r['recommendation_error']) for r in groups[name]]) for name in names])
    frontier = [i for i in np.argsort(means) if not np.any(
        (means <= means[i]) & (errors <= errors[i]) & ((means < means[i]) | (errors < errors[i])))]

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.55), layout='constrained')
    left.scatter(means, errors, color='#878787', s=17)
    left.plot(means[frontier], errors[frontier], '--', color='#555555', lw=1)
    options = [('decay_100_1', '$c=100$', '#009E73', (5, -20)),
               ('epsilon_0.1', 'Fixed 0.10', '#D55E00', (4, 5)),
               ('ucb1', 'UCB1', '#0072B2', (-36, 11)),
               ('balanced', 'Balanced', '#7851A9', (-42, 6))]
    for name, title, color, offset in options:
        if name in groups:
            i = names.index(name)
            left.scatter(means[i], errors[i], color=color, s=25, zorder=3)
            left.annotate(title, (means[i], errors[i]), xytext=offset, textcoords='offset points', fontsize=8)
    left.set(xlabel=f'Mean pilot loss at $T={horizon:,}$', ylabel='Recommendation error (%)')

    future = np.linspace(0, 50000, 201)
    for name, title, color, _ in (options[0], options[2], options[3]):
        if name in groups:
            i = names.index(name)
            losses = pilot[i] + future[:, None]*recommendation[i]
            mean = losses.mean(axis=1)
            margin = 1.96*losses.std(axis=1, ddof=1)/np.sqrt(losses.shape[1])
            right.plot(future/1000, mean, color=color, label=title, lw=1.7)
            right.fill_between(future/1000, mean-margin, mean+margin, color=color, alpha=.16)
    if 'decay_100_1' in groups and 'ucb1' in groups:
        i, j = names.index('decay_100_1'), names.index('ucb1')
        slope = recommendation[i].mean() - recommendation[j].mean()
        if slope:
            crossing = (means[j] - means[i])/slope
            if 0 < crossing < future[-1]:
                position = crossing/1000
                right.axvline(position, color='#767676', ls=':', lw=1)
                right.text(position+1.0, .14, f'{position:.1f}k', transform=right.get_xaxis_transform(),
                           fontsize=8, color='#555555')
    right.set(xlabel='Deployment decisions $H$ (thousands)', ylabel='Mean pilot + deployment loss')
    if right.lines:
        right.legend(loc='upper left', fontsize=8)
    save(fig, figures, 'deployment_tradeoff')
