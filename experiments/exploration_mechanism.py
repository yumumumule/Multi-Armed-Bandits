"""Measure how exploration schedules affect regret components and recommendation error."""
from .common import arguments, bandit_experiment
from src.plotting import deployment_tradeoff, exploration_mechanism


def settings(config):
    study = config['mechanism']
    policies = [f'decay_{c}_1' for c in study['inverse_time_scales']] + study['comparators']
    yield 'mechanism_wide', config['means'], policies
    yield 'mechanism_clustered', study['clustered_means'], [*policies, 'balanced']
    yield 'mechanism_validation', config['means'], ['decay_25_1', 'decay_50_1', 'ucb1']
    # A fresh stream checks the original boundary choice against nearby alternatives.
    yield 'mechanism_clustered_validation', study['clustered_means'], [
        'decay_50_1', 'decay_100_1', 'decay_200_1', 'decay_400_1', 'ucb1']


def main():
    args, config = arguments(__doc__)
    for name, means, policies in settings(config):
        bandit_experiment(args, config, name, means, policies, diagnostics=True)
    exploration_mechanism(args.output / 'data', args.output / 'figures', config)
    deployment_tradeoff(args.output / 'data', args.output / 'figures', config)


if __name__ == '__main__':
    main()
