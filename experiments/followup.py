"""Compare diminishing exploration across horizons and reward settings."""
from .common import arguments, bandit_experiment
from src.plotting import followup


def settings(config):
    horizons = config['scaling_horizons']
    yield 'followup_main', config['means'], max(horizons), horizons
    for name, means in config['followup']['reward_environments'].items():
        yield f'followup_{name}', means, config['horizon'], []


def main():
    args, config = arguments(__doc__)
    for name, means, horizon, checkpoints in settings(config):
        bandit_experiment(args, config, name, means, config['followup']['policies'],
                          horizon=horizon, checkpoints=checkpoints)
    followup(args.output / 'data', args.output / 'figures')


if __name__ == '__main__':
    main()
