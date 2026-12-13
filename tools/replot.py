"""Regenerate all default scientific figures from existing CSV files."""
import argparse
import json
from pathlib import Path
from src.plotting import (
    comparison, deployment_tradeoff, epsilon, exploration_mechanism, followup, gaps, hoeffding, scaling,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    data, figures = args.results/'data', args.results/'figures'
    path = args.results / 'metadata' / 'scaling_metadata.json'
    if not path.exists():  # Older saved runs stored metadata next to data/ and figures/.
        path = args.results / 'scaling_metadata.json'
    config = json.loads(path.read_text(encoding='utf-8'))['config']
    comparison(data,figures)
    epsilon(data,figures)
    gaps(data,figures)
    hoeffding(data,figures)
    scaling(data,figures,config['means'])
    followup(data,figures)
    exploration_mechanism(data,figures,config)
    deployment_tradeoff(data,figures,config)
    print('Regenerated eight PNG and eight PDF figures from saved CSVs.')


if __name__ == '__main__':
    main()
