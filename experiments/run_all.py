from .compare_algorithms import main as comparison
from .epsilon_analysis import main as epsilon
from .reward_gap_analysis import main as gaps
from .hoeffding_verification import main as hoeffding
from .regret_scaling import main as scaling
from .followup import main as followup
from .exploration_mechanism import main as mechanism


def main():
    for experiment in [comparison, epsilon, gaps, hoeffding, scaling, followup, mechanism]:
        experiment()


if __name__ == "__main__":
    main()
