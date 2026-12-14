"""Run the archived finite-expectile MSE control at either FEQ discount."""
import argparse
from pathlib import Path
import sys

from . import feq_temporal_controls_core_v1 as historical
from . import train_feq_temporal_controls_v1 as training


class FiniteTargetControl:
    RECIPES = ('V_root9',)

    def __init__(self, discount):
        self.discount = discount

    def config_for(self, environment, recipe):
        if recipe not in self.RECIPES:
            raise ValueError(recipe)
        cfg = historical.config_for(environment, recipe)
        # The historical state constructor uses a shared static architecture
        # name. Both discount fields and the return bounds use the actual gamma.
        cfg['discount'] = self.discount
        cfg['onestep_specification']['discount'] = self.discount
        return cfg

    def source_paths(self):
        return [*historical.source_paths(), Path(__file__).resolve()]

    def __getattr__(self, name):
        return getattr(historical, name)


def main():
    args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    args.add_argument('--discount', type=float, choices=(.995, .999), required=True)
    options, training_args = args.parse_known_args()
    # The archived trainer accepts its backend as a module global. An adapter
    # in this process keeps its update, checkpoint and evaluation formats intact.
    training.core = FiniteTargetControl(options.discount)
    sys.argv[1:] = training_args
    training.main()


if __name__ == '__main__':
    main()
