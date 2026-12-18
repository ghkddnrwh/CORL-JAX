"""Same CPU50 protocol for the equal-query FEQ target integration controls."""
from . import feq_target_integration_core_v1 as core
from . import evaluate_feq_temporal_controls_v1 as runner

if __name__ == '__main__':
    # The same paired CPU50 evaluation, with no learned value updates.
    runner.main(core=core, learned_value=lambda recipe: False)
