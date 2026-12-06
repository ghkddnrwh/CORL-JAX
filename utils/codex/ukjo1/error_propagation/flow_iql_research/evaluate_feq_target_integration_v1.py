"""Same CPU50 protocol for the equal-query FEQ target integration controls."""
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_target_integration_core_v1 as core
from utils.codex.ukjo1.error_propagation.flow_iql_research import evaluate_discount_0995_n9_v1 as runner

if __name__ == '__main__':
    runner.core = core
    runner.main()
