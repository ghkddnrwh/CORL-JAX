"""Use the unchanged CPU50 protocol for frozen-pretrained-Flow FEQ."""
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_flow_pretrain_core_v1 as core
from utils.codex.ukjo1.error_propagation.flow_iql_research import evaluate_discount_0995_n9_v1 as evaluator


if __name__ == '__main__':
    evaluator.core = core
    evaluator.main()
