"""Use the existing checkpoint/resume loop for the coupled-N FEQ study."""
import fcntl
from pathlib import Path
import sys
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_coupled_samples_core_v1 as core
from utils.codex.ukjo1.error_propagation.flow_iql_research import train_discount_0995_n9_v1 as runner


def main():
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.core = core
        runner.return_bounds = core.return_bounds
        runner.main()


if __name__ == '__main__':
    main()
