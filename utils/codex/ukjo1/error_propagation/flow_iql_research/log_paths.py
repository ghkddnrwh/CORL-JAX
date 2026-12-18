"""Default FEQ storage. The repository's archive may live on another disk."""
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
LOG_ROOT = PROJECT_ROOT / "logs" / "archive" / "codex" / "ukjo1" / "error_propagation"
DIAGNOSIS_ROOT = LOG_ROOT / "diagnosis"


# Approved source transitions for the 2026-12-18 relocation. This manifest is
# needed only for runs whose saved hashes predate the move.
_TRANSITIONS_SHA256 = "51b03ad1568e6de6c80301f4dc8c9439117d2e6218089e120e28574b7d25977b"


def verify_run_sources(run, recorded, current=None):
    """Require exact hashes, including the run snapshot when a file was relocated."""
    if current is None:
        current = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in recorded}
    if current == recorded:
        return
    if recorded.keys() != current.keys():
        raise ValueError(f"Different source files for {run}")
    manifest = LOG_ROOT / "migration/20261218/source_transitions.json"
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != _TRANSITIONS_SHA256:
        raise ValueError(f"Invalid migration record at {manifest}")
    transitions = json.loads(data)
    for name, expected in recorded.items():
        if expected == current[name]:
            continue
        path = Path(name)
        snapshot = Path(run) / "source" / path.name
        if (
            path.parent != Path(__file__).resolve().parent
            or transitions.get(path.name) != [expected, current[name]]
            or hashlib.sha256(snapshot.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Source mismatch for {name} in {run}")
