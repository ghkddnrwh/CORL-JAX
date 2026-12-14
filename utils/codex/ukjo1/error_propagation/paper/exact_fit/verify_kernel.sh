#!/usr/bin/env bash
# Independently type-check the proof terms of every claim listed in Audit.lean.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

toolchain="$(lean --print-prefix)"
mapfile -t claims < <(awk '$1 == "#print" && $2 == "axioms" { print $3 }' Audit.lean)
if (( ${#claims[@]} == 0 )); then
    echo "Audit.lean does not list any declarations." >&2
    exit 1
fi
checker_config="$(mktemp)"
trap 'rm -f -- "$checker_config"' EXIT
cat > "$checker_config" <<'JSON'
{
    "use_stdin": true,
    "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
    "unpermitted_axiom_hard_error": true,
    "nat_extension": true,
    "string_extension": true,
    "pp_to_stdout": true,
    "print_success_message": true
}
JSON

lake env lean --run "$toolchain/src/lean/LeanExport.lean" FEQ.Separation -- "${claims[@]}" |
    "$toolchain/bin/nanoda_bin" "$checker_config"
