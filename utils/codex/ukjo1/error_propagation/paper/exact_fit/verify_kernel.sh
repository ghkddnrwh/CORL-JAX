#!/usr/bin/env bash
# Independently type-check the proof terms of every claim listed in the selected audit.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "${1:-}" in
    "") audit=Audit.lean; module=FEQ.Separation ;;
    --sharp) audit=AuditSharp.lean; module=FEQ.SharpSeparation ;;
    *) echo "Usage: $0 [--sharp]" >&2; exit 2 ;;
esac
toolchain="$(lean --print-prefix)"
mapfile -t claims < <(awk '$1 == "#print" && $2 == "axioms" { print $3 }' "$audit")
if (( ${#claims[@]} == 0 )); then
    echo "$audit does not list any declarations." >&2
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

# FEQ_USE_LEAN_PATH=1 also supports isolated builds outside the checkout.
runner=(lake env lean)
if [[ "${FEQ_USE_LEAN_PATH:-0}" == 1 ]]; then
    runner=(lean)
fi
"${runner[@]}" --run "$toolchain/src/lean/LeanExport.lean" "$module" -- "${claims[@]}" |
    "$toolchain/bin/nanoda_bin" "$checker_config"
