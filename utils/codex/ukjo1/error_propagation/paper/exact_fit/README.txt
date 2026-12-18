FEQ exact-fit separation

Read feq_exact_fit.tex for the theorem, full proof and assumptions. The PDF,
figure, numerical results and Lean verification log are under the repository
directory logs/archive/codex/ukjo1/error_propagation/theory/exact_fit_separation/.

Reproduce the Lean proof from this directory

    lake update
    lake build
    lake env lean Audit.lean
    ./verify_kernel.sh

The project pins Lean 4.36.0 and the mathlib revision in lake-manifest.json.
For a small mathlib download on a new machine, use the following in place
of the first command. The cache command fetches the transitive dependencies
of the imports needed by this proof.

    MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
    lake exe cache get Mathlib.Basic.Real.Basic Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Tactic.NormNum Mathlib.Tactic.Positivity Mathlib.Tactic.FieldSimp Mathlib.Analysis.SpecificLimits.Basic Mathlib.Topology.Order.MonotoneConvergence Mathlib.Dynamics.FixedPoints.Topology Mathlib.Topology.Instances.Real.Lemmas

Regression.lean starts from the weighted scalar losses on the eight core
state-action pairs. exact_value_fit certifies a global, unique minimizer for
every real input, including ties. critic_certificate and mse_certificate
identify the critic and control-C fits. empirical_root checks the label for
every binary bank count. conditional_residual and conditional_fit_floor
bound the statewise estimating-equation residual.

Separation.lean proves convergence of the signed coefficient in all three
discount regimes. Its generic argument g in update and star denotes the
effective discount d = gamma*(1-rho). matched_separation uses gamma and rho
explicitly. It proves that the three policy rankings eventually differ as
specified in the paper. deployed_return_gap solves the two policies' Bellman
equations. normalized_nine checks the nonzero high-discount limit for K=9.
Audit.lean lists the axioms used by the public claims. verify_kernel.sh
exports those declarations and their transitive dependencies and checks them
with the independent Rust type checker Nanoda. The derivation of the
bank and action probabilities, convergence of the remaining critic
coordinates, and the perturbation argument are in the mathematical proof.

Reproduce the numerical cross-check and PDF from the repository root

    proof_dir="$(pwd)/utils/codex/ukjo1/error_propagation/paper/exact_fit"
    result_dir="$(pwd)/logs/archive/codex/ukjo1/error_propagation/theory/exact_fit_separation"
    OPENBLAS_NUM_THREADS=1 python "$proof_dir/verify.py" --output "$result_dir"
    cd "$result_dir"
    pdflatex -halt-on-error "$proof_dir/feq_exact_fit.tex"
    pdflatex -halt-on-error "$proof_dir/feq_exact_fit.tex"

verify.py needs NumPy and Matplotlib. It solves all 256 candidate sign
systems for each regression input, checks sign consistency, and compares
the resulting fits with the closed form. The communicating-MDP check uses
the full transition tensor and solves each deployed policy's five-state
Bellman system directly. The PDF is self-contained once compiled.
