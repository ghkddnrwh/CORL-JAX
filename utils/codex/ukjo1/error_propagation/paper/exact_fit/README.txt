FEQ manuscript theorem on the sharp stability threshold

The manuscript source is ../current_paper.tex, from the section
"Expectile Regression Residuals and Learning Instability" to the start of
"Flow Expectile Q", with its proof at the end of the manuscript. Add
residual_refs.bib to the bibliography databases when assembling the paper.
Copy decision_gap.pdf next to the manuscript to include the numerical figure.
The full source is an in-progress ICML draft. The standalone excerpt uses
a standard article layout with a short recap of the two referenced equations.

The new theorem uses a tabular critic and swaps groups at each non-reset
transition. The earlier paper below, feq_exact_fit.tex, has a restricted
critic and self-loops. Its threshold and numerical results belong to that
earlier construction only.

From this directory, after installing the dependencies described below,
run the following to check the new theorem and reproduce the excerpt.

    lake build FEQ.SharpSeparation
    lake env lean AuditSharp.lean
    ./verify_kernel.sh --sharp
    repo="$(git rev-parse --show-toplevel)"
    out="$repo/logs/archive/codex/ukjo1/error_propagation/theory/sharp_residual"
    OPENBLAS_NUM_THREADS=1 python verify_sharp.py --output "$out"
    python render_sharp.py --output "$out"

The numerical check uses NumPy and Matplotlib. It enumerates the 256 core
sign patterns and solves the 10-entry Bellman system. It tests both initial
signs, two main discounts, both sides of the threshold at six expectile
levels and five bank sizes. The figure and CSV files contain deterministic
population iterations. The PDF needs pdfLaTeX, BibTeX and newtxtext.

Map from the mathematical argument to the Lean modules

* SharpBound.lean proves the secant and normal-equation argument and the
  finite-sum contraction bound (fitted_cycle). OptimalAlong only requires
  optimality along the line joining the two fits, which follows from
  global minimization over the common linear class.
* Profile.lean constructs and analyzes the group intercept and signed
  score under the Bernoulli action law for arbitrary tau in (1/2,1).
* Swap.lean solves the constrained regression, certifies global
  optimality and identifies the near-zero and large-input gains.
* SharpSeparation.lean proves endpoint sharpness, the existence of an
  expanding full-support parameter choice above threshold, convergence
  of the scalar iteration, persistent rank reversal, the residual identity,
  the finite-candidate score inequality and the return loss from the
  deployed policies' Bellman equations. AuditSharp.lean lists the public
  results checked independently with Nanoda.

The mathematical appendix connects the MDP and the scalar equations,
derives the best-of-N probabilities and proves convergence of the
remaining offsets. It also derives the numerical branch used in the
table. These steps are not claimed as Lean formalizations.

-----------------------------------------------------------------------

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
