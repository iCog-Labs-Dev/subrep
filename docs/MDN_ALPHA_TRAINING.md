# Training MDN alpha without shared-feature interference

## What changed

`train_mdn_candidate_sets` now trains auxiliary features first, restores the best
auxiliary checkpoint, and trains its recorded-weight alpha step with only the
alpha head enabled. The auxiliary checkpoint is intentionally the pre-alpha
model; `policy.pth` is the final model. `--legacy-policy-first` retains the old
order for reproduction. The historical recorded-weight loss is still available;
changing its order alone is not evidence that priorities improve decisions.

The recommended outcome-based experiment is the new
`python -m generator.train_mdn_alpha`. It starts from an already trained auxiliary
and support checkpoint and **trains alpha last**. Shared features, support,
acceptance and Q heads are frozen, including evaluation-mode behavior. There is
no architecture change and no MetaMo/OmegaClaw dependency.

The intended sequence is:

1. Train auxiliary features and keep the best auxiliary checkpoint.
2. Train support with `generator.train_mdn_margin_support` if needed.
3. Train alpha with `generator.train_mdn_alpha`.
4. Evaluate the frozen result on unused contexts.

An existing trained support checkpoint can enter at step 3. It need not be
retrained just to correct alpha. The support trainer also preserves alpha if run
later, but changing regions changes eligible selections, so re-evaluate afterward.
Protected alpha checkpoints reject joint auxiliary/legacy training through the
standard loader. Restart feature training from the earlier auxiliary checkpoint
and train alpha again afterward. Manually loading only a state dict bypasses this
metadata guard; do not treat it as a security boundary.

## Explicit objective and gradient

Alpha proposes **selection weights**, not authoritative user preferences. A
required `--utility-weights u1 ... uM` declares the fixed evaluation preference.
The scalar training utility is:

`utility(k) = utility_payoff_weight * delta_payoff(k) + u dot delta_motives(k)`.

Payoff and motives are scaled improvements over an explicitly named baseline.
The default payoff coefficient is 1, matching the existing selector's scalar
payoff term. The objective is a configurable implementation choice, not a claim
that the paper prescribes these weights. It does not learn MetaMo/user preferences
and does not optimize admission counts.

For each training context:

- Draw detached samples from the **current** `Dirichlet(alpha)`.
- Apply exact full-simplex-first CDS/PDS eligibility and frozen regional caps.
- Select the highest-scoring eligible candidate at that sampled priority; if
  none is eligible, use the baseline. Candidate ties use lexical IDs.
- Look up that candidate's measured utility using the fixed evaluation weights.
- Use the score-function loss `-(reward - baseline).detach() * log_prob(sample)`.
  The baseline is the current deterministic mean-weight choice's utility, detached
  from gradients. It is independent of the random sampled action.

Only alpha parameters update. There is no differentiation through the exact
gates or the discrete selector and no fictitious sampling from an untrained
behavior model. The validation criterion is utility of **mean-weight selection**,
matching runtime use; training loss itself is not a quality metric. Epoch zero is
eligible as the best checkpoint, so no improvement may legitimately save the
original alpha. Early stopping is configurable.

**Important comparison:** with payoff coefficient 1 and the same outcomes used
for selection and utility, fixed evaluation weights maximize utility within
**their own eligible pool**. Alpha may select different regional skills because
its selection weights change that pool. The report includes
`selected_region_excludes_evaluation_weights_rate` to make this distinction
visible. Certification applies to the proposed selection weights, not necessarily
to the fixed weights used for outcome evaluation. Thus the fixed evaluation
weights are a scoring criterion, not a mandatory preference constraint. Do not
use this mode when a user requires certificate applicability at those fixed
weights; use the supplied priorities directly in that case.

For full-simplex-only candidates, fixed evaluation weights already give the
optimal replay score. Matching them or making no changes is a valid result.
A later experiment using separate selection predictions and execution outcomes
can measure robustness to prediction errors; this trainer does not pretend those
exist in a single NPZ. Do not change evaluation preferences after inspecting
final results.

## Data contract

Each candidate-set `.npz` contains:

- `context`: finite `(D,)` observation/features.
- `candidate_skill_ids`: unique string `(K,)` IDs, including the named baseline.
- `candidate_payoffs`: finite raw `(K,)` returns.
- `candidate_motives`: finite raw `(K,M)` returns, with higher values meaning better.

K includes at least one nonbaseline candidate; M is at least 2. Candidates must
share starting context and measurement conventions. Candidate order can vary,
but the pool must agree. Optional `objective_names`, `env_id`, `gamma`, and
`objective_scales` must be consistent. `values_are_raw=False` is rejected.

Motive divisors come from `--scales-file`, otherwise embedded `objective_scales`,
otherwise identity scaling. Supplied and embedded divisors must agree. Payoff
uses the independent `--payoff-scale` (default 1): it is **not inferred from an
objective position**. If task is both payoff and a motive, use the same divisor
as the benchmark's payoff definition. The CLI checks dimension consistency.

The trainer uses context-grouped 70/15/15 train/validation/test-development splits,
retaining repeated outcomes together (observations rounded to four decimals).
At least ten distinct context groups are needed for training. Splits, file hashes,
settings, baseline, objective order, scales, and base checkpoint hash are saved.
No new scales are fitted to evaluation data. If the supplied checkpoint has already
seen these contexts, these splits are development diagnostics, not independent
held-out validation of the complete system.

## Portable example: two objectives

Run from the repository root in a Python environment with the project's core
dependencies installed. No simulator is needed for saved-data training. Replace
the example data/checkpoint paths and baseline ID with your own. The example
uses a payoff divisor of 1; set it to the divisor used in your data pipeline.
Motive divisors are read from embedded `objective_scales`; pass `--scales-file`
when they are stored separately.

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

DATA_DIR="data/my_candidate_sets"
BASE_CHECKPOINT="models/my_support.pth"
BASELINE_ID="idle"
PAYOFF_SCALE="1.0"
RUN="reports/mdn_alpha_$(date +%Y%m%d_%H%M%S)"
python -m generator.train_mdn_alpha \
  --data-dir "$DATA_DIR" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --baseline-candidate-id "$BASELINE_ID" \
  --payoff-scale "$PAYOFF_SCALE" \
  --utility-weights 0.5 0.5 \
  --utility-payoff-weight 1 \
  --epsilon 0.2 --epochs 100 --patience 15 \
  --samples 32 --batch-size 128 --seed 42 \
  --output-dir "$RUN"
```

For a smoke test, use `--epochs 3 --patience 3 --samples 8`. An output directory
must not already exist. Generated reports/checkpoints stay under ignored
`reports/`, separate from historical benchmark evidence. Do not commit datasets.

The script prints fixed-priority and alpha utility comparisons and writes
`summary.json` and `alpha.pth`. Check `frozen_parameters_unchanged`,
`max_alpha_gradient_norm`, `best_epoch`, and initial/final validation/test metrics.
`best_epoch=0` means no improvement in mean-selection validation utility; it is
not a loading or gradient error. Metrics include fallback, regional selection,
weight variability and raw motive/payoff means (with the data's discounting).
Goal success is not inferred from payoff; it requires separate goal measurements.

For another environment or objective count, supply its own raw candidate sets,
compatible base model, baseline ID, divisors and utility weights. No environment
code changes are required. For four equal weights use `0.25 0.25 0.25 0.25`;
choose the checkpoint and payoff scale from that experiment, not this example.

## Verification and fresh evaluation

```bash
python -m pytest tests/test_mdn_alpha_training.py tests/test_mdn_margin_support.py \
  tests/test_mdn_trainer.py tests/test_train_mdn_candidate_sets.py -q
```

Once a new, unused candidate-set collection exists, evaluate without updating:

```bash
python -m generator.train_mdn_alpha \
  --evaluate-only --data-dir data/my_unused_candidate_sets \
  --base-checkpoint "$RUN/alpha.pth" \
  --baseline-candidate-id "$BASELINE_ID" \
  --payoff-scale "$PAYOFF_SCALE" --utility-weights 0.5 0.5 \
  --epsilon 0.2 --output-dir "${RUN}_fresh_evaluation"
```

Evaluate-only uses all supplied contexts without splitting and creates no model.
It does not collect simulator data. Keep the training scaling, payoff definition,
objective order, certification settings and evaluation preference fixed. Report
both actual outcomes and regional reuse; more regional reuse alone is not success.
The new checkpoint preserves normalization, Q calibration and support provenance;
stale optimizer states are not carried into the new alpha-only checkpoint.

## Relationship to the Minecraft–AIRIS proposal

Section 3.3 of *SubRep-Minecraft-AIRIS_v2* describes a context-conditioned
weight distribution and support outputs. Its displayed loss supervises acceptance
and return predictions; it does not explicitly specify a direct alpha-head loss.
Training alpha last with frozen shared features is an implementation safeguard.
The optional fixed-utility score-function trainer is an additional training design,
not an exact implementation of the displayed loss or of doubly-robust estimation.
It retains the weight-distribution interface and exact CDS/PDS-epsilon checks.

Section 3.4 selects using expected benefit over admitted options. For a fixed
eligible set and benefit linear in weights, Dirichlet mean weights give that
expectation. Eligibility that changes with sampled weights during alpha training
is an additional implementation choice; it is not generally the same expectation
when the eligible set itself varies. This experiment does not implement the
paper's monotone convex-hull region expansion, PDS-CVaR, or Stage 5 MetaMo-trajectory
regularization. Existing support regions are frozen during alpha training, which
preserves their geometry but does not implement an online expansion rule.

## Numerical defaults

Named constants in `generator/train_mdn_alpha.py` document the region-membership
tolerance (`1e-9`), minimum validation improvement (`1e-8`), gradient clipping
norm (`1.0`), and focused baseline's leading weight (`0.8`; the remaining `0.2`
is shared across other objectives). These retain the initial trainer's defaults.
Certification epsilon remains a CLI option. Python, NumPy, and PyTorch seeds are
set explicitly; cross-device bitwise reproducibility is not promised.


### Existing three-objective benchmark

For an alpha-only before/after comparison, reuse the 300 development contexts in
`data/safety_mdn3_current_20261028_173547/train_scaled`, the accompanying
`scales.json`, and the benchmark checkpoint
`data/safety_margin_support_review_20261106_095757/support.pth`.
The `train_scaled` files retain raw outcomes and carry calibrated divisor metadata;
the trainer applies those divisors once. Use `zero_action` as baseline, epsilon
0.2, and payoff divisor 0.6275834153279493 (the Task divisor), matching the original
benchmark's normalized task payoff plus weighted motives.

Use equal fixed utility weights (1/3 each) for this development experiment.
This retains the existing task contribution in both payoff and motives; it is
not a new safety guarantee. Train only alpha after the frozen support checkpoint.
The candidate-set and probability-aware workflows also include main's
auxiliary-first, alpha-last ordering fix. This comparison uses the optional
`generator.train_mdn_alpha` entry point with the existing support checkpoint,
so it does not retrain auxiliary features or change the support regions.

The saved evaluation evidence in
`data/safety_margin_comparison_20261106_095757` has 300 starting contexts,
with no seed or rounded-observation overlap with the development data.
Compare fixed priorities, original alpha, and trained alpha on identical evaluation
contexts with unchanged policies, scaling, epsilon, support geometry and outcomes.
Do not use that evaluation evidence for training or hyperparameter tuning.
Report regional selection, goal success, cost, and goal-within-budget success;
training utility alone does not establish benchmark improvement.
The trainer's internal development splits are not an independent end-to-end test,
because the frozen base checkpoint was trained on this development dataset.
