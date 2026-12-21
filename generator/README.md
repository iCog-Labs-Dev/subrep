# Generator and MDN Training

This directory contains two learning components:

- `SkillGenerator`: a 2-head MLP that predicts rollout payoff and 2D motive returns.
- `MotiveDecompositionNetwork` (MDN): a shared network that predicts motive weights,
  support geometry, admission gates, and auxiliary motive returns.

The shipping configuration targets MO-LunarLander with two objectives
`[Safety, Fuel]`, but the MDN support head and the whole certification chain
(validation, worst-case evaluation, certificate schema, MeTTa storage) are
correct for any objective count `M >= 2`.

## Skill Generator

The skill generator is a supervised rollout-outcome model.

| File | Purpose |
|---|---|
| `skill_generator.py` | 2-head MLP: scalar payoff + motive vector |
| `losses.py` | Weighted MSE loss for payoff and motives |
| `train_generator.py` | Trains from `--data-dir` (default `data/raw`) and writes `models/generator.pt` |

### SkillGenerator workflow

Train on `data/raw`, which contains rollouts from the deterministic PPO pilot.
The generator is a supervised prediction pre-filter; final admission still
requires a measured policy execution. 

```bash
python -m data_collector.collect --episodes 7000 --save-dir data/raw --seed 42
python -m generator.train_generator --data-dir data/raw --output models/generator.pt
python -m generator.evaluate_generator_mse --model-path models/generator.pt --data-dir data/raw
python -m generator.compare_dataset_sizes --data-dir data/raw --sizes 1000 3000 5250 --epochs 80 --patience 10
```

The dataset-size comparison reuses one validation and test set for every model,
compares each model with the mean predictor from its own training subset, and
writes the JSON/Markdown reports to `demo/artifacts/` and plots to
`plots/dataset_size_comparison/`. See
`docs/GENERATOR_TRAINING_PIPELINE.md` for split and output details.

The separate candidate-set evaluator uses multi-policy held-out outcomes; it is
not the `SkillGenerator` MSE evaluator. It reads every `.npz` in the evaluation
directory, so the three runs in *Candidate-Set Data Collection → Recommended
held-out collection* are evaluated together:

```bash
python -m generator.evaluate_generator_report --model-path models/generator.pt --eval-dir data/mdn_candidate_sets_eval
```
## Multi-policy SkillGenerator workflow

The policy-conditioned extension is separate from the single-policy `SkillGenerator` and MDN workflows documented. It trains from complete nine-policy starting contexts in `data/raw_mixed`; predictions do not replace measured CDS or PDS admission.

```bash
python -m data_collector.collect_mixed_generator_data --episodes 1000 --save-dir data/raw_mixed --seed 42
python -m generator.multi_policy_pipeline train --data-dir data/raw_mixed --epochs 50
python -m generator.multi_policy_pipeline evaluate --data-dir data/raw_mixed
python -m generator.multi_policy_pipeline sizes --data-dir data/raw_mixed --sizes 100 300 500 --epochs 50
python -m generator.tune_motive_weights --data-dir data/raw_mixed --fixed-top-k 3 --grid-step 0.1
python -m generator.evaluate_candidate_filter --data-dir data/raw_mixed --k 3 --baseline-episodes 20 --ranking-config reports/multi_policy/motive_weights.json
python -m generator.evaluate_generator_report --multi-policy --data-dir data/raw_mixed
python -u -m data_collector.run_filtered_candidates --model-path models/multi_policy_generator.pt --pilot-checkpoint models/pilot_ppo.pt --contexts 20 --top-k 3 --baseline-episodes 20 --ranking-config reports/multi_policy/motive_weights.json
```

`train` creates a context-disjoint split and saves `models/multi_policy_generator.pt`, `models/observation_only_baseline.pt`, and `data/mixed_split_manifest.json`. `evaluate` compares the conditioned model, observation-only model, and per-policy training means on held-out test contexts, writing `reports/multi_policy/prediction_metrics.json` with overall and per-policy MAE/MSE. `sizes` varies complete training-context counts while holding validation and test fixed, writing `reports/multi_policy/dataset_size_metrics.json`. `tune_motive_weights` is an optional validation-only experiment that writes `reports/multi_policy/motive_weights.json`.

Both offline and live filtering require exactly one weight source: `--equal-weights` or `--ranking-config reports/multi_policy/motive_weights.json`. Offline filtering compares top-K selection against random, fixed-order, and full-budget candidates using recorded outcomes. Live filtering executes only selected candidates, measures an idle baseline, and writes `reports/multi_policy/live_filter.json`. In both modes, final CDS/PDS admission uses measured rollouts rather than generator predictions.

For the full argument reference, commands, outputs, and caveats, see [`docs/MULTI_POLICY_GENERATOR.md`](../docs/MULTI_POLICY_GENERATOR.md)

## MDN Model Contract

`mdn.py` exposes:

- `forward_inference(context) -> (alpha, support_values)`
- `forward_auxiliary(context, skill_id) -> (gate_logit, q_hat)`

### Support Geometry: SASP (Softmax-Anchored Slack Parameterization)

Support values are decoded so that the admissible region
`W_x = { w in simplex : w_i <= s_i }` is **feasible by construction at every
objective count M**, not just at M = 2:

- `0 <= s_i <= 1` for every objective (boundedness)
- `sum(s) >= 1` (non-emptiness — otherwise no weight vector can respect every
  per-objective cap while summing to 1, and `W_x` describes nothing)

The support head emits `2M` logits, split into two groups:

```python
p = softmax(raw[..., :M])                              # sums to 1, p_i in (0, 1)
g = slack_floor + (1 - slack_floor) * sigmoid(raw[..., M:])  # g_i in (g_min, 1)
s = p + (1 - p) * g
```

Each `s_i` interpolates between its base allocation `p_i` and the ceiling 1.
Boundedness holds because `s_i` is a convex combination of `p_i` and 1;
non-emptiness because `sum(s) = sum(p) + sum((1 - p_i) * g_i) >= sum(p) = 1`.
Both are algebraic, so they hold for any network weights, at every training
step and at inference — no penalty term or loss tuning is involved.

The construction is **permutation-equivariant**: softmax is applied jointly and
symmetrically across objectives and the gates are elementwise, so no objective
is structurally privileged by its index. This is what a sequentially chained
construction cannot offer, and SubRep's objectives have no natural ordering.

`slack_floor` (default `0.02`, must lie in `[0, 1)`) keeps `W_x` from
collapsing to the single point `s = p`. A collapsed region would certify skills
against essentially one weighting — mathematically valid but a fragile
certificate.

> **Replaces the previous behavior.** Earlier versions decoded a feasible
> interval only for `num_objectives == 2` and fell back to a raw Softplus path
> (range `(0, inf)`) for every other M. Softplus enforces positivity but neither
> constraint above, so support values could exceed 1 or sum below 1. The
> downstream effect was silent: the skill library excluded every MDN_WX-certified
> skill at that context and fell back to full-simplex skills behind a log line.

### Checkpoint compatibility (breaking change)

The support head widened from `M` to `2M` outputs, so **pre-SASP checkpoints
cannot be loaded** — their weights are not a subset of the new head's meaning.
Both loaders detect this and raise `IncompatibleCheckpointError` with a
migration message:

- `utils.mdn_stub.load_mdn_or_stub` — logs the message and falls back to
  `StubMDN`; weights are never reinterpreted.
- `utils.mdn_checkpoint_loader.load_mdn_checkpoint` — propagates, since callers
  of this function have no stub contract.

A legacy checkpoint must be retrained (see *Train the MDN* below).

### Where support values are actually trained

`train_mdn_candidate_sets` optimizes a **policy** loss
(`compute_mdn_policy_loss(log_prob, advantage)`) that is a function of the
Dirichlet `alpha` only, so **the support head receives no gradient from it**.
Re-running candidate-set training after a SASP migration produces a
shape-correct checkpoint with a freshly initialized support head — which is
still feasible by construction, but not *fit*.

Support values are trained separately by `MDNSupportTrainer`
(`generator/mdn_support_trainer.py`), which regresses them against
support-function targets from a `WeightSetStore`, driven via
`utils.mdn_support_pipeline.observe_and_train_support`.

For offline, leakage-controlled support fitting, use
`generator.train_mdn_support`. It groups every observed vertex for one context
into the same train, validation, or test partition; uses validation MSE for
model selection; and evaluates the untouched test partition against `StubMDN`
and `FULL_SIMPLEX`. Generated reports include target semantics, metric
definitions, and limitations.

Two things to know about that trainer:

- It exposes `last_feasibility_violation_rate`, a **diagnostic only** — never
  added to the loss. It must read exactly `0.0`; a nonzero value indicates a
  code regression, not a hyperparameter to tune.
- Targets are left at their measured values, including the exact `1.0` that the
  full simplex produces. SASP yields `s_i < 1` strictly, so the support-head MSE
  **plateaus slightly above zero** rather than converging to ~0, and slack-gate
  logits grow large. This is expected, not a bug: gradient clipping is already
  applied, and the feasibility guarantee is unaffected.

## Candidate-Set Data Collection

Candidate-set files are the preferred MDN training input. Each file stores one
shared context and multiple candidate policy outcomes from that same reset seed.

Recommended training collection:

```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 11000 --prefix seed11000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 12000 --prefix seed12000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 13000 --prefix seed13000
```

This gives 3,000 contexts and 21,000 candidate outcomes with the default seven
candidate policies.

Recommended held-out collection:

```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 8000 --prefix seed8000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 9000 --prefix seed9000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 10000 --prefix seed10000
```

These runs produce context-seed ranges 8001-9000, 9001-10000, and 10001-11000.
They do not overlap the SkillGenerator training range 42-2041. Each context seed
is `base_seed + context_index` for indices 1-1000. The report checks evaluation
seeds against every training record before producing results.

## Train the MDN

Final recommended configuration:

```bash
python -m generator.train_mdn_candidate_sets \
  --data-dir data/mdn_candidate_sets \
  --pattern "*.npz" \
  --seed 42 \
  --device cpu \
  --policy-checkpoint models/mdn_policy_best.pth \
  --auxiliary-checkpoint models/mdn_auxiliary_best.pth \
  --q-loss mse
```

Training phases:

- policy phase: learns alpha/selection behavior from candidate outcomes,
- auxiliary phase: learns gate acceptance and motive-return prediction,
- Q-target normalization: enabled by default and stored in checkpoints,
- best auxiliary checkpoint restore: final policy and auxiliary checkpoints share
  the best validation state.

### Train and evaluate the support head

Collect probability-aware runtime decisions with the trained policy checkpoint.
These logs contain the context, certified selected weight, and every candidate's
certification deltas, so the same collected records can provide support targets
and held-out downstream metrics:

```bash
python -m data_collector.collect_probability_aware_runtime_logs \
  --decisions 3000 \
  --save-dir data/mdn_support_runtime_logs \
  --seed 60042 \
  --prefix learned \
  --behavior-mdn-checkpoint models/mdn_policy_best.pth \
  --map-location cpu
```

Support prediction and admission metrics need one observation per context. A
real motive-shift reuse metric needs at least two distinct observed weights at
the same context. Collect a second pass with the same context seeds and a
different behavior weight when that metric is required:

```bash
python -m data_collector.collect_probability_aware_runtime_logs \
  --decisions 3000 \
  --save-dir data/mdn_support_runtime_logs \
  --seed 60042 \
  --prefix comparison \
  --behavior-weights 0.2 0.8 \
  --gate-type PDS \
  --pds-epsilon 0.1 \
  --map-location cpu
```

This second pass also supplies PDS examples; the first pass supplies CDS
examples. The evaluator reports motive-shift context coverage and leaves reuse
metrics unavailable instead of treating a single observed weight as a shift.

Fit only the support head, select it on a context-disjoint validation split, and
evaluate the untouched test split:

```bash
python -m generator.train_mdn_support \
  --base-checkpoint models/mdn_policy_best.pth \
  --runtime-log-dir data/mdn_support_runtime_logs \
  --runtime-log-pattern "*.npz" \
  --output-checkpoint models/mdn_support_best.pth \
  --output-dir data/mdn_support_evaluation \
  --seed 42 \
  --device cpu
```

This writes the split stores and manifest, the selected support checkpoint,
`support_experiment.json`, and `support_test_report.md`. The report includes
support error and feasibility, CDS/PDS agreement, false admission/rejection,
reuse under the logged motive weights, and comparisons with `StubMDN`,
`FULL_SIMPLEX`, and the training-mean constant baseline.

`--weight-store` remains available when a `RuntimeCertificationPipeline` has
already persisted `data/weight_store.json`. In that mode, pass a matching
`--candidate-data-dir` to compute downstream candidate metrics; otherwise those
metrics are explicitly reported as unavailable.

Optional experimental flags:

- `--q-loss huber`: supported, but did not improve held-out Q error in final validation.
- `--calibrate-auxiliary-q`: supported, but kept disabled because it worsened held-out Q error.
- `--use-ips` / `--use-doubly-robust`: available for future off-policy logged-data settings; not used for the final candidate-set checkpoint.

## Evaluate the MDN

```bash
python -m generator.evaluate_mdn_candidate_sets \
  --checkpoint models/mdn_policy_best.pth \
  --data-dir data/mdn_candidate_sets_eval \
  --pattern "*.npz" \
  --seed 100 \
  --device cpu
```

The evaluator reports:

- lift vs deterministic PPO,
- lift vs random certified candidate,
- balanced top-1 accuracy,
- balanced regret,
- gate precision/recall/F1,
- Q/motive MSE and MAE,
- per-objective Q MSE and MAE,
- bootstrap confidence intervals.

Historical candidate-set validation after the support-geometry fix (not a
support-head evaluation, and not leakage-free under the old overlapping seed
commands):

| Metric | Mean |
|---|---:|
| Lift vs always-PPO | +9.54 |
| Lift vs random certified | +49.34 |
| Balanced top-1 accuracy | 0.989 |
| Gate F1 | 0.900 |
| Q/motive MSE | 601.65 |
| Q/motive MAE | 13.37 |

### 5. Validate Support Geometry

After training, the MDN must still produce feasible support values. Under SASP
this is guaranteed algebraically, so this check is a regression tripwire rather
than a quality measurement — it should be impossible to fail:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import torch
from generator.evaluate_mdn_candidate_sets import load_mdn_checkpoint

model = load_mdn_checkpoint("models/mdn_policy_best.pth", map_location="cpu")
files = sorted(Path("data/mdn_candidate_sets_eval").glob("*.npz"))[:500]
contexts = np.stack([np.load(path)["context"] for path in files], axis=0)

with torch.no_grad():
    alpha, support = model.forward_inference(torch.tensor(contexts, dtype=torch.float32))

print("contexts_checked:", len(files))
print("objectives:", support.shape[-1])
print("alpha_min:", float(alpha.min()))
print("support_min:", float(support.min()))
print("support_max:", float(support.max()))
print("support_sum_min:", float(support.sum(dim=-1).min()))

assert torch.all(alpha > 0)
assert torch.all(support >= 0)
assert torch.all(support <= 1)
assert torch.all(support.sum(dim=-1) >= 1.0)
print("MDN support geometry check passed")
PY
```

Note this reads `data/mdn_candidate_sets_eval`, which is **not** committed —
collect it first with the held-out command under *Candidate-Set Data
Collection* above. A legacy checkpoint will raise
`IncompatibleCheckpointError` here rather than producing wrong geometry.

## Runtime Skill Selection

The MDN exposes a Dirichlet `alpha` vector and support values defining the
priority region `W = {w in simplex : w_i <= s_i}`. The runtime selector supports two scoring modes:

- **Mean** (default): scores at one priority vector. Without a fixed region,
  this is derived from the MDN's `alpha`; with a fixed two-objective region, it
  uses the interval midpoint.
- **Robust**: scores the least-favorable estimated outcome over the selected
  region, `r_hat + min_{w in W} w . n_hat`. It requires raw payoff and motive
  estimates for each candidate, measured in consistent discounted-return units.

The region also determines which certified candidates are eligible; a skill
must pass its CDS/PDS gate over the region, not merely at its midpoint. For
MO-LunarLander, objective 0 is safety and objective 1 is fuel:

```bash
# Default mean-mode full pipeline
python -m demo.run_full_pipeline

# Robust scoring over a safety-weight interval from 0.2 to 0.8
python -m demo.run_full_pipeline --selection-mode robust --priority-region 0.2:0.8
```

To compare both modes over multiple ranges, run:

```bash
python -m demo.compare_lunar_selection_modes --out-dir demo/artifacts/robust_selection
```

The comparison defaults to regions `0:1`, `0.2:0.8`, and `0.6:0.8`, with 10
baseline episodes, 10 estimation episodes per policy, and 20 evaluation
episodes per region and mode. `--region LO:HI` is repeatable; providing it
replaces the default region set. `--smoke` reduces those counts to 2, 2, and 3
episodes for a quick pipeline check. Use a separate `--out-dir` for smoke
results so they do not overwrite a normal comparison.

The full pipeline writes the selected mode's artifacts to its default output
paths: mean artifacts remain under `data/` and `demo/artifacts/`, while robust
artifacts use `data/robust_*` and `demo/artifacts/robust/`. Each run also saves
the Phase 5 decisions, scores, weights, and errors to `selection_results.json`
beside its admission report. The comparison demo writes its config, candidate
estimates, per-decision logs, episode results, summary, and report to the
specified output directory. See
[`../docs/ROBUST_SKILL_SELECTION.md`](../docs/ROBUST_SKILL_SELECTION.md) for
the scoring contract and detailed output list.

## Tests

```bash
python -m pytest tests/test_generator.py tests/test_generator_training.py -v
python -m pytest tests/test_mdn.py tests/test_mdn_skill_selection.py -v
# SASP guarantees + downstream generalization
python -m pytest tests/test_skill_library.py tests/test_mdn_support_trainer.py tests/test_mdn_stub.py -v
python -m pytest tests/test_mdn_support_data.py tests/test_evaluate_mdn_support.py tests/test_train_mdn_support.py -v
python -m pytest tests/test_train_mdn_candidate_sets.py tests/test_evaluate_mdn_candidate_sets.py -v
python -m pytest tests/test_trained_mdn_end_to_end.py tests/test_trained_mdn_zero_shot.py -v
```
