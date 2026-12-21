# SubRep: Subgoal Refinement and Representation Learning

## Executive Summary
This project develops a standalone **SubRep** implementation that transforms skill discovery into a **certificate-driven, auditable process**. SubRep certifies skills via two mathematical tests (**CDS/PDS**) that guarantee composition safety across motive shifts, preventing negative transfer before skills enter the library.

This project validates the core mechanism in **MO-LunarLander**, storing certified skills as native **MeTTa Atoms** for future Hyperon integration.

## Objectives & Key Results (OKRs)


| Objective | Goal | Implemented Capabilities |
| :--- | :--- | :--- |
| **1. Neural Skill Generator + MDN** | Generate skill summaries and learn motive geometry from experience | 2-head MLP for payoff/motives; MDN input/output contract with **feasibility guaranteed by construction at any objective count** (SASP); candidate-set MDN training and evaluation; auxiliary gate/Q heads |
| **2. Core Certification** | Implement CDS/PDS admission tests | CDS test; PDS-epsilon test; MO-LunarLander integration |
| **3. MeTTa Certificate Storage** | Store certificates as native atoms | Certificate schema; Hyperon-backed MeTTa bridge; store/retrieve/query operations |
| **4. Validation** | Demonstrate the certificate-driven mechanism works | Certified skills pass; unsafe skills are rejected; admission reports document pass/fail behavior |

## Quick Start

### 1. Prerequisites
- Python 3.8+
- Git

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/iCog-Labs-Dev/subrep.git
cd subrep


#Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 3. Validation

```bash
# Run all tests
python -m pytest -v

# Run certification tests only
python -m pytest tests/test_certification_gates.py -v

# Validate the MDN support-value feasibility guarantee at M = 2, 3, 5, 10, 50
python -m pytest tests/test_mdn.py -v

# Validate the exact greedy W_x solver and the M >= 2 certification chain
python -m pytest tests/test_skill_library.py -v

# Run the full demo pipeline
python -m demo.run_full_pipeline

# Validate mid-episode motive-shift reuse behavior
python -m pytest tests/test_mid_episode_reuse_demo.py -v
```

> MeTTa-backed tests require the `hyperon` package, which is Linux/macOS only. On Windows they are
> skipped automatically via `pytest.importorskip`; run the suite under WSL to exercise them.

## Running the Demo Pipeline

```bash
python -m demo.run_full_pipeline
```

The demo pipeline:

- computes an idle baseline,
- executes a mixed candidate pool: deterministic PPO, stochastic PPO, perturbed/noisy PPO, fixed-action policies, and random policy,
- uses the SkillGenerator, when available, only as a pre-filter for promising base-PPO starting contexts,
- computes `delta_r` and `delta_n`,
- certifies skills with CDS/PDS,
- stores admitted certificates in MeTTa and `SkillLibrary`,
- writes admission reports to `demo/artifacts/`,
- runs MDN-based skill selection from the certified library.
- demonstrates zero-shot reuse after a mid-episode motive-priority shift:
  a previously certified global skill remains reusable without retraining,
  while a contextual MDN_WX skill can be correctly rejected under shifted
  runtime support geometry.

### Mean and robust skill selection

The pipeline uses mean selection by default. Mean mode scores skills at one
priority vector; robust mode scores each eligible skill by its least-favorable
estimated payoff and motive outcome over a priority region. Robust selection
does not replace CDS/PDS certification: candidates must still be certified and
pass the applicable region checks. Robust estimates come from candidate
rollouts and use the same discounted-return units across candidates.

For MO-LunarLander, objective 0 is safety and objective 1 is fuel. Use
`--priority-region LO:HI` to set the range of safety weights for robust
selection:

```bash
# Robust selection over the MDN-predicted region
python -m demo.run_full_pipeline --selection-mode robust

# Robust selection over safety weights from 0.2 to 0.8
python -m demo.run_full_pipeline --selection-mode robust --priority-region 0.2:0.8
```

The comparison demo runs mean and robust selection on the same policies,
regions, certification settings, and evaluation seeds. It uses three regions
by default (`0:1`, `0.2:0.8`, and `0.6:0.8`); pass `--region LO:HI` once or
more to choose a single region or a custom set. `--smoke` is a short
end-to-end check (2 baseline, 2 estimation, and 3 evaluation episodes) rather
than a full comparison (10, 10, and 20 episodes respectively):

```bash
python -m demo.compare_lunar_selection_modes --smoke \
  --out-dir demo/artifacts/robust_selection/smoke

python -m demo.compare_lunar_selection_modes \
  --out-dir demo/artifacts/robust_selection
```

The full pipeline keeps mean and robust outputs separate:

| Output | Mean (default) | Robust |
|---|---|---|
| Certificates | `data/certificates.metta` | `data/robust_certificates.metta` |
| Skill library | `data/library.json` | `data/robust_library.json` |
| Admission report | `demo/artifacts/admission_report.json` and `.md` | `demo/artifacts/robust/admission_report.json` and `.md` |
| Selection decisions | `demo/artifacts/selection_results.json` | `demo/artifacts/robust/selection_results.json` |

The comparison demo writes `config.json`, `candidate_estimates.json`,
`decisions.jsonl`, `evaluation_episodes.csv`, `summary.json`, and `REPORT.md`
to its `--out-dir`. Running smoke and normal comparisons with separate output
directories preserves both sets of results. See
[`docs/ROBUST_SKILL_SELECTION.md`](docs/ROBUST_SKILL_SELECTION.md) for scoring,
eligibility, region, and output details.

To open the Streamlit demo app:

```bash
streamlit run demo/streamlit_subrep_demo.py
```

The Streamlit app is the demo interface. It can run the real
pipeline from the sidebar, then presents the full SubRep story in one place:
skill execution, improvement calculation, CDS/PDS admission, certificate
storage, trained-MDN selection, zero-shot reuse, and the final audit tables.

## PPO Pilot Reproducibility

```bash
# Regenerate the committed PPO pilot checkpoint
python -m pilot.train_pilot --seed 7 --output models/pilot_ppo.pt

# Validate the checkpoint without retraining
python -m pytest tests/test_pilot_performance.py -v
```

## Optional SafeRL Benchmark Pilot

Safety-Gymnasium uses older pinned Gymnasium/Pygame versions, so keep it in a
separate Python 3.10 environment instead of the main SubRep `.venv`:

```bash
conda create -n subrep-safety python=3.10 -y
conda activate subrep-safety
python -m pip install -r requirements-safety.txt
```

Smoke-test the benchmark install:

```bash
python - <<'PY'
import safety_gymnasium

env = safety_gymnasium.make("SafetyPointGoal1-v0")
obs, info = env.reset(seed=42)
obs, reward, cost, terminated, truncated, info = env.step(env.action_space.sample())
env.close()

print("Safety-Gymnasium works")
print("obs shape:", obs.shape)
print("reward:", reward)
print("cost:", cost)
PY
```

Train the lightweight PPO baseline and collect first-pass SafeRL candidate
rollouts. `--no-capture-output` makes conda stream progress logs live:

```bash
conda run --no-capture-output -n subrep-safety python -m pilot.train_safety_gymnasium_ppo \
  --env-id SafetyPointGoal1-v0 \
  --total-updates 5 \
  --rollout-steps 256 \
  --update-epochs 2 \
  --minibatch-size 128 \
  --max-episode-steps 200 \
  --eval-episodes 5 \
  --output models/safety_ppo_point_goal.pt

conda run --no-capture-output -n subrep-safety python -m data_collector.collect_safety_gymnasium_rollouts \
  --env-id SafetyPointGoal1-v0 \
  --contexts 25 \
  --max-steps 200 \
  --save-dir data/safety_gymnasium_rollouts \
  --seed 42 \
  --ppo-checkpoint models/safety_ppo_point_goal.pt
```

Then switch back to the main SubRep environment before certification. The
Safety-Gymnasium conda environment is only for collecting benchmark rollouts;
the certification/report path uses the normal SubRep dependencies, including
Hyperon/MeTTa:

```bash
conda deactivate
source .venv/bin/activate
```

Certify the collected SafeRL rollouts and generate the admission/reuse report:

```bash
python -m demo.run_safety_gymnasium_pipeline \
  --rollout-dir data/safety_gymnasium_rollouts \
  --pds-epsilon 1.0
```

The SafeRL wrapper maps benchmark outputs into SubRep format:

```text
reward -> task payoff / task motive
cost   -> safety motive, with larger values meaning safer behavior
```

The SafeRL certification pilot uses `zero_action` as the same-context baseline.
Every other candidate, including the trained PPO candidate when present, is
compared against that baseline, certified with CDS/PDS, and only admitted
certificates enter `CertificateStore` and `SkillLibrary`. The generated report
also includes a zero-shot reuse query under task-focused and safety-focused
weights without retraining.

SafeRL report outputs:

- `demo/artifacts/safety_gymnasium_admission_report.json`
- `demo/artifacts/safety_gymnasium_admission_report.md`
- `data/safety_gymnasium_certificates.metta`
- `data/safety_gymnasium_library.json`

The written pilot summary is in
[`docs/SAFERL_BENCHMARK_PILOT.md`](docs/SAFERL_BENCHMARK_PILOT.md).

## Admission Report Output

After running the demo pipeline, admission statistics are generated at:

- `demo/artifacts/admission_report.json`
- `demo/artifacts/admission_report.md`

The report includes:

- total attempted, admitted, and rejected skills,
- admission and rejection rates,
- CDS and PDS pass counts,
- failure reasons for rejected skills,
- example admitted/rejected records,
- MDN source and support-geometry metadata,
- `infeasible_support_events`: a permanent feasibility counter, expected to read `0`. SASP makes an
  empty `W_x` algebraically impossible, so any nonzero value signals a code regression rather than a
  tuning problem.

### Full Certification Audit

Beyond the summary counts, the report carries **one audit entry per evaluated candidate**, so every
admission and rejection can be inspected individually rather than through a handful of examples:

- `audit_entries`: one record per candidate, each containing the skill ID, candidate policy, gate
  type, admitted/rejected, `delta_r`, the complete `delta_n` vector, weight region type, support
  values and support feasibility for `MDN_WX`, epsilon, admission margin, rejection category and
  reason, baseline policy, environment, seed, and episode length,
- `rejection_categories`: rejections grouped by cause — `GATE_FAILED`,
  `DUPLICATE_SKILL_ID`, `LIBRARY_REVERIFICATION_FAILED`, `INFEASIBLE_SUPPORT` — rather than by
  message text, so one cause counts once,
- `by_policy` and `by_weight_region`: attempted/admitted/rejected/CDS/PDS totals per candidate
  policy and per weight region.

Each entry records the **exact inequality** the gates compared, with both sides exposed:

```text
CDS:  delta_r + worst_case >= 0
PDS:  delta_r + worst_case >= -epsilon

worst_case = min(delta_n)                    # FULL_SIMPLEX
           = min_w (w . delta_n) over W_x    # MDN_WX, via the exact greedy solver
```

Both gate evaluations are stored for every candidate, admitted or rejected, so the report shows
which gates were tried and how each fared — not only the gate that happened to admit. Vectors are
rendered at their full length, so records stay readable at any objective count.

The Markdown report adds matching sections: `Per-Candidate Audit` (with an `MDN_WX Support Geometry`
sub-table when contextual decisions are present), `Summary by Candidate Policy`,
`Summary by Weight Region`, and `Rejection Categories`.

A representative mixed-candidate run produces both accepted and
rejected skills:

| Metric | Value |
| :--- | ---: |
| Total attempted | 10 |
| Admitted | 3 |
| Rejected | 7 |
| CDS admissions | 2 |
| PDS admissions | 1 |

`ppo_deterministic` and `noop` clear CDS. `ppo_then_side_tradeoff` is the
bounded-trade-off case: worst case `-2.73`, so CDS rejects while PDS admits inside
the `5.0` budget. Everything else is rejected before entering `CertificateStore`
or `SkillLibrary`. Episode 10 re-runs `ppo_deterministic` from a different start
state and is rejected — admission is a property of the rollout, not the policy.

> **These counts changed in `fix/lunar-lander-fuel-reward-sign`.** The previous
> split (7 admitted / 3 rejected) came from a sign-inverted fuel objective that
> credited wasted fuel as a benefit; a random policy cleared CDS under it. See
> *Objective Mapping* below and `docs/INTEGRATION_REPORT.md` §2.2.

## MDN Checkpoint Behavior

The pipeline looks for the trained MDN checkpoint at:

```text
models/mdn_policy_best.pth
```

If a **SASP-compatible** checkpoint is present, the pipeline uses the trained MDN and records:

```text
mdn_source: trained_checkpoint
```

The pipeline falls back to `StubMDN` in two cases, so tests and smoke runs always work. The stub
returns fixed alpha/support values and should not be confused with the trained MDN.

1. **The checkpoint is missing.**
2. **The checkpoint predates SASP.** The support head widened from `M` to `2M` outputs, so older
   weights cannot be reinterpreted — the first `M` logits are now softmax base-allocation logits and
   the last `M` are slack gates, which is not what the old weights meant. Both loaders detect this
   and raise `IncompatibleCheckpointError` rather than silently producing wrong support geometry.

> **The checkpoint currently committed to this repository is pre-SASP.** Running the demo today
> therefore prints `MIGRATION REQUIRED` and reports `mdn_source: stub`. **This is correct behavior,
> not a failure.** Retrain to restore `trained_checkpoint` — see *MDN Training and Evaluation* below.

Note that `train_mdn_candidate_sets` optimizes a policy loss that is a function of the Dirichlet
`alpha` alone, so it does **not** train the support head. Support values are trained separately by
`MDNSupportTrainer` (`generator/mdn_support_trainer.py`) against `WeightSetStore` targets. A retrain
produces a shape-correct checkpoint with a freshly initialized support head — still feasible by
construction, but not fitted.

## MDN Training and Evaluation

### Collect Training Candidate Sets

```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 42 --prefix seed42
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 43 --prefix seed43
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 44 --prefix seed44
```

This produces 3,000 contexts and 21,000 candidate outcomes with the default
candidate set: deterministic PPO, stochastic PPO, fixed noop/engine policies,
and random policy.

### Train the MDN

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

Outputs:

- `models/mdn_policy_best.pth`: trained MDN policy/runtime checkpoint
- `models/mdn_auxiliary_best.pth`: trained auxiliary checkpoint

Final MDN training uses candidate-set supervised training with normalized Q targets and MSE Q loss. IPS/DR support exists in the auxiliary trainer for future off-policy logged-data settings, but the final candidate-set checkpoint is not DR-trained.

### Evaluate the MDN

```bash
python -m generator.evaluate_mdn_candidate_sets \
  --checkpoint models/mdn_policy_best.pth \
  --data-dir data/mdn_candidate_sets_eval \
  --pattern "*.npz" \
  --seed 100 \
  --device cpu
```

The evaluator reports lift versus PPO/random baselines, balanced top-1 accuracy, regret, gate F1, Q/motive error, per-objective Q diagnostics, and bootstrap confidence intervals.

## Multi-Objective Benchmark

SubRep includes a lightweight synthetic benchmark for validating the
certification chain beyond the original two-objective LunarLander setup. It
checks CDS/PDS admission, `SkillLibrary.query_admissible()`, `MDN_WX` support
regions, reuse under motive shifts, negative-transfer cases, query timing, and
simple baselines for `M = 3, 4, 5+`.

```bash
python -m demo.run_multi_objective_benchmark \
  --objectives 3 4 5 \
  --candidates 48 \
  --seeds 11 23 37 \
  --output demo/artifacts/multi_objective_benchmark.json \
  --markdown-output demo/artifacts/multi_objective_benchmark.md
```

Outputs:

- `demo/artifacts/multi_objective_benchmark.json`
- `demo/artifacts/multi_objective_benchmark.md`

## Project Structure

| Folder | Description |
| :--- | :--- |
| `env/` | MO-LunarLander wrapper and skill execution loop |
| `baseline/` | Idle baseline and improvement computation |
| `generator/` | Skill generator, MDN model, trainers, and evaluators |
| `pilot/` | PPO pilot policy, training entry point, and checkpoint utilities |
| `certification/` | CDS/PDS gates, certificate schema, and MeTTa storage |
| `library/` | Runtime skill library and selection strategies |
| `utils/` | Shared MDN, geometry, data, checkpoint, and report helpers |
| `data_collector/` | Raw rollout and candidate-set data collectors |
| `demo/` | End-to-end pipeline and generated admission reports |
| `tests/` | Unit, integration, runtime, and end-to-end tests |

## Technical Specifications

### Environment

- **Platform:** `mo-gymnasium` (`MO-LunarLander-v3`)
- **Observation Space:** `(8,)`
- **Reward Space:** `(2,)` mapped to `[Safety, Fuel]`

#### Objective Mapping

`MO-LunarLander-v3` emits four raw objectives, which `SubRepEnv._map_rewards`
folds into SubRep's two:

```text
raw[0] terminal result (+100 landed / -100 crashed)  ->  Safety = raw[0] + raw[1]
raw[1] dense potential-based shaping                 ->
raw[2] main engine cost  (-m_power, <= 0)            ->  Fuel   = raw[2] + raw[3]
raw[3] side engine cost  (-s_power, <= 0)            ->
```

Every motive is **larger-is-better**, since CDS admits on
`delta_r + min_i(delta_n_i) >= 0`.

The engine entries arrive as non-positive costs, so their sum is already oriented
correctly — `0.0` when no engine fires, negative as fuel burns — and is passed
through unchanged. Negating it would make burning fuel outrank conserving it;
`tests/test_env.py::test_fuel_objective_prefers_less_fuel` pins the ordering.

The SafeRL adapter *does* negate, because Safety-Gymnasium's `cost` is
positive-is-worse. Same transform, opposite input convention — check the sign of
the source before mapping a new environment.

### Neural Generator

- **Architecture:** 2-head MLP
- **Input:** state vector `(8,)`
- **Outputs:** scalar payoff `(1,)`, motive vector `(2,)`
- **Training data:** single-policy rollouts (`data/raw`), split into train
  (75%), validation (12.5%), and test (12.5%) sets; the split
  assignment is persisted to `data/generator_split_manifest.json`
- **Training:** supervised MSE on the train split only; validation loss
  drives model selection and early stopping; the best-validation checkpoint
  is saved, with mid-training checkpoints written as new bests are found
- **Evaluation:** MSE on the held-out test split (`evaluate_generator_mse.py`);
  certification-focused metrics — admission rate, rejection reasons,
  payoff/motive improvement over baseline, and comparison against the
  non-neural candidate policies — on held-out seeds
  (`evaluate_generator_report.py`)

## Multi-policy Neural Generator 

The policy-conditioned generator predicts payoff, Safety, and Fuel for each of the nine existing candidate policies from a shared observation and policy ID. The original single-policy generator and MDN workflows above remain unchanged. Prediction ranks candidates; **only measured rollouts** are passed to the existing CDS/PDS certification gates.

Run from the repository root, after installing the project dependencies and preparing `models/pilot_ppo.pt`:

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

The collection command writes nine `.npz` policy outcomes per context to `data/raw_mixed/`. Training writes `models/multi_policy_generator.pt`, `models/observation_only_baseline.pt`, and the context-level `data/mixed_split_manifest.json`; evaluation writes `reports/multi_policy/prediction_metrics.json`; size comparisons write `reports/multi_policy/dataset_size_metrics.json`; held-out generator evaluation writes `reports/multi_policy/generator_evaluation_report.json`; optional weight tuning writes `reports/multi_policy/motive_weights.json`; offline filtering writes `reports/multi_policy/filter_metrics.json` and `reports/multi_policy/results_summary.md`; live filtering writes `reports/multi_policy/live_filter.json`.

Offline and live filtering require exactly one weight source. Replace `--equal-weights` with `--ranking-config reports/multi_policy/motive_weights.json` to use validation-tuned weights. Supplying neither option or both options is an argument error.
See [multi-policy commands and outputs](docs/MULTI_POLICY_GENERATOR.md) for argument details, direct-entry-point alternatives, and interpretation.

### MDN

- **Input:** context vector `(8,)`
- **Outputs:** Dirichlet alpha, support values, auxiliary gate logit, auxiliary Q prediction
- **Support head width:** `2M` logits — first `M` are base-allocation, last `M` are slack gates
- **Support Contract (any M):** `0 <= s_i <= 1` and `sum(s) >= 1`

Support values define the admissible weighting region `W_x = { w in simplex : w_i <= s_i }` that the
CDS and PDS gates evaluate against. Both constraints are required for that region to be non-empty:
if `sum(s) < 1`, no weight vector can respect every per-objective cap while summing to 1.

They are decoded by **SASP** (Softmax-Anchored Slack Parameterization), which makes both constraints
hold **by construction at any objective count**:

```python
p = softmax(raw[..., :M])                                     # sums to 1
g = slack_floor + (1 - slack_floor) * sigmoid(raw[..., M:])   # in (g_min, 1)
s = p + (1 - p) * g
```

`s_i` is a convex combination of `p_i` and 1, so `s_i` is in `[0, 1]`; and
`sum(s) = sum(p) + sum((1 - p_i) * g_i) >= 1`. Both are algebraic, so they hold for any network
weights at every training step and at inference — no penalty term or coefficient tuning is involved.
The construction is permutation-equivariant, so no objective is privileged by its index, and
`slack_floor` prevents `W_x` collapsing to a single point.

### MDN training order

Candidate-set and probability-aware log workflows train auxiliary features first,
restore the selected auxiliary checkpoint, and train alpha with the other
parameters frozen. The final policy checkpoint preserves normalization metadata.
The candidate-set `--legacy-policy-first` option retains the previous workflow
for reproduction. See [training-order notes](docs/MDN_TRAINING_ORDER.md).

### Optional outcome-based alpha training

`python -m generator.train_mdn_alpha --help` trains only alpha from a finalized
auxiliary/support checkpoint using measured candidate outcomes and explicit
utility weights. It reports fixed-priority baselines and preserves frozen heads.
See [data contract, portable commands, and limitations](docs/MDN_ALPHA_TRAINING.md).

### Optional margin-based support-head training

`python -m generator.train_mdn_margin_support --help` describes the
**environment-independent** offline trainer. Users supply their own measured
candidate outcomes and a dimension-compatible base MDN checkpoint. No simulator
or environment-specific imports are required by the trainer. The existing
architecture and exact CDS/PDS gates remain unchanged.

Each `.npz` file represents one starting-context rollout and contains:

- `context`: finite numeric vector `(D,)`.
- `candidate_skill_ids`: distinct string IDs `(K,)`, including the baseline.
- `candidate_payoffs`: finite cumulative scalar payoffs `(K,)`.
- `candidate_motives`: finite cumulative motive returns `(K,M)`, with M >= 2.

All outcomes must be measured from that same starting context using consistent
horizons, discounts, and objective order. Higher values must mean better outcomes
(negate costs). The same candidates in the same order are currently required
across files. At least ten distinct context groups are required. Repeated observations (rounded
to four decimals) stay together in one split; all their outcomes are retained.
Training weights rollout records equally, so contexts with more repeats have
more influence. Optional metadata
`env_id`, `gamma`, and `objective_names` must be consistent across files. Legacy
files without these fields are accepted; their semantics are the collector's
responsibility. If `values_are_raw` is supplied it must be true. The existing
MO-LunarLander candidate collector emits the required fields, with `noop` as an
available baseline. No Safety objective or environment is assumed.

The trainer subtracts the explicitly named baseline separately from payoffs and
motives. Optional `--scales-file` JSON contains positive `divisors` of length M;
without it motive scales are identity. `--payoff-scale` independently scales
payoff improvements (default 1). Scales must be fitted before final evaluation
and then frozen; no automatic coordinate is used as payoff.

Example after collecting MO-LunarLander candidate data and training a compatible
base MDN:

```bash
python -m generator.train_mdn_margin_support \
  --data-dir data/my_candidates \
  --baseline-candidate-id noop \
  --base-checkpoint models/my_auxiliary.pth \
  --output-dir data/my_margin_run \
  --eligibility feasible --epsilon 0.2 --regularization 0.1 --epochs 500
```

Eligibility is explicit: `all` uses every non-baseline candidate; `feasible`
(default) uses candidates whose recorded payoff/motives could pass at some
simplex weight; `positive-payoff` further requires positive payoff improvement.
Hinge penalties are averaged within records, then across eligible records.
The anchor `regularization * mean((1-caps)^2)` discourages gratuitous shrinking.
The default 0.1 is a development choice, not a validated optimum or semantic
guarantee. Only support-head parameters are optimized. Epsilon zero uses the CDS
margin; positive epsilon uses existing PDS-epsilon, not draft coverage-PDS.
The solver is exact for capped simplices and differentiable almost everywhere.

A seeded context-disjoint 70/15/15 split selects the validation-best checkpoint,
including the initial model. Data, base checkpoint and optional scales hashes
are recorded. If the base MDN saw these contexts, this is only a head-fitting
split, not independent end-to-end evaluation. Always certify predicted regions
with the exact gates on fresh contexts. Existing target-regression training
remains available. This method is a documented adaptation of the draft.

### Certification

- **CDS:** Cone-Dominant Subtask, universal-benefit admission
- **PDS-epsilon:** Pareto-Dominant Subtask, bounded trade-off admission
- **Supported regions:** `FULL_SIMPLEX` and `MDN_WX` at any `M >= 2`
- **Worst-case evaluation:** exact `O(M log M)` greedy support function, no vertex enumeration

The gates need `h_Wx(c) = max { w . c : w in simplex, w_i <= s_i }`. This is a linear program with a
closed-form greedy solution — sort coordinates by coefficient descending and fill each to its cap
until total mass 1 is placed — exact because the feasible set is the base polytope of a polymatroid.
Vertex enumeration was retired because its cost grows combinatorially with M.

### MeTTa Integration

- **Package:** `hyperon`
- **Active implementation:** `certification/metta_bridge.py` and `certification/metta_storage.py`
- **Persistence:** `data/certificates.metta`

## Documentation

- `generator/README.md`: skill-generator and MDN training/evaluation
- `docs/GENERATOR_TRAINING_PIPELINE.md`: skill-generator train/val/test pipeline, exact commands, and file outputs
- `data/README.md`: rollout and candidate-set data schemas
- `docs/CERTIFICATE_STORAGE.md`: certificate schema and MeTTa atom format
- `docs/ZERO_SHOT_PROTOCOL.md`: full-simplex and MDN_WX reuse protocol
- `docs/INTEGRATION_REPORT.md`: integration and validation report
- `docs/METTA_INTEGRATION.md`: MeTTa and Hyperon integration notes
- `docs/IPS_DR_LOGGED_TRAINING.md`: probability-aware logged-data workflow for IPS/DR checkpoints
- `docs/MULTI_POLICY_GENERATOR.md`:  policy conditioned skill-generator train/val/test pipeline, exact commands, and file outputs
- [MeTTa Python Integration Guide](https://metta-lang.dev/docs/learn/tutorials/python_use/metta_python_basics.html)

## Future Work

- Retrain the MDN under SASP and validate held-out metrics; the committed checkpoint is pre-SASP.
- Exercise the MDN on a testbed with more than two objectives. The support head, certification chain,
  certificate schema and MeTTa storage are all correct at any `M >= 2`, but MO-LunarLander only
  provides `[Safety, Fuel]`, so M > 2 is currently covered by tests rather than by a live environment.
- Add MetaMo integration for dynamic weight management and risk budgets.
- Explore cross-paradigm skill sources through logic macros and evolutionary programs.
- Expand benchmark comparisons against MORL baselines.
<<<<<<< HEAD
=======



>>>>>>> 6e90d658 ( document the workflow)
