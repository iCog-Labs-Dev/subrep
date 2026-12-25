# Data Artifacts

The repo uses several generated data formats:

- raw rollout records for the `SkillGenerator`,
- policy-conditioned candidate records for the multi-policy `SkillGenerator`,
- same-context candidate-set records for MDN training and evaluation.

Generated datasets are ignored by git and should be regenerated locally unless
attached as an external artifact.

> **Datasets collected before `fix/lunar-lander-fuel-reward-sign` are stale.**
> The wrapper negated the engine-cost sum, inverting the `Fuel` motive. A positive
> `motives[1]` on a rollout that fired an engine marks an old-mapping file; the
> corrected value is always `<= 0`. Recollect before training an MDN, and retrain
> `models/mdn_auxiliary_best.pth`. Safety-Gymnasium rollouts use a separate
> adapter and are unaffected.

## Raw Rollout Records

Default path:

```text
data/raw/*.npz
```

Collect raw rollout records:

```bash
python -m data_collector.collect
```

Per-file schema:

| Key | Shape | Description |
|---|---:|---|
| `obs` | `(8,)` | Initial MO-LunarLander observation |
| `payoff` | scalar | Discounted scalar payoff |
| `motives` | `(2,)` | Discounted `[Safety, Fuel]` motive returns |
| `skill_id` | scalar/string | Policy or skill identifier |
| `terminated` | scalar/bool | Whether the episode ended naturally |
| `behavior_probability` | scalar/float, optional | Behavior-policy probability when available |

These records train `models/generator.pt` through supervised payoff/motive
regression. `generator/train_generator.py` splits them into train (75%),
validation (12.5%), and test (12.5%) sets by filename, persisting the
assignment to `data/generator_split_manifest.json` so evaluation scripts
read back the same split rather than recomputing it. See
`docs/GENERATOR_TRAINING_PIPELINE.md` for the full training/evaluation
sequence.

## Multi-policy Candidate Records

Default path:

```text
data/raw_mixed/*.npz
```

Collect one measured rollout from each of the nine registered policies for
1000 shared starting contexts:

```bash
python -m data_collector.collect_mixed_generator_data --episodes 1000 --save-dir data/raw_mixed --seed 42
```

`--episodes` counts starting contexts, not total rollout files. This collection
produces 9000 `.npz` files for 1000 contexts with complete collection coverage.
Use a fresh `data/raw_mixed` directory because the collector refuses to overwrite
an existing rollout file.

Per-file schema:

| Key | Shape | Description |
|---|---:|---|
| `obs` | `(8,)` | Initial MO-LunarLander observation |
| `payoff` | scalar | Discounted scalar payoff |
| `motives` | `(2,)` | Discounted `[Safety, Fuel]` motive returns |
| `skill_id` | scalar/string | Candidate policy identifier |
| `policy_id` | scalar/int | Stable policy ID used by the conditioned model |
| `context_seed` | scalar/int | Shared reset seed |
| `collector_seed` | scalar/int | Collection seed |
| `policy_checkpoint` | scalar/string | Pilot checkpoint path |
| `checkpoint_sha256` | scalar/string | Pilot checkpoint provenance |
| `gamma` | scalar/float | Discount factor |
| `step_count` | scalar/int | Executed step count |
| `stop_reason` | scalar/string | Episode stop reason |
| `terminated` | scalar/bool | Whether the episode ended naturally |
| `behavior_probability` | scalar/float, optional | Behavior-policy probability |

The multi-policy training pipeline uses these records to save
`models/multi_policy_generator.pt`, `models/observation_only_baseline.pt`, and
the context-disjoint train/validation/test assignment in
`data/mixed_split_manifest.json`. Keep the corrected `[Safety, Fuel]` outcome
mapping consistent across collection and training.

## Candidate-Set Records

Default paths:

```text
data/mdn_candidate_sets/*.npz
data/mdn_candidate_sets_eval/*.npz
```

Candidate-set records are the preferred MDN input because each file contains
multiple candidate outcomes from the same starting context.

Collect training candidate sets:

```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 10000 --prefix seed10000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 11000 --prefix seed11000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets --seed 12000 --prefix seed12000
```

Collect held-out candidate sets:

```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 3000 --prefix seed3000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 4000 --prefix seed4000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 5000 --prefix seed5000
```

These produce context seeds 3001-6000, separated from SkillGenerator training
seeds 42-2041. Use a fresh directory when replacing an older evaluation set.


Per-file schema:

| Key | Shape | Description |
|---|---:|---|
| `context` | `(8,)` | Shared initial observation |
| `context_seed` | scalar/int | Reset seed used for the shared context |
| `candidate_skill_ids` | `(K,)` | Candidate policy identifiers |
| `candidate_payoffs` | `(K,)` | Discounted scalar payoff per candidate |
| `candidate_motives` | `(K, 2)` | Discounted `[Safety, Fuel]` returns per candidate |
| `terminated_flags` | `(K,)` | Candidate terminal flags |
| `behavior_probabilities` | `(K,)` | Candidate behavior probabilities or `NaN` |
| `step_counts` | `(K,)` | Executed step count per candidate |
| `stop_reasons` | `(K,)` | Stop reason per candidate rollout |

## Generated Pipeline Outputs

The demo pipeline writes:

```text
data/certificates.metta
data/library.json
demo/artifacts/admission_report.json
demo/artifacts/admission_report.md
```

These files are run outputs. Regenerate them with:

```bash
python -m demo.run_full_pipeline
```

If a SASP-compatible `models/mdn_policy_best.pth` is present, the admission report records
`mdn_source: trained_checkpoint`. If it is missing or predates SASP, it records `mdn_source: stub`.

## Optional Safety-Gymnasium Rollout Records

Default path:

```text
data/safety_gymnasium_rollouts/*.npz
```

Collect SafeRL candidate rollouts:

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

Per-file schema:

| Key | Shape | Description |
|---|---:|---|
| `env_id` | scalar/string | Safety-Gymnasium environment ID |
| `context` | `(obs_dim,)` | Shared initial observation |
| `context_seed` | scalar/int | Reset seed used for the shared context |
| `candidate_skill_ids` | `(K,)` | Candidate policy identifiers |
| `candidate_payoffs` | `(K,)` | Discounted task payoff per candidate |
| `candidate_motives` | `(K, 2)` | Discounted `[Safety, Task]` returns, where `Safety = -cost` |
| `candidate_safety_costs` | `(K,)` | Positive discounted safety cost |
| `candidate_task_returns` | `(K,)` | Discounted task reward |
| `step_counts` | `(K,)` | Executed step count per candidate |
| `stop_reasons` | `(K,)` | Stop reason per candidate rollout |

If `--ppo-checkpoint` is provided and the checkpoint exists,
`ppo_deterministic` is included as an additional candidate. Without that
checkpoint, the collector still runs the simple-policy pilot and the PPO
baseline is reported as `n/a`.

Certify collected SafeRL rollouts:

```bash
python -m demo.run_safety_gymnasium_pipeline \
  --rollout-dir data/safety_gymnasium_rollouts \
  --pds-epsilon 1.0
```

This uses `zero_action` as the same-context baseline, computes `delta_r` and
`delta_n` for the remaining candidates, runs CDS/PDS, stores only admitted
certificates, and writes:

```text
data/safety_gymnasium_certificates.metta
data/safety_gymnasium_library.json
demo/artifacts/safety_gymnasium_admission_report.json
demo/artifacts/safety_gymnasium_admission_report.md
```

## Tests

```bash
python -m pytest tests/test_data_collector.py tests/test_mdn_data_adapter.py tests/test_safety_gymnasium_pipeline.py -v
```