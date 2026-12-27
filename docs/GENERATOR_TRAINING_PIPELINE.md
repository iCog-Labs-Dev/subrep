# SkillGenerator Training/Evaluation Pipeline

Documented, rerunnable pipeline for training and evaluating the neural
`SkillGenerator` (`generator/skill_generator.py`). No changes are made to
`certification/*` or `baseline/*` -- this pipeline only feeds real,
already-computed outcomes into those existing modules and reports what
comes back.

The generator trains on `data/raw` (single-policy, `ppo_deterministic`
rollouts) only, and `data/raw_mixed` (multi-policy) reuses one starting context across
multiple policies -- see
`generator/README.md`.

## 1. Collect training data

```bash
python -m data_collector.collect --episodes 2000 --save-dir data/raw --seed 42
```

This produces training context seeds 42-2041. The report later checks evaluation
seeds against the training `.npz` files before producing results.

## 2. Collect held-out evaluation data (non-overlapping seeds)

The collector uses `context_seed = --seed + context_index` with indices 1-1000.
Use these ranges after training seeds 42-2041; the report also checks the
evaluation seeds against every training `.npz` file before producing results:
```bash
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 8000 --prefix seed8000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 9000 --prefix seed9000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 10000 --prefix seed10000
```

These runs produce disjoint context-seed ranges 8001-9000, 9001-10000, and
10001-11000. Keep only the intended held-out files in this eval directory. For
training data in a different location, pass `--training-data-dir` to the report
command.

## 3. Train

```bash
python -m generator.train_generator --data-dir data/raw --output models/generator.pt
```

Splits collected files into train (75%), validation (12.5%), and test
(12.5%) sets by filename, saves the assignment to
`data/generator_split_manifest.json`, trains on the train split only,
tracks validation loss for model selection and early stopping, and writes
mid-training checkpoints (`models/generator_checkpoint.pt`) as new best
epochs are found. Device (GPU/CPU) is selected automatically.

## 4. Evaluate prediction error on the held-out test split

```bash
python -m generator.evaluate_generator_mse --model-path models/generator.pt --data-dir data/raw
```

Reads back the manifest from Step 3 and evaluates only the records labeled
`"test"`. Reports payoff MSE and each motive feature's MSE (Safety, Fuel)
separately, and compares the trained model against a mean-outcome baseline
(the training set's mean payoff/motives, predicted for every input,
ignoring the state) -- a model that does not beat this baseline has not
demonstrably learned a useful, state-dependent pattern.

## 5. Certification-focused report on held-out seeds

```bash
python -m generator.evaluate_generator_report --model-path models/generator.pt --eval-dir data/mdn_candidate_sets_eval
```

The evaluator reads every `.npz` file in `--eval-dir`; the three runs above are
therefore evaluated together (3,000 contexts total). Keep only the intended
held-out files in that directory. For every context, it certifies every real candidate
outcome under the unmodified `CDSGate` and `PDSGate`, reporting each
separately: `cds_admission_rate` (unconditionally beneficial, zero
tolerance) and `pds_admission_rate` (usable under permitted trade-off --
the operative admission decision, since PDS with `epsilon >= 0` is a
relaxation of CDS: `cds_admit` always implies `pds_admit`). Rejection
reasons are tracked against PDS only, since a PDS rejection is what
actually excludes a candidate. Also reports the generator's predicted
payoff correlated against the real `ppo_deterministic` outcome (the only
skill the generator's training data covers), plus average predicted vs.
actual payoff and motives, and a comparison of `ppo_deterministic` against
the five non-neural candidate policies.

## 6. Does more training data help?

For example, compare 1,000, 3,000, and 5,250 training records from a 7,000-record
source pool. The command derives the minimum pool from the largest size and the
12.5% validation/test holdouts, reuses those holdouts for every model, and
compares each model with a mean predictor computed from its own training subset.
If the input lacks the required data, it reports the estimated minimum and
prints a safe append command for the current data directory. The collector
continues episode numbering for the selected prefix and uses reproducible
episode-specific seeds. The message also provides an isolated-dataset option;
context-grouped splitting can require more records than the estimate.

```bash
python -m generator.compare_dataset_sizes --data-dir data/raw --sizes 1000 3000 5250 --epochs 150 --patience 10
```

Set `--validation-fraction` and `--test-fraction` to change the holdout
proportions. The input-pool size is calculated automatically from the largest
requested training size and those fractions. Contexts with matching starting
observations remain together in one split.

The shared holdouts are saved once under
`data/dataset_size_comparison_rollouts/fixed_split/{test,validation}/`.
Each requested training subset is saved under
`data/dataset_size_comparison_rollouts/size_N/train/`; no training-pool copy or
split manifest is written. The JSON results and Markdown analysis report are
written to `demo/artifacts/`; plots are written to
`plots/dataset_size_comparison/`. These generated outputs are ignored by git.

## Rerunning end to end

```bash
python -m data_collector.collect --episodes 2000 --save-dir data/raw --seed 42
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 8000 --prefix seed8000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 9000 --prefix seed9000
python -m data_collector.collect_candidate_sets --contexts 1000 --save-dir data/mdn_candidate_sets_eval --seed 10000 --prefix seed10000
python -m generator.train_generator --data-dir data/raw --output models/generator.pt
python -m generator.evaluate_generator_mse --model-path models/generator.pt --data-dir data/raw
python -m generator.evaluate_generator_report --model-path models/generator.pt --eval-dir data/mdn_candidate_sets_eval
```

## Files in this pipeline

| File | Role |
|---|---|
| `generator/dataset_split.py` | Computes and persists the train/val/test file assignment |
| `generator/train_generator.py` | Trains on train split, selects best checkpoint via val split |
| `generator/evaluate_generator_mse.py` | Test-split MSE per feature, vs. mean-outcome baseline |
| `generator/evaluate_generator_report.py` | CDS or PDS admission, rejection reasons, baseline comparison, on held-out seeds |
| `generator/compare_dataset_sizes.py` | Test MSE across multiple training-data sizes, fixed val/test |
| `generator/skill_generator.py` | Model definition (unchanged) |
| `certification/*`, `baseline/*` | Reused as-is; not modified |


## Multi-policy extension (separate from the single-policy pipeline above)

The legacy commands and `data/raw` workflow above are unchanged. The policy-conditioned extension uses `data/raw_mixed` and a separate context-level split manifest; each starting context contains outcomes for all nine known candidate policies.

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

The outputs are, respectively: `data/raw_mixed/*.npz`; `models/multi_policy_generator.pt`, `models/observation_only_baseline.pt`, and `data/mixed_split_manifest.json`; `reports/multi_policy/prediction_metrics.json`; `reports/multi_policy/dataset_size_metrics.json`; `reports/multi_policy/motive_weights.json`; `reports/multi_policy/filter_metrics.json` and `reports/multi_policy/results_summary.md`; `reports/multi_policy/generator_evaluation_report.json`; and `reports/multi_policy/live_filter.json`.

Training creates a context-disjoint train/validation/test split, then trains the policy-conditioned and observation-only comparison models. The conditioned model standardizes payoff, Safety, and Fuel targets before calculating training loss and forces the `noop` policy's Fuel prediction to zero. Evaluation reports held-out overall and per-policy metrics; the size comparison fixes validation and test contexts while varying complete training contexts.

Offline and live filtering require exactly one weight source. Use `--equal-weights` for equal Safety/Fuel weights, or `--ranking-config reports/multi_policy/motive_weights.json` after the optional validation-tuned weight experiment. Supplying neither option or both options is an argument error. The offline filter uses previously measured outcomes; the live filter executes only the selected candidates and measures an idle baseline directly. CDS/PDS admission is always applied to measured rollouts, not generator predictions.

See [`MULTI_POLICY_GENERATOR.md`](MULTI_POLICY_GENERATOR.md) for detailed command usage, configurable paths, and interpretation.
