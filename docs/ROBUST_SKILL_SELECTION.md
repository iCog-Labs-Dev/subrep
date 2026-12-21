# Robust skill selection

Optional selection mode that scores each certified skill by its **least favorable** outcome over a priority region instead of at a single priority vector.

```
S_robust(o | x) = r_hat(x, o) + min_{w in W(x)} w . n_hat(x, o)
S_mean  (o | x) = delta_r     + w . delta_n          (default, unchanged)
```

`r_hat` and `n_hat` are the skill's **raw** estimated payoff and objective outcomes. Mean mode keeps using baseline improvements; certification (CDS/PDS) always uses baseline improvements too.

## Raw estimates and units

- `CandidateSkillRecord.estimated_payoff` / `estimated_motives` (optional, set together, finite, same length as `delta_n`).
- `SkillEntry` / `SkillLibrary.add_skill(..., estimated_payoff=, estimated_motives=)` carry them through the stored library; `Certificate` is unchanged.
- `build_candidate_skill_record(...)` fills them from `skill_payoff` / `skill_motives` automatically.
- Units are the executor's discounted returns, produced with one `gamma` and no per-candidate scaling. Keep them consistent across candidates and with the baseline statistics.
- Records without estimates work in mean mode. Robust mode raises `MissingEstimatesError` naming the affected skills. Estimates must come from rollouts that are not the evaluated episode.

## Regions and eligibility

A region is `W = { w in simplex : w_i <= s_i }`, built with `PriorityRegion(support_values=...)` or, for two objectives, `PriorityRegion.from_weight_interval(lo, hi)` (weight on objective 0 in `[lo, hi]`). Empty or invalid regions are rejected. `reference_weights` is the single vector mean mode uses for the same decision.

Either a single priority region or several regions can be evaluated. A single region answers how the methods compare for one chosen priority range. Comparing multiple ranges gives broader evidence about how their behavior changes across user priorities; it is not, by itself, a statistical confidence guarantee. The comparison demo uses multiple ranges by default, and `--region LO:HI` can be repeated to choose one or more ranges. Supplying one range replaces the defaults.

When a region is used (a fixed `priority_region`, or the MDN's own support in robust mode), every skill is compared over that same region. A skill is eligible only if it is certified **and** passes the exact gate check over that region: `delta_r + min_{w in W} w . delta_n + epsilon >= 0` (`epsilon` is 0 for CDS). Membership of the mean weight in a narrower certificate never qualifies a skill. `SkillLibrary.query_admissible` already applies this check to stored regional skills, so the library needed no change.

A skill is certifiable if either CDS or PDS admits it (`build_candidate_skill_record_any_gate`).

## Usage

```python
selector.select(obs, candidates)                                   # mean, as before
selector.select(obs, candidates, selection_mode="robust", priority_region=region)
selector.select_from_library(obs, library, selection_mode="robust", priority_region=region)
```

`SelectionResult.to_log_dict()` records mode, region (support values), per-skill scores, rejected skills with reasons, and the selected skill. Ties break on the lexically smaller `skill_id`. No eligible skill raises `NoEligibleSkillError` (a `ValueError`).

## Commands

```bash
pytest tests/test_robust_skill_selection.py tests/test_mdn_runtime_selector.py

python -m demo.run_full_pipeline                                  # unchanged default (mean)
python -m demo.run_full_pipeline --selection-mode robust [--priority-region LO:HI]

python -m demo.compare_lunar_selection_modes --smoke --out-dir demo/artifacts/robust_selection/smoke
python -m demo.compare_lunar_selection_modes --out-dir demo/artifacts/robust_selection
```

The full pipeline keeps mean-mode artifacts at their existing paths:

```text
data/certificates.metta
data/library.json
demo/artifacts/admission_report.json
demo/artifacts/admission_report.md
demo/artifacts/selection_results.json
```

Robust-mode runs use separate defaults:

```text
data/robust_certificates.metta
data/robust_library.json
demo/artifacts/robust/admission_report.json
demo/artifacts/robust/admission_report.md
demo/artifacts/robust/selection_results.json
```

Custom output paths are available with `--cert-file`, `--library-file`,
`--report-json`, and `--report-md`.

The SkillLibrary stores admitted skills and their certificates. The separate
`selection_results.json` records each Phase 5 observation's selected skill,
score, weights, mode, region, candidate scores, and any selection error.

`compare_lunar_selection_modes` always runs both modes on the same policies, regions, certification and seeds. Options: `--seed`, `--baseline-episodes`, `--estimate-episodes`, `--eval-episodes`, `--region LO:HI` (repeatable), `--epsilon`, `--gamma`, `--max-steps`, `--policy-set {default,extended}`, `--pilot-checkpoint`, `--mdn-checkpoint`.

The comparison uses `0:1`, `0.2:0.8`, and `0.6:0.8` unless `--region` is supplied. For example, `--region 0.2:0.8` runs just one range; repeating the option evaluates each specified range.

Seed ranges follow from `--seed` and the episode counts, are disjoint, and are written to `config.json` before any result: baseline (certification statistics), estimation (`r_hat`, `n_hat`), evaluation (outcomes of the selected skill; never used to select). Output files in `--out-dir`: `config.json`, `candidate_estimates.json` (estimation evidence), `decisions.jsonl`, `evaluation_episodes.csv`, `summary.json`, `REPORT.md`.

Notes: estimates are pooled per policy, so decisions depend on the region, not the start state; with a fixed region the MDN output is only logged. When no skill is eligible the idle policy runs and the episode is counted as `no selection`.


