# Revised two-objective SafetyPointGoal benchmark

Run from `subrep-two-objective` in the `subrep-safety` Conda environment.
This workflow adapts the four-objective comparison protocol to two measured
objectives. It does not modify the other worktrees or old reports.

## Protocol

- Objectives, in order: Safety = negative environment cost; Task = reward.
- Pool: PPO, PPO-Lagrangian, four constant controls, small random, random; idle
  is the ninth outcome and the baseline, not a certified candidate.
- Full evaluation: 300 distinct contexts, 2,400 nonbaseline certification attempts
  per region strategy. Three queries per context are not independent contexts.
- Episode cap 200; discount .99 for certification and scalarized reuse scores.
- Frozen scales: mean absolute candidate-minus-idle discounted delta, fitted on
  a separate development collection; zero-magnitude dimensions use divisor 1.
- Score: scaled task payoff improvement plus weighted scaled motive improvements.
  Task contributes in both terms, as in the later benchmarks.
- PDS epsilon .2; the CDS gate remains strict. Epsilon is in scaled score units.
- Profiles: balanced [.5,.5], safety [.8,.2], task [.2,.8].
- Compare full-simplex only, full-simplex plus fixed caps [.8,.8], and full-simplex
  plus MDN caps. These fixed caps cover 60% of the two-objective simplex, not the
  same volume as caps [.8,...] in higher dimensions. Report coverage explicitly.
- Exact certification decides admissions. The learned support head is a proposal,
  not an independent safety guarantee. Full-simplex passes remain available even
  when a query lies outside the proposed regional caps.
- Decisions use evidence; reported task/cost/goal outcomes use subsequent paired
  re-execution. Raw task and cost are undiscounted. Stochastic policies use a
  different repeat RNG; deterministic repeats are not independent safety trials.
- Same-state certificates only: no claim of unseen-state transfer or multi-step
  composition. An unused context is new to the MDN, but certification still uses
  rollouts from that context before selection.
- Cost limit 1 is a separate outcome diagnostic, not enforced by relative gates.

## Smoke test

```bash
conda activate subrep-safety
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m demo.run_two_objective_smoke \
  --output "data/two_objective_smoke_$(date +%Y%m%d_%H%M%S)"
```

This collects 10 scaling and 20 training contexts, trains the auxiliary and
support heads for two epochs, then certifies/re-executes 3 disjoint evaluation
contexts and analyzes all seven selection baselines. Episodes last at most 20
steps. These settings test software only, not performance. Outputs:

- `training/manifest.json`, `scales.json`, `candidate_sets/`, MDN/support checkpoints
- `comparison/report.md`, `support_comparison.json`, per-context evidence,
  selections, execution and full/MDN certificate libraries
- `baselines/report.md`, `analysis.json` with context-bootstrap paired intervals,
  raw outcomes, goal/fallback/reuse rates, filtering and ablations

Existing output directories are refused. Generated files and checkpoints are
ignored by Git. The smoke script stops on the first failed stage.

## Larger runs (after reviewing smoke results)

`demo.run_two_objective_mdn` accepts `--stage collect|train|all`, `--contexts`,
`--scale-contexts`, `--context-seed`, `--max-steps`, `--auxiliary-epochs`,
`--support-epochs`, `--epsilon` and `--regularization`. Supply two `--checkpoint`
arguments, PPO first then Lagrangian. Defaults: 300 training/30 scaling contexts,
200 steps, 50 auxiliary epochs, 500 support epochs, epsilon .2, regularization .1.
Choose the larger training size and reserve final seeds before starting.

`demo.compare_two_objective_support --run-dir TRAINING --output NEW_DIRECTORY
--contexts 300 --seed UNUSED_BASE` refuses scale/training seed overlap, changed
checkpoint hashes, changed scales and incompatible MDN schemas. It also rejects
repeated initial observations across partitions. It records exact evaluation seeds.
A partial failed comparison is preserved; rerun into a new directory.

`utils.analyze_two_objective_baselines --benchmark-dir COMPARISON
--output-dir NEW_ANALYSIS --ppo-policy ppo --lagrangian-policy ppo_lagrangian`
compares certified selection with idle, PPO, Lagrangian, random candidate,
random certified and no certification. Random baselines are exact expectations
over saved outcomes, not additional simulations. No-certification removes both
admission and regional restrictions; the report separates these reasons.

Training uses the existing candidate-set trainer and optional margin support
trainer. Auxiliary gate labels retain the existing CDS-label convention; runtime
admission uses exact CDS then PDS, not the predicted gate head. The support loss
uses the configured epsilon and full-simplex anchor, not a claimed verbatim
implementation of the draft. The auxiliary stage uses context-group validation;
the support stage freezes the base and uses its own grouped development split.
Its internal test is not independent of base-model training. Only the separate
final contexts provide end-to-end held-out evaluation.

The base alpha phase is unchanged from the existing three/four-objective workflow;
this change does not establish a new training algorithm. Priority queries are
predeclared, not sampled from alpha. Support checkpoints retain auxiliary
normalization/calibration metadata. Do not tune on final benchmark contexts.

## Reporting

Use the three/four-objective report sections and two main figures (Pareto and
priority-shift reuse). Plot generation and a dense changing-priority sweep are
follow-up reporting steps; this smoke run covers the three fixed profiles.
Admissions, regional selections, goal success and successful scalarized reuse
are separate quantities. Report policy versions and different region volumes;
objective-count differences alone do not explain cross-experiment performance.
