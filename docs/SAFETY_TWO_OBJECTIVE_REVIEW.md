# Two-objective benchmark restart

## Workspace

This worktree is `subrep-two-objective`, branch `two-objective-benchmark-clean`,
based on cleaned benchmark commit `19132ea`. It preserves the existing history.
It shares Git history with the other worktrees but has its own checked-out files.
Generated datasets and the copied policy checkpoints are ignored by Git.

The collector supports two objectives and the separate-critic Lagrangian model.
The new `demo.run_two_objective_mdn` and `demo.compare_two_objective_support`
entry points implement the two-objective workflow. See SAFETY_TWO_OBJECTIVES.md
for the protocol and small end-to-end smoke command. The legacy contextual
runner remains the three-objective entry point.

## Review of the supplied two-objective PDF

The old report already includes admissions, fixed-policy/random baselines,
Pareto analysis, a priority-shift reuse curve and a certification ablation.
Its pipeline uses CDS/PDS without a learned MDN region. PDS admissions do not
by themselves establish MDN-based regional certification.

Other differences to resolve:

- PDS epsilon was 1.0 rather than the later experiments' 0.2. Match the
  payoff/motive scaling convention before comparing epsilon values.
- The old report uses task/safety profiles (0.9/0.1 in the legacy code).
  The newer convention is balanced plus one profile per objective with 0.8
  on the emphasized objective. For two objectives use three profiles.
- Legacy collector safety costs/task returns are discounted motive totals.
  Report undiscounted execution cost and task return separately from discounted
  certification scores, consistently with the revised three/four-objective reports.
- Add goal success and fallback rates alongside scalarized scores and reuse.
- Distinguish global and regional admissions from actual regional selections.
- Compare full-simplex, fixed-region and learned-region certification using the
  same candidates, contexts, scaling and selection rules.
- Report all objectives in ablations; distinguish gate rejection from selection
  outside a certificate's region. A combined gate-removal experiment is not a
  separate CDS-versus-PDS ablation.
- Relative certification is not an absolute safety guarantee. Replace generic
  'unsafe candidate' claims with measured cost comparisons and declared limits.
- Keep training, development, and final evaluation contexts disjoint. Group
  uncertainty estimates by context, not repeated priority queries.

## Legacy context audit

On 2026-12-08 the local `subrep/data` folders contained:

| Folder suffix | Records | Reset-seed range |
|---|---:|---|
| seed42_ctx100_lagrangian | 100 | 45–144 |
| seed43_ctx100_lagrangian | 100 | 44–143 |
| seed44_ctx100_lagrangian | 100 | 45–144 |

Together these contain 300 records but only 101 distinct reset seeds. Exact
provenance linking these files to every PDF table has not been established.
Do not describe these records as 300 independent contexts or three independently
trained policy seeds. The replacement evaluation should use 300 distinct contexts.

## Replacement experiment

Keep eight nonbaseline candidates plus idle, yielding 2,400 candidate/context
combinations over 300 distinct evaluation contexts. Copy the existing PPO
monitored v1 and Lagrangian episodecost v3 checkpoints locally; these are an
updated policy pair, not an exact reproduction of the legacy experiment.

Before a large new collection, generalize the contextual comparison to two
objectives and validate scaling, MDN dimensions, certificate region storage,
raw execution measurements and disjoint splits in a small end-to-end run.
Then collect training data, train the MDN/support head, freeze settings, and
evaluate on unused contexts.

Use the same report sections as the three/four-objective reports: setup,
admissions and region use, execution outcomes, baselines, Pareto analysis,
priority-shift reuse, ablations, limitations and conclusion. Include two main
figures (Pareto and reuse); retain additional diagnostics as supplementary.
Consistent structure does not imply matching results or controlled causal
comparisons across objective counts.
