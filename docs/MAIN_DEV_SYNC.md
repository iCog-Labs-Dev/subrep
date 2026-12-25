# Synchronizing main into the integration branch

This merge brings `main` at `53d7f1c` into `dev` at `2d04d59`.

## Included changes

- Generator training and evaluation improvements, context-grouped dataset splits,
  multi-policy prediction, candidate filtering and their tests.
- Auxiliary-first MDN training and optional outcome-based alpha and margin-based
  support-head training.
- Fresh spawned workers for effect-table measurement, avoiding inherited Torch
  thread pools on Linux.
- Documentation and ignore rules from both branches.

## Integration behavior preserved

The MetaMo and OmegaClaw adapters, certification gates, skill library, frozen
experiment settings and integration checkpoints are unchanged from `dev`.
The CI workflow continues to test both integrations and require MetaMo.

`main` contains a different `models/pilot_ppo.pt`, with different learned tensor
values, not only different metadata. This merge intentionally keeps the `dev`
checkpoint used for the integration evaluations. It also keeps `dev`'s
`demo/run_full_pipeline.py` and its tests: `main`'s revised demo is paired with the
other checkpoint, and combining it with the retained checkpoint failed the
PDS trade-off regression. Switching that checkpoint/demo pair should be a
separate evaluated change.

Training workflows do change: candidate-set and probability-aware training now
train auxiliary features before alpha, with the documented legacy option
available for reproduction. The optional trainers are not automatically run.
Candidate collection now defaults to running until the environment ends instead
of a 200-step cap; supply `--max-steps 200` when reproducing the older collection
setup. Existing integration rollout settings remain unchanged.

## Validation

The combined `tests/`, OmegaClaw and MetaMo–OmegaClaw suites passed:
2,270 tests passed and 2 expected failures, with no skips. The 6 WebSocket tests
passed separately with local socket access enabled: 2,276 passing tests total.
The run used Python 3.12, `SUBREP_REQUIRE_METAMO=1`, and
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

Automated tests
cover simulated execution and the WebSocket protocol; they are not a new
real-provider OmegaClaw evaluation or a rerun of the published benchmark.
