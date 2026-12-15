# Conditioning the MDN on MetaMo

Until now MetaMo's weights went straight into SubRep's selection (the **direct mapping**), and the
Motive Decomposition Network saw only the lander's 8-number observation, was trained on a
hand-written schedule, and fed side reports. This note describes an MDN that reads MetaMo's
motivational state, how it is trained from MetaMo's weights and measured outcomes, and the optional
mode in which SubRep decides with it. After the comparison was reviewed, this mode became the
integration's default on MO-LunarLander (`demo/run_lunar_lander_metamo.py`; `--mode direct` runs
the direct mapping). It needs this checkpoint, `models/lunar_metamo_mdn.pth`, and the setup it was
trained with: the epsilon scale on, the task risk and the training appraisal scales (§3). A missing
or incompatible checkpoint stops the run; it never falls back silently.

The code is in `bridge/mdn_context.py`, `bridge/mdn_priorities.py`, `bridge/mdn_controller.py` and
`experiments/lunar_lander_mdn/`; how one step runs is in `bridge/README.md` ("The optional MDN
mode"), and the reproduction commands in `experiments/lunar_lander_mdn/README.md`. The frozen
comparison with the direct mapping is in `docs/lunar_lander_mdn_comparison.md`.

## 1. Inputs: only what is known before the decision

| Group | Features | Count |
|---|---|---|
| Environment | the start observation | 8 |
| MetaMo goals | G, in MetaMo's order (Individuation … Social) | 8 |
| MetaMo modulators | M, in MetaMo's order (Valence … Securing) | 6 |
| Recent feedback | the last outcome as MetaMo appraised it (novelty, conduciveness, risk, effort), whether that skill was admitted, `has_feedback` (0 on a sequence's first step) | 6 |

28 inputs, named by the governor (`MetaMoGovernor.context_features()`), normalised with statistics
fitted on the training rows and stored in the checkpoint. They are read before certification; the
governor's state changes only after the selected skill flies, so no input holds the current step's
outcome (`tests/test_bridge_mdn_context.py`).

## 2. Targets: MetaMo guides, measured outcomes adjust

For one decision, with A the skills the direct mapping admitted (its own ε, the task-failure guard
first):

- `pick(w)` is SubRep's choice under weight w: the best Δr + w·Δn in A, ties to the lowest id;
- `gain(w)` is that skill's **measured** Δr + w·Δn on the start s + 10000, which the gates never saw;
- `W*` is the set of weights (a lattice of step 0.001) whose own pick held up there: gain(w) ≥ 0.

| Target | Formula | What it means |
|---|---|---|
| Dirichlet mean | w_target = normalise((1 − λ)·w_meta + λ·centroid(W*)), or w_meta when W* is empty | MetaMo's weight anchors it; the weights whose picks held up pull it |
| Concentration | α* = κ·w_target | κ is a fixed setting (below) |
| Support region | s*ᵢ = max(max over W* of wᵢ, w_meta,ᵢ); no target when W* is empty | the smallest box holding every weight whose pick held up, plus MetaMo's own; Σs* ≥ 1 by construction |

A decision with nothing admitted, or only the noop, carries no outcome target: no choice depended
on w. The episode cache holds every skill's outcome on the unseen start, so every action's outcome
is known and no propensity weighting is needed; the doubly-robust estimator is for logs where only
the chosen action's outcome is known.

**Why κ is not learned.** MetaMo's weights are a deterministic function of (G, M); fitting the
Dirichlet's likelihood to them would drive κ to infinity and collapse CVaR to a single score. κ is
chosen by the rule below instead. It matters: a more concentrated distribution has a higher tail, so
CVaR admits more (§4).

**Loss.** Log-MSE on α plus MSE on s where a row has a support target; Adam, learning rate 0.003,
hidden size 64, early stopping on the validation rows (patience 300).

## 3. Data: different motivational states, development starts only

Starts 100000–100399 for training and 200000–200099 for validation, none used before; flights from
s + 10000. Each split runs four regimes over every sequence of ten starts, each with a fresh
governor, driven by the direct-mapping controller:

| Regime | How | Training rows | Securing above 0.75 |
|---|---|---|---|
| Natural | the loop as it is | 400 | 4 % |
| Varied goals | initial goals jittered by up to ±0.2 per sequence | 400 | 7 % |
| Sustained caution | the noop flies for the first 5 decisions, whatever SubRep selected | 400 | 58 % |
| Recovery | 3 forced noop flights, then normal decisions | 400 | 42 % |

Forced flights shape MetaMo's feedback only. Each row records `forced`, SubRep's own selection, and
the skill that flew; forcing exists only in `collect.py`, and the comparison runner has no way to
force a flight (`tests/test_lunar_lander_mdn_experiment.py`). The final comparison's starts
(300000–300299) are never read before the settings are frozen.

## 4. Choosing λ and κ

Fixed in `development_settings.json` before training: for each λ ∈ {0, 0.25, 0.5} and
κ ∈ {20, 50, 100}, train, then run the MDN mode over the ten validation sequences (held-out); drop
pairs that fail the coverage thresholds (MetaMo's weight inside the region on ≥ 90 % of decisions,
refusals ≤ 10 %); keep the highest landed rate, then the lower fuel use, then the smaller κ.

| λ | κ | validation loss | landed | mean flown fuel | CVaR-only admissions |
|---|---|---|---|---|---|
| 0 | 20 / 50 / 100 | 0.009 / 0.011 / 0.010 | 0.86 | −128.4 | 78 / 116 / 135 |
| 0.25 | 20 / 50 / 100 | 0.017 / 0.018 / 0.016 | 0.86 | −127.6 | 76 / 125 / 152 |
| 0.5 | 20 / 50 / 100 | 0.033 / 0.032 / 0.032 | 0.87 | −127.4 | 82 / 138 / 166 |

Every pair passed coverage (MetaMo's weight inside the region on every decision, no refusals). The
rule chose **λ = 0.5, κ = 20**, stopped at epoch 856: training loss 0.031, validation loss 0.033.
The landed rates differ by one decision in a hundred, so the choice rests mostly on the tie-breaks.
The checkpoint is `models/lunar_metamo_mdn.pth` (version `2.0`, SHA-256 `d4f8efb3…`), with this
table, the data fingerprint and the MetaMo commit (`4171b1d`) in its metadata.

## 5. Controlled examples

On start 400000, which no split uses, from MetaMo's starting state, one input at a time
(`experiments/lunar_lander_mdn/examples.py`):

| Securing | MetaMo Safety weight | MDN mean Safety weight | | Self goal | MetaMo | MDN |
|---|---|---|---|---|---|---|
| 0.50 | 0.632 | 0.551 | | 0.3 | 0.507 | 0.517 |
| 0.70 | 0.696 | 0.572 | | 0.7 | 0.671 | 0.566 |
| 0.95 | 0.766 | 0.598 | | 1.3 | 0.851 | 0.617 |

Five crashes, then five landings, through a real MetaMo governor:

| Step | Securing | MetaMo Safety weight | MDN mean Safety weight |
|---|---|---|---|
| before the first crash | 0.50 | 0.632 | 0.551 |
| after five crashes | 1.00 | 0.902 | 0.737 |
| after five landings | 0.16 | 0.416 | 0.459 |

The MDN follows MetaMo in direction everywhere, more weakly: λ = 0.5 pulls its mean halfway toward
the weights whose picks held up, which sit nearer the middle of the simplex. A test asserts the
direction only (`test_the_trained_checkpoint_responds_to_motivation`).

## 6. What the support region turned out to be

The learned region is close to the whole simplex (support about (1.0, 0.98) throughout the examples).
On LunarLander, the landing skills' picks hold up on unseen starts under almost every weighting, so
W* covers most of the simplex and so does the target. In the development comparison (validation
starts) PDS over the region and PDS over the full simplex admitted almost the same skills, and the
two arms flew identically. The region's effect is measured, and on this environment it is small.

## 7. Limitations

- **The MDN mode is looser than the direct mapping by design.** CVaR is a second way in and has no
  tolerance. On the validation starts it admitted 82 skills that PDS rejected; on the unseen start
  41 of those landed, 7 crashed and 34 timed out. One was selected, and it landed. These numbers
  are reported per arm in the comparison. Each such admission is recorded as a `CVAR` certificate,
  with its CVaR value as its margin and the evidence to compute that value again
  (`certification/README.md`), and the full-simplex arms check every weighting on every call.
- κ is a chosen setting, not learned; the selection rule is on validation data only.
- The training targets use the cached counterfactual flights: full information, so no
  doubly-robust estimation.
- Two objectives only; the targets, the lattice and the bridge are dimension-generic, but untested
  on a real m > 2 environment.
- MetaMo appraises outcomes with its own weights, not the MDN's.
- Goal decomposition and the OmegaClaw adapter keep their current setup; the model gives goal
  decomposition's `PrioritySource` shape (`ContextualMdnPriorities.priority_source`) without either
  being changed.
