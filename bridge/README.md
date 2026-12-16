# `bridge/` — MetaMo ↔ SubRep coupling layer

All coupling logic lives here. MetaMo stays a pure motivational engine and is
consumed read-only; nothing in this package is pushed upstream.

## What this does

Each step, MetaMo emits three quantities that SubRep previously took from
static config:

| Quantity | Where it goes |
|---|---|
| `weights` (on the objective simplex) | `score_skill_entry(entry, weight)` — `library/skill_selector.py:21` |
| `pds_epsilon` | stamped onto `candidate.epsilon` → `PDSGate(epsilon=…)` — see [Two budgets, two routes](#two-budgets-two-routes) |
| `cvar_tail_level` | `certify_candidate_skills(cvar_confidence=…)` → `CVaRGate(confidence=…)` — `certification/cvar_test.py:19` |

The executed outcome feeds back through `stimulus.py` into MetaMo's appraisal
comonad Ψ, closing the loop.

In PDS full-simplex mode, the weights affect selection only: admission is
Δr + min Δn ≥ −tolerance, which has no w in it
(`tests/test_bridge_controller.py::test_priorities_do_not_change_full_simplex_pds_admission`).

## Two budgets, two routes

The two risk budgets reach the gates by **different mechanisms**. This looks
like accidental inconsistency and is not — do not "simplify" it away.

`RuntimeCertificationPipeline.certify_candidate_skills` accepts
`cvar_confidence` as a call parameter but has **no `epsilon` parameter**
(`utils/mdn_runtime_pipeline.py:279-287`). It resolves the PDS budget per
candidate instead, via `_candidate_epsilon` → `_effective_epsilon`, which reads
`candidate.epsilon` and falls back to the static `config.pds_epsilon` when that
is `None` (`utils/mdn_runtime_pipeline.py:423-431`).

So:

| Budget | Route |
|---|---|
| `cvar_tail_level` | call parameter — passed straight through to the gate |
| `pds_epsilon` | **stamped onto each candidate record** before certification |

`MetaMoController.certify` does the stamping in `_with_epsilon`
(`bridge/controller.py`), using `dataclasses.replace` on the frozen
`CandidateSkillRecord`. The helper is duck-typed: callers may pass lightweight
stand-ins that are not `CandidateSkillRecord`, and those pass through
untouched.

**Why this matters.** Without the stamp, the governor's ε is computed every
step, stored on `StepRecord`, printed by the demo — and silently ignored by the
gate, which keeps using the static config value. The failure is invisible:
every other signal still moves, so nothing looks wrong.
`test_bridge_e2e.py::test_s1_epsilon_change_flips_a_borderline_admission` is
the regression guard.

### Cached certificates follow the current budgets

The pipeline caches certificates per `(context, skill)`. Once budgets vary per
step, a cached approval can go stale: a skill certified at ε = 0.10 would stay
admitted, and be selected, after ε fell to 0.00, although a fresh check
rejects it.

So on a cache hit the pipeline compares the stored certificate's budgets (its
`epsilon`, and its `cvar_confidence` when a CVaR gate is in use) with the
current ones. If they match, the stored verdict is reused, exactly as before.
If they differ, the stored delta is **rechecked under the current budgets**, and
the returned record carries the current verdict, margin and ε. The stored
certificate is never modified; it stays as the historical record
(`get_certification_result`).

The recheck uses the W_x region the certificate was issued under, not the
current one. Certifying a skill records the selection weight into W_x, so the
current region was partly shaped by that very certification. Only the risk
budget should differ from the original check.

Regression guards: `test_bridge_e2e.py::test_s1c_cached_approval_is_not_selected_after_epsilon_tightens`
(through the controller, down to selection) and the budget-recheck tests in
`test_mdn_runtime_pipeline.py`.

## ε in environment units

**The problem.** ε is dimensionless, in [0, 0.5] (`budget.py`). The PDS gate
compares it directly with Δr + min Δn, which is in the environment's reward
units. On the Minecraft stub those margins sit inside (−0.1, 0), so ε decides
admissions. On MO-LunarLander they are in the hundreds: across 800
candidate–seed pairs on seeds 1–40, no candidate changes admission between
ε 0 and 0.5.

**The decision: a fixed unit with a task-failure guard**, in
`epsilon_scale.py`, optional and off by default:

- **The unit.** The PDS tolerance becomes ε·U, so ε reads as a fraction of a
  typical candidate change. U is measured once on calibration seeds and stays
  fixed. On LunarLander, U = s_r + s_n = 50.0 + 250.9 = 300.9 (the
  `appraisal_scales` formula, extended candidates, seeds 1–20; per-seed CV
  0.234), stored as `LUNAR_LANDER_EPSILON_UNIT` in `env/lunar_lander_metamo.py`.
  Δr and Δn are not rescaled, so selection scores and stored certificates keep
  their meaning; only the admission line moves.
- **The guard.** A candidate whose own payoff (baseline payoff + Δr) is below
  `payoff_floor` fails the task and is rejected at every ε, before the
  pipeline. On LunarLander the floor is 0: a crash scores −100, a timeout 0,
  a landing +100. Under ε·U, crashes against a crashing baseline sit within
  1–40 units of the band, so without the guard a loose ε would admit them.
  Because it acts before the pipeline, a failing candidate never enters the
  certificate cache or W_x.
- **Guard rejections are counted apart from PDS rejections.** The record says
  why (`metadata["rejection_reason"] == "task_failure"`), `StepRecord` counts
  them (`task_failures`), and the demo prints them in a `fail` column, so a
  report never credits the PDS gate with rejecting crashes.
- **It fails closed.** With the scale on, nothing can pass by default:
  - a missing or non-finite baseline payoff, or a non-finite Δr, raises
    `ValueError` instead of reading as a pass;
  - a record the scale cannot stamp and mark rejected (it needs the dataclass
    fields `epsilon`, `is_certified` and `metadata`, as `CandidateSkillRecord`
    has) raises `TypeError` before anything runs;
  - every candidate sent to the pipeline has its approval cleared first, so the
    pipeline's verdict is the only approval that can come back. The pipeline
    itself also returns a candidate its gates reject as unapproved
    (`utils/mdn_runtime_pipeline.py`, `certify_candidate_skills`), so the same
    holds with the scale off.
- **Reports read this step's decisions.** `MetaMoController.last_records` is set
  on every `certify()` call, including the task failures. When every candidate
  fails and the pipeline is skipped, the demo and `experiments/epsilon_scale/live.py`
  still show this step's rejections, not the previous step's approvals.

**Why not the alternatives** (held-out seeds 21–40, the same records):

| Alternative | Why not |
|---|---|
| Raw ε | 0 of 400 admissions change between ε 0 and 0.5 |
| Normalise Δr and Δn by their scales | admits 115 crashes at some ε, and changes the selection scores, so selection and cached certificates change too |
| Normalise per step, from the current candidates | one candidate's admission depends on which other candidates are present |
| A fixed unit with no guard | admits 120 crashes at some ε |
| A fixed unit, with failures kept at raw ε | measured the same as the guard here, but a failure whose margin is within ε of zero would still be admitted: crash safety would depend on the units, not on a rule |
| Raise ε_max in `budget.py` | the same arithmetic, but it puts LunarLander's units into the signal MetaMo emits, so ε means something different in every environment |

**What it gives**, measured with `experiments/epsilon_scale/`:

- no crash is admitted at any ε;
- 20 of 120 trade-off candidates (`env/lunar_lander_candidates.py`) change
  admission between ε 0 and 0.5;
- every `ppo_deterministic` landing is admitted at ε 0.1 (18 of 18);
- admission is monotonic in ε;
- timeouts (own payoff 0) pass the guard and are sometimes admitted, but on
  seeds 1–40, at any ε in [0, 0.5] and any Safety weight in [0, 1], a timeout
  is never selected: an admitted landing's Δr is 100 higher.

**What it does not fix.** The live ε stays small after landings, because a
clean landing still reads as moderately risky to MetaMo. In the demo
(`--candidates tradeoff --epsilon-scale on`, seeds 1–16), ε ranges over
0–0.109, so the tolerance stays under 33, and the scale changes one admission
and no selection. The scale makes ε able to decide; how much it decides in the
live loop depends on the feedback MetaMo receives. With the measured task risk
(below, `--risk task`), the same run's ε ranges over 0.100–0.372, and the
live ε changes an admission on 3 of 16 steps.

**Recalibrating U.** Re-run `experiments/epsilon_scale/collect.py` and
`analyse.py` when the candidates, the baseline or the reward mapping change,
and update the constant and its comment together. For a new environment,
measure its own U the same way; the bridge code does not change.

Regression guards: `tests/test_bridge_epsilon_scale.py` (synthetic, no MetaMo),
and in `tests/test_lunar_lander_integration.py`,
`test_a_tighter_epsilon_rejects_a_real_trade_off_landing` and
`test_real_crashes_are_rejected_at_the_loosest_epsilon`.

## Measured risk

**The problem.** By default the stimulus derives risk from the worst objective
change, tanh(max(0, −min Δn) / motive_scale) (`stimulus.py`). That measures
change against the baseline, not danger. On MO-LunarLander the noop baseline
crashes, so a clean landing still spends more fuel than doing nothing and reads
as moderately risky: about 0.39 for a median landing. Fed 30 landings, MetaMo's
Securing stays at 0.905 and ε at 0.028, so caution never relaxes after good
outcomes and ε never gets room to act. Across 840 episodes on seeds 1–40, the
default risk also fails to separate crashes from landings: a random crash reads
as riskier than a random landing only 45% of the time across all candidate sets
(`experiments/caution_recovery/results.md`).

**The decision: an optional measured risk on the outcome.**
`SkillOutcome.risk: Optional[float] = None` (`protocol.py`), the last field,
validated to [0, 1]. When set, the stimulus uses it instead of the Δn-derived
value. The rejection penalty (+0.25 for a non-admitted outcome) applies either
way. This mirrors the existing `novelty` override. The bridge stays generic:
what counts as danger is the environment's call, and without `risk` nothing
changes. MetaMo is not touched.

**LunarLander's task danger** lives in `env/lunar_lander_rollout.py`, off by
default: `episode_outcome(..., task_risk=True)` reads the flown episode's own
result. A crash is 1.0, a landing 0.1, and anything else (the time limit, or a
step cap) 0.5. The demo turns it on with `--risk task`.

**Why the landing level is 0.1.** The real governor was fed real flown outcomes
(seeds 1–40, the ppo demo's appraisal scales):

| Landing risk | 30 landings: Securing / ε | 30 crashes, then 16 landings: ε | Landings to bring Securing down 0.3 |
|---|---|---|---|
| from Δn (default) | 0.905 / 0.028 | 0.016 | never |
| 0.0 | 0.045 / 0.382 | 0.376 | 1 |
| **0.1** | **0.082 / 0.366** | **0.350** | **2** |
| 0.2 | 0.172 / 0.330 | 0.322 | 4 |
| 0.25 | 0.325 / 0.268 | 0.165 | 8 |
| 0.3 | 0.812 / 0.069 | 0.054 | never |

- **MetaMo settles in one of two states:** relaxed (ε about 0.33–0.38) or
  cautious (ε about 0.05). The switch lies between landing risks 0.22 and 0.28
  as the appraisal scales move by ±20%, so a level near it is fragile, and
  there is no stable level in between.
- **0.1 stays relaxed across that range,** recovers in 2 landings after a
  30-crash streak, and rests below ε_max 0.5.
- **Relaxed is not careless:** from rest, one crash cuts ε from 0.37 to 0.13,
  and a second takes it to 0.
- **0.0 behaves almost the same and recovers slightly faster,** but treats a
  landing as entirely safe.

**Abstentions.** In `noop` mode the baseline flies, so the outcome carries the
baseline's task risk (a crash, so 1.0). In `stop` mode nothing flies, so there
is no measured risk: the stimulus risk is the 0.25 penalty alone.

`MetaMoGovernor.last_stimulus` exposes the appraisal inputs built from the last
outcome, read-only, so the demo can record the feedback it sent.

Regression guards: the measured-risk stimulus tests in
`tests/test_bridge_controller.py`; the recovery, re-tightening and
reproducibility tests in `tests/test_lunar_lander_metamo.py`; the mapping tests
in `tests/test_lunar_lander_rollout.py`;
`test_real_crashes_then_real_landings_raise_then_relax_caution` in
`tests/test_lunar_lander_integration.py`; and
`test_abstention_feedback_is_recorded_in_both_modes` in
`tests/test_run_lunar_lander_metamo.py`.

## Layout

| File | Imports MetaMo? | Purpose |
|---|---|---|
| `protocol.py` | no | `SkillOutcome`, `GovernorSignal`, `MotivationalGovernor` |
| `budget.py` | no | ε/α formulas — **the sign correction lives here** |
| `weights.py` | no | `w_meta`: 8 goals → 6 objectives |
| `stimulus.py` | no | outcome → appraisal inputs |
| `epsilon_scale.py` | no | optional: ε → PDS tolerance ε·U, plus the task-failure guard |
| `controller.py` | no | per-step orchestration, torch seeding |
| `mdn_context.py` | no | ψ: the observation plus the governor's named state, checked |
| `mdn_priorities.py` | no | the MetaMo-conditioned MDN, its checks and its version `2.0` checkpoint |
| `mdn_controller.py` | no | the MDN mode, the integration default (see [The MDN mode (default)](#the-mdn-mode-default)), and `build_metamo_controller` for either mode |
| `_loader.py` | path only | locates the MetaMo checkout |
| `governor.py` | **yes — only here** | `MetaMoGovernor` (and its named `context_features()`), plus `FakeGovernor` |

Everything except `governor.py` is testable with no MetaMo present. The import
in `governor.py` is lazy, so even that module imports cleanly without it.

**Why the isolation:** MetaMo's own `usecase/` code imports `metamo.core` /
`metamo.state` (`usecase/agents/metamo_agent.py:10`,
`usecase/simulation/runner.py:27`) while the repository root actually exposes
`core/`, `category/`, `dynamics/` — there is no `metamo/` package. Upstream's
import surface has demonstrably churned, so a future rename should be a
one-file fix.

## Getting MetaMo on the path

Not pip-installable (no `pyproject.toml` / `setup.py`), and its modules use
root-relative absolute imports (`core/state.py:6` does
`from core.config import …`), so its repo root must be importable.

`_loader.py` resolves, in order:

1. `$SUBREP_METAMO_PATH`
2. `<subrep>/external/metamo` — the pinned submodule
3. `<workspace>/MetaMo-Python` — sibling checkout

To pin it as a submodule:

```bash
git submodule add https://github.com/iCog-Labs-Dev/MetaMo-Python external/metamo
git -C external/metamo checkout 4171b1d459aba897dc17489e2e8a6a31cc9ac4f2
```

No new dependencies: the modules actually imported —
`{core, category, dynamics, openpsi, magus}` — form a closed subgraph needing
only numpy. `pygame` is imported solely by `usecase/simulation/`, which is
never touched.

---

## ⚠️ The α sign correction

**This is the single most important thing in this package.**

The reference specification
([SubRep-Minecraft-AIRIS_v2](https://drive.google.com/file/d/1Rpvusi_nIEIheElX7kUKQY88Dw0fazgS/view))
gives:

```
ε = ε₀ − a₁·securing + a₃·approach
α = α₀ + b₁·securing + b₂·threshold − b₃·approach
```

SubRep's CVaR gate is a **lower-tail mean at quantile `confidence`**
(`certification/cvar_test.py:54-58`):

```python
var_threshold = np.quantile(values, self.confidence)
tail_values   = values[values <= var_threshold]
return float(np.mean(tail_values))
```

so **α ↑ → shallower tail → CVaR ↑ → easier to admit → *less* conservative.**

Under the paper's formulas as written, rising `securing` therefore **tightens
PDS while loosening CVaR**. The two gates move against each other on the same
modulator, which cannot be intended.

### Resolution

1. **`confidence = α_t` numerically — no remapping.** The conventions already
   agree: the specification states α = 0.1 and ε₀ = 0.10, and
   SubRep defaults to `cvar_confidence = 0.1` / `pds_epsilon = 0.1`
   (`utils/mdn_runtime_pipeline.py:125-127`). A `1 − α_t` remap would send
   0.1 → 0.9 — the mean of the worst 90%, essentially the plain expectation —
   silently disabling the gate.
2. **Flip the b-signs** so α tightens with securing.

```
ε_t = clip(ε₀ − a₁·(securing−0.5) + a₃·(approach−0.5),  0.0,   ε_max)
α_t = clip(α₀ − b₁·(securing−0.5) − b₂·(threshold−0.5)
                + b₃·(approach−0.5),                     α_min, α_max)
```

`test_bridge_budget.py::test_securing_tightens_both_gates` fails loudly if the
published signs are ever reintroduced.

### Why deviations from 0.5

MetaMo squashes modulators through `1/(1+exp(−4(M−0.5)))` every step
(`openpsi/appraisal.py:97`) and initialises them to 0.5
(`core/engine.py:81`), so **M ∈ (0,1) with neutral 0.5**. Using raw values
would mean ε₀/α₀ did not hold at the neutral state.

### Coefficients

`ε₀ = α₀ = 0.1`, `a₁ = 0.4`, `a₃ = 0.2`, `b₁ = 0.4`, `b₂ = 0.2`, `b₃ = 0.2`.

`a₁ = 0.4` is **pinned by the specification's own trace** and reproduces its
reported values exactly at neutral approach:

| Modulator | Formula | Specified |
|---|---|---|
| securing 0.55 | `0.1 − 0.4(0.05) = 0.08` | ε = 0.08 |
| securing 0.45 | `0.1 − 0.4(−0.05) = 0.12` | ε = 0.12 |

The sigmoid compresses toward 0.5, so realistic securing spans roughly
[0.2, 0.85] — usable range ≈ ±0.35, not ±0.5.

### `α_min` is numerical, not stylistic

The CVaR tail holds ≈ `α · n_samples` draws. At n=1000, α=0.01 leaves 10 —
a noisy estimate and a flickering gate. Floor:
`max(0.02, min_tail_samples / n_samples)`, default 50 samples.

---

## The two α's must never touch

|  | `cvar_tail_level` (MetaMo) | `mdn_alpha` (MDN) |
|---|---|---|
| Type | scalar `float` | `np.ndarray`, length m |
| Range | (0, 1] | strictly positive |
| Meaning | CVaR tail mass | Dirichlet concentration |
| Enters via | `CVaRGate(confidence=…)` | `.admit(…, mdn_alpha=…)` |
| Source | modulators | `generator/mdn.py` |

They share the letter α and nothing else. This package never names a variable
`alpha`; `GovernorSignal.validate()` rejects a vector where the scalar belongs.

---

## Determinism

`CVaRGate.get_cvar` draws from `Dirichlet(...).sample()` on the **global torch
RNG, unseeded** (`certification/cvar_test.py:51`) — so certification is not
reproducible by default. `MetaMoController` seeds before each certification
pass and records the seed on every `StepRecord`.

---

## Calibration status — read before trusting the numbers

The reference specification reports three weight vectors:

```
w̄0 (dusk, patrol risk)  = [0.35, 0.15, 0.20, 0.20, 0.05, 0.05]
w̄1 (patrol appears)     = [0.38, 0.17, 0.18, 0.17, 0.05, 0.05]
w̄3 (villagers, trading) = [0.25, 0.25, 0.20, 0.20, 0.05, 0.05]
```

**These cannot be reproduced exactly**, because the paper never states the goal
vector `G` at those moments — only qualitative modulator movement. Any matrix
fitted to hit them numerically would be inventing `G`.

So `DEFAULT_GOAL_AFFINITY` and `DEFAULT_MODULATOR_GAIN` are **semantically
motivated, not fitted**, and the tests assert what the paper actually
determines: ordering, direction of change, and simplex invariants. Treat the
coefficients as a defensible starting point to tune against a real
environment, not as reproductions of published values.

### Appraisal scaling matters

`stimulus.py` squashes through `tanh`. Leaving `payoff_scale` / `motive_scale`
at 1.0 while the environment reports deltas of order 10 saturates risk on the
first step and pins the modulators at their bounds, flattening the coupling
into a constant. Set them from the environment's actual magnitudes —
`env/minecraft_rollout.py::appraisal_scales` derives them from the candidate
spread.

Too **small** a scale saturates just the same. The task reward is sparse (only
trading earns it), so the mean |Δr| is ~0.002 and one trade would read as five
units of payoff. `appraisal_scales` therefore floors both scales at
`APPRAISAL_SCALE_FLOOR`, the specified trade value (0.01): one specified trade
reads as one unit. The governor takes its scales once, at construction, so they
come from the start-state candidates.

**Given scales for runs that must be comparable.** The LunarLander demo also
computes its scales from the first step's candidates, so a run that starts at
another seed would appraise outcomes differently. `--appraisal-scales
PAYOFF,MOTIVE` (`demo/run_lunar_lander_metamo.py`) gives them explicitly instead.
The held-out evaluation fixes them at the values every development run used,
seed 1's: payoff 114.286, motive 232.156. On the evaluation seeds the scales
then depend on no evaluation data. Over seeds 1–20 the payoff scale ranges
64.3–114.3 (seed 1 is the largest) and the motive scale 182.6–334.1 (seed 1 is
at the median). Under `--risk task` the risk MetaMo receives reads neither
scale; only conduciveness and novelty do.

---

## MetaMo weights and the MDN region

Four weight objects meet in the loop, and they answer different questions:

| Object | Comes from | Used for |
|---|---|---|
| w_t | MetaMo (`w_meta`) | selection: which admitted skill runs now |
| Dirichlet(α_MDN(x)) | the MDN's concentration head at context x | CVaR: the weights a skill must be robust to |
| the MDN support region {w : wᵢ ≤ sᵢ(x)} | the MDN's support head at x | the weights the MDN considers plausible at x (reported; restricts nothing, except in the MDN mode below, where PDS certifies over it) |
| the pipeline's W_x store | the weights certified skills were selected with at x | the PDS and CDS region, when a context recurs |

**The rule.** MetaMo chooses the weights used now; the MDN supplies the
weights a skill must be robust to. CVaR samples those weights from the MDN's
Dirichlet, Dirichlet(α_MDN(x)), over the whole simplex
(`certification/cvar_test.py`). The support region comes from a separate head
of the MDN and does not restrict those samples: at seed 1's start observation
(concentration (37.1, 14.0), support (0.774, 0.325)), 43 % of them lie outside
it. The support-region check is reported separately, as whether w_t lies where
the MDN considers weights plausible; it changes no CVaR value and no verdict.

**The membership test** is `inside_support_region(w, s)` in `weights.py`: inside
when wᵢ ≤ sᵢ for every i, within 1e-6. It is the definition goal decomposition
already uses to refuse priorities outside the MDN's region
(`decomposition/verifier.py`, `Priorities`), restated here so the bridge does
not import goal decomposition. It is exact and works for any number of
objectives.

**Outside the region.** The demo reports, on every step where an MDN is given
or CVaR is in use, whether w_t is inside (`w_t_inside_mdn_region`). A step
outside the region changes no verdict: the configured gates decide as they
would anyway.

## The MDN mode (default)

SubRep decides with the distribution of an MDN conditioned on MetaMo's state.
After the comparison was reviewed this became the integration's default, wherever
a trained conditioned MDN exists: on MO-LunarLander,
`demo/run_lunar_lander_metamo.py` runs it unless given `--mode direct`. The
comparison itself found no measurable difference from the direct mapping
(`docs/lunar_lander_mdn_comparison.md`). The direct mapping above stays
available:
- `--mode direct` on the demo;
- `build_metamo_controller(mode="direct", pipeline=...)` in code.

The Minecraft-stub demo stays on the direct mapping, because no conditioned MDN
exists for its six objectives. MetaMo still owns the motivational update and both
risk budgets; SubRep still owns certification and the final selection.

**What the MDN mode needs:**
- a MetaMo-conditioned MDN checkpoint, by default `models/lunar_metamo_mdn.pth`
  (`--mdn-checkpoint`): version `2.0`, Safety/Fuel, and the governor's 28 inputs;
- the setup it was trained with: MetaMo's governor, the epsilon scale on, the
  task risk, and the training appraisal scales (read from the checkpoint's
  training settings unless `--appraisal-scales` is given).

**What it refuses:**
- a missing or incompatible checkpoint stops the run with a usage error naming
  `--mode direct`. The mode never falls back silently, so a run that says it
  used the MDN mode always did;
- options that contradict the mode are refused the same way: `--governor
  fixed`, `--epsilon-scale off`, `--risk motive`, `--gates`/`--cvar`, and the
  observation-only `--mdn` side report.

**Inside the mode,** a step whose prediction is refused (point 3 below) runs as
the direct mapping. It is shown in the `ref` column and counted in the run
summary.

**The MDN's input, ψ** (`mdn_context.py`): the start observation, then
MetaMo's goals and modulators in MetaMo's order, then the last outcome as MetaMo
appraised it (novelty, conduciveness, risk, effort), whether that outcome's
skill was admitted, and `has_feedback`. The governor names these itself
(`MetaMoGovernor.context_features()`), so only `governor.py` knows MetaMo's
names and nothing here fixes a size. ψ is read before certification; the
governor's state changes only after the selected skill flies, so ψ never
contains the current step's outcome.

**One step** (`MdnConditionedController`):

1. MetaMo's signal is read; its ε and CVaR tail level are kept.
2. The MDN predicts a concentration α(ψ) and support values s(ψ). A prediction
   that breaks the constraints (α positive and finite, sᵢ in [0, 1], Σs ≥ 1)
   raises.
3. If the Dirichlet mean lies outside its own region, the prediction is not
   used: the step runs as the direct mapping (MetaMo's weights, full-simplex
   PDS, no CVaR) and is recorded as refused. So the weights used to select
   always lie in the region a PDS approval covers.
4. Certification: the task-failure guard first, in the bridge, so a task
   failure never reaches a gate; then the pipeline, with ψ as the MDN's input
   (`mdn_context=`) and the observation still the certificate key. A skill is
   admitted when **PDS over the MDN's region** passes (Δr + min over the region
   of w·Δn ≥ −tolerance, `pds_over_mdn_support`) **or CVaR** over the full
   Dirichlet passes (tail average ≥ 0 at MetaMo's tail level). Each record's
   metadata has every gate's verdict (`gate_verdicts`) and the admission
   route (`admission_route`). A CVaR-only admission is recorded as `CVAR`: its
   margin is its CVaR value, the failing PDS margin is kept as `base_margin`,
   and its samples are drawn from a recorded seed, so it converts into a
   `CVAR` certificate that the skill library can check again exactly. This
   holds in any pipeline that runs CVaR: without a configured `cvar_seed`, each
   candidate's seed is drawn from the global torch RNG and recorded.
5. Selection: the best admitted Δr + w̄·Δn with w̄ the Dirichlet mean, which is
   the expected score under the distribution.
6. The flown outcome goes back to MetaMo, appraised with MetaMo's own weights.

**The mode is looser than the direct mapping by design:** the region narrows
the PDS check, and CVaR is a second way in. CVaR has no tolerance and does not
move with ε. The comparison measures the two effects apart: `mdn_full_simplex`
is the same mode with full-simplex PDS, and `mdn_selection` selects by the mean
with full-simplex PDS and no CVaR. The region never filters CVaR's samples.

**Full simplex means every call.** Without `pds_over_full_simplex`, the
pipeline checks a start it has seen before against the weights skills were
already certified under there (the W_x store above), a smaller set, so a skill
rejected once could pass on a later call with the same outcomes and budget.
`mdn_full_simplex`, `mdn_selection`, the fallback on refused steps, and the
experiment's `direct` and `fixed` arms set it, so every call checks every
weighting. The demo's own pipeline keeps the store, as before.

**Pipeline options** (`utils/mdn_runtime_pipeline.py`, all off by default):
`mdn_context=` on the certify calls, `pds_over_mdn_support`,
`pds_over_full_simplex`, `record_gate_verdicts` and `cvar_seed`. With
`mdn_context`, a stored certificate is also rechecked when the MDN's
concentration or support for that input changes.

**Reusing stored CVaR skills.** A `CVAR` skill in the skill library holds
under an MDN distribution, so the MDN selectors
(`MDNRuntimeSelector.select_from_library`, `SkillSelector.select_by_mdn`) pass
the current distribution and `cvar_tail_level`, the current risk level, into
`query_admissible()`. The skill is reused only while its CVaR under them is
still >= 0. A library holding a CVaR skill needs `cvar_tail_level`; without it
the selectors raise rather than judge the skill at the level it was certified
under. `SkillLibrary.load()` rechecks every CVaR skill from its stored evidence
and refuses a file that no longer holds.

**The checkpoint** is `models/lunar_metamo_mdn.pth`, version `2.0`, with its
feature names, input normalisation, training settings, metrics, validation
table, data fingerprint and MetaMo commit. `ContextualMdnPriorities.load`
refuses any other version, other objectives or other features; goal
decomposition's loader accepts only `1.0`, so it cannot pick this one up. Goal
decomposition and the OmegaClaw adapter are unchanged; `priority_source()` gives
goal decomposition's `PrioritySource` shape for later use.

`docs/mdn_metamo_conditioning.md` describes the training targets, the data and
how to reproduce the checkpoint.

## Known limitation: OR semantics + an untrained MDN

The demo runs `gate_type="PDS"`, `use_cvar=True`, `require_cds_or_cvar=True`,
which returns `result or cvar_result` (`utils/mdn_runtime_pipeline.py:590-592`).
There is no AND mode.

With an **untrained** MDN the Dirichlet concentration is arbitrary and the CVaR
gate admits nearly everything, so it can overrule PDS rejections and ε stops
being observable in the admitted count. Switch to `PDS` without `use_cvar`
before drawing conclusions about gate behaviour.

A trained MDN does not remove the problem; it changes which candidates CVaR
lets through. On LunarLander (seeds 1–40, the task-failure guard first), the
untrained MDN's CVaR admits slightly fewer than PDS, while the trained one,
fitted to weigh Safety at about 0.73, admits 90–95 of 97 timeouts that PDS
rejects, at every tail level tested. The LunarLander demo therefore reports
PDS, CVaR, OR and AND apart whenever an MDN is given or CVaR is in use
(`docs/subrep_metamo_integration.md`, "Trained MDN and CVaR").

Every assertion in `test_bridge_e2e.py` that concerns ε or abstention runs with
`use_cvar=False` for this reason.

---

## Adaptive against fixed settings: the held-out evaluation

`experiments/lunar_lander_adaptive/` compares the loop with MetaMo's adaptive
signal against the same loop with MetaMo's starting signal held fixed, two
ablations and five baselines, on LunarLander seeds committed before they were
flown. The results are in `docs/lunar_lander_adaptive_evaluation.md`.

**Built on the bridge without changing it.**
- **The ablations:** a wrapper around the governor overrides only the weights,
  or only ε and α, in the signal SubRep certifies and selects with. MetaMo is
  still stepped with every flown outcome.
- **Random-certified selection:** overrides `MetaMoController.select()`.
- **No certification:** overrides `certify()`. It keeps the real verdicts aside
  and returns every record as admitted, which also bypasses the task-failure
  guard.

None of these is needed by the bridge itself, so they live in
`experiments/lunar_lander_adaptive/arms.py`.

**Held-out execution.** With `--execute-seed-offset N`, the demo certifies on
seed s and flies the selected skill from s + N. The certificate then becomes a
prediction about a start the gates never saw. The default, N = 0, flies the
certified seed, so the gate has seen the exact outcome it admits.

**What it found.**
- **Adaptive against fixed settings: no measurable difference** in either mode.
- **MetaMo's weights changed 4 of 50 picks.** On these candidates, most switch
  points lie above the Safety weights MetaMo visits after landings.
- **Its budget changed 2:** it admitted a landing where the fixed budget
  abstained, and the `noop` fallback crashes.
- **Certified ranking does much better than random selection,** in this run.
- **About 65 % of admissions still hold on an unseen start.**

Each MetaMo arm ran as one sequence of connected steps, so these comparisons
are exploratory. The evaluation report lists what limits these results: the
fallback, the baseline, single-start certificates, the candidate set, and the
single connected sequence per arm.

**The episode cache is reused only if its flights would be the same.** It
records a fingerprint of everything that shapes a flight (the PPO checkpoint,
the code that flies an episode, the rollout constants, the platform) and where
it was built. A run whose fingerprint differs flies the episodes again
(`experiments/lunar_lander_adaptive/provenance.py`, `cache.py`).

---

## How Δr and Δn are estimated

All estimation on the MetaMo path lives in `env/minecraft_rollout.py`, used by
the demo and the end-to-end tests. It follows the
reference specification's definitions for an option of duration τ from state x:

```
r̂(x, o) = Σ_{t<τ} γ^t · r(x_t, a_t)     task reward: info["task_reward"]
n̂(x, o) = Σ_{t<τ} γ^t · φ(x_t)          state features: env.phi()
Δ(x, o) = (r̂, n̂)(x, o) − (r̂, n̂)(x, idle)
```

| Rule | Why |
|---|---|
| Task reward separate from the objectives | The specification's r and φ are different functions. `Δr = ΣΔn` made the score `Σ(1 + wᵢ)Δnᵢ`, where w barely moves the result |
| φ summed as **levels**, including x₀ | "How safe the agent was", not "how much safety changed" |
| One horizon, `DEFAULT_HORIZON = 3`, for evaluation, execution and feedback | Measuring an option over 24 steps and running it for 1 made the estimates meaningless |
| Re-evaluated at every decision, from the current state | Threat changes during an episode; a Δ frozen at step 0 cannot follow it |
| Rollouts on `copy.deepcopy(env)` | Exact for the numpy stub; never touches the live episode. `evaluate_option` is the one place to change for a real environment |

It does **not** use `baseline/idle_policy.py`. That code sums the reward vector
as the task reward and accumulates per-step changes — correct for the
2-objective LunarLander environment it was written for, where the objectives
*are* reward components, and left untouched. The replaced lines are kept as
`# OLD:` comments in `run_option` with that explanation.

### Stub calibration

The PDS gate admits when `Δr + min(Δn) ≥ −ε`, and MetaMo drives ε over
`[0, 0.1]`, so ε can only decide options whose margin lies in `(−0.1, 0)`.
Under the rules above the stub's original reward tables put every margin
between −0.3 and −1.0: PDS rejected everything at every ε.

`_REWARD_SCALE = 0.08` in `env/minecraft_stub.py` (one uniform factor on the
whole objective vector, noise included) was **measured** across a full threat
cycle to put every option inside the band, spread from ≈ −0.015 to ≈ −0.083.
Each ε therefore admits a different subset; IronGolemSpawn's worst change
(−0.083) matches the specification's O5 (−0.08); and DiscountChain's margin
falls as threat peaks, so a tightening ε stops the agent trading under attack.
`test_minecraft_stub.py` pins all of this. If a test there fails, re-measure —
don't nudge.

This replaces the earlier hand-built `RiskyForage` action, which existed only
because nothing else could reach the band.

### What the demo shows — and what it can't yet

With the estimation fixed, the demo's selection changes over a run. It also
shows a current limitation: under threat, Securing jumps to about 0.94 at the
first threat and stays between 0.93 and 0.98. MetaMo no longer pins it at 1.0,
but anything above 0.75 at neutral Approach already takes ε to 0 under
`a1_securing = 0.4` — and with every margin negative, PDS then admits nothing,
so the agent abstains until threat eases. Retuning the budget gains is not
addressed here. With ε held at its 0.1 baseline instead,
selection tracks threat: trade when calm, defend as threat peaks, trade again
as it falls.
