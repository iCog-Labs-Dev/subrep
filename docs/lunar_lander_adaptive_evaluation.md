# Adaptive MetaMo settings on MO-LunarLander: a frozen, held-out evaluation

This report compares the MetaMo → SubRep loop with adaptive MetaMo settings against the same loop
with fixed settings, two ablations and five baselines, on 50 seeds that no earlier run used. Every
setting was committed before those seeds were flown. Every number below comes from
`runs/lunar_lander_adaptive/frozen_settings/summary.md` and `summary.json`, which
`experiments/lunar_lander_adaptive/analyse.py` writes. Section 15 has the commands that regenerate
them.

## 1. What this evaluates, and what it doesn't

**Two modes, reported separately:**
- **Same-seed replay.** Each step certifies the candidates on seed s, then flies the selected skill
  from the same seed s. The gate has seen the exact outcome it admits, so this mode measures the
  decision rule with perfect per-episode foresight. It does not measure how well a certificate
  generalises.
- **Held-out execution.** Each step certifies on seed s and flies the selected skill from
  s + 10000, a start the gates never saw. The certificate then becomes a prediction, and wrong
  admissions are possible. This is the "certify once, reuse" measurement.

**Scope:**
- one environment, MO-LunarLander;
- two objectives, Safety and Fuel;
- 15 candidate policies;
- one MetaMo commit (`4171b1d`).

The results describe this test bed. Section 13 lists what it can and cannot show.

## 2. Results in brief

- **Primary comparison (adaptive − fixed): no measurable difference, in either mode.**
  - Same seed: landed 48 vs 46; mean flown ΔFuel −106.5 vs −95.9. The arms flew different skills on 6 of 50 seeds.
  - Held out: landed 43 vs 43; ΔFuel −131.0 vs −124.7. Different skills on 5 of 50 seeds.
- **MetaMo's weights changed 4 of 50 picks.**
  - 3 of the 4 were swaps between `ppo_deterministic` and `ppo_stochastic`.
  - The fourth (seed 5043) chose `ppo_deterministic` over `ppo_waste_main_12`.
  - The fuel differences were 1–23 units.
- **MetaMo's budget changed 2 of 50 picks (same seed), and these were the consequential ones.** On
  seeds 5032 and 5046 the fixed arm admitted nothing, flew the fallback, `noop`, and crashed. The
  adaptive ε admitted a skill that landed. On held-out starts this did not repeat.
- **Ranking matters (exploratory).** Picking the best admitted skill instead of a random admitted
  one saves 35 to 45 units of fuel per episode, in both modes (p = 2×10⁻⁹ and 3×10⁻⁴).
- **The loop beats random selection and doing nothing (exploratory).** Same seed / held out, it
  lands:
  - 72 / 60 percentage points more often than a random candidate;
  - 96 / 86 points more often than `noop`.
- **Why "exploratory".** MetaMo carries every outcome into the next step, so each MetaMo arm's 50
  steps are one connected sequence. The p-values treat them as 50 independent trials, so they
  overstate the evidence (section 6). The differences above are large and consistent across seeds,
  but this run alone does not establish them.
- **The loop does not beat PPO alone,** and certification does not beat no certification: no
  measurable difference in either mode.
- **Certificates partly hold on unseen starts.**
  - 43 of 47 selected skills landed there.
  - The same gate would still admit 158 of 244 admissions (65 %) on the new start.
  - Landings fall from 48 to 43 when the gate has not seen the start.
- **MetaMo's budget stays in a usable range.** Securing never reaches 0.95 in the adaptive arm. ε is
  0 on 1 of 100 steps.
- **A live re-run without the episode cache gives identical steps** in all 18 arm–mode runs.

**Taken together:**
- **What works:** the loop works end to end, under settings frozen in advance. In this run,
  certified ranking does much better than random selection and doing nothing (exploratory, see
  section 6).
- **What this test bed doesn't show:** adaptive MetaMo settings neither help nor hurt measurably.
  The candidates rarely give MetaMo's weights a real choice to make. When the gates abstain, the
  fallback crashes. And on starts the gates have not seen, the loop lands about as often as the PPO
  pilot alone.
- **What would show more:** section 14 lists what would let a test bed show whether adaptation helps.

## 3. The arms

All arms run on the same seeds and the same 15 candidates. The primary comparison, adaptive − fixed,
was declared before the run. Every other comparison is secondary.

| Arm | Weights and budgets | Selection | Answers |
|---|---|---|---|
| `adaptive` | MetaMo | best Δr + w·Δn among the admitted | the main result |
| `fixed` | MetaMo's starting signal, held: w = (0.632, 0.368), ε = 0.1, α = 0.1 | same | the main comparison |
| `adaptive_weights_fixed_budgets` | MetaMo's weights; fixed ε, α | same | do the weights matter |
| `fixed_weights_adaptive_budgets` | fixed weights; MetaMo's ε, α | same | do the budgets matter |
| `random_certified` | MetaMo | uniform among the admitted | does ranking matter |
| `no_certification` | MetaMo's weights | best score among **all** candidates; no gates, no task-failure guard | does certification matter |
| `random_candidate` | none | uniform among the candidates | random selection |
| `baseline_policy` | none | always `noop` | doing nothing |
| `ppo` | none | always `ppo_deterministic` | the PPO pilot alone |

In the two ablations, MetaMo still appraises every flown outcome and is stepped as usual. Only the
signal SubRep certifies and selects with is overridden (`experiments/lunar_lander_adaptive/arms.py`).
The fixed arm holds its signal constant and does not appraise outcomes, so its records carry no
feedback to MetaMo by design. Its flown outcomes are recorded like every other arm's.

## 4. Frozen settings

`experiments/lunar_lander_adaptive/frozen_settings.json`:
- committed alone, in commit `b28bc9b42d70ff2651a3eeb5f9752d24beff24dc` (the commit that added
  `frozen_settings.json`), before any of the seeds below was flown;
- SHA-256 `6df6cee749f486e67ecc95b0eb665821a4f66f6a89a86573c14c466e2eee1629`.

The run script refuses settings that are not committed and unchanged. The final run recorded
`"frozen": true`, and its git status was clean apart from one untracked local folder.

| Setting | Value | Why |
|---|---|---|
| Scoring | the landing counts in both Δr and ΔSafety | kept after the re-check in section 12 |
| ε scale | tolerance = ε × 300.9; candidates with own payoff below 0 fail the task and are rejected first | puts MetaMo's ε into LunarLander's delta units |
| Appraisal scales | payoff 114.286, motive 232.156 | the values every development run used (seed 1); fixed, so the evaluation seeds do not set them |
| Risk fed to MetaMo | the flown episode's task danger: crash, landing or timeout | — |
| Budget coefficients, weight mapping | the bridge defaults; `lunar_lander_weights` | unchanged |
| Candidates | `tradeoff`: 15 policies, `noop` included as the baseline | — |
| Gates | PDS decides; the trained MDN (`models/lunar_mdn.pth`) and CVaR are reported beside it | CVaR with this MDN admits nearly every candidate the guard lets through |
| Nothing admitted | fly `noop` | — |
| Torch seed | 1 | the value every development run used |
| Random arms' seed | 0 | — |
| Safety-weight bands | 0–0.45, 0.45–0.6, 0.6–1 | from the Safety weights MetaMo reached on development seeds |

Platform of the final run:
- Python 3.12.3, Linux (WSL2);
- numpy 2.4.4, torch 2.12.0, gymnasium 1.3.0, mo-gymnasium 1.3.2, box2d 2.3.10;
- MetaMo `4171b1d`.

Flight results differ slightly by platform.

## 5. Seeds

- **Evaluation:** 5000–5049. **Held-out execution:** 15000–15049.
- **Neither range was used by:**
  - any development run of this loop (seeds 1–40 and 100–199);
  - the MDN's training and its held-out check (0–299 and 1000–1099, `demo/train_lunar_mdn.py`);
  - any default seed range in the repository.
- **The run script refuses these seeds** unless the settings are frozen.

## 6. How the results are judged

The rules were fixed before any result was read:
- **Only landed (0/1) and flown ΔFuel carry a verdict.** A difference counts only if:
  - its 95 % bootstrap interval excludes 0 (10 000 resamples, fixed seed), **and**
  - the two-sided exact sign test is below 0.05.

  Each test alone can over-claim when few seeds differ, or when a few large differences dominate.
  For example, adaptive − PPO fuel on the same seed has a sign test of p = 0.006, but its interval
  includes 0, so it is not counted.
- **Every other number is descriptive.**
- **When two arms flew the same skill on every seed,** the comparison is uninformative.
- **No correction for multiple comparisons.** There are 7 secondary comparisons × 2 metrics × 2
  modes. They are labelled secondary, and nothing is claimed from them alone.

**One qualification, added after the run: the steps are connected.**
- **What connects them.** In the arms whose governor is MetaMo (adaptive, both ablations, random
  certified, no certification), each step's weights and budgets depend on the outcomes of the steps
  before it. An arm's 50 steps are therefore one connected sequence, not 50 independent trials.
  Seed 5046 held out shows it: ε had fallen to 0.155 after earlier failures, and the adaptive arm
  abstained. The fixed arm and the policy arms carry nothing between steps.
- **What it means for the statistics.** The bootstrap resamples steps, and the sign test counts
  them, as if they were independent. With connected steps, both can overstate the evidence. Every
  comparison in this report involves a MetaMo arm, so **every interval, p-value and verdict below is
  exploratory**: it describes this run, not a result across independent repetitions.
- **What it does not change.** The verdicts are computed exactly as before, and no number changes.
  A null result stays null, since over-confident statistics can only make a difference look more
  certain. So the primary result, no measurable difference, is unaffected. The "higher" and "lower"
  verdicts are the ones to read as exploratory.
- **What would establish them.** Several independent sequences on new seeds, with MetaMo reset at
  the start of each and the comparison made across sequences (section 14).

## 7. Results: same-seed replay

| Arm | Landed | Crashed | Timeout | Mean flown ΔFuel | Abstained | Admitted / scored | CDS / PDS-only |
|---|---|---|---|---|---|---|---|
| adaptive | 48 | 2 | 0 | −106.5 | 2 | 245/700 | 205/40 |
| fixed | 46 | 4 | 0 | −95.9 | 4 | 232/700 | 205/27 |
| adaptive weights, fixed budgets | 46 | 4 | 0 | −95.2 | 4 | 232/700 | 205/27 |
| fixed weights, adaptive budgets | 48 | 2 | 0 | −107.2 | 2 | 245/700 | 205/40 |
| random certified | 48 | 2 | 0 | −141.2 | 2 | 245/700 | 205/40 |
| no certification | 49 | 1 | 0 | −113.0 | 0 | 700/700 | 205/40 |
| random candidate | 12 | 28 | 10 | −144.8 | — | — | — |
| baseline policy (`noop`) | 0 | 50 | 0 | 0.0 | — | — | — |
| PPO | 46 | 4 | 0 | −125.6 | — | — | — |

ΔFuel is measured against `noop`, which burns none, so a lower value means more fuel burned.

**How to read the CDS / PDS-only split:**
- the pipeline labels every record PDS, so the split comes from the margin Δr + min Δn;
- at least 0 passes CDS too;
- below 0, inside the tolerance, passes PDS only.

The 205 CDS admissions are the same in every arm. The 13 extra PDS-only admissions in the
adaptive-budget arms come from ε rising above 0.1.

**Paired comparisons** (a − b, per seed; exploratory, see section 6):

| Comparison | Kind | Seeds flying different skills | Landed: mean diff [95 % CI], p | Flown ΔFuel: mean diff [95 % CI], p | Verdict, exploratory (landed / fuel) |
|---|---|---|---|---|---|
| adaptive − fixed | **primary** | 6/50 | +0.040 [0.000, +0.100], 0.5 | −10.6 [−27.9, +1.1], 0.69 | no measurable difference / no measurable difference |
| adaptive weights, fixed budgets − fixed | secondary | 4/50 | 0.000, — | +0.7 [0.0, +1.7], 0.125 | no measurable difference / no measurable difference |
| fixed weights, adaptive budgets − fixed | secondary | 2/50 | +0.040 [0.000, +0.100], 0.5 | −11.2 [−28.4, 0.0], 0.5 | no measurable difference / no measurable difference |
| adaptive − random certified | secondary | 36/50 | 0.000, — | +34.7 [+22.5, +47.5], 2.1×10⁻⁹ | no measurable difference / **higher** |
| adaptive − no certification | secondary | 3/50 | −0.020 [−0.060, 0.000], 1 | +6.5 [−1.8, +21.3], 1 | no measurable difference / no measurable difference |
| adaptive − random candidate | secondary | 50/50 | +0.720 [+0.600, +0.840], 2.9×10⁻¹¹ | +38.3 [+10.6, +66.7], 0.48 | **higher** / no measurable difference |
| adaptive − baseline policy | secondary | 48/50 | +0.960 [+0.900, +1.000], 7.1×10⁻¹⁵ | −106.5 [−120.1, −94.5], 7.1×10⁻¹⁵ | **higher** / **lower** |
| adaptive − PPO | secondary | 29/50 | +0.040 [−0.040, +0.120], 0.63 | +19.1 [−5.0, +51.4], 0.006 | no measurable difference / no measurable difference |

"Lower" fuel against the baseline policy is expected: landing burns fuel, and `noop` burns none.

## 8. Results: held-out execution

| Arm | Landed | Crashed | Timeout | Mean flown ΔFuel | Abstained | Admitted / scored | CDS / PDS-only |
|---|---|---|---|---|---|---|---|
| adaptive | 43 | 4 | 3 | −131.0 | 3 | 244/700 | 205/39 |
| fixed | 43 | 5 | 2 | −124.7 | 4 | 232/700 | 205/27 |
| adaptive weights, fixed budgets | 43 | 5 | 2 | −122.5 | 4 | 232/700 | 205/27 |
| fixed weights, adaptive budgets | 43 | 4 | 3 | −133.2 | 3 | 244/700 | 205/39 |
| random certified | 38 | 6 | 6 | −175.9 | 4 | 235/700 | 205/30 |
| no certification | 45 | 2 | 3 | −134.3 | 0 | 700/700 | 205/39 |
| random candidate | 13 | 28 | 9 | −154.8 | — | — | — |
| baseline policy (`noop`) | 0 | 50 | 0 | 0.0 | — | — | — |
| PPO | 45 | 3 | 2 | −123.6 | — | — | — |

**Paired comparisons** (a − b, per seed; exploratory, see section 6):

| Comparison | Kind | Seeds flying different skills | Landed: mean diff [95 % CI], p | Flown ΔFuel: mean diff [95 % CI], p | Verdict, exploratory (landed / fuel) |
|---|---|---|---|---|---|
| adaptive − fixed | **primary** | 5/50 | 0.000, — | −6.4 [−25.3, +5.6], 0.375 | no measurable difference / no measurable difference |
| adaptive weights, fixed budgets − fixed | secondary | 4/50 | 0.000, — | +2.2 [+0.1, +6.0], 0.125 | no measurable difference / no measurable difference |
| fixed weights, adaptive budgets − fixed | secondary | 1/50 | 0.000, — | −8.5 [−25.6, 0.0], 1 | no measurable difference / no measurable difference |
| adaptive − random certified | secondary | 37/50 | +0.100 [0.000, +0.200], 0.125 | +44.9 [+8.9, +77.0], 3.1×10⁻⁴ | no measurable difference / **higher** |
| adaptive − no certification | secondary | 4/50 | −0.040 [−0.100, 0.000], 0.5 | +3.3 [−4.3, +11.5], 0.63 | no measurable difference / no measurable difference |
| adaptive − random candidate | secondary | 50/50 | +0.600 [+0.440, +0.760], 6.9×10⁻⁸ | +23.8 [−19.3, +66.3], 0.48 | **higher** / no measurable difference |
| adaptive − baseline policy | secondary | 47/50 | +0.860 [+0.760, +0.940], 2.3×10⁻¹³ | −131.0 [−164.0, −104.3], 1.4×10⁻¹⁴ | **higher** / **lower** |
| adaptive − PPO | secondary | 29/50 | −0.040 [−0.140, +0.060], 0.69 | −7.4 [−34.3, +13.5], 0.85 | no measurable difference / no measurable difference |

**Same seed against held out:**

| Arm | Landed: same seed / held out | Mean flown ΔFuel: same seed / held out |
|---|---|---|
| adaptive | 48 / 43 | −106.5 / −131.0 |
| fixed | 46 / 43 | −95.9 / −124.7 |
| random certified | 48 / 38 | −141.2 / −175.9 |
| no certification | 49 / 45 | −113.0 / −134.3 |
| PPO | 46 / 45 | −125.6 / −123.6 |

**Foresight is worth 3 to 5 landings to the arms that pick the best admitted skill,** and 10 to
the random-certified arm. PPO, which ignores the certificates, barely changes between modes. On
unseen starts, the certified loop lands about as often as PPO alone.

## 9. What changed decisions

Counted per step against the fixed starting weights and ε (`adaptive` arm):

| | Same seed | Held out |
|---|---|---|
| Picks changed by MetaMo's weights | 4/50 | 4/50 |
| Steps where some ε in [0, 0.5] changes an admission | 33/50 | 33/50 |
| Admissions gained / lost by MetaMo's ε against 0.1 | +13 / −0 | +12 / −0 |
| Picks changed by MetaMo's ε | 2/50 | 1/50 |
| Picks changed by certification (best of all candidates against best admitted) | 2/50 | 3/50 |
| Candidates rejected by the task-failure guard / by PDS | 326 / 129 | 326 / 130 |
| Steps with nothing admitted (`noop` flown, always a crash) | 2 | 3 |

- **The weights.**
  - In the weights-only ablation, the 4 seeds where the pick differed from the fixed arm's (5002,
    5010, 5019, 5043) all used less fuel, by 1, 7, 3 and 23 units. That is the same direction on
    every seed the weights touched, but too few seeds for a verdict (p = 0.125).
  - MetaMo relaxes caution after landings, so the Safety weight spends 45 of 50 steps in the
    0–0.45 band (same seed).
  - On development seeds 1–40, 28 of this candidate set's 41 switch points (the Safety weights where
    the best admitted skill changes) lie above 0.6, and 17 above 0.9 (see "How far priorities have
    to move" in `docs/subrep_metamo_integration.md`). Lower Safety weights rarely change the best
    skill.
- **The budget.**
  - On seeds 5032 and 5046, the fixed ε of 0.1 admitted nothing, so the fixed arm flew `noop` and
    crashed. MetaMo's higher ε admitted a skill that landed. That is the 2 extra landings of both
    adaptive-budget arms.
  - On the held-out starts this did not repeat:
    - on 5032, the skill MetaMo's ε admitted timed out on the new start;
    - on 5046, MetaMo's ε had fallen to 0.155 after earlier failures, and the adaptive arm
      abstained too.
- **The gates against no gates.**
  - The guard rejects every crash, 326 of 700 candidate evaluations.
  - PDS rejects another 129. Among them, on seed 5034, is `ppo_deterministic`, which lands.
    - Its Δr is +200: a landing against `noop`'s crash.
    - Its ΔFuel is −331, so the margin Δr + min Δn is −131, beyond the tolerance of 109 at that
      step's ε of 0.36.
    - The adaptive arm abstained and crashed. The no-certification arm flew `ppo_deterministic`
      and landed.

    This is why no-certification lands slightly more often: 49 vs 48 on the same seed (seed 5034),
    and 45 vs 43 held out (seeds 5034 and 5046, where the adaptive arm abstained and no-certification
    flew a skill that landed).
- **Fallbacks.** Every abstention flew `noop`, and `noop` crashed on all 100 of its flights.

**Results per Safety-weight band** (`adaptive`; where MetaMo's weights moved, and how those steps
ended):

| Safety weight | Same seed: steps, landed | Held out: steps, landed |
|---|---|---|
| 0–0.45 | 45, 43 landed | 36, 31 landed |
| 0.45–0.6 | 4, 4 landed | 11, 9 landed |
| 0.6–1 | 1, 1 landed | 3, 3 landed |

The fixed arm stays at 0.632, in the top band, on every step.

**How good the choices were.** Two descriptive measures, both in the units of the selection score
Δr + w·Δn:
- **Missed value:** on each start, the score of the best skill that doesn't fail the task there
  (or 0 for `noop`), minus the score of the skill actually flown.
  - It is scored with that step's weights; the policy arms use the fixed starting weights.
  - 0 means the best available choice was made.
- **Decision margin:** how far ahead the chosen skill's score was of the second-best admitted
  skill's. A small margin means a close call.

> **Same measures, different names.** `summary.md`, `summary.json` and `analyse.py` use the
> standard decision-making terms:
> - **"Regret"** (`regret`) is the missed value.
> - **"Score gap"** (`score_gap`) is the decision margin.
>
> Each pair is the same measure, computed the same way. "Regret" is not a judgement on the work:
> in decision-making it means only how much better the best available choice would have been than
> the choice made.

| Arm | Missed value, same seed: mean (steps above 0) | Missed value, held out: mean (steps above 0) |
|---|---|---|
| adaptive | 0.5 (1) | 52.3 (25) |
| fixed | 21.0 (4) | 56.6 (29) |
| random certified | 23.6 (38) | 101.0 (45) |
| no certification | 0.5 (1) | 43.6 (25) |
| PPO | 35.7 (28) | 44.7 (36) |
| random candidate | 426.7 (50) | 392.0 (49) |
| baseline policy (`noop`) | 340.2 (50) | 364.6 (50) |

- **On the same seed, all of the missed value in the adaptive and fixed arms comes from
  abstaining.**
  - Adaptive: 1 step (seed 5034).
  - Fixed: 4 steps (5008, 5032, 5034, 5046), each one an abstention that crashed while a skill that
    doesn't fail the task was available.
  - On every step where they flew a skill, they flew the best one.
- **On held-out starts,** missed value grows for every certified arm. It comes from skills that do
  not land on the new start and from abstentions, and the certified arms end close to PPO.
- **The decision margin is small.** Its median is 3.3 score points for adaptive and 2.5 for fixed,
  against scores in the hundreds. Most choices are close calls between the two PPO pilots, whose
  outcomes are nearly identical. So where the weights did flip such a choice, the fuel difference
  was small (1–7 units).

## 10. Certificates as predictions (held-out)

| `adaptive` | |
|---|---|
| Selected skills that landed on the held-out start | 43/47 |
| Admissions the same gate would also admit there | 158/244 (65 %) |
| Rejections the same gate would admit there | 63/456 (14 %) |
| Certified to land, did not | 4 |
| Mean absolute error of the selected skill: Δr / ΔSafety / ΔFuel | 10.6 / 97.2 / 46.5 |

On the same seed, the prediction errors and the failed certified landings are all 0, as they must
be: the certificate and the flight are the same episode.

**Reuse per skill (admissions still admitted on the held-out start):**
- the PPO pilots hold best: `ppo_deterministic` 38/44, `ppo_stochastic` 41/43;
- the fuel-wasting variants hold worst: `ppo_waste_main_18` 2/14, `ppo_waste_main_20` 0/10,
  `ppo_waste_side_20` 6/22.

A certificate from one start is a weak prediction for a skill whose outcome varies a lot between
starts.

## 11. MetaMo's behaviour, and the MDN and CVaR side report

| `adaptive` | Same seed | Held out |
|---|---|---|
| ε | 0.100–0.372 | 0.000–0.374 |
| α | 0.098–0.411 | 0.050–0.399 |
| Safety weight | 0.217–0.632 | 0.241–0.713 |
| Securing | 0.068–0.501 | 0.062–0.896 |
| Steps with ε = 0 / α at its floor (0.05) | 0 / 0 | 1 / 5 |
| Mean risk fed back | 0.136 | 0.196 |

- **MetaMo never saturates in the adaptive arm:** Securing stays below 0.95 throughout.
- **It responds to outcome quality.** In the random-certified arm on held-out starts, worse picks
  bring more timeouts and crashes. Securing passes 0.95 from step 4 and reaches 1.0, ε is 0 on 14
  steps, and α sits at its floor on 27.
- **CVaR is far more permissive than PDS (same seed).** It would admit 369 candidates against PDS's
  245, 124 of them ones PDS rejects: nearly all of the 374 the task-failure guard lets through. It
  decides nothing here: PDS's reported verdict agrees with the decision on every candidate.
- **MetaMo's weights rarely lie inside the trained MDN's support region:** 0 of 50 steps (same seed)
  and 1 of 50 (held out). The MDN is trained to a schedule, not to MetaMo.

## 12. Counting the landing once or twice

The landing result counts in both Δr and ΔSafety. Before the freeze, this was re-checked against
counting it once, under the task-danger risk, on development seeds 1–40. The rule was written before
the run: switch only on a measured benefit, with no loss elsewhere.

**What the re-check found:**
- **identical selections** on 40 seeds and on 48 live steps;
- **the same recovery:** 3 landings bring ε back to 0.1 under both conventions;
- **fewer ε-sensitive records** when counting once (31 vs 38).

The convention was kept. The full table is in "Payoff and Safety" in
`docs/subrep_metamo_integration.md`, and `experiments/count_once/` reproduces it.

## 13. Limitations

- **Same-seed replay has perfect foresight.** Its results show the decision rule, not
  generalisation. The held-out mode is the measurement of reuse.
- **One environment, two objectives.** With Safety and Fuel only, a weight vector is one number.
  Most of the trade-off space lies where MetaMo seldom goes.
- **The candidate set is dominated by the PPO pilots.** `ppo_deterministic` and `ppo_stochastic`
  make 44 of the adaptive arm's 48 picks (same seed). Weights can only change which of the two flies,
  plus the occasional fuel-wasting variant.
- **The fallback always crashes.** When nothing is admitted, `noop` flies, and it crashed on every
  one of its 100 flights. A strict gate therefore turns abstention into a crash.
- **The baseline makes fuel bind.** Every candidate is measured against `noop`, which crashes
  without burning fuel. So every landing shows a large fuel loss, min Δn is almost always Fuel, and
  PDS can reject skills that land (seed 5034).
- **Certificates come from one start.** 65 % of admissions hold on a new start, and 4 certified
  landings did not land.
- **The MDN is trained to a schedule, not to MetaMo.** MetaMo's weights are almost never inside its
  region, and CVaR with it admits nearly every candidate the task-failure guard lets through. It is
  reported, not used to decide.
- **The bridge coefficients were designed, not fitted:** the weight mapping, the budget gains and
  the ε unit.
- **The appraisal scales come from seed 1.** Its payoff scale is the largest of seeds 1–20 (114.3,
  against a median of 92.9); its motive scale is at the median (232.2, against 231.8). A larger
  payoff scale gives a landing's or crash's Δr less weight in MetaMo's conduciveness. Under the
  task-danger risk, the risk itself reads neither scale.
- **50 seeds and a strict verdict rule.** A difference needs at least 6 differing seeds, all in the
  same direction, or more seeds with a clear majority. The primary comparison had 6 and 5 differing
  seeds, in mixed directions.
- **Connected steps, one sequence per arm.** In every MetaMo arm, each step depends on the outcomes
  before it, and each arm was run as one sequence. The statistics treat its steps as independent,
  so every interval, p-value and verdict is exploratory (section 6). This run has no independent
  repetitions to measure that uncertainty properly.

## 14. What the results show needs improving

These come from the measurements above. Each states what was observed, why it limits the
evaluation, and what change would address it.

1. **A safe fallback instead of `noop`.**
   - **Observed:** every abstention crashed (2–4 per certified arm and mode). The only landings
     MetaMo's budget gained were abstentions it avoided. On the same seed, abstaining is the only
     source of missed value in the adaptive and fixed arms.
   - **Why it limits:** with a fallback that always fails, a stricter gate can only lose landings.
     Caution has no safe option to fall back to.
   - **What would address it:** a fallback that is itself safe, for example the best skill the guard
     doesn't reject, or a known landing controller. Abstention would then cost fuel, not the
     episode.
2. **Candidates whose trade-offs fall inside the weight range MetaMo actually visits.**
   - **Observed:** MetaMo's Safety weight sits at 0.22–0.71, mostly below 0.45. The switch points
     where the best skill changes lie mostly above 0.6 (28 of 41 on development seeds), so the
     weights changed only 4 of 50 picks.
   - **Why it limits:** if no switch point lies where the weights move, adaptive and fixed weights
     make the same decisions, and the primary comparison cannot show a difference.
   - **What would address it:** candidates that trade Safety for Fuel at Safety weights between
     about 0.2 and 0.6, such as faster, less careful landings. Then MetaMo's movement would decide
     between real alternatives.
3. **Certificates checked over several starts, not one.**
   - **Observed:** only 65 % of admissions hold on a new start. The fuel-wasting variants hold
     worst (0 of 10 for `ppo_waste_main_20`), and 4 skills certified to land did not.
   - **Why it limits:** a skill admitted on one lucky start is flown as if certified.
   - **What would address it:** admission on the outcome over several starts, for example the worst
     case or a lower quantile. Then a certificate predicts what it claims on starts it hasn't seen.
4. **An environment with more objectives.**
   - **Observed:** with two objectives, MetaMo's 8 goals collapse onto one number, the Safety
     weight.
   - **Why it limits:** the weights can express almost nothing beyond "more or less careful", and the
     mapping's goal structure is untested.
   - **What would address it:** an environment with more objectives whose candidates trade them
     against each other. The six-objective Minecraft stand-in (`env/minecraft_stub.py`) has the
     objectives. Different goals would then favour different skills, and the dimension-generic
     bridge would face the case it was built for.

The results also point to two more:

5. **A baseline that lands.**
   - **Observed:** against a `noop` that crashes without burning fuel, every landing shows a large
     fuel loss, and PDS rejected a skill that lands (`ppo_deterministic`, seed 5034).
   - **Why it limits:** the gate's worst-objective test reads fuel against a baseline that never
     uses any, which penalises the very behaviour the task asks for.
   - **What would address it:** measuring Δ against a baseline that completes the task, for example
     the PPO pilot. Then "improvement" means improving on a landing, not on a crash.
6. **Independent sequences for the statistics.**
   - **Observed:** each MetaMo arm ran as one sequence of 50 connected steps, and the comparisons
     treat those steps as independent (section 6).
   - **Why it limits:** the intervals and p-values can overstate the evidence. So no "higher" or
     "lower" verdict in this run is established, however large the difference.
   - **What would address it:** several independent sequences on new, unused seeds, with MetaMo
     reset at the start of each and feedback kept within it. The sequence would then be the unit the
     statistics count, with settings frozen before the run as here.

## 15. Reproduction

From the repository root, on Linux, with the project's environment and the MetaMo submodule at
`4171b1d`:

```bash
unset SUBREP_METAMO_PATH
python experiments/lunar_lander_adaptive/run_evaluation.py \
    --settings experiments/lunar_lander_adaptive/frozen_settings.json
python experiments/lunar_lander_adaptive/analyse.py runs/lunar_lander_adaptive/frozen_settings \
    > runs/lunar_lander_adaptive/frozen_settings/summary.md
```

- **The run:** flies 3,750 episodes once into an episode cache, then runs every arm in both modes
  from it. It took about 8 minutes on the first run and about 35 on a re-run on the same machine;
  most of the time is flying the episodes.
- **The re-run with the fingerprinted cache.** After the cache began recording its flight
  fingerprint, the final run was repeated from the unchanged `frozen_settings.json`. The old cache
  carried no fingerprint, so its 3,750 episodes were flown again. Every flight, every step and
  printed row of all 18 arm–mode runs, and every number in the summary came out identical.
- **Reusing the cache.** A later run reuses the saved cache only if its candidates, its seeds and
  its flight fingerprint all match. The fingerprint covers the PPO checkpoint, the code that flies
  an episode, the rollout constants, and the platform and package versions
  (`experiments/lunar_lander_adaptive/provenance.py`). Otherwise the episodes are flown again.
  `run_info.json` records which happened and why, and where the cache that was used was built.
- **Checking the cache against live flights.**
  - `tests/test_lunar_lander_adaptive_evaluation.py` checks, on development seeds, that a cached run
    equals a live one.
  - On the evaluation seeds, flying all 9 arms live in both modes gave identical steps and printed
    rows in all 18 runs.
- **Re-running** gives identical JSON.
- **The count-once re-check:**

  ```bash
  python experiments/epsilon_scale/collect.py
  python experiments/count_once/recheck.py
  ```

How the evaluation works, and every metric, is described in
`experiments/lunar_lander_adaptive/README.md`. In the summary files, "Regret" is this report's missed
value and "Score gap" its decision margin (see section 9).
