# The direct MetaMo mapping against the MDN mode on MO-LunarLander

**Question.** Does SubRep decide better on MO-LunarLander when it uses the distribution of an MDN
conditioned on MetaMo's state (the MDN mode) than when it uses MetaMo's weights directly (the
direct mapping, the default when this comparison was run)?

**Answer on this run.** No measurable difference in either landing or fuel use. The MDN mode landed
on 5 more of 300 held-out decisions (271 against 266). Three of those came from the one thing it
can do that the direct mapping cannot: admit, through CVaR, a skill on a start where PDS admitted
nothing, so the loop did not fall back to the idle baseline and crash.

**The default since review.** The comparison was run with the direct mapping as the default, and
it was to stay so until these results were reviewed. After review, the MDN mode was made the
integration's default on MO-LunarLander (`demo/run_lunar_lander_metamo.py`; `--mode direct` keeps
the direct mapping). That was a decision taken on review: the comparison itself found no measurable
difference.

The mode, its inputs and its training are described in `docs/mdn_metamo_conditioning.md`; the
commands are in `experiments/lunar_lander_mdn/README.md`.

## 1. Setup

| | |
|---|---|
| Settings | `experiments/lunar_lander_mdn/frozen_settings.json`, committed before any of its starts was run (SHA-256 `3165026a…`); the run records it as frozen |
| Code | this branch, with the two certification fixes in §9; MetaMo `4171b1d` |
| Checkpoint | `models/lunar_metamo_mdn.pth`, version 2.0, SHA-256 `d4f8efb3…` (checked at load); λ = 0.5, κ = 20 |
| Starts | 300000–300299, used by no earlier run and by neither training nor validation; held-out flights from 310000–310299 |
| Sequences | 30 independent sequences of 10 decisions. Each starts a fresh governor, pipeline and controller; feedback carries over within a sequence, never across. Arms are paired by sequence |
| Candidates | 14 non-idle skills (`tradeoff`), the idle baseline, the task-failure guard first |
| Modes | **held-out** (certify on s, fly from s + 10000; primary) and same-seed |
| Runtime | 308 s, every flight from one episode cache |

**Arms**

| Arm | Weights | Admission after the guard |
|---|---|---|
| `direct` (the default when this ran) | MetaMo's | PDS over the full simplex |
| `mdn` | the MDN's Dirichlet mean | PDS over the MDN's region, or CVaR over its distribution |
| `mdn_full_simplex` | the MDN's mean | PDS over the full simplex, or CVaR |
| `mdn_selection` | the MDN's mean | PDS over the full simplex |
| `fixed` | MetaMo's starting weights, held | PDS over the full simplex |

"Over the full simplex" holds on every call: these arms, and the fallback the MDN arms use on a
refused step, check every weighting even on a start the pipeline has certified before.

**Rule, fixed before the run.** Only two comparisons carry a verdict: `mdn` against `direct`
(primary) and `mdn` against `mdn_full_simplex` (secondary), held-out, on landed rate and mean flown
fuel per sequence. A difference needs a bootstrap 95 % interval that excludes 0 and a sign test
below 0.05 over the 30 sequences. Every other number is descriptive.

## 2. The comparisons (held-out)

| `mdn` − `direct` | Mean difference per sequence | 95 % interval | Sign test p | Verdict |
|---|---|---|---|---|
| Landed rate | +0.017 | [−0.003, +0.040] | 0.625 | no measurable difference |
| Mean flown fuel | +1.0 | [−3.7, +7.4] | 1.000 | no measurable difference |
| Fuel on the 264 starts where both landed | +1.1 | [−0.9, +4.3] | 0.727 | descriptive |

Fuel deltas are negative when fuel is spent, so a positive difference means the MDN mode used
less. 11 of the 30 sequences flew a different skill on at least one step.

| `mdn` − `mdn_full_simplex` | | | | |
|---|---|---|---|---|
| Landed rate, mean flown fuel | 0 | [0, 0] | — | uninformative: the two arms flew the same skill on every start |

## 3. Per arm (held-out, 300 decisions each)

| Arm | Landed | Crashed | Timed out | Mean flown ΔSafety | Mean flown fuel | Abstentions |
|---|---|---|---|---|---|---|
| `direct` | 266 (88.7 %) | 26 | 8 | +271.9 | −126.3 | 8 |
| `mdn` | 271 (90.3 %) | 24 | 5 | +274.6 | −125.3 | 5 |
| `mdn_full_simplex` | 271 | 24 | 5 | +274.6 | −125.3 | 5 |
| `mdn_selection` | 268 | 27 | 5 | +272.4 | −122.6 | 8 |
| `fixed` | 264 | 27 | 9 | +270.7 | −128.4 | 8 |

**Admissions** (over 300 × 14 candidate checks):

| Arm | PDS only | CVaR only | Both | Guard rejections |
|---|---|---|---|---|
| `direct` | 1,442 | — | — | 1,934 |
| `mdn` | 1 | 244 | 1,469 | 1,934 |
| `mdn_full_simplex` | 0 | 267 | 1,446 | 1,934 |
| `mdn_selection` | 1,446 | — | — | 1,934 |

**How the CVaR-only admissions did on the unseen start** (`mdn`): of 244, 107 landed, 128 timed
out and 9 crashed. Selection rarely picked them: 3 times, and all 3 landed. Each is recorded with
the route `CVAR`, its CVaR value as its margin and the evidence to compute that value again, so it
converts into a `CVAR` certificate (`certification/README.md`).

**Selection changes against `direct`:** `mdn` 23 steps in 11 sequences; `mdn_selection` 19 steps in
10 sequences; `fixed` 44 steps in 22 sequences.

**Support coverage:** MetaMo's weight was inside the MDN's region on every decision, the MDN's mean
was inside its own region on every decision, and no step was refused.

## 4. Where the difference came from

The 23 held-out steps where `mdn` and `direct` selected differently:

| `direct` | `mdn` | Steps |
|---|---|---|
| a PDS-admitted skill, landed | another PDS-admitted skill, landed | 11 |
| abstained, flew idle, **crashed** | a **CVaR-only** skill, **landed** | 3 |
| a PDS-admitted skill, timed out | another, landed | 3 |
| a PDS-admitted skill, crashed | another, landed | 1 |
| a PDS-admitted skill, landed | another, crashed | 2 |
| same result, different skill (crashed or timed out) | | 3 |

Three of the five extra landings are the starts 300139, 300234 and 300237. There, PDS admitted
nothing, so the direct mapping abstained and flew idle, which crashes. CVaR admitted a skill, it was
selected, and it landed. The other two extra landings are the net of choosing by the MDN's mean
among the same PDS admissions: four better outcomes and two worse. `mdn_selection`, which only
selects by the mean, gained 2.

In same-seed mode (the gate saw the outcome it admits), `mdn` landed on 295 against 292, and the
three extra landings are the same three rescued abstentions.

## 5. What the support region did

Nothing measurable. The `mdn` and `mdn_full_simplex` arms flew the same skill on every start in
both modes. The learned region is close to the whole simplex (support about (1.0, 0.98)), because on
LunarLander the landing skills' picks hold up on unseen starts under almost every weighting, and the
region is trained from exactly that. PDS over the region passed 1,470 skills against 1,446 over the
full simplex, but CVaR admitted all but one of the extra 24 anyway, so the two arms' admitted sets
differ by one skill (1,714 against 1,713), and that skill was never selected.

## 6. Same-seed mode (descriptive)

| `mdn` − `direct`, same-seed | Mean difference | 95 % interval | Sign test p |
|---|---|---|---|
| Landed rate | +0.010 | [0.000, +0.027] | 0.500 |
| Mean flown fuel | −3.7 | [−9.4, −0.1] | 0.007 |
| Fuel on the 292 starts where both landed | −0.2 | [−0.8, +0.3] | 0.118 |

Over all flights, the MDN mode used more fuel. Where both arms landed, the difference is 0.2 units:
most of the gap is the three rescued abstentions, which landed and spent fuel where idle crashed and
spent none. Same-seed numbers carry no verdict.

## 7. Controlled examples

On start 400000 (unused), from MetaMo's starting state, the MDN's mean Safety weight follows
MetaMo's in direction, more weakly:

| Change | MetaMo Safety weight | MDN mean Safety weight |
|---|---|---|
| Securing 0.5 → 0.95 | 0.632 → 0.766 | 0.551 → 0.598 |
| Self goal 0.3 → 1.3 | 0.507 → 0.851 | 0.517 → 0.617 |
| Five crashes | 0.632 → 0.902 | 0.551 → 0.737 |
| then five landings | 0.902 → 0.416 | 0.737 → 0.459 |

As Securing rises, CVaR admits one or two more fuel-wasting variants (`ppo_waste_main_18`, `_20`) on
that start; the selection stays `ppo_deterministic` throughout.

## 8. Limitations

- **One run, 30 sequences.** The landing gain is 5 decisions in 300; its interval includes 0.
- **The MDN mode is looser by design.** CVaR has no tolerance and does not move with ε. Its
  admissions transfer poorly: 44 % of the CVaR-only admissions landed on the unseen start, and 52 %
  timed out. Selection by score kept almost all of them from flying; a different ranking or pool
  could fly more of them.
- **The region constrains almost nothing here,** so the comparison with full-simplex PDS cannot show
  an effect. On an environment where good choices depend more on the weighting, it could.
- **The gain is mostly a fallback effect.** Three of five extra landings come from not abstaining. The
  direct mapping's abstentions fly the idle baseline, which crashes; a better fallback would close
  most of this gap for both modes.
- **κ is a chosen setting,** fixed by the written rule on validation data; λ and κ moved the
  validation landing rate by at most one decision in a hundred.
- **The MDN follows MetaMo more weakly than MetaMo itself moves,** because λ = 0.5 pulls its mean
  halfway toward the weights whose picks held up.
- Two objectives only; the bridge and the targets are dimension-generic but untested on m > 2.

## 9. The re-run after two certification fixes

The comparison was first run with two gaps in the certification code, both now fixed, and then run
again from the unchanged frozen settings and checkpoint:

1. **Full-simplex checks on every call.** On a start it had certified before, the pipeline checked
   PDS only against the weights skills had already been certified under there, so a rejected skill
   could pass on a later call. The full-simplex arms and the fallback now check every weighting on
   every call (`pds_over_full_simplex`). No pipeline in this run certifies a start twice, so this
   changed no admission.
2. **CVaR-only admissions recorded as such.** They were labelled PDS with a negative PDS margin, so
   they could not become certificates. They are now recorded as `CVAR`, with their CVaR value as the
   margin and the evidence to compute it again, and CVaR draws each candidate's samples from a
   recorded seed (`cvar_seed`) so that value is reproducible.

**What changed:** no selection, no flight and no result, in any arm or mode, so every verdict and
every number in §2, §3 (except the admissions below), §4 and §6 is as before. The seeded CVaR
samples moved a handful of CVaR verdicts that sit near 0: held-out, the `mdn` arm's CVaR-only
admissions went from 242 to 244 (104 → 107 landed on the unseen start, 129 → 128 timed out, 9
crashed in both) and `mdn_full_simplex`'s from 265 to 267. The numbers above are the re-run's.

The run was repeated once more after three later changes, again from the unchanged settings and
checkpoint: stored CVaR skills reused by the MDN selectors only under the current distribution and
risk level, a recorded seed for every CVaR approval, and the MDN mode as the demo's default. Every
decision, in every arm and mode, came out identical.

## 10. Reproduce

In WSL, with the venv active and `SUBREP_METAMO_PATH` unset, after the training steps in
`experiments/lunar_lander_mdn/README.md`:

```bash
python -m experiments.lunar_lander_mdn.run_comparison --settings experiments/lunar_lander_mdn/frozen_settings.json
python -m experiments.lunar_lander_mdn.analyse runs/lunar_lander_mdn/frozen_settings --examples \
    > runs/lunar_lander_mdn/frozen_settings/summary.md
```

The run refuses to start unless `frozen_settings.json` is committed and unchanged and the checkpoint
matches its SHA-256. The episode cache for the final starts is built on first use and reused
afterwards; the whole run took about eight minutes on six worker processes.
