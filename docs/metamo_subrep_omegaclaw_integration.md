# MetaMo → SubRep → OmegaClaw Integration

**Purpose:** Explain each decision of the MetaMo loop through OmegaClaw before the selected skill
flies, without letting the explanation change the decision.

## Goal

The MetaMo loop (`docs/subrep_metamo_integration.md`) already decides on its own: MetaMo sets the
priorities and the risk budgets, and SubRep certifies, ranks and selects a skill under them. This
integration adds an explanation of each decision. SubRep's evidence for the decision is sent to
Omega, the agent behind OmegaClaw, after SubRep selects and before the skill flies. The reply is
checked against that evidence and logged. It never changes the pick, the flight or MetaMo's update.

It runs on MO-LunarLander, in both of the loop's modes, on decisions recorded by the frozen runs or
made live.

Relevant code:

- `bridge/`: the MetaMo coupling; `bridge/mdn_controller.py` is the MDN mode
- `integration/omegaclaw/`: the OmegaClaw package (the explanation contract, the prompt, the
  checks, the WebSocket gateway to Omega, the audit log)
- `integration/metamo_omegaclaw/`: the adapter from the loop's decisions to that contract
- `experiments/lunar_lander_adaptive/`: the direct mapping's frozen evaluation, whose decisions are
  replayed (`docs/lunar_lander_adaptive_evaluation.md`)
- `experiments/lunar_lander_mdn/`: the frozen comparison of the two modes, whose decisions are
  replayed (`docs/lunar_lander_mdn_comparison.md`)

---

## 1. The loop and the roles

```text
MetaMo: goals and modulators; weights w, PDS budget ε, CVaR tail level α
  -> the MDN (MDN mode): weights and region W_x from MetaMo's state
  -> SubRep: task-failure guard, PDS gate or CVaR, ranking, selection or abstention
  -> Omega: explanation and advisory concerns, checked and logged
  -> the selected skill flies (noop when SubRep abstains)
  -> its outcome goes back to MetaMo
```

| Component | Owns | Does not |
|---|---|---|
| MetaMo | The weights, ε and α; appraising each flown outcome with its own weights | Certify, rank or select skills |
| SubRep | The MDN's prediction, the guard, the PDS and CVaR gates, the ranking, and the decision or abstention | Change MetaMo's state or budgets |
| Omega | An explanation and advisory concerns, before the flight | Choose, veto or re-rank skills |

Omega is asked after the decision and before the flight, so an explanation never describes a
flight; the checks reject one that claims a skill was executed. The request is in
`EXPLANATION_ONLY` mode, and a reply must give `SUBREP_DECISION` as its selection basis.

---

## 2. The two modes

**The MDN mode (the default).** An MDN conditioned on MetaMo's state predicts a Dirichlet
distribution over the weights and a region W_x = {w on the simplex : wᵢ ≤ sᵢ}. The distribution's
mean replaces MetaMo's weights for the step. After the task-failure guard, a skill is admitted by
the PDS gate over W_x, or by the CVaR gate over the distribution when PDS rejects it. When the mean
lies outside its own region, the prediction is refused and the step runs as the direct mapping
(`bridge/mdn_controller.py`).

**The direct mapping.** MetaMo's weights, and the PDS gate over the full simplex, after the same
guard. With `gates` `pds-or-cvar` or `cvar` in its settings, the CVaR gate also runs, over the
distribution of the MDN at the settings' `mdn` for the start observation: an MDN that is not
conditioned on MetaMo. With `pds-or-cvar` it admits a skill PDS rejects; with `cvar` its verdict
alone decides.

MetaMo keeps the risk budgets in both modes. The adapter reads which mode a step ran in from the
step itself, so a refused prediction is explained as the direct mapping.

---

## 3. How a decision becomes an explanation

### 3.1 The request

`integration/metamo_omegaclaw/requests.py` builds one `RecommendationRequest` per decision from the
step's candidates. It does not use the package's `service.py`, which works from a skill library of
stored certificates, while the loop certifies every candidate afresh on each start.

- **Weights:** the weights SubRep scored with: the MDN's mean in the MDN mode, MetaMo's in the
  direct mapping and on a refused step.
- **Admitted skills,** each with its score Δr + Σ wᵢ·Δnᵢ, its Δr and Δn, and a certificate whose
  content depends on how it was admitted:

| Admitted by | Gate type | Margin | Region |
|---|---|---|---|
| PDS over the full simplex | CDS when Δr + min Δn ≥ 0, otherwise PDS | Δr + min Δn, plus the tolerance for PDS | `FULL_SIMPLEX` |
| PDS over the MDN's region | CDS or PDS, with the worst change over W_x in place of min Δn | as above | `MDN_WX`, with ψ, the MDN's concentration and its support values |
| CVaR (the MDN mode; the direct mapping with `pds-or-cvar` or `cvar`) | `CVAR` | the CVaR value, at least 0 | `MDN_WX`, with the MDN's concentration; support values 1 where the PDS gate checks the full simplex |

  A `CVAR` skill also carries its CVaR evidence: the value, the tail level α, the sample count, the
  sample seed and the base gate's own margin. That margin is negative where the base gate or CVaR
  admits, and of any sign where CVaR decides alone. Like every `MDN_WX` skill, a `CVAR` skill is
  certified for the MDN's distribution, not for every weighting, so it has no certified
  alternatives.
- **Rejected skills:** `GATE_FAILED` exclusions, whose reason names the check that rejected the
  skill: the task-failure guard, the PDS gate, both the PDS gate and the CVaR gate where either
  admits, or the CVaR gate where it decides alone.
- **The decision:** the contract ranks the admitted skills itself, and the builder raises
  `DecisionMismatch` unless the contract's pick is SubRep's or both abstain.
- **Task context:** the decision step, the seed the candidates were certified on and the seed the
  pick flies from, ε and the PDS tolerance, the mode, MetaMo's Securing, Threshold and Approach,
  in the MDN mode whether the prediction was refused, and, wherever CVaR can admit, α.

In a live run every margin the adapter computes is checked against the pipeline's own. The MDN
mode's pipeline derives each CVaR seed from its own seed, the start and the skill, so the live hook
computes each CVaR value again and checks it against the record's. The direct mapping draws its
CVaR seeds at random, so there the value is read from the result the pipeline stored for the step,
and checked against the record's margin. In a replay, the CVaR values are not in the recorded
steps, so `integration/metamo_omegaclaw/replay.py` computes each one again from the seed the run
derived, and refuses a value that disagrees with the recorded verdict.

### 3.2 What Omega is told, and how its reply is checked

`integration/omegaclaw/adapter.py` writes the request into the prompt, as JSON by default or as
MeTTa text with `--evidence-format metta`, with rules for reading it: what each exclusion stage
means, that a runner-up is only the skill the decision names, which evidence an advisory concern
must cite. When a request holds a `CVAR` skill, one more rule says what a CVaR admission is
(`adapter.py:415`).

The reply is checked in three layers:

1. **Format:** the reply's schema, its request ID, its mode and its selection basis.
2. **The decision:** the reply's selected skill and abstention echo SubRep's, it cites the
   decision's scores, and every advisory concern cites the evidence it needs. For example,
   `CVAR_ONLY_ADMISSION` must be about a selected `CVAR` skill whose base gate rejected it, and cite
   its gate type and CVaR value.
3. **The explanation text** (`integration/omegaclaw/claims.py`): the skills named and the roles
   given to them, and the scores, weights, deltas, numbers and alternatives quoted in the prose,
   are compared with the request.

An invalid reply gets one correction prompt. A reply that fails again is recorded as
`invalid_response`; no reply before the gateway's timeout is recorded as `backend_error` and not
retried. In every case SubRep's decision stands.

---

## 4. What changed in the OmegaClaw package

The package's contract knew CDS and PDS only. A decision whose admitted set held a skill admitted by
CVaR alone could not be sent without calling that skill something it is not. That is 121 of the 300
held-out decisions of the comparison's `mdn` arm. The changes, all additive:

| File | Change |
|---|---|
| `contracts.py` | the `CVAR` gate type; `CvarEvidence` and its checks (a `CVAR` skill must carry it, must be `MDN_WX`, and its margin must equal its CVaR value; no other skill may carry it; its base margin may be of any finite sign); the `CVAR_ONLY_ADMISSION` concern; request schema `v5` |
| `adapter.py` | the CVaR rule in the prompt, added only when a request holds a `CVAR` skill, and true where the base gate rejected the skill and where CVaR decided alone; the CERTIFICATION stage named as CDS, PDS or CVaR |
| `validation.py` | the evidence `CVAR_ONLY_ADMISSION` must cite, and that the pick's base gate rejected it |
| `metta_export.py` | request schema `v5` |
| `service.py` | `recommend_from_library` and `build_request_from_library` take the current `mdn_alpha` and, optionally, the tail level, and pass them to `SkillLibrary.query_admissible`; a `CVAR` certificate's evidence is copied into the request |

Every CDS or PDS request reads as before apart from the schema version and the stage wording. Every
existing package test passes; one case, which refused a CVaR certificate whose base gate passed,
now refuses a non-finite base margin instead.

In the adapter (`integration/metamo_omegaclaw/`), the direct mapping's CVaR decisions are explained
with both CVaR settings, and the live hook computes the MDN mode's CVaR values again (§3.1).

---

## 5. Running it

Replay recorded decisions, with no flights:

```bash
python -m integration.metamo_omegaclaw replay \
  --run-dir runs/lunar_lander_adaptive/frozen_settings --arm all --mode all
python -m integration.metamo_omegaclaw replay \
  --run-dir runs/lunar_lander_mdn/frozen_settings --arm all --mode all
```

Run the loop live, asking Omega before each flight (`--mode mdn` is the default):

```bash
python -m integration.metamo_omegaclaw live --first-seed 300000 --steps 10 --execution held_out
python -m integration.metamo_omegaclaw live --mode direct --first-seed 5000 --steps 10 --execution held_out
```

The frozen evaluation ran the direct mapping with `gates` `pds`. To explain its CVaR, pass a
settings file whose `gates` is `pds-or-cvar` or `cvar`, for example a copy of
`experiments/lunar_lander_adaptive/development_settings.json`, with `--settings`.

Both commands default to a deterministic synthetic stand-in for Omega and write the audit log and a
JSON report under `runs/omegaclaw_lunar_lander/`. For Omega itself, add `--backend live` with the
gateway flags (`--host`, `--port`, `--path`, `--timeout`, the token in `SUBREP_OMEGA_TOKEN`) and the
required `--provider`, `--model` and `--omega-image`, then start the Omega container as in "Live Demo
With Omega" in `integration/omegaclaw/README.md`. Every flag is described in
`integration/metamo_omegaclaw/README.md`.

---

## 6. Verification

### 6.1 With the synthetic stand-in

The stand-in (`integration/metamo_omegaclaw/synthetic.py`) answers every request deterministically
and correctly from the request itself. It tests the requests, the checks, the audit and that the
loop decides the same with and without OmegaClaw. It does not test what a language model writes.

| Run | Decisions | Result |
|---|---|---|
| Replay, the direct mapping's evaluation (four arms, both execution modes, seeds 5000–5049) | 400 | 374 accepted, 26 abstained, all valid on the first attempt |
| Replay, the comparison of the two modes (five arms, both execution modes, starts 300000–300299) | 3,000 | 2,932 accepted, 68 abstained, all valid on the first attempt; 913 admitted skills are `CVAR`, each with its CVaR value computed again at 0 or above; 12 picks are CVaR admissions |
| Replay in MeTTa, starts 300139, 300000 and 300045 | 3 | all valid |
| Live, MDN mode, starts 300000–300009, held-out flights | 10 | every step record identical to the comparison's `mdn` arm |
| Live, the direct mapping, seeds 5000–5009, held-out flights | 10 | every step record identical to the evaluation's `adaptive` arm |
| Live, the direct mapping with `pds-or-cvar`, development seeds 2–6, held-out flights | 5 | 5 accepted; 17 admitted skills `CVAR`, the picks CDS |
| Live, the direct mapping with `cvar`, development seeds 2–6, held-out flights | 5 | 5 accepted; all 40 admitted skills `CVAR`, the picks among them |

The test suite on the CI paths (`tests/`, `integration/omegaclaw/tests`,
`integration/metamo_omegaclaw/tests`), with MetaMo required: 2,057 passed, 2 xfailed, 0 skipped.

### 6.2 With the real Omega

**Setup:** provider `OpenAIAPI`, model `asi1-mini`, image
`singularitynet/omega@sha256:ae7e8c32b97b36b54d3e5b65a2426d6ee6cf72405df6a3dac532d3ca2de04200`. Each
run used a fresh Omega on an empty memory, with a 300-second timeout per request. The five runs took
2 h 29 min.

The replays were limited to the decisions that hold every kind of case: the whole direct-mapping
evaluation, and the `mdn` arm of the comparison on held-out flights, the arm whose CVaR admissions
decide. The comparison's other arms largely repeat its picks.

| Run | Decisions | Accepted | Abstained | Refused | Valid on the first attempt |
|---|---|---|---|---|---|
| Live, MDN mode, starts 300130–300139 | 10 | 10 | 0 | 0 | 7 |
| Live, the direct mapping, seeds 5000–5009 | 10 | 8 | 1 | 1 | 8 |
| Replay in MeTTa, starts 300139, 300000 and 300045 | 3 | 2 | 1 | 0 | 3 |
| Replay, the comparison's `mdn` arm, held-out flights | 300 | 286 | 5 | 9 | 285 |
| Replay, the direct mapping's evaluation | 400 | 354 | 26 | 20 | 363 |
| **Total** | **723** | **660** | **33** | **30** | **666** |

- **SubRep's decisions did not change.** Both live runs gave step records identical to the recorded
  ones for those starts, 10 of 10 each, and every replayed request named the recorded pick. The
  abstentions are SubRep's: 5 and 26, as recorded.
- **Every CVaR pick was explained and accepted:** five, at start 300139 in the live run, in MeTTa
  and in the replay, and at 300234 and 300237 in the replay. 251 admitted skills across the runs
  were `CVAR`.
- **Eleven requests timed out** in the two replays, while Omega's own logs record its connection to
  the provider timing out. All eleven were run again with a fresh Omega and accepted, ten on the
  first attempt; the table counts the second run.
- **Latency:** a median of 3.5–5.2 seconds per decision in each run; in the four runs of ten or
  more decisions, 18–26 seconds at the 95th percentile; at most 185 seconds.
- **Correction prompts:** 57 across the 723 decisions.

**Why the 30 refusals were refused:**

| Cause | Refusals |
|---|---|
| The checks misread a correct explanation: the word after "runner-up is" read as a skill ID | 23 |
| The checks misread a correct explanation: unlabelled numbers in a list of margins read as scores | 1 |
| Omega raised an advisory concern the evidence does not support, or without the evidence it needs | 4 |
| Omega's reply broke the format: a field the reply does not allow, or the selected skill not named | 2 |

- **The first misreading.** Omega writes an advisory message such as "The score gap between the
  selected skill and runner-up is small (2.55)." The runner-up pattern in
  `integration/omegaclaw/claims.py` takes the word after "runner-up is" as the name of a skill, finds
  no skill called `small` (or `very`), and flags `UNKNOWN_SKILL`. It caused 23 refusals and 33 of the
  57 correction prompts.
- **The second misreading.** At start 300037, Omega listed the admitted skills' certificate margins,
  "CDS for ppo_deterministic (margin 111.79), ppo_stochastic (114.89), …". The numbers without their
  own "margin" label were compared with the skills' scores and flagged `SCORE_MISMATCH`.
- **Omega's own errors were caught.** For example, at seeds 5009 and 5010 it reported that a PDS ε
  had been used to admit the selected skill, which passed CDS, and at seed 5007 it said another skill would
  rank higher under a condition SubRep does not list.

**The direct mapping's CVaR,** with the same provider, model and image: development seeds 2–6, five
steps per setting, held-out flights, a fresh Omega per run.

| Run | Decisions | Accepted | Refused | Timed out | Valid on the first attempt |
|---|---|---|---|---|---|
| `pds-or-cvar` | 5 | 5 | 0 | 0 | 5 |
| `cvar` | 5 | 1 | 3 | 1 | 0 |

- **SubRep's decisions did not change:** both runs gave step records identical to the stand-in runs
  of the same settings and seeds. Every request built; 57 admitted skills were `CVAR`, and in the
  `cvar` run all five picks were CVaR admissions whose base gate also passed.
- **Every refusal came from one misreading.** In the `cvar` run, Omega described the runner-up as
  having "slightly lower deltas: Safety 200.989 and Fuel -91.0", a comparison with the selected
  skill. The delta check in `integration/omegaclaw/claims.py` reads "lower" as a decrease, so it
  took Safety as −200.989 and flagged `DELTA_MISMATCH`. At seeds 2 and 3 the sentence is true; at
  seed 6 it is also wrong in substance, calling the runner-up's Fuel change of −143 lower than the
  selected skill's −144.
- **The time-out** (seed 5) came on the second attempt; Omega's log records no provider time-out.
  The result is reported as it is.

### 6.3 What each shows

- **The stand-in** shows that every recorded and live decision becomes a valid request, in both modes
  and both formats; that a `CVAR` admission carries CVaR evidence that can be computed again; and
  that asking OmegaClaw changes nothing the loop records.
- **The real Omega** shows that a language model can explain these decisions within the contract: 660
  of 723 explanations passed every check, and the checks caught the errors it made. It also shows
  where the checks are too strict, and what they do not check (§7).

---

## 7. Known limitations

**Of the explanation:**

1. **The checks refuse some correct explanations.** 24 of the 30 refusals in the main real-Omega
   runs of §6.2, and 2 of the 3 in the direct mapping's CVaR run, are misreadings of correct text:
   a word after "runner-up is" read as a skill ID, unlabelled margins read as scores, and a
   comparison ("lower deltas") read as a decrease. They fail safe, refusing a correct explanation
   rather than accepting a wrong one, and SubRep's decision is unaffected.
2. **The checks flag known kinds of error; they cannot prove an explanation correct.**
   - Scores, weights and deltas are attributed to their skill and objective, but other numbers need
     only appear in the request: at MetaMo's neutral state ε and α are both 0.1, so a 0.1 quoted for
     the wrong one passes.
   - Counts written as words are not checked. In an earlier live run with the real Omega on the same
     starts, "Six skills" was followed by eight names, and the explanation passed.
   - Leaving something out is not flagged. Of the five CVaR picks, two explanations described the
     CVaR admission with its value and base margin; three did not mention CVaR at all.
   - No check reads which gate a skill is said to be admitted by, so "admitted by PDS" about a
     `CVAR` skill passes.
3. **Omega keeps one memory per run,** so explanations within a run are not independent. Each real
   run in §6.2 started on an empty memory.

**Of the CVaR evidence:**

4. **The rejection wording names CDS and PDS only.** The package's description of a `GATE_FAILED`
   exclusion is "Failed the SubRep CDS/PDS certification gates" (`integration/omegaclaw/contracts.py:71`),
   although where CVaR runs a rejected skill also failed CVaR. Each exclusion's own reason names the
   right gates. The real Omega repeated the description in three of its five explanations of the CVaR
   picks.
5. **In the direct mapping, the live hook reads a CVaR admission's evidence from the pipeline's
   stored result,** because its CVaR seeds are random. It checks that the result is the step's own;
   if a start were certified twice in one run under a changed budget, it would raise. Each step of a
   run certifies a new start.
6. **A library entry's region type is the entry's, not its certificate's.** `SkillLibrary.add_skill`
   defaults the region type to `FULL_SIMPLEX`, while a `CVAR` certificate is always `MDN_WX`, and the
   service sends the entry's type. A `CVAR` skill added without its region arguments is refused by
   the contract.

**Of the test bed:**

7. **Two objectives only,** Safety and Fuel. The builder takes the objective names as input, so more
   objectives need no change to it.
