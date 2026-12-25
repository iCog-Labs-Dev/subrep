# MetaMo → SubRep → Omega on MO-LunarLander

This folder sends Omega real decisions: those of the MetaMo loop on MO-LunarLander
(`bridge/`, `demo/run_lunar_lander_metamo.py`), recorded or made live, through the
explanation contract of the OmegaClaw package (`integration/omegaclaw/`). The package's
own scenarios use synthetic evidence. This folder only translates SubRep's decisions into
that contract and calls it; it adds no decision logic.

The integration report is `docs/metamo_subrep_omegaclaw_integration.md`.

It covers both of the loop's modes (`bridge/mdn_controller.py`):

- **The MDN mode (the default):** an MDN conditioned on MetaMo's state predicts a
  Dirichlet distribution over the weights and a region W_x = {w on the simplex :
  wᵢ ≤ sᵢ}. The distribution's mean replaces MetaMo's weights for the step. A skill
  is admitted by the PDS gate over W_x, or by the CVaR gate over the distribution.
  When the mean lies outside its own region, the prediction is refused and the
  step runs as the direct mapping.
- **The direct mapping:** MetaMo's weights, and the PDS gate over the full
  simplex. With `gates` `pds-or-cvar` or `cvar` in its settings, the CVaR gate
  also runs, over the distribution of the MDN at the settings' `mdn` for the
  start observation: beside PDS, or deciding alone.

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

Omega is asked **after SubRep selects and before the skill flies**, so an
explanation never describes a flight; the checks reject one that claims a skill
was executed. Its reply goes to the audit log and the run report only: the pick,
the flight and MetaMo's update are the same with or without it.

## Files

| File | Role |
|---|---|
| `requests.py` | One decision → one `RecommendationRequest`, in either mode |
| `replay.py` | Requests from the recorded steps of a run, with `CvarRecomputer` for the MDN mode's CVaR admissions |
| `controller.py` | `ExplainingMixin`, in front of either controller (`ExplainingController`, `ExplainingMdnController`), and `run_live()` |
| `synthetic.py` | `GroupedSyntheticBackend`, a deterministic stand-in for Omega |
| `__main__.py` | `python -m integration.metamo_omegaclaw replay` and `live` |
| `tests/` | The tests, and recorded decisions (`tests/data/lunar_lander_steps.json`) |

## How a decision becomes a request

`requests.py` builds the request directly from the step's candidates; it does not
go through the package's `service.py`, which works from a skill library of stored
certificates, while the loop certifies every candidate afresh on each start.

- **Weights:** the weights SubRep scored with: the MDN's mean in the MDN mode;
  MetaMo's in the direct mapping and on a refused step; the fixed ones in the arms
  that hold them fixed. An MDN-mode request leaves MetaMo's own weights out,
  because the step did not score with them; an explanation that quotes one of
  them as an objective's weight is flagged (`WEIGHT_MISMATCH`).
- **Admitted skills:** the score is recomputed as Δr + Σ wᵢ·Δnᵢ, and evidence is
  `OBSERVED`. What the certificate says depends on how the skill was admitted:
  - **PDS over the full simplex** (the direct mapping, a refused step, and the
    MDN arms that check the full simplex): CDS when Δr + min Δn ≥ 0, otherwise PDS.
    The margin is Δr + min Δn for CDS and that plus the tolerance for PDS, so it is
    never negative. `epsilon` is 0 for CDS and the PDS tolerance (ε × 300.9, in
    delta units) for PDS. The region is `FULL_SIMPLEX`.
  - **PDS over the MDN's region:** the same split, with the worst objective
    change over W_x in place of min Δn. The region is `MDN_WX`, with the step's
    ψ, the MDN's concentration and its support values.
  - **CVaR:** `CVAR`. The margin is the CVaR value, at least 0; `epsilon` is the
    PDS tolerance, the base gate's budget. The CVaR evidence holds the value, the
    tail level α, the sample count, the sample seed and the base gate's own
    margin. That margin is negative where the base gate or CVaR admits (the MDN
    mode, and the direct mapping with `pds-or-cvar`), and of any sign where CVaR
    decides alone (`cvar`). The region is `MDN_WX` with the MDN's concentration;
    its support values are the MDN's in the `mdn` arm, and 1 for every objective
    where the PDS gate checks the full simplex. Like every `MDN_WX` skill, a
    `CVAR` skill is certified for the MDN's distribution, not for every
    weighting, so it has no certified alternatives; in the MDN mode most
    admissions are `MDN_WX`, so `certified_alternatives` is mostly empty.

  In a live run every margin the adapter computes is checked against the
  pipeline's own, and a difference raises. A CVaR value is computed again from
  the seed the MDN mode's pipeline derives, and must equal the record's. The
  direct mapping draws its CVaR seeds at random, so there the value is read from
  the result the pipeline stored for the step, and must equal the record's
  margin.
- **Rejected skills:** `GATE_FAILED` exclusions. The reason says which check
  rejected the skill: the task-failure guard (its own payoff is below the floor),
  the PDS gate, both the PDS gate and the CVaR gate where either admits, or the
  CVaR gate where it decides alone. Reasons contain no numbers.
- **The decision:** the contract ranks the admitted skills itself. The builder
  checks that the contract's pick is SubRep's, or that both abstain, and raises
  `DecisionMismatch` otherwise.
- **Task context:** the environment, the decision step, `decision_seed` (the
  start the candidates were certified on), `flight_seed` (the start the pick
  flies from), `pds_epsilon` (the ε the gate used), `pds_tolerance`, `mode`
  (`mdn` or `direct`), and MetaMo's Securing, Threshold and Approach when the arm
  has them. The MDN mode adds `prediction_refused`, and every step where CVaR can
  admit adds `cvar_tail_level` (α).

## Running it

Replay recorded decisions, with no flights. Only the arms that select the best
admitted score can be replayed. In the direct mapping's evaluation
(`experiments/lunar_lander_adaptive/`) they are `adaptive`, `fixed`,
`adaptive_weights_fixed_budgets` and `fixed_weights_adaptive_budgets`:
`random_certified` picks at random and `no_certification` admits everything. In
the comparison of the two modes (`experiments/lunar_lander_mdn/`) every arm can
be replayed: `mdn`, `mdn_full_simplex` and `mdn_selection` in the MDN mode,
`direct` and `fixed` in the direct mapping.

```bash
python -m integration.metamo_omegaclaw replay \
  --run-dir runs/lunar_lander_adaptive/frozen_settings --arm all --mode all
python -m integration.metamo_omegaclaw replay \
  --run-dir runs/lunar_lander_mdn/frozen_settings --arm all --mode all
```

A recorded MDN-mode step holds each candidate's gate verdicts and admission
route, but not its CVaR value. The replay computes each CVaR admission's value
again with the CVaR gate and the sample seed the run derived from its torch seed,
the start and the skill id (the seed and sample count come from the run's
`run_info.json`), and refuses a value that disagrees with the recorded verdict.

Run the loop live, asking Omega before each flight. `--mode mdn`, the default,
builds the MDN mode as `build_metamo_controller` and the comparison's `mdn` arm
build it, from the comparison's settings (its checkpoint, checked by its SHA-256,
candidates, appraisal scales and torch seed). `--mode direct` builds the direct
mapping from an evaluation settings file exactly as the evaluation builds its
adaptive arm. `--settings` defaults to the mode's frozen settings, and
`--execution held_out` flies each pick from the settings' held-out start.

```bash
python -m integration.metamo_omegaclaw live \
  --first-seed 300000 --steps 10 --execution held_out
python -m integration.metamo_omegaclaw live --mode direct \
  --first-seed 5000 --steps 10 --execution held_out
```

The direct mapping takes `gates` `pds`, `pds-or-cvar` or `cvar` from its settings.
The frozen evaluation ran with `pds`, so to explain its CVaR, pass a settings file
whose `gates` is changed, for example a copy of
`experiments/lunar_lander_adaptive/development_settings.json`:

```bash
python -m integration.metamo_omegaclaw live --mode direct \
  --settings runs/settings_cvar.json --first-seed 2 --steps 5 --execution held_out
```

Both commands default to a deterministic synthetic backend and write the audit log
and a JSON report under `runs/omegaclaw_lunar_lander/`. The report holds, for
every decision, its step, both seeds, SubRep's pick or abstention, the gate of
each admitted skill, α, the outcome, the advisory-concern codes and the latency;
in live mode it also holds the mode and the loop's own step records.
`--evidence-format metta` writes the request into the prompt as MeTTa text
instead of JSON (see the package README's "MeTTa Export"). For Omega itself, add
`--backend live` and the flags of the package README's "Live Demo With Omega":
`--host`, `--port`, `--path`, `--token` (or `SUBREP_OMEGA_TOKEN`), `--timeout`,
and the required `--provider`, `--model` and `--omega-image`.

The synthetic backend here, `synthetic.py`, groups the excluded skills by stage.
The package's `SyntheticOmegaBackend` writes one sentence per excluded skill. When
all fourteen LunarLander candidates are excluded, that reply runs past the
1500-character explanation limit, so a correct abstention would come back
`invalid_response`.

**What the synthetic backend gives on the recorded runs:**
- **Replay of the direct mapping's evaluation:** all 400 recorded decisions (four
  arms, both modes, 50 seeds) build valid requests that name the recorded pick.
  374 come back `accepted` and 26 `abstained`, all on the first attempt.
- **Replay of the comparison:** all 3,000 recorded decisions (five arms, both
  modes, 300 starts) build valid requests that name the recorded pick. 2,932 come
  back `accepted` and 68 `abstained`, all on the first attempt. 913 admitted
  skills are `CVAR`, each with a CVaR value computed again at 0 or above, and 12
  picks are CVaR admissions.
- **Live:** ten held-out steps in each mode give step records identical to the
  recorded ones for those starts: from 300000 in the MDN mode (the comparison's
  `mdn` arm) and from 5000 in the direct mapping (the evaluation's `adaptive`
  arm).
- **Live, the direct mapping's CVaR:** five held-out steps from development seed 2
  with `pds-or-cvar` (17 admitted skills `CVAR`) and with `cvar` (all 40 `CVAR`,
  every pick a CVaR admission whose base gate also passed): every request builds,
  and all ten come back `accepted` on the first attempt.

## Limitations

- **Both modes are explained, and the MDN mode is the default.** In the direct
  mapping, CVaR runs with an MDN that is not conditioned on MetaMo: the one at the
  settings' `mdn`.
- **Guard rejections are reported as `GATE_FAILED`,** the certification stage,
  with the reason naming the guard. The contract has no separate code for them.
- **Omega keeps one memory per run,** so explanations within a run are not
  independent of each other. Every report states this.
- **The checks attribute scores, weights, deltas and gates to their skill and
  objective, and compare ε and α with the request's values of each, but other
  numbers need only appear in the request.** An
  explanation that quotes the PDS tolerance as a skill's admission margin passes.
  At MetaMo's neutral state ε and α are both 0.1, so a 0.1 quoted for the wrong
  one passes too; the request names them apart (`pds_epsilon`,
  `cvar_tail_level`). The checks flag known kinds of error; they cannot prove an
  explanation correct.
- **Two objectives only,** Safety and Fuel. The builder takes the objective names
  as input and checks them against each Δn, so more objectives need no change to
  it.

## Tests

```bash
python -m pytest integration/metamo_omegaclaw/tests -v
```

`tests/test_lunar_lander.py` maps recorded LunarLander decisions
(`tests/data/lunar_lander_steps.json`) onto the contract without flying anything:
steps of the direct mapping's evaluation, and steps of the comparison of the two
modes, among them a pick CVaR alone admitted. `tests/data/extract_lunar_lander_mdn_steps.py`
writes the comparison's steps into that file:

```bash
python integration/metamo_omegaclaw/tests/data/extract_lunar_lander_mdn_steps.py \
  runs/lunar_lander_mdn/frozen_settings
```

The live tests fly a short MetaMo loop in each mode: the direct mapping on
development seeds, and the MDN mode on the comparison's first starts, whose first
step must equal the comparison's own record. They check that each explanation
comes before its flight, and that the loop's records are identical with OmegaClaw,
without it, with an advisory concern, and with a failing backend. The direct
mapping is also flown with `pds-or-cvar` and with `cvar`, and the MDN mode's CVaR
values computed live must equal the replay's. These tests need MetaMo and are
skipped without it; the MDN-mode and CVaR ones also need the MDN and PPO
checkpoints.
