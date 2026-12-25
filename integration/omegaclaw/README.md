# SubRep to Omega Explanation Integration

## What This Integrates

SubRep and Omega have different responsibilities:

- **SubRep** executes candidate policies, compares them with a baseline, certifies
  them with CDS/PDS (or CVaR, beside the base gate or alone), stores
  certificates, and decides which skills are admissible.
- **Omega** is a stateful neural-symbolic agent. The sibling checkout currently
  identifies itself as `Omega`, although the task and some upstream artifacts use
  the OmegaClaw name.
- **This package** sends an immutable, authoritative SubRep decision snapshot to
  Omega and accepts only an explanation that echoes that decision. It never asks
  Omega to select, certify, admit, exclude, or execute a skill.

The integration belongs in SubRep because SubRep owns the safety boundary and must
validate the external explanation before anything downstream can use it. The
Omega repository remains an independently runnable dependency.

## Safety Boundary

```text
SubRep SkillLibrary
  -> query_admissible()                 owned by SubRep
  -> apply local risk budget            owned by SubRep
  -> apply explicit exclusions          owned by SubRep
  -> compute final selection/abstention  owned by SubRep
  -> build versioned decision snapshot
  -> request explanation from Omega
  -> validate exact decision echo         owned by SubRep
  -> save request and response
  -> return decision plus explanation     no skill execution
     (the decision alone if Omega fails)
```

Omega has no selection authority. SubRep deterministically computes the largest
`final_selection_score`, using lexical skill ID order for exact ties, before the
request leaves the process. Omega must echo `subrep_decision.selected_skill_id` and
`subrep_decision.abstain` exactly. Unknown evidence references, changed decisions,
unsupported modes, malformed JSON, and mismatched request IDs are rejected, and so
are explanations whose claims contradict the request (see [Validation](#validation)).

## Package Structure

| Path | Responsibility |
|---|---|
| `contracts.py` | Versioned request, response, risk, evidence, and outcome contracts |
| `service.py` | Calls SubRep admissibility and applies local risk/exclusion filters |
| `adapter.py` | Builds the prompt, parses output, validates it, and records failures |
| `validation.py` | Format checks on a response, and the factual checks on it and its advisory concerns |
| `claims.py` | Factual checks: compares what an explanation claims with the request |
| `alternatives.py` | Weight conditions under which a lower-ranked certified skill would score higher |
| `metta_export.py` | Writes the request as MeTTa text and reads it back |
| `websocket_gateway.py` | Private server for Omega's existing WebSocket client channel |
| `audit.py` | Append-only JSONL storage of complete inputs and outcomes |
| `scenarios.py` | Nine predefined acceptance scenarios using synthetic evidence |
| `synthetic_backend.py` | Deterministic non-LLM backend used only for tests and review |
| `demo.py` | Reproducible synthetic and live demo entry point |
| `live_trials.sh` | Repeated live trials, each with a fresh Omega memory |
| `compare_runs.py` | Compares run reports and writes the review sheet for a person |
| `tests/` | Contract, claims, validation, adapter, scenario, demo, and WebSocket flow tests |

## Data Contract

Each request contains:

- a unique request ID and timestamp,
- task context,
- named normalized objective weights,
- a local risk budget,
- the authoritative `subrep_decision`, including the selected and runner-up scores,
- admitted skill IDs and final scores for auditability,
- explanation evidence containing weights and objective deltas,
- audit-only certificate evidence that cannot affect ranking. For an `MDN_WX`
  certificate it also carries the certified region, copied from the certificate:
  `wx_support_values` (the largest weight each objective may have, in
  `objective_order`), `wx_support_directions`, `mdn_alpha` and the
  `certification_context` the region was predicted from. A `CVAR` certificate, for
  a skill the CVaR gate admitted, is always `MDN_WX` and also carries its CVaR
  evidence: `cvar_value` (its admission margin, at least 0), the tail level
  `cvar_confidence`, `cvar_samples`, `cvar_seed`, and the base gate's own
  `base_margin`. The base margin is negative when the base gate rejected the
  skill and CVaR admitted it, and of any sign when CVaR alone decided. A library
  with CVAR certificates needs the current `mdn_alpha`, and optionally the current
  tail level `cvar_confidence`, on the service, as `SkillLibrary.query_admissible`
  does: a CVAR skill is admitted only if its CVaR under them is at least 0, and is
  otherwise excluded as `NOT_RUNTIME_ADMISSIBLE`,
- explicit exclusions and SubRep-owned reason codes,
- an evidence label, either `OBSERVED` or `SYNTHETIC`,
- `context`, in three groups that are never mixed:
  - `certificate_records`: measured history, copied from each admitted skill's
    certificate (environment, baseline, episode length, seed, discount `gamma`,
    timestamp, version);
  - `user_requirements`: what the user asked for;
  - `assumptions`: what is taken as true without being measured or required.

  SubRep's caller places each requirement or assumption in its group
  (`user_requirements=` and `assumptions=` on the service), never the model. Item IDs
  cannot contain dots, because they are part of evidence paths such as
  `context.user_requirements.fuel_limit`. The request holds no earlier decisions.
- `certified_alternatives`: for each lower-ranked admitted skill, the one-weight
  changes under which it would score higher than the selected skill, computed by
  SubRep in `alternatives.py`. Each condition names an objective, a direction
  (`ABOVE` or `BELOW`) and a `threshold_weight`, where the two scores are equal; the
  other weights are rescaled in proportion, with the risk budget, exclusions and
  certificates unchanged. Only skills certified on the whole simplex (`FULL_SIMPLEX`)
  are compared, because an `MDN_WX` certificate was checked for the request's region
  only. Excluded skills are never alternatives. The conditions are advisory: the
  selection does not change, and Omega may only cite them.

Omega must return one JSON object containing:

```json
{
  "schema_version": "subrep.omegaclaw.explanation.response.v1",
  "request_id": "the supplied request ID",
  "mode": "EXPLANATION_ONLY",
  "selected_skill_id": "the exact SubRep decision skill ID or null",
  "abstain": false,
  "selection_basis": "SUBREP_DECISION",
  "explanation": "a short explanation using only supplied evidence",
  "evidence_refs": ["subrep_decision.selected_score"],
  "advisory_concerns": []
}
```

For a selection, `evidence_refs` must include `subrep_decision.selected_score` and,
when present, `subrep_decision.runner_up_score`. For abstention, it must include
`subrep_decision.reason_code`. Every reference must resolve to a path in the exact
request snapshot: a value, or a section that holds values, such as `objective_order`.
List items use dotted indexes (`exclusions.0.stage`); the bracket form
`exclusions[0].stage` is accepted and stored dotted. Optional advisory concerns are
non-binding, restricted to the codes defined in `contracts.py`, and must cite
evidence relevant to that specific concern. The explanation is at most 1,500
characters (`MAX_EXPLANATION_CHARS`). The prompt asks for about 1,000
(`EXPLANATION_TARGET_CHARS`), because the model overshoots the number it is given: in
the live run every over-long answer had been asked for "under 1500". It also asks for
plain sentences in a fixed order (the decision, why, the runner-up, each exclusion, then
caveats), with field names kept to `evidence_refs`, and for every delta of the selected
skill and the runner-up worded as "a safety delta of 0.8". When the selected skill was
admitted by CVaR, it asks for the sentence "<skill> was admitted by CVaR", since most
live CVaR picks left that out. It says so when
`certified_alternatives` is empty, since a live answer described alternative conditions
that did not exist. One invalid response may be retried; all attempts remain in the
audit record. See [When Omega Fails](#when-omega-fails).

## MeTTa Export

`metta_export.py` writes the same request as MeTTa text, and reads it back:
`metta_to_payload(request_to_metta(request.to_dict()))` equals the JSON payload for
every scenario, and a test checks that hyperon parses it as one expression.

```text
(subrep-explanation-request
  (subrep_decision (selected_skill_id "skill_safety") (abstain False) ...)
  (objective_order (list "safety" "efficiency"))
  (exclusions (list (record (skill_id "skill_efficiency") (stage "OPERATOR") ...)))
  ...)
```

A mapping is a field whose contents are fields, a list is `(list ...)`, and a mapping
inside a list is `(record ...)`. Field names are the JSON keys, so an evidence path
such as `subrep_decision.selected_score` names the same value in both forms. A key that
is not a plain symbol, such as `recent history` in `task_context`, is written as a quoted
string, `("recent history" ...)`, so every key the JSON form accepts is exported too.
The request refuses keys that are not strings, such as `1`: JSON would quietly turn
`1` into `"1"`, and MeTTa cannot name a field `1`.

Omega reads the MeTTa form as prompt text, exactly as it reads JSON; it does not add
it to its atomspace or query it. Checked in `singularitynet/omegaclaw:latest`
(digest `b819e71e…`): a channel message goes into the model prompt; the `metta` skill
in `src/skills.metta` evaluates only an expression the model itself writes; and
`IMPORT_KB_ON_START` loads files into a Chroma embedding memory, not the atomspace.
`demo.py --evidence-format metta` and `EVIDENCE_FORMAT=metta` in `live_trials.sh` send
the request this way; the response is JSON in both formats.

## Validation

Every response is checked before it is accepted, and each problem is recorded as a
finding with a category:

- **Format findings** concern the response itself: valid JSON, the exact schema, the
  request ID, the length limit, and citations that exist in the request.
- **Factual findings** come from comparing what the response says with the request.
  The explanation and every advisory-concern message are checked. The checks flag:
  - a decision echo that differs from SubRep's decision;
  - a skill called selected or runner-up that SubRep did not select or rank second,
    including a name that is not in the request;
  - an excluded skill described by the wrong stage, such as an operator exclusion
    called a certification failure;
  - scores, weights, or objective deltas given to the wrong skill or objective, or
    with the wrong sign ("decreased by 0.1" states a delta of -0.1);
  - numbers that are not in the request;
  - claims that a skill was executed, run, or deployed;
  - synthetic evidence that is presented as real, or not disclosed;
  - an alternative that is excluded (`ALTERNATIVE_NOT_ELIGIBLE`), has no condition
    computed by SubRep (`ALTERNATIVE_UNSUPPORTED`), is preferred with no condition
    stated (`ALTERNATIVE_UNCONDITIONAL`), or is given a condition with the wrong
    objective, direction or threshold (`ALTERNATIVE_CONDITION_MISMATCH`);
  - an alternative that "should be used" or that SubRep "should switch to"
    (`ALTERNATIVE_AS_DECISION`), even under a condition;
  - a seed, discount (`gamma`) or episode length that differs from the skill's
    certificate record (`CERTIFICATE_RECORD_MISMATCH`);
  - a user requirement called measured or assumed, or an assumption called measured
    or required (`CONTEXT_LABEL_MISMATCH`);
  - an earlier decision, which the request never holds (`PAST_DECISION_CLAIM`);
  - an empty `user_requirements` or `assumptions` group described as holding items,
    as in "context.assumptions are stated assumptions" (`EMPTY_CONTEXT_DESCRIBED`).
    Saying it is empty, denying it ("no user requirements") or making it hypothetical
    ("any assumption") is accepted;
  - the objective order given as the cause of a priority, as in "objective_order lists
    safety first, so safety dominates" (`OBJECTIVE_ORDER_AS_PRIORITY`). Priority traced
    to the weights, or denied, is accepted;
  - a skill said to be admitted by, or to hold a certificate of, a gate other than its
    `gate_type` (`GATE_MISMATCH`), such as "admitted by PDS" for a CVaR skill whose base
    gate rejected it (a negative `base_margin`). The base gate's rejection ("PDS rejected
    it") is accepted, and so is a CDS or PDS claim about a CVaR skill with no negative
    `base_margin`, since CVaR may decide alone after its base gate passed. A claim about
    all skills ("all passed CDS except X") is not read as a claim about X;
  - an epsilon, or a CVaR tail level (`cvar_confidence`, α, "the lowest 10%"), that is
    none of the request's values of that kind (`EPSILON_MISMATCH`,
    `TAIL_LEVEL_MISMATCH`). The two are often both 0.1, so a number that is both is
    accepted for either;
  - a number of skills that counts none of the request's groups: the admitted, the
    excluded, all of them, or the exclusions at one stage or for one reason
    (`SKILL_COUNT_MISMATCH`). A count that names its group, such as "five admitted
    skills" or "two skills were excluded", must count that group, unless it is followed
    by a bracketed list of that many skills ("four skills were excluded (a, b, c, d)"),
    which it then counts. "Two other skills"
    may leave one out, and "the top two skills" may be any number up to the admitted
    count.
- The explanation must also be complete: it gives every objective delta of the selected
  skill and of the runner-up (`MISSING_SKILL_DELTAS`), and says that a selected skill
  admitted by CVaR was (`CVAR_ADMISSION_NOT_STATED`). Naming CVaR is not enough:
  a sentence must say, with admission wording such as "admitted by CVaR" or "passed the
  CVaR gate", that the selected skill was admitted by it. Advisory-concern messages
  are not held to this.
- An advisory concern must also cite the evidence that supports its code.
  `CVAR_ONLY_ADMISSION`, for a pick only the CVaR gate admitted after its base gate
  rejected it (a negative `base_margin`), cites the selected skill's `gate_type` and
  `cvar_value`, as `PDS_EPSILON_USED` cites its `gate_type` and `epsilon`.

A rejected response gets one correction prompt that quotes its findings. The factual
checks match known kinds of wrong statements, one clause at a time, and ignore
negated or hypothetical ones ("not a certification failure", "would have selected").
A paraphrase they do not recognise passes, so a response without findings has no
errors detected by the checks; it is not proven accurate. A person reviews live
responses with the review sheet described under
[Repeated Live Trials](#repeated-live-trials).

### Known Limitations of the Checks

The checks read Omega's free text, so they catch the kinds of wrong statements they
were written for and no others:

- **Reworded wrong statements pass.** "On efficiency it gains 0.1" passes when the
  efficiency delta is -0.1, because no check recognises that wording. In a gap review,
  five of six reworded wrong statements passed.
- **Most omissions pass.** Only the deltas of the selected skill and the runner-up, and
  a CVaR admission of the selected skill, are required. An explanation that leaves out
  an exclusion, a score or the main reason for the selection is not flagged. A delta
  counts as given when its objective and size appear for its skill, so a wrong sign
  there is left to the delta check.
- **Some facts are not checked against their field.** For the admission margin,
  `delta_r` and risk-budget values, a number only has to appear somewhere in the
  request: "admission margin is 0.8" passes when 0.8 is a weight and the margin is 0.1.
- **Epsilon and the tail level are read only next to their name** ("epsilon 0.05",
  "tail level 0.2", "the lowest 20%"). "alpha" also names the MDN's `mdn_alpha`, so a
  bare "alpha" accepts those values too.
- **A gate is read only from admission wording** ("admitted by", "passed", "a CDS
  certificate", "gate_type PDS"), so a wrong gate stated another way passes.
- **Numbers after "margin" in a list are read as margins** up to the next "score", as
  in "skill_a (margin 0.1), skill_b (0.4)". A wrong score written unlabelled after a
  margin passes.
- **A direction word that compares two skills gives no sign** ("slightly lower
  deltas", "lower than"), so a sign stated only that way is not checked.
- **Only plural skill counts are read** ("six skills"). "One skill" is as often the
  selected skill as a group, so it is not checked.
- **Negated and hypothetical clauses are skipped**, so a wrong statement written as one
  is not checked.
- **Alternative conditions are read in one shape:** an objective, then a direction
  word, then optionally a number. "If the efficiency weight rose above 0.5" is
  checked; "were efficiency to dominate" or a condition stated as a score passes
  unchecked. A condition with no number is checked for objective and direction only.
- **Passive ranking is read only with "by" and a skill ID:** "skill_safety would be
  outscored by skill_efficiency" is checked; "skill_safety loses out to the efficiency
  skill" passes unchecked.
- **Environment, baseline and version names in the certificate records** are not
  checked; only the seed, discount and episode length are.
- **A context item is recognised by its ID** (`landing_conditions` or "landing
  conditions"). A requirement or assumption described in other words is not checked.
  In a clause that names both groups ("the requirement ... and the assumption ..."),
  only "measured" is checked, since the other group's label may belong to the other
  item.
- **An empty context group is recognised by its name** ("user requirements",
  "stated requirements", "assumptions"). A negation earlier in the same part of the
  sentence covers it, so "no skill ran, and the user requirements were met" passes.
- **Objective order as priority is read only with a cause word** ("so", "because",
  "makes", "means") between the order and a priority word. "Safety comes first in
  objective_order and dominates" passes unchecked.
- **A time is skipped only when quoted exactly** as the request holds it. Written any
  other way ("13:29 UTC"), its digits are read as numbers and may be flagged.
- **Synthetic evidence called real:** a negation anywhere earlier in the clause covers
  the claim ("so no gate, score, or certificate outcome described here is real"), unless
  "so", "because", "since", "therefore", "thus" or "hence" comes between. A wrong claim
  after an unrelated negation in the same clause, with none of those words, passes.

A structured-claims design, in which SubRep checks each value Omega states against
its evidence path, would close the first three; it is deferred.

## When Omega Fails

SubRep's decision never depends on Omega. Every outcome carries `selected_skill_id`,
`abstain`, and the full `subrep_decision`, whatever its status. `explanation_available`
says whether an explanation came with it:

| Status | Meaning | `explanation_available` | `explanation` |
|---|---|---|---|
| `accepted` / `abstained` | Omega's explanation passed every check | `true` | Omega's text |
| `invalid_response` | Every attempt failed the checks | `false` | `None` |
| `backend_error` | Omega could not be reached or did not answer | `false` | `None` |
| `request_error` | SubRep could not write its evidence into the prompt, so Omega was not asked | `false` | `None` |

- An invalid response gets one correction prompt (`invalid_response_retries`).
- A transport error, such as a dropped connection, is retried once with the same
  prompt (`backend_error_retries`). A timeout is not retried, because waiting again
  rarely helps.
- If a check itself raises an unexpected error, the attempt is recorded as
  `INTERNAL_VALIDATION_ERROR` and the decision is still returned.
- A reply whose request ID matches no request sent so far is surfaced at once, so
  validation rejects it and the correction prompt names the ID, instead of the
  request waiting out its timeout. A late reply to an earlier request is ignored.
- Numbers in the prompt are rounded to 12 significant digits, so the model sees
  `0.82` rather than `0.8200000000000001`. The audit keeps the exact request, and the
  checks compare against the exact values.

## Install

From the SubRep root:

```powershell
python -m pip install -r requirements.txt
```

The integration adds `websockets` for compatibility with Omega's `WSChannel`.

## Reproducible Synthetic Demo

This command runs all nine predefined scenarios without an LLM and writes the
complete audit trail. Every input is labeled `SYNTHETIC`.

```powershell
python -m integration.omegaclaw.demo --backend synthetic `
  --audit-path data/omegaclaw/synthetic_demo.jsonl `
  --report-path data/omegaclaw/synthetic_demo_report.json
```

Expected decisions:

| Scenario | What it tests | Expected result |
|---|---|---|
| `clear_preferred_skill` | Safety is dominant | `skill_safety` |
| `changed_task_priorities` | Efficiency becomes dominant | `skill_efficiency` |
| `excluded_skill` | The preferred skill is excluded by the operator | `skill_safety` |
| `no_admissible_options` | The only candidate failed certification | Abstain |
| `risk_budget_exclusion` | A PDS skill exceeds the zero-epsilon risk budget | `skill_efficiency` |
| `runtime_inadmissible` | A skill is not runtime admissible for the current weights | `skill_efficiency` |
| `mixed_exclusions` | One request excludes a skill at every stage | `skill_safety` |
| `close_alternative` | Safety leads narrowly; a certified alternative is reported | `skill_safety` |
| `abstention_mixed_reasons` | Every option is excluded, for different reasons | Abstain |

## Live Demo With Omega

Omega has no inbound REST API. Its existing programmatic interface is a WebSocket
**client**, so this package hosts the corresponding private server.

1. Build the sibling Omega checkout once, from `iCog/Omega`:

```bash
docker build -t omega:local .
```

2. Start the SubRep live demo from the SubRep root. Use a dedicated short-lived
   token:

```powershell
$env:SUBREP_OMEGA_TOKEN = "replace-with-a-dedicated-random-token"
python -m integration.omegaclaw.demo --backend live `
  --host 0.0.0.0 --port 8765 --path /agent `
  --provider ASICloud --model minimax/minimax-m3 `
  --omega-image singularitynet/omega:latest `
  --audit-path data/omegaclaw/live_demo.jsonl `
  --report-path data/omegaclaw/live_demo_report.json
```

   A live run must name the provider, model, and Omega image, so every report shows
   what was tested; the demo refuses to start without them. Give the image digest
   (`docker image inspect --format '{{index .RepoDigests 0}}' <image>`) for an exact
   record.

3. In Bash or WSL, start Omega with its WebSocket channel and the same token.
   The verified workspace run used ASICloud:

```bash
export WS_URL='ws://host.docker.internal:8765/agent'
export WS_TOKEN='replace-with-a-dedicated-random-token'
export ASI_API_KEY='your-provider-key'
./scripts/omega start -d omega:local -p ASICloud -t websocket
```

No explanation text is copied into Telegram or IRC. The demo sends each
request over the channel and validates the returned JSON automatically.

If Omega runs directly on the host rather than in Docker, use
`ws://127.0.0.1:8765/agent`. Keep the endpoint on a private interface. The gateway
does not terminate TLS itself; place it behind a TLS reverse proxy that exposes
`wss://` if traffic leaves the host or a trusted container network.

The successful verification used the published OmegaClaw image directly because
the local image build was blocked by slow package downloads. When using
`singularitynet/omega:latest` directly, let the image use its default security
policy path and do not pass numeric loop overrides. The published image is rooted
at `/PeTTa/repos/OmegaClaw-Core`, while the current local checkout launcher targets
`/PeTTa/repos/Omega`.

Verified published-image alternative:

```bash
docker run -d -it --name omega-subrep-live \
  --security-opt no-new-privileges:true --init \
  --add-host=host.docker.internal:host-gateway \
  --tmpfs /tmp:size=64m,mode=1777 \
  --tmpfs /var/tmp:size=64m,mode=1777 \
  --tmpfs /run:size=16m,mode=755 \
  --volume omega-subrep-live-memory:/PeTTa/repos/OmegaClaw-Core/memory \
  -e ASI_API_KEY -e IMPORT_KB_ON_START=0 \
  singularitynet/omega:latest \
  commchannel=websocket provider=ASICloud embeddingprovider=Local \
  WS_URL=ws://host.docker.internal:8765/agent \
  WS_TOKEN="$WS_TOKEN" model=minimax/minimax-m3
```

After the demo finishes, stop the continuous Omega process to avoid unnecessary
provider calls:

```bash
docker rm -f omega omega-subrep-live 2>/dev/null || true
```

## Repeated Live Trials

`live_trials.sh` runs every scenario against the published Omega image, starting
each trial on a new, empty memory volume. Omega replays its saved history into every
model call, so trials that share a memory are not independent. Run it from the
SubRep root with Docker running:

```bash
export ASI_API_KEY='your-provider-key'
TRIALS=5 bash integration/omegaclaw/live_trials.sh
```

An OpenAI-compatible endpoint works too:

```bash
export OPENAIAPI_API_KEY='your-provider-key'
PROVIDER=OpenAIAPI OPENAIAPI_URL='https://your-endpoint/v1/' MODEL=minimax/minimax-m3 \
  TRIALS=1 bash integration/omegaclaw/live_trials.sh
```

Other settings are `TIMEOUT` (seconds per request), `IMAGE`, `SCENARIOS`, `OUT`,
`EVIDENCE_FORMAT` (`json`, the default, or `metta`), and `PY`; the script header lists
them all. The format decides how the prompt carries the request; the comparison never
pools runs that used different formats. The output folder holds one report per trial,
the audit trail, Omega's logs with the token masked, `comparison.md`, and
`review.csv`. To record a person's review, fill `reviewer_factually_correct`,
`reviewer_complete`, `reviewer_clear` and `reviewer_more_useful_than_raw` (each yes or
no; only the first is required) and `reviewer_notes` in `review.csv`, save it as
`reviewed.csv`, and rebuild the comparison:

```bash
python -m integration.omegaclaw.compare_runs --report <trial report> [--report ...] \
  --output <folder>/comparison.md --reviewed-csv <folder>/reviewed.csv
```

## Evaluation: JSON Versus MeTTa Evidence

On 2026-12-12 and 13, every scenario ran three times in each evidence format,
alternating the formats round by round so that provider drift affected both alike.

- **Setup:** `singularitynet/omegaclaw:latest` (digest `b819e71e…`), the SingularityNET
  OpenAI-compatible endpoint, model `minimax/minimax-m3.1-flash`, `TIMEOUT=300`, one
  retry after an invalid response, and a new Omega memory for every trial. Earlier runs
  in this README used `minimax/minimax-m3`, which the endpoint no longer serves.
- **Spoiled trials:** the host slept during three trials, which then recorded hours of
  latency; they were rerun and replaced. 27 trials per format count below.

| | JSON | MeTTa |
|---|---:|---:|
| Valid explanation in the end | 25 of 27 | 22 of 27 |
| Rejected on both attempts | 0 | 4 |
| Timed out (300 s) | 2 | 1 |
| Valid on the first attempt, as run | 13 | 5 |
| Valid on the first attempt, current checks | 16 | 8 |
| Median latency, every request | 90 s | 90 s |
| 95th percentile latency, every request | 301 s | 219 s |

"Current checks" re-assesses the archived answers after the false alarms this run and
its review found were fixed: a quoted certificate time read as numbers, a clause naming
both context groups, a negation far before "real" or "measured evidence", "(a
decrease)" read onto the next number, and MeTTa's `Nil` read as a skill name. The fixes
made eight rejected first attempts and one retry valid. The review then found wrong
answers the checks had accepted, and two checks were added for them:
`EMPTY_CONTEXT_DESCRIBED` rejects exactly the five answers describing empty context
groups as filled, and `OBJECTIVE_ORDER_AS_PRIORITY` exactly the one giving the objective
order as the priority. Together they reject the four wrong answers that had been
accepted, and no answer the review found correct. The checks added after that (gates,
epsilon and tail level, skill counts, missing deltas) change no first attempt; they reject
four retries, two per format, that leave the runner-up's deltas out, all four judged
incomplete in the review.

**Why the MeTTa answers fail.** Most first-attempt failures are evidence paths Omega
guessed from the MeTTa layout and that do not exist: 22 responses cited such paths,
and 44 of the 45 paths address a keyed section by position
(`explanation_evidence.skills.0.objective_deltas.efficiency`,
`context.certificate_records.0.baseline_id`), often inside advisory concerns.
Five more MeTTa answers were rejected for writing "runner_up_skill_id is Nil": that
is correct, since `Nil` is MeTTa's empty value, but the checks read "nil" as a skill
name, a false alarm that only the MeTTa format triggers. The checks now read `Nil` as
null; three of those five answers are valid under them, and the other two also fail
another check. JSON answers failed mostly on length (over 1,500 characters, four times) and on the false alarms
above.

**Chosen format: JSON.** Both forms carry the same information (the MeTTa export
round-trips to the JSON payload exactly), and Omega reads both as prompt text, so MeTTa
gives Omega nothing it can query today. With MeTTa, Omega answered validly on the first
attempt far less often (8 of 27 against 16 of 27), and four answers failed outright.
JSON stays the default; `--evidence-format metta` remains for a later Omega that loads the request as atoms.

**What the checks can miss.** The automated checks catch the wrong statements listed in
[Validation](#validation) and no others: see
[Known Limitations of the Checks](#known-limitations-of-the-checks). Whether an
explanation is correct, complete, clear and more useful than SubRep's raw record is
judged in the `reviewer_*` columns of the review sheet.

**Review of the explanations.** Every attempt that produced an explanation, 84 in all
(37 JSON, 47 MeTTa; the three timeouts produced none), was read against its request.
An explanation counts as correct if it agrees with SubRep's decision, evidence and
context; complete if it gives the decision, the scores, the weights, each admitted
skill's deltas and every exclusion with its stage; clear if it reads easily within
1,500 characters; and more useful than the raw record if an operator would understand
the decision faster from it than from the request JSON.

| | JSON, accepted (25) | MeTTa, accepted (22) | Every attempt (84) |
|---|---:|---:|---:|
| Correct | 23 | 20 | 78 |
| Complete | 23 | 20 | 80 |
| Clear | 24 | 22 | 75 |
| More useful than the raw record | 25 | 20 | 82 |

- **Accuracy.** No explanation misstated a selection, score, weight, delta, threshold
  or exclusion stage. The six wrong ones misdescribe the situation: five describe the
  empty `user_requirements` and `assumptions` as if they held stated items, and one says
  `objective_order` makes safety dominant, when priority comes from the weights. Four
  of the six passed every check of the run and were accepted, two per format. The
  `EMPTY_CONTEXT_DESCRIBED` and `OBJECTIVE_ORDER_AS_PRIORITY` checks added after the
  review now reject all four.
- **Completeness.** Four retries leave deltas out: two omit the runner-up's, and two
  (both MeTTa) give none. Those two are also the only answers judged no more useful
  than the raw record.
- **Clarity.** Seven of the nine unclear answers are over the 1,500-character limit,
  and the checks rejected them; one repeats itself, and one is mostly a list of field
  paths.
- **Usefulness.** Every accepted JSON answer, and 20 of 22 accepted MeTTa answers,
  states the decision and why in plain words, with the numbers that support it, which
  the raw record leaves the reader to work out.

**Check after the prompt fixes.** The review led to two prompt changes: the prompt now
says which context groups are empty, and asks for about 1,000 characters. One JSON
round of the nine scenarios was then run with the same model and image (2026-12-14).
Four trials lost to a Docker DNS failure, which stopped Omega's proxy from resolving
its API hosts, were rerun.

| | Format run, JSON (27) | Prompt check, JSON (9) |
|---|---:|---:|
| Valid explanation in the end | 25 | 9 |
| Valid on the first attempt, as run | 13 | 7 |
| First attempts over 1,500 characters | 4 of 25 | 1 of 9 |
| Median first-attempt length | 1,353 | 1,201 |
| Median latency | 90 s | 66 s |
| Explanations reviewed correct | 23 of 25 | 9 of 9 |

None of the nine describes an empty context group as filled; three of these scenarios
drew that error before. Nine trials are too few to measure a rate, so the first-attempt
and length figures show the direction only.

**To repeat it**, from the SubRep root with Docker running:

```bash
export OPENAIAPI_API_KEY='your-provider-key'
for round in 1 2 3; do for fmt in json metta; do
  PY=.venv/Scripts/python PROVIDER=OpenAIAPI OPENAIAPI_URL='https://your-endpoint/v1/' \
    MODEL=minimax/minimax-m3.1-flash IMAGE=singularitynet/omegaclaw:latest TRIALS=1 \
    EVIDENCE_FORMAT=$fmt OUT=../omegaclaw-runs/${fmt}_r$round \
    bash integration/omegaclaw/live_trials.sh
done; done
python -m integration.omegaclaw.compare_runs $(printf -- '--report %s ' ../omegaclaw-runs/*/*_trial1.json) \
  --output ../omegaclaw-runs/comparison.md --review-csv ../omegaclaw-runs/review.csv
```

Fill in the `reviewer_*` columns of `review.csv`, save it as `reviewed.csv`, and run
`compare_runs` again with `--reviewed-csv ../omegaclaw-runs/reviewed.csv` to merge the
review into the report.

Keep `OUT` relative: the script turns off Git Bash path conversion, so an absolute
`/c/...` path is written under `C:\c\`. Keep the host awake for the whole run. The
run reports, audit trail and review sheet behind the table above are kept outside the
repository, like all generated data.

## MetaMo → SubRep → Omega on MO-LunarLander

The scenarios above use synthetic evidence. `integration/metamo_omegaclaw/` sends Omega
real decisions through this package's contract: those of the MetaMo loop on
MO-LunarLander, in both of its modes, recorded or made live. Its README describes the
mapping, how to run it, and its limitations.

## Tests

```powershell
python -m pytest integration/omegaclaw/tests -v
```

The WebSocket flow test starts the real SubRep gateway and a simulated Omega
protocol client. It verifies a complete transport and validation round trip but
is still labeled synthetic; only `--backend live` exercises the actual Omega
agent and configured model provider.
