# Certification

`certification/` contains SubRep's mathematical admission gates and certificate
storage layer.

## Gates

| File | Purpose |
|---|---|
| `cds_test.py` | Cone-Dominant Subtask gate: `delta_r + min(delta_n) >= 0` |
| `pds_test.py` | Pareto-Dominant Subtask gate: `delta_r + min(delta_n) >= -epsilon` |
| `cvar_test.py` | Optional distribution-aware CVaR gate using MDN alpha |
| `gate.py` | Shared input validation base class |

The gates support full-simplex certification, optional `WeightSet`-restricted certification (legacy
M = 2 path), and `support_values`-restricted certification for contextual `W_x` flows at any M.
The `W_x` path evaluates the region's support function via an exact O(M log M) greedy solver rather
than enumerating vertices.

## Certificates

| File | Purpose |
|---|---|
| `certificate_schema.py` | Validated immutable certificate dataclass |
| `metta_bridge.py` | Certificate <-> Hyperon MeTTa atom conversion |
| `metta_storage.py` | Hyperon space-backed certificate store |

Certificates record gate metrics, baseline metadata, environment metadata, and
optional MDN/W_x audit evidence for contextual certificates.

`gate_type` is the gate that admitted the skill: `CDS`, `PDS`, or `CVAR` for a
skill CVaR admitted after the base gate failed. A `CVAR` certificate is an
`MDN_WX` certificate (it holds under the MDN's Dirichlet, `mdn_alpha`) and
carries the evidence to compute its CVaR value again:

| Field | Meaning |
|---|---|
| `cvar_value` | the tail average; equal to `admission_margin`, and >= 0 |
| `cvar_confidence` | the tail level, in (0, 1] |
| `cvar_samples`, `cvar_seed` | the sample count and the seed the samples were drawn from |
| `base_margin` | the base gate's own margin, which failed |

`epsilon` stays the base gate's budget. Other certificates serialise exactly as
before: the CVaR fields appear only on `CVAR` certificates.

**Checked again.** `CVaRGate.get_cvar(..., seed=)` draws its samples from the
given seed without touching the global torch RNG. `SkillLibrary.add_skill`
recomputes a `CVAR` certificate's value from its own evidence and refuses it
unless the value comes out exactly as issued and >= 0.
`SkillLibrary.query_admissible` admits a `CVAR` skill only under the current
distribution (`mdn_alpha=`) and risk level (`cvar_confidence=`), when its CVaR
there is >= 0; the MDN selectors pass both. `SkillLibrary.load()` rechecks every
`CVAR` skill the same way as `add_skill`, and refuses a file that no longer
holds. Every CVaR approval records its seed: derived from `cvar_seed` when the
pipeline sets one, otherwise drawn from the global torch RNG and saved. The per-weight
queries (`query_by_weights` in the library and the MeTTa store) leave `CVAR`
certificates out, because they are not a claim about one weight vector.

## Tests

```bash
python -m pytest tests/test_certification_gates.py -v
python -m pytest tests/test_certificate_storage.py tests/test_certificate_mdn_audit_storage.py -v
python -m pytest tests/test_cvar_certificates.py -v
```
