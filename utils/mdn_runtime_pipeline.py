"""Runtime certification pipeline with W_x tracking and certificate permanence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from baseline.improvement_calculator import ImprovementCalculator
from certification.cds_test import CDSGate
from certification.cvar_test import CVaRGate
from certification.pds_test import PDSGate
from generator.mdn import MotiveDecompositionNetwork
from generator.mdn_support_trainer import MDNSupportTrainer
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_selection import alpha_to_mean_weights, select_best_candidate
from utils.support_geometry import make_basis_query_directions, simplex_support_values
from utils.weight_set_store import WeightSet, WeightSetStore


@dataclass(frozen=True)
class CertificationResult:
    """Result of a single skill certification attempt."""
    skill_id: str
    is_certified: bool
    gate_type: str
    was_already_certified: bool
    admission_margin: float
    delta_r: float
    delta_n: tuple[float, ...]
    epsilon: float = 0.0
    weight_region_type: str = "FULL_SIMPLEX"
    certification_context: tuple[float, ...] | None = None
    mdn_alpha: tuple[float, ...] | None = None
    wx_support_directions: tuple[tuple[float, ...], ...] | None = None
    wx_support_values: tuple[float, ...] | None = None
    # CVaR tail level the result was issued under. Together with `epsilon` it
    # records the risk budgets in force, so a cached result can be rechecked
    # when either budget changes.
    cvar_confidence: float | None = None
    # Each gate's own verdict, as (gate, passed) pairs, when the pipeline is
    # configured with `record_gate_verdicts`; otherwise None.
    gate_verdicts: tuple[tuple[str, bool], ...] | None = None
    # How the skill was admitted, with `record_gate_verdicts`: the base gate
    # ("CDS" or "PDS") when it passed, "CVAR" when CVaR alone admitted it.
    # For a CVaR admission, `admission_margin` is the CVaR value (>= 0) and
    # `base_margin` keeps the base gate's own (negative) margin; `cvar_seed`
    # and `cvar_samples` let the CVaR value be computed again exactly.
    admission_route: str | None = None
    cvar_value: float | None = None
    base_margin: float | None = None
    cvar_seed: int | None = None
    cvar_samples: int | None = None


def certification_result_to_certificate_kwargs(
    result: CertificationResult,
    *,
    timestamp: str,
    seed: int,
    gamma: float,
    baseline_id: str,
    environment: str,
    episode_length: int,
    version: str,
    epsilon: float | None = None,
) -> dict[str, object]:
    """Build Certificate constructor kwargs without dropping runtime audit fields."""
    if not result.is_certified:
        raise ValueError("Only certified runtime results can be converted to certificates")

    if result.admission_route == "CVAR":
        return _cvar_certificate_kwargs(
            result, timestamp=timestamp, seed=seed, gamma=gamma, baseline_id=baseline_id,
            environment=environment, episode_length=episode_length, version=version,
        )

    gate_type = result.gate_type.strip().upper()
    if gate_type == "CDS":
        certificate_epsilon = 0.0 if epsilon is None else float(epsilon)
        if certificate_epsilon != 0.0:
            raise ValueError("CDS certificates must use epsilon == 0.0")
    elif gate_type == "PDS":
        if epsilon is None:
            if result.epsilon is None:
                raise ValueError("PDS certificate conversion requires epsilon")
            certificate_epsilon = float(result.epsilon)
        else:
            certificate_epsilon = float(epsilon)
    else:
        raise ValueError(f"Unsupported certificate gate_type: {result.gate_type!r}")

    return {
        "skill_id": result.skill_id,
        "gate_type": gate_type,
        "delta_r": float(result.delta_r),
        "delta_n": tuple(float(v) for v in result.delta_n),
        "admission_margin": float(result.admission_margin),
        "epsilon": certificate_epsilon,
        "timestamp": timestamp,
        "seed": seed,
        "gamma": gamma,
        "baseline_id": baseline_id,
        "environment": environment,
        "episode_length": episode_length,
        "version": version,
        "weight_region_type": result.weight_region_type,
        "certification_context": result.certification_context,
        "mdn_alpha": result.mdn_alpha,
        "wx_support_directions": result.wx_support_directions,
        "wx_support_values": result.wx_support_values,
    }


def _cvar_certificate_kwargs(result: CertificationResult, **audit: object) -> dict[str, object]:
    """A CVaR admission as a CVAR certificate, with the evidence to check it again.

    The margin is the CVaR value. The base gate's budget stays as `epsilon`
    and its failing margin as `base_margin`.
    """
    missing = [name for name in ("cvar_value", "cvar_confidence", "cvar_seed", "cvar_samples", "mdn_alpha")
               if getattr(result, name) is None]
    if missing:
        raise ValueError(f"a CVaR admission needs {missing} to become a certificate")
    return {
        "skill_id": result.skill_id,
        "gate_type": "CVAR",
        "delta_r": float(result.delta_r),
        "delta_n": tuple(float(v) for v in result.delta_n),
        "admission_margin": float(result.cvar_value),
        "epsilon": float(result.epsilon),
        **audit,
        "weight_region_type": result.weight_region_type,
        "certification_context": result.certification_context,
        "mdn_alpha": result.mdn_alpha,
        "wx_support_directions": result.wx_support_directions,
        "wx_support_values": result.wx_support_values,
        "cvar_value": float(result.cvar_value),
        "cvar_confidence": float(result.cvar_confidence),
        "cvar_samples": int(result.cvar_samples),
        "cvar_seed": int(result.cvar_seed),
        "base_margin": None if result.base_margin is None else float(result.base_margin),
    }


# The gate types a runtime result can carry: records and certificates accept
# CDS or PDS only (utils/mdn_contracts.py, certification/certificate_schema.py).
# CVaR is an additional gate, switched on with `use_cvar`.
_PIPELINE_GATE_TYPES = ("CDS", "PDS")


def _check_gate_type(gate_type: object) -> None:
    """Refuse a gate type the pipeline cannot certify with."""
    if not isinstance(gate_type, str) or gate_type.upper() not in _PIPELINE_GATE_TYPES:
        raise ValueError(
            f"gate_type must be 'CDS' or 'PDS', got {gate_type!r}. Records and "
            "certificates carry CDS or PDS only. To certify with CVaR, keep "
            "gate_type 'CDS' or 'PDS' and set use_cvar=True; with "
            "require_cds_or_cvar=False the CVaR verdict alone decides."
        )


def _check_options(config: "RuntimePipelineConfig") -> None:
    """Refuse a combination of options the pipeline does not run."""
    _check_gate_type(config.gate_type)
    if config.pds_over_mdn_support and config.gate_type.upper() != "PDS":
        raise ValueError(
            "pds_over_mdn_support certifies the PDS gate over the MDN's support "
            f"region, so it needs gate_type 'PDS', got {config.gate_type!r}"
        )
    if config.pds_over_mdn_support and config.pds_over_full_simplex:
        raise ValueError(
            "pds_over_mdn_support and pds_over_full_simplex name different regions; "
            "set at most one"
        )


@dataclass
class RuntimePipelineConfig:
    """Runtime certification settings.

    `gate_type` is the base gate, CDS or PDS. `use_cvar` adds the CVaR gate:
    with `require_cds_or_cvar` the base gate or CVaR admits; without it, CVaR
    alone decides. Either way the result carries the base gate type.

    Two options, both off by default, serve a caller that conditions the MDN
    on more than the certificate context (see `mdn_context` on the certify
    methods):

    * `pds_over_mdn_support`: the PDS gate checks a skill only over the
      region the MDN predicts, W_x = {w in the simplex : w_i <= s_i}, instead
      of the full simplex or the stored weight set. The result records the
      region as its W_x support values. Needs `gate_type` PDS.
    * `record_gate_verdicts`: each record's metadata carries every gate's own
      verdict and the admission route.

    Whenever CVaR runs (`use_cvar`), each result records its admission route:
    a CVaR-only admission is labelled CVAR, carries its CVaR value as its
    margin, the base gate's margin, and the seed and sample count that
    reproduce the value, so it always converts into a CVAR certificate.

    Two more, also off by default:

    * `pds_over_full_simplex`: the base gate always checks the full simplex.
      Without it, a context seen before is checked against the weights skills
      were already certified under there (the stored W_x), which is a smaller
      set, so a skill rejected once can pass on a later call.
    * `cvar_seed`: CVaR draws each candidate's samples from a seed derived from
      this value, the context and the skill id. Without it, each candidate's
      seed is drawn from the global torch RNG and recorded. Either way the
      CVaR value can be computed again exactly (for example by the skill
      library).
    """

    gate_type: str = "CDS"
    cvar_confidence: float = 0.1
    cvar_samples: int = 1000
    pds_epsilon: float = 0.1
    use_cvar: bool = False
    require_cds_or_cvar: bool = True
    train_support_after_certify: bool = True
    store_path: Optional[str] = None
    pds_over_mdn_support: bool = False
    record_gate_verdicts: bool = False
    pds_over_full_simplex: bool = False
    cvar_seed: Optional[int] = None

    def __post_init__(self) -> None:
        _check_options(self)


class RuntimeCertificationPipeline:
    """Full runtime certification pipeline with W_x tracking and certificate permanence.

    This pipeline:
    1. Checks if a skill is already certified (permanence). The stored
       certificate is kept as the historical record; if the risk budgets (PDS
       epsilon, CVaR tail level) differ from the ones it was issued under,
       eligibility is rechecked under the current budgets.
    2. Runs gate tests against actual W_x (not simplex fallback)
    3. Records certified weights into W_x store
    4. Trains the support head after certification
    5. Persists W_x store to disk
    """

    def __init__(
        self,
        model: MotiveDecompositionNetwork,
        weight_store: WeightSetStore,
        support_trainer: Optional[MDNSupportTrainer] = None,
        config: Optional[RuntimePipelineConfig] = None,
    ) -> None:
        self.model = model
        self.weight_store = weight_store
        self.support_trainer = support_trainer
        self.config = config or RuntimePipelineConfig()
        # The config is mutable; check what it holds now, not only what it was built with.
        _check_options(self.config)
        self._certified_skills: dict[tuple[tuple[float, ...], str], CertificationResult] = {}
        # The W_x region each stored result was gated against, snapshotted at
        # certification time. A budget recheck must judge the same claim over
        # the same region: W_x grows from the weights of certified skills, so
        # rechecking against the CURRENT W_x would judge a skill partly by the
        # weights recorded when it was certified.
        self._certified_regions: dict[
            tuple[tuple[float, ...], str], Optional[WeightSet]
        ] = {}
        # Each gate's verdict from the latest gate run, read right after it
        # when `record_gate_verdicts` is on.
        self._last_verdicts: Optional[tuple[tuple[str, bool], ...]] = None
        # The latest gate run's admission route and CVaR value and seed, read
        # right after it when `record_gate_verdicts` is on.
        self._last_route: Optional[str] = None
        self._last_cvar_value: Optional[float] = None
        self._last_cvar_seed: Optional[int] = None

        if self.config.store_path is not None:
            self._load_store()

    def certify_skill(
        self,
        *,
        context: np.ndarray,
        skill_id: str,
        skill_payoff: float,
        skill_motives: np.ndarray,
        baseline_stats: dict[str, Any],
        weights_used: Optional[np.ndarray] = None,
        epsilon: Optional[float] = None,
        cvar_confidence: Optional[float] = None,
        mdn_context: Optional[np.ndarray] = None,
    ) -> CertificationResult:
        """Run the full certification pipeline for a single skill.

        Returns a CertificationResult with is_certified=True if the skill passes
        gate tests (or was already certified).

        `epsilon` and `cvar_confidence` allow a caller (e.g. a motivational
        governor) to supply per-step risk budgets. Both default to None, which
        falls back to the values on `self.config`.

        `mdn_context`, when given, is what the MDN is called with, in place of
        `context`: for CVaR, for the MDN support region, and for the audit
        fields. `context` stays the certificate and W_x key. A caller can so
        condition the MDN on more than the key, such as a motivational state.
        With it, a stored result is also rechecked when the MDN's concentration
        or support for this input differ from the ones it was issued under.

        A result already stored for this context and skill is returned as-is
        while the budgets are unchanged. If they differ from the ones it was
        issued under, the stored delta is rechecked under the current budgets
        and a copy carrying the current verdict is returned; the stored result
        itself is never modified.
        """
        context_key = self.weight_store._context_key(context)
        permanence_key = (context_key, skill_id)
        model_input = context if mdn_context is None else np.asarray(mdn_context)

        if permanence_key in self._certified_skills:
            stored = self._certified_skills[permanence_key]
            current_epsilon = self._effective_epsilon(epsilon)
            current_confidence = self._effective_cvar_confidence(cvar_confidence)
            if not self._budgets_changed(
                stored, epsilon=current_epsilon, cvar_confidence=current_confidence
            ) and not (mdn_context is not None and self._mdn_changed(stored, model_input)):
                return stored
            is_eligible, margin = self._recheck_eligibility(
                stored,
                context=model_input,
                weight_set=self._certified_regions.get(permanence_key),
                epsilon=current_epsilon,
                cvar_confidence=current_confidence,
                cvar_seed=self._cvar_seed_for(context_key, skill_id),
            )
            margin, route_fields = self._route_fields(margin, is_eligible)
            return replace(
                stored,
                is_certified=is_eligible,
                admission_margin=margin,
                epsilon=current_epsilon,
                cvar_confidence=current_confidence,
                gate_verdicts=self._recorded_verdicts(),
                **route_fields,
                **(
                    self._build_audit_fields(model_input, self._certified_regions.get(permanence_key))
                    if mdn_context is not None
                    else {}
                ),
            )

        calculator = ImprovementCalculator(baseline_stats)
        delta_r, delta_n = calculator.compute_improvements(
            skill_payoff=skill_payoff,
            skill_motives=skill_motives,
        )

        weight_set = self._gating_set(context)
        effective_epsilon = self._effective_epsilon(epsilon)
        is_certified = self._run_gate_tests(
            delta_r,
            delta_n,
            model_input,
            weight_set,
            epsilon=effective_epsilon,
            cvar_confidence=cvar_confidence,
            cvar_seed=self._cvar_seed_for(context_key, skill_id),
        )
        verdicts = self._recorded_verdicts()
        margin, route_fields = self._route_fields(
            self._compute_admission_margin(
                delta_r, delta_n, model_input, weight_set,
                epsilon=effective_epsilon, cvar_confidence=cvar_confidence,
            ),
            is_certified,
        )
        # Before observe_certified_weight below can grow this context's W_x.
        region = _snapshot_region(weight_set)
        audit_fields = self._build_audit_fields(model_input, weight_set)

        if is_certified and weights_used is not None:
            self.weight_store.observe_certified_weight(context, weights_used)
            if self.config.train_support_after_certify and self.support_trainer is not None:
                self.support_trainer.training_step()

        result = CertificationResult(
            skill_id=skill_id,
            is_certified=is_certified,
            gate_type=self.config.gate_type,
            was_already_certified=False,
            admission_margin=margin,
            delta_r=float(delta_r),
            delta_n=tuple(float(v) for v in delta_n),
            epsilon=effective_epsilon,
            cvar_confidence=self._effective_cvar_confidence(cvar_confidence),
            gate_verdicts=verdicts,
            **route_fields,
            **audit_fields,
        )

        self._certified_skills[permanence_key] = result
        self._certified_regions[permanence_key] = region
        return result

    def certify_candidate_skills(
        self,
        *,
        context: np.ndarray,
        candidate_skills: list[CandidateSkillRecord],
        baseline_stats: dict[str, Any],
        weights_used: Optional[np.ndarray] = None,
        cvar_confidence: Optional[float] = None,
        mdn_context: Optional[np.ndarray] = None,
    ) -> list[CandidateSkillRecord]:
        """Certify a batch of candidate skills and return updated records.

        For each candidate, checks permanence, runs gate tests against W_x,
        and records certified weights.

        A certificate already stored for this context and skill stays as the
        historical record. While the candidate's PDS epsilon and this call's
        CVaR tail level match the ones it was issued under, its verdict is
        reused. If either differs, the stored delta is rechecked under the
        current budgets, and the returned record carries the CURRENT verdict,
        margin and epsilon -- so a skill certified under a looser budget is
        not admitted once the budget tightens past its margin.

        A candidate the gates reject is returned with `is_certified=False`,
        whatever approval it arrived with, so only this call's verdict can
        approve a record it returns.

        `mdn_context` is as in `certify_skill`: the MDN's input in place of
        `context`, which stays the key. With it, a stored certificate is also
        rechecked when the MDN's concentration or support differ. With
        `record_gate_verdicts`, every returned record's metadata carries
        `gate_verdicts`, each gate's own verdict, admitted or not.
        """
        context_key = self.weight_store._context_key(context)
        weight_set = self._gating_set(context)
        current_confidence = self._effective_cvar_confidence(cvar_confidence)
        model_input = context if mdn_context is None else np.asarray(mdn_context)
        updated_records = []

        for candidate in candidate_skills:
            permanence_key = (context_key, candidate.skill_id)

            if permanence_key in self._certified_skills:
                stored = self._certified_skills[permanence_key]
                current_epsilon = self._candidate_epsilon(candidate)
                if self._budgets_changed(
                    stored, epsilon=current_epsilon, cvar_confidence=current_confidence
                ) or (mdn_context is not None and self._mdn_changed(stored, model_input)):
                    is_eligible, margin = self._recheck_eligibility(
                        stored,
                        context=model_input,
                        weight_set=self._certified_regions.get(permanence_key),
                        epsilon=current_epsilon,
                        cvar_confidence=current_confidence,
                        cvar_seed=self._cvar_seed_for(context_key, candidate.skill_id),
                    )
                    epsilon_now = current_epsilon
                    verdicts = self._recorded_verdicts()
                    margin, route_fields = self._route_fields(margin, is_eligible)
                else:
                    is_eligible = stored.is_certified
                    margin = stored.admission_margin
                    epsilon_now = stored.epsilon
                    verdicts = stored.gate_verdicts
                    route_fields = {"admission_route": stored.admission_route, "cvar_value": stored.cvar_value}
                if is_eligible and weights_used is not None:
                    self._observe_certified_weight(context, weights_used)
                updated_records.append(
                    CandidateSkillRecord(
                        skill_id=candidate.skill_id,
                        delta_r=stored.delta_r,
                        delta_n=stored.delta_n,
                        is_certified=is_eligible,
                        gate_type=stored.gate_type,
                        metadata=self._with_verdicts(candidate.metadata, verdicts, route_fields),
                        admission_margin=margin,
                        epsilon=epsilon_now,
                        baseline_id=candidate.baseline_id,
                    )
                )
                continue

            effective_epsilon = self._candidate_epsilon(candidate)

            is_certified = self._run_gate_tests(
                candidate.delta_r,
                np.array(candidate.delta_n),
                model_input,
                weight_set,
                epsilon=effective_epsilon,
                cvar_confidence=cvar_confidence,
                cvar_seed=self._cvar_seed_for(context_key, candidate.skill_id),
            )
            verdicts = self._recorded_verdicts()
            route_snapshot = (self._last_route, self._last_cvar_value, self._last_cvar_seed)
            # Before _observe_certified_weight below can grow this context's W_x.
            region = _snapshot_region(weight_set)
            audit_fields = self._build_audit_fields(
                model_input,
                weight_set,
            )

            if is_certified:
                if weights_used is not None:
                    self._observe_certified_weight(context, weights_used)
                self._last_route, self._last_cvar_value, self._last_cvar_seed = route_snapshot
                margin, route_fields = self._route_fields(
                    self._compute_admission_margin(
                        candidate.delta_r,
                        np.array(candidate.delta_n),
                        model_input,
                        weight_set,
                        epsilon=effective_epsilon,
                        cvar_confidence=cvar_confidence,
                    ),
                    True,
                )
                result = CertificationResult(
                    skill_id=candidate.skill_id,
                    is_certified=True,
                    gate_type=self.config.gate_type,
                    was_already_certified=False,
                    admission_margin=margin,
                    delta_r=candidate.delta_r,
                    delta_n=candidate.delta_n,
                    epsilon=effective_epsilon,
                    cvar_confidence=current_confidence,
                    gate_verdicts=verdicts,
                    **route_fields,
                    **audit_fields,
                )
                self._certified_skills[permanence_key] = result
                self._certified_regions[permanence_key] = region
                updated_records.append(
                    CandidateSkillRecord(
                        skill_id=candidate.skill_id,
                        delta_r=candidate.delta_r,
                        delta_n=candidate.delta_n,
                        is_certified=True,
                        gate_type=result.gate_type,
                        metadata=self._with_verdicts(candidate.metadata, verdicts, route_fields),
                        admission_margin=result.admission_margin,
                        epsilon=result.epsilon,
                        baseline_id=candidate.baseline_id,
                    )
                )
                continue

            # Rejected: return it unapproved, whatever approval it arrived
            # with (an earlier check's verdict, or a record reused from an
            # earlier step), so it cannot reach selection.
            if verdicts is not None:
                updated_records.append(
                    replace(
                        candidate,
                        is_certified=False,
                        metadata=self._with_verdicts(candidate.metadata, verdicts),
                    )
                )
            else:
                updated_records.append(
                    candidate if not candidate.is_certified else replace(candidate, is_certified=False)
                )

        return updated_records

    def get_certification_result(
        self,
        *,
        context: np.ndarray,
        skill_id: str,
    ) -> CertificationResult | None:
        """Return the stored certification result for a context/skill pair, if any."""
        context_key = self.weight_store._context_key(context)
        return self._certified_skills.get((context_key, skill_id))

    def _candidate_epsilon(self, candidate: CandidateSkillRecord) -> float:
        if self.config.gate_type.upper() == "PDS":
            return self._effective_epsilon(candidate.epsilon)
        return 0.0

    def _effective_epsilon(self, epsilon: float | None) -> float:
        if self.config.gate_type.upper() == "PDS":
            return self.config.pds_epsilon if epsilon is None else float(epsilon)
        return 0.0

    def _effective_cvar_confidence(self, cvar_confidence: float | None) -> float:
        """Resolve the CVaR tail level for this call.

        Mirrors `_effective_epsilon`: a per-call value wins, otherwise the
        configured default applies. This is the scalar tail-mass argument to
        `CVaRGate(confidence=...)`, NOT the MDN's Dirichlet concentration
        vector `mdn_alpha`, which is a separate positive array of length m.
        """
        if cvar_confidence is None:
            return self.config.cvar_confidence
        return float(cvar_confidence)

    def _uses_cvar(self) -> bool:
        """Whether the CVaR tail level can affect this pipeline's verdicts."""
        return bool(self.config.use_cvar)

    def _budgets_changed(
        self,
        stored: CertificationResult,
        *,
        epsilon: float,
        cvar_confidence: float,
    ) -> bool:
        """Whether the current risk budgets differ from a stored result's.

        `epsilon` and `cvar_confidence` are effective (already resolved)
        values. The CVaR tail level only counts when a CVaR gate is in use.
        """
        if stored.epsilon != epsilon:
            return True
        return (
            self._uses_cvar()
            and stored.cvar_confidence is not None
            and stored.cvar_confidence != cvar_confidence
        )

    def _recheck_eligibility(
        self,
        stored: CertificationResult,
        *,
        context: np.ndarray,
        weight_set: Optional[WeightSet],
        epsilon: float,
        cvar_confidence: float,
        cvar_seed: Optional[int] = None,
    ) -> tuple[bool, float]:
        """Re-run the gates on a stored result's delta under current budgets.

        `weight_set` is the region the result was originally gated against
        (see `_certified_regions`), so only the risk budgets differ from the
        original check. Returns (is_eligible, admission_margin). Read-only:
        the stored result stays as the historical certificate.
        """
        delta_n = np.array(stored.delta_n)
        is_eligible = self._run_gate_tests(
            stored.delta_r,
            delta_n,
            context,
            weight_set,
            epsilon=epsilon,
            cvar_confidence=cvar_confidence,
            cvar_seed=cvar_seed,
        )
        margin = self._compute_admission_margin(
            stored.delta_r,
            delta_n,
            context,
            weight_set,
            epsilon=epsilon,
            cvar_confidence=cvar_confidence,
        )
        return bool(is_eligible), float(margin)

    def _observe_certified_weight(self, context: np.ndarray, weights_used: np.ndarray) -> None:
        self.weight_store.observe_certified_weight(context, weights_used)
        if self.config.train_support_after_certify and self.support_trainer is not None:
            self.support_trainer.training_step()

    def select_and_certify(
        self,
        *,
        context: np.ndarray,
        candidate_skills: list[CandidateSkillRecord],
        baseline_stats: dict[str, Any],
    ) -> tuple[str, np.ndarray, list[CandidateSkillRecord]]:
        """Select best candidate using MDN alpha, then certify all candidates.

        Returns (selected_skill_id, weights_used, updated_candidate_records).
        """
        context_tensor = __import__("torch").tensor(context, dtype=__import__("torch").float32, device=self.model.device if hasattr(self.model, "device") else "cpu")
        with __import__("torch").no_grad():
            alpha, support_values = self.model.forward_inference(context_tensor)
        alpha_np = alpha.detach().cpu().numpy()
        weights_used = alpha_to_mean_weights(alpha_np)

        updated_records = self.certify_candidate_skills(
            context=context,
            candidate_skills=candidate_skills,
            baseline_stats=baseline_stats,
            weights_used=weights_used,
        )

        selected_skill_id, _ = select_best_candidate(updated_records, weights_used)
        return selected_skill_id, weights_used, updated_records

    def get_support_values(self, context: np.ndarray) -> np.ndarray:
        """Get W_x support function values for a context."""
        return self.weight_store.get_support_values(context)

    def observe_certified_weight(self, context: np.ndarray, weights_used: np.ndarray) -> None:
        """Record a selected weight vector for a certified or stored skill reuse."""
        self._observe_certified_weight(context, weights_used)

    def save_store(self, path: Optional[str] = None) -> str:
        """Persist W_x store to disk."""
        save_path = path or self.config.store_path or "data/weight_store.json"
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        self.weight_store.save(save_path)
        return save_path

    def _load_store(self) -> None:
        """Load W_x store from disk if it exists and is non-empty."""
        if self.config.store_path and Path(self.config.store_path).exists():
            content = Path(self.config.store_path).read_text(encoding="utf-8")
            if content.strip():
                loaded = WeightSetStore.load(self.config.store_path)
                self.weight_store._store = loaded._store

    def _run_gate_tests(
        self,
        delta_r: float,
        delta_n: np.ndarray,
        context: np.ndarray,
        weight_set: Optional[WeightSet],
        *,
        epsilon: float | None = None,
        cvar_confidence: float | None = None,
        cvar_seed: Optional[int] = None,
    ) -> bool:
        """Run configured gate tests against W_x.

        `context` is the MDN's input. Each gate's own verdict, the admission
        route and the CVaR value are kept (`_last_verdicts`, `_last_route`,
        `_last_cvar_value`) for `record_gate_verdicts`. `cvar_seed` seeds the
        CVaR samples; None draws them from the global torch RNG, as before.
        """
        gate_type = self.config.gate_type.upper()
        effective_confidence = self._effective_cvar_confidence(cvar_confidence)

        if gate_type == "CDS":
            gate = CDSGate()
            result = gate.admit(delta_r, delta_n, weight_set=weight_set)
        elif gate_type == "PDS":
            gate = PDSGate(epsilon=self.config.pds_epsilon if epsilon is None else float(epsilon))
            if self.config.pds_over_mdn_support:
                _, support = self._mdn_outputs(context)
                result = gate.admit(delta_r, delta_n, support_values=support)
            else:
                result = gate.admit(delta_r, delta_n, weight_set=weight_set)
        else:
            raise ValueError(f"Unknown gate_type: {gate_type}")
        self._last_verdicts = ((gate_type.lower(), bool(result)),)
        self._last_route = gate_type if result else None
        self._last_cvar_value = None
        self._last_cvar_seed = None

        if self.config.use_cvar:
            with __import__("torch").no_grad():
                context_tensor = __import__("torch").tensor(context, dtype=__import__("torch").float32, device=self.model.device if hasattr(self.model, "device") else "cpu")
                alpha, _ = self.model.forward_inference(context_tensor)
            alpha_np = alpha.detach().cpu().numpy()
            cvar_gate = CVaRGate(confidence=effective_confidence, n_samples=self.config.cvar_samples)
            # The same test as `admit`, keeping the value for the record.
            cvar_gate.validate_inputs(delta_r, delta_n)
            cvar_value = cvar_gate.get_cvar(delta_r, delta_n, alpha_np, seed=cvar_seed)
            cvar_result = cvar_value >= 0.0
            self._last_verdicts += (("cvar", bool(cvar_result)),)
            self._last_cvar_value = float(cvar_value)
            self._last_cvar_seed = cvar_seed

            if self.config.require_cds_or_cvar:
                if not result and cvar_result:
                    self._last_route = "CVAR"
                return result or cvar_result
            self._last_route = "CVAR" if cvar_result else None
            return cvar_result

        return result

    def _mdn_outputs(self, model_input: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The MDN's concentration and support values for one input."""
        torch = __import__("torch")
        context_tensor = torch.tensor(
            np.asarray(model_input, dtype=np.float32).reshape(-1),
            dtype=torch.float32,
            device=self.model.device if hasattr(self.model, "device") else "cpu",
        )
        with torch.no_grad():
            alpha, support = self.model.forward_inference(context_tensor)
        return (
            alpha.detach().cpu().numpy().reshape(-1),
            support.detach().cpu().numpy().reshape(-1),
        )

    def _uses_mdn(self) -> bool:
        """Whether the MDN's output can affect this pipeline's verdicts."""
        return bool(self.config.use_cvar or self.config.pds_over_mdn_support)

    def _mdn_changed(self, stored: CertificationResult, model_input: np.ndarray) -> bool:
        """Whether the MDN's concentration or support for this input differ from a stored result's.

        Only counts when the MDN can affect the verdict. A stored result that
        recorded neither is treated as changed.
        """
        if not self._uses_mdn():
            return False
        alpha, support = self._mdn_outputs(model_input)
        if self.config.use_cvar:
            if stored.mdn_alpha is None or tuple(float(v) for v in alpha) != stored.mdn_alpha:
                return True
        if self.config.pds_over_mdn_support:
            if (
                stored.wx_support_values is None
                or tuple(float(v) for v in support.astype(np.float32)) != stored.wx_support_values
            ):
                return True
        return False

    def _gating_set(self, context: np.ndarray) -> Optional[WeightSet]:
        """The weight set the base gate checks for this context.

        None means the full simplex. With `pds_over_full_simplex`, that is
        always the answer, whatever weights the store has recorded here.
        """
        if self.config.pds_over_full_simplex:
            return None
        return self.weight_store.get_weight_set(context)

    def _cvar_seed_for(self, context_key: tuple, skill_id: str) -> Optional[int]:
        """The seed for one candidate's CVaR samples; None when CVaR does not run.

        With `cvar_seed`, the seed is derived from it, the context and the skill
        id, so the same setup always draws the same samples. Without it, a seed
        is drawn from the global torch RNG, so runs still follow the caller's
        torch seeding, and the seed is recorded with the approval. Either way
        every CVaR value can be computed again from its evidence.
        """
        if not self.config.use_cvar:
            return None
        if self.config.cvar_seed is None:
            import torch

            return int(torch.randint(0, 0x7FFFFFFF, (1,)).item())
        text = f"{int(self.config.cvar_seed)}|{context_key!r}|{skill_id}"
        return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF

    def _route_fields(self, base_margin: float, admitted: bool) -> tuple[float, dict[str, Any]]:
        """The margin to report and the route fields, from the latest gate run.

        The route is recorded whenever CVaR runs, and with
        `record_gate_verdicts`. A CVaR-only admission then reports its CVaR
        value as the margin, keeps the base gate's own margin as
        `base_margin`, and carries the seed and sample count that reproduce
        its value. Otherwise nothing changes.
        """
        if not (self.config.record_gate_verdicts or self.config.use_cvar):
            return float(base_margin), {}
        route = self._last_route if admitted else None
        if route != "CVAR":
            return float(base_margin), {"admission_route": route, "cvar_value": None, "base_margin": None,
                                        "cvar_seed": None, "cvar_samples": None}
        return float(self._last_cvar_value), {
            "admission_route": "CVAR",
            "cvar_value": float(self._last_cvar_value),
            "base_margin": float(base_margin),
            "cvar_seed": self._last_cvar_seed,
            "cvar_samples": int(self.config.cvar_samples),
        }

    def _recorded_verdicts(self) -> Optional[tuple[tuple[str, bool], ...]]:
        """The latest gate run's verdicts when they are to be recorded, else None."""
        return self._last_verdicts if self.config.record_gate_verdicts else None

    @staticmethod
    def _with_verdicts(
        metadata: dict[str, Any],
        verdicts: Optional[tuple[tuple[str, bool], ...]],
        route_fields: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """A copy of a record's metadata, with `gate_verdicts` (and the route) when they are recorded."""
        copied = dict(metadata)
        if verdicts is not None:
            copied["gate_verdicts"] = dict(verdicts)
            if route_fields and route_fields.get("admission_route") is not None:
                copied["admission_route"] = route_fields["admission_route"]
                if route_fields.get("cvar_value") is not None:
                    copied["cvar_value"] = route_fields["cvar_value"]
        return copied

    def _build_audit_fields(
        self,
        context: np.ndarray,
        weight_set: Optional[WeightSet],
    ) -> dict[str, object]:
        """Return certificate audit fields for the active certification region.

        `context` is the MDN's input. With `pds_over_mdn_support`, the region
        is the MDN's own support region for that input.
        """
        if self.config.pds_over_mdn_support:
            alpha, support = self._mdn_outputs(context)
            return {
                "weight_region_type": "MDN_WX",
                "certification_context": tuple(
                    float(v) for v in np.asarray(context, dtype=np.float32).reshape(-1)
                ),
                "mdn_alpha": tuple(float(v) for v in alpha),
                "wx_support_directions": tuple(
                    tuple(float(v) for v in row)
                    for row in make_basis_query_directions(len(support))
                ),
                "wx_support_values": tuple(float(v) for v in support.astype(np.float32)),
            }
        uses_mdn_distribution = bool(self.config.use_cvar)
        uses_contextual_weight_set = weight_set is not None and not weight_set.is_empty()

        if not uses_mdn_distribution and not uses_contextual_weight_set:
            return {
                "weight_region_type": "FULL_SIMPLEX",
                "certification_context": None,
                "mdn_alpha": None,
                "wx_support_directions": None,
                "wx_support_values": None,
            }

        torch = __import__("torch")
        context_array = np.asarray(context, dtype=np.float32).reshape(-1)
        context_tensor = torch.tensor(
            context_array,
            dtype=torch.float32,
            device=self.model.device if hasattr(self.model, "device") else "cpu",
        )
        with torch.no_grad():
            alpha, _ = self.model.forward_inference(context_tensor)

        support_directions, support_values = _wx_support_evidence(
            self.weight_store.num_objectives,
            weight_set,
        )

        return {
            "weight_region_type": "MDN_WX",
            "certification_context": tuple(float(v) for v in context_array),
            "mdn_alpha": tuple(float(v) for v in alpha.detach().cpu().numpy().reshape(-1)),
            "wx_support_directions": tuple(
                tuple(float(v) for v in row)
                for row in support_directions
            ),
            "wx_support_values": tuple(float(v) for v in support_values),
        }

    def _compute_admission_margin(
        self,
        delta_r: float,
        delta_n: np.ndarray,
        context: np.ndarray,
        weight_set: Optional[WeightSet],
        *,
        epsilon: float | None = None,
        cvar_confidence: float | None = None,
    ) -> float:
        gate_type = self.config.gate_type.upper()

        if gate_type == "CDS":
            return CDSGate().get_admission_margin(delta_r, delta_n, weight_set=weight_set)
        if gate_type == "PDS":
            gate = PDSGate(epsilon=self.config.pds_epsilon if epsilon is None else float(epsilon))
            if self.config.pds_over_mdn_support:
                _, support = self._mdn_outputs(context)
                return gate.get_admission_margin(delta_r, delta_n, support_values=support)
            return gate.get_admission_margin(
                delta_r,
                delta_n,
                weight_set=weight_set,
            )

        raise ValueError(f"Unknown gate_type: {gate_type}")


def _snapshot_region(weight_set: Optional[WeightSet]) -> Optional[WeightSet]:
    """Copy a W_x region so later observations cannot change it."""
    if weight_set is None or weight_set.is_empty():
        return None
    return WeightSet(vertices=[np.array(v, copy=True) for v in weight_set.vertices])


def _wx_support_evidence(
    num_objectives: int,
    weight_set: Optional[WeightSet],
) -> tuple[np.ndarray, np.ndarray]:
    """Return standard-basis W_x support geometry for SkillLibrary replay."""
    support_directions = make_basis_query_directions(num_objectives)
    if weight_set is None or weight_set.is_empty():
        support_values = simplex_support_values(support_directions)
    else:
        support_values = weight_set.get_support_values(support_directions)
    return support_directions, support_values.astype(np.float32)
