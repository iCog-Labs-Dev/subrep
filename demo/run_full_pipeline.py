"""
run_full_pipeline.py — End-to-end SubRep pipeline demonstration.

Runs a small mixed set of candidate policies in MO-LunarLander, certifying each
candidate via CDS/PDS gates and storing admitted certificates in MeTTa +
SkillLibrary.

Usage:
    python -m demo.run_full_pipeline
    python -m demo.run_full_pipeline --selection-mode robust [--priority-region LO:HI]
"""
from __future__ import annotations

import argparse
import json
import os
import torch
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from env.lunar_lander_wrapper import SubRepEnv
from env.skill_executor import SkillExecutor
from baseline.idle_policy import IdlePolicy
from baseline.improvement_calculator import ImprovementCalculator
from certification.cds_test import CDSGate
from certification.pds_test import PDSGate
from certification.certificate_schema import Certificate
from certification.metta_storage import CertificateStore
from library.skill_library import SkillLibrary, support_values_feasible
from library.skill_selector import SkillSelector
from generator.skill_generator import SkillGenerator
from utils.admission_report import (
    AdmissionRecord,
    AdmissionReport,
    RejectionCategory,
    evaluate_gates,
)
from utils.mdn_stub import load_mdn_or_stub, StubMDN
from generator.mdn_runtime_selector import MDNRuntimeSelector
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_selection import PriorityRegion, alpha_to_mean_weights
from data_collector.collect_candidate_sets import CandidatePolicy, build_default_candidate_policies

# ── Configuration ─────────────────────────────────────────────────────────────
NUM_EPISODES        = 9
BASELINE_EPISODES   = 20
GAMMA               = 0.99
MAX_STEPS: int | None = None
SEED                = 42
PDS_EPSILON         = 5.0
CERT_FILE           = "data/certificates.metta"
LIBRARY_FILE        = "data/library.json"
ROBUST_CERT_FILE    = "data/robust_certificates.metta"
ROBUST_LIBRARY_FILE = "data/robust_library.json"
ENV_NAME            = "MO-LunarLander-v3"
VERSION             = "0.1.0"
# Single source for the baseline label: the certificate records it, and the
# audit report falls back to it for candidates that never get a certificate.
BASELINE_ID         = "idle_policy_v1"
MDN_CHECKPOINT_PATH = "models/mdn_policy_best.pth"  # Will fallback to stub if not found
REPORT_JSON_PATH    = "demo/artifacts/admission_report.json"
REPORT_MD_PATH      = "demo/artifacts/admission_report.md"
ROBUST_REPORT_JSON_PATH = "demo/artifacts/robust/admission_report.json"
ROBUST_REPORT_MD_PATH   = "demo/artifacts/robust/admission_report.md"
# ──────────────────────────────────────────────────────────────────────────────


def _parse_policy_output(action_output) -> tuple[int, float | None]:
    """Return action/probability from policy callables used in the demo."""
    if isinstance(action_output, tuple):
        action, probability = action_output
        return int(action), float(probability) if probability is not None else None
    return int(action_output), None


def _ppo_then_burst_policy(
    base_policy,
    *,
    burst_start: int,
    burst_len: int,
    fixed_action: int,
):
    """Follow PPO, fire a fixed action for a bounded burst, then hand control back to PPO."""
    burst_end = burst_start + burst_len

    class PPOThenBurstPolicy:
        def __init__(self) -> None:
            self.steps = 0

        def reset(self) -> None:
            self.steps = 0

        def __call__(self, obs: np.ndarray) -> tuple[int, float]:
            self.steps += 1
            if burst_start <= self.steps < burst_end:
                return int(fixed_action), 1.0
            action, probability = _parse_policy_output(base_policy(obs))
            return action, probability if probability is not None else 1.0

    return PPOThenBurstPolicy()


def _noisy_ppo_policy(
    base_policy,
    env: SubRepEnv,
    *,
    noise_probability: float,
    seed: int,
):
    """Mostly follow PPO, but occasionally choose a non-PPO action."""
    rng = np.random.default_rng(seed)
    action_count = int(env.env.action_space.n)

    def policy_fn(obs: np.ndarray) -> tuple[int, float]:
        base_action, base_probability = _parse_policy_output(base_policy(obs))
        if rng.random() < noise_probability:
            alternatives = [action for action in range(action_count) if action != base_action]
            return int(rng.choice(alternatives)), noise_probability / float(len(alternatives))
        return base_action, base_probability if base_probability is not None else 1.0

    return policy_fn


def _build_demo_candidate_policies(env: SubRepEnv) -> tuple[CandidatePolicy, ...]:
    """Build the demo candidate pool with safe, unsafe, and near-boundary policies."""
    default_policies = build_default_candidate_policies(env)
    ppo_deterministic = default_policies[0]
    ppo_stochastic = default_policies[1]
    fixed_and_random = default_policies[2:]

    return (
        ppo_deterministic,
        CandidatePolicy(
            "ppo_then_burst_policy",
            _ppo_then_burst_policy(
                ppo_deterministic.policy_fn,
                burst_start=160,
                burst_len=50,
                fixed_action=3,
            ),
        ),
        ppo_stochastic,
        CandidatePolicy(
            "ppo_noisy_actions",
            _noisy_ppo_policy(
                ppo_deterministic.policy_fn,
                env,
                noise_probability=0.30,
                seed=SEED + 301,
            ),
        ),
        *fixed_and_random,
    )


def _make_certificate(
    skill_id: str,
    delta_r: float,
    delta_n: np.ndarray,
    margin: float,
    episode_length: int,
    gate_type: str = "CDS",
    epsilon: float =0.0,
) -> Certificate:
    """Build a fully-validated Certificate from computed improvements."""
    return Certificate(
        skill_id=skill_id,
        gate_type=gate_type,
        delta_r=float(delta_r),
        delta_n=tuple(float(v) for v in delta_n),
        admission_margin=float(margin),
        epsilon=epsilon,
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed=SEED,
        gamma=GAMMA,
        baseline_id=BASELINE_ID,
        environment=ENV_NAME,
        episode_length=episode_length,
        version=VERSION,
        weight_region_type="FULL_SIMPLEX",
        certification_context=None,
        mdn_alpha=None,
        wx_support_directions=None,
        wx_support_values=None,
    )


def _resolve_output_paths(
    selection_mode: str,
    cert_file: str | None,
    library_file: str | None,
    report_json_path: str | None,
    report_md_path: str | None,
) -> tuple[str, str, str, str]:
    """Resolve mode-specific output paths and explicit overrides."""
    if selection_mode == "robust":
        return (
            cert_file or ROBUST_CERT_FILE,
            library_file or ROBUST_LIBRARY_FILE,
            report_json_path or ROBUST_REPORT_JSON_PATH,
            report_md_path or ROBUST_REPORT_MD_PATH,
        )
    return (
        cert_file or CERT_FILE,
        library_file or LIBRARY_FILE,
        report_json_path or REPORT_JSON_PATH,
        report_md_path or REPORT_MD_PATH,
    )


def _save_selection_results(
    report_json_path: str,
    selection_mode: str,
    priority_region: PriorityRegion | None,
    decisions: list[dict],
) -> str:
    """Save selection decisions beside the mode-specific admission report."""
    output_path = Path(report_json_path).with_name("selection_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection_mode": selection_mode,
        "fixed_priority_region": (
            list(priority_region.support_values) if priority_region is not None else None
        ),
        "decisions": decisions,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(output_path)


def run_pipeline(
    selection_mode: str = "mean",
    priority_region: PriorityRegion | None = None,
    cert_file: str | None = None,
    library_file: str | None = None,
    report_json_path: str | None = None,
    report_md_path: str | None = None,
) -> dict:
    """Run the full 10-episode certification pipeline and return statistics.

    ``selection_mode`` ("mean" by default, or "robust") and ``priority_region``
    only affect the Phase 5 MDN selection demo.
    """
    cert_file, library_file, report_json_path, report_md_path = _resolve_output_paths(
        selection_mode,
        cert_file,
        library_file,
        report_json_path,
        report_md_path,
    )
    print("=" * 60)
    print("  SubRep End-to-End Pipeline Demo")
    print("=" * 60)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # ── 1. Environment + Baseline ──────────────────────────────────────────────
    print("\n[Init] Setting up environment and computing baseline...")
    env = SubRepEnv(seed=SEED)
    env.env.action_space.seed(SEED)
    idle = IdlePolicy(env=env, idle_action=0, gamma=GAMMA)
    baseline_stats = idle.run_baseline_episodes(
        num_episodes=BASELINE_EPISODES, seed=SEED
    )
    print(
        f"[Init] Baseline computed over {BASELINE_EPISODES} episodes | "
        f"mean payoff={baseline_stats['baseline_payoff']:.4f}"
    )

    calculator = ImprovementCalculator(baseline_stats)
    gate = CDSGate()
    pds_gate = PDSGate(epsilon=PDS_EPSILON)  # Bounded trade-off budget on rollout-return scale

    # ── 1.5 Load Skill Generator (Pre-Filter) ─────────────────────────────────
    generator_available = False
    model = None
    try:
        print("[Init] Loading trained SkillGenerator from models/generator.pt...")
        model = SkillGenerator(input_dim=8, hidden_dim=64, motive_dim=2)
        model.load("models/generator.pt")
        model.eval()  # Set to inference mode
        generator_available = True
        print("[Init] SkillGenerator loaded successfully")
    except FileNotFoundError:
        print("[Init] Warning: models/generator.pt not found. Using random search fallback.")
        print("[Init] Train generator with: python -m generator.train_generator")


    # ── 2. Stores ──────────────────────────────────────────────────────────────
    print("[Init] Initializing CertificateStore (MeTTa) and SkillLibrary...")
    cert_store = CertificateStore()
    library = SkillLibrary(cert_store=cert_store, save_path=library_file)
    selector = SkillSelector(library=library, seed=SEED)

    # ── 3. Candidate Loop ─────────────────────────────────────────────────────
    candidate_policies = _build_demo_candidate_policies(env)
    candidate_names = ", ".join(candidate.skill_id for candidate in candidate_policies)
    print(f"[Init] Candidate policy pool: {candidate_names}")

    print(f"\n[Loop] Running {NUM_EPISODES} candidate attempts...\n")
    print(
        f"{'Ep':>4}  {'Candidate':>24}  {'Search':>6}  {'Payoff':>9}  {'Δr':>8}  {'min(Δn)':>8}  "
        f"{'CDS':>3}  {'PDS':>3}  {'Result':>10}  {'Lib':>4}"
    )
    print("-" * 98)

    admitted = 0
    rejected = 0
    first_admitted_ep = None
    cds_pass_count = 0
    pds_pass_count = 0

    # Per-episode records for the upcoming admission report
    episode_records: list[dict] = []

    # Initialize admission report collector
    report = AdmissionReport()

    for ep in range(1, NUM_EPISODES + 1):
        candidate = candidate_policies[(ep - 1) % len(candidate_policies)]
        candidate_name = candidate.skill_id
        skill_id = f"skill_{ep:03d}_{candidate_name}"
        if hasattr(candidate.policy_fn, "reset"):
            candidate.policy_fn.reset()

        # SELECT — pick a skill or search for a good starting state
        searches = 0
        max_search = 500
        found_promising_state = False
        obs = None
        use_generator_prefilter = (
            generator_available
            and model is not None
            and candidate_name in {"ppo_deterministic", "ppo_stochastic"}
        )

        if use_generator_prefilter:
            while not found_promising_state and searches < max_search:
                searches += 1
                obs, _ = env.reset()

                # Predict outcome using the SkillGenerator
                with torch.no_grad():
                    pred_payoff, pred_motives = model(torch.tensor(obs, dtype=torch.float32))
                    pred_dr, pred_dn = calculator.compute_improvements(
                        pred_payoff.item(), pred_motives.numpy()
                    )
                    # Does the model THINK it will pass either gate?
                    if gate.admit(pred_dr, pred_dn) or pds_gate.admit(pred_dr, pred_dn):
                        found_promising_state = True
        else:
            searches = 1
            # Non-prefiltered candidates use deterministic context seeds so the
            # admission report can be reproduced exactly.
            obs, _ = env.reset(seed=SEED + 1000 + ep)
            found_promising_state = True

        # EXECUTE — run one episode
        executor = SkillExecutor(
            env=env,
            policy_fn=candidate.policy_fn,
            gamma=GAMMA,
            max_steps=MAX_STEPS,
        )
        payoff, motives, terminated = executor.run_episode(initial_obs=obs)
        episode_length = int(executor.last_run_info.get("steps", 0))

        # CERTIFY — compute improvements and run CDS/PDS gates
        delta_r, delta_n = calculator.compute_improvements(payoff, motives)
        admitted_cds = gate.admit(delta_r, delta_n)
        admitted_pds = pds_gate.admit(delta_r, delta_n)

        admitted_flag = admitted_cds or admitted_pds
        active_gate = "CDS" if admitted_cds else "PDS"
        margin = gate.get_admission_margin(delta_r, delta_n) if admitted_cds else pds_gate.get_admission_margin(delta_r, delta_n)

        # Record both gate inequalities with their exact numeric sides, for
        # admitted and rejected candidates alike. `gate_type` below still names
        # only the admitting gate, so this is what preserves "which gates were
        # evaluated and how each fared" in the audit.
        gate_evaluations = evaluate_gates(
            delta_r=float(delta_r),
            delta_n=delta_n,
            epsilon=PDS_EPSILON,
        )

        # Determine human-readable failure reason for rejected skills
        failure_reason: str | None = None
        rejection_category: str | None = None
        if not admitted_flag:
            worst_case_score = delta_r + float(np.min(delta_n))
            rejection_category = RejectionCategory.GATE_FAILED
            failure_reason = (
                f"delta_r + min(delta_n) below CDS/PDS thresholds "
                f"(score={worst_case_score:.4f}, PDS threshold={-PDS_EPSILON:.4f})"
            )

        # Defined before the branch so the rejected path can test it safely.
        cert: Certificate | None = None

        if admitted_flag:
            # STORE — save to cert_store (MeTTa) then to library
            cert = _make_certificate(
                skill_id=skill_id,
                delta_r=delta_r,
                delta_n=delta_n,
                margin=margin,
                episode_length=int(episode_length),
                gate_type=active_gate,
                epsilon=PDS_EPSILON if active_gate == "PDS" else 0.0,
            )
            store_added = cert_store.add(cert)
            lib_added = False
            if store_added:
                lib_added = library.add_skill(
                    skill_id,
                    cert,
                    candidate.policy_fn,
                    # Raw rollout returns, kept for optional robust selection.
                    estimated_payoff=float(payoff),
                    estimated_motives=tuple(float(v) for v in motives),
                )

                if not lib_added:
                    # ROLLBACK: library rejected — remove from cert_store to stay in sync
                    cert_store.remove_skill(skill_id)
                    failure_reason = "library.add_skill() rejected after math re-verification"
                    rejection_category = RejectionCategory.LIBRARY_REVERIFICATION_FAILED
                    admitted_flag = False
                    rejected += 1
                    result_str = "REJECTED ❌"
                else:
                    # Successfully admitted to both stores
                    if admitted_cds:
                        cds_pass_count += 1
                    else:
                        pds_pass_count += 1
                    admitted += 1
                    if first_admitted_ep is None:
                        first_admitted_ep = ep
                    result_str = "ADMITTED ✅"
            else:
                # Duplicate skill_id — treat as rejected
                failure_reason = "duplicate skill_id already in cert_store"
                rejection_category = RejectionCategory.DUPLICATE_SKILL_ID
                admitted_flag = False
                rejected += 1
                result_str = "REJECTED ❌"
        else:
            rejected += 1
            result_str = "REJECTED ❌"

        # Audit context. An admitted skill has a stored certificate, so read the
        # context from it rather than re-asserting literals here -- the
        # certificate is the record of what was actually certified, and reading
        # it means the report cannot drift from it. A rejected skill has no
        # certificate (or had it rolled back), so its context has to come from
        # the evaluation itself.
        if admitted_flag and cert is not None:
            audit_region = cert.weight_region_type
            audit_support = cert.wx_support_values
            audit_baseline = cert.baseline_id
            audit_environment = cert.environment
            audit_seed = cert.seed
            audit_length = cert.episode_length
        else:
            audit_region = "FULL_SIMPLEX"
            audit_support = None
            audit_baseline = BASELINE_ID
            audit_environment = ENV_NAME
            audit_seed = SEED
            audit_length = int(episode_length)

        audit_support_feasible = (
            support_values_feasible(audit_support) if audit_support is not None else None
        )

        # Record episode data for admission report
        episode_record_dict = {
            "skill_id": skill_id,
            "candidate_policy": candidate_name,
            "admitted": admitted_flag,
            "gate_type": active_gate if admitted_flag else None,
            "delta_r": float(delta_r),
            # Full vector, not the first two components: a truncated motive
            # vector is neither correct nor inspectable beyond two objectives.
            "delta_n": tuple(float(v) for v in delta_n),
            "margin": float(margin),
            "epsilon": PDS_EPSILON if active_gate == "PDS" else 0.0,
            "failure_reason": failure_reason,
            "weight_region_type": audit_region,
            "support_values": audit_support,
            "support_feasible": audit_support_feasible,
            "gate_evaluations": gate_evaluations,
            "rejection_category": rejection_category,
            "baseline_id": audit_baseline,
            "environment": audit_environment,
            "seed": audit_seed,
            "episode_length": audit_length,
        }
        episode_records.append(episode_record_dict)
        report.add_from_dict(episode_record_dict)

        print(
            f"{ep:>4}  {candidate_name:>24}  {searches:>6d}  {payoff:>9.3f}  "
            f"{delta_r:>8.3f}  {float(np.min(delta_n)):>8.3f}"
            f"  {'Y' if admitted_cds else 'N':>3}  {'Y' if admitted_pds else 'N':>3}"
            f"  {result_str:>12}  {library.count():>4}"
        )

        # Invariant assertion: cert_store and library must always be in sync
        assert cert_store.count() == library.count(), (
            f"Ep {ep}: SYNC ERROR — cert_store.count()={cert_store.count()} != "
            f"library.count()={library.count()}"
        )

    # ── 4. Persistence ─────────────────────────────────────────────────────────
    print("\n[Save] Persisting pipeline state to disk...")
    os.makedirs("data", exist_ok=True)
    cert_store.save_to_file(cert_file)
    library.save(library_file)
    print(f"[Save] certificates → {cert_file}")
    print(f"[Save] library      → {library_file}")

    # ── 4.5. Generate Admission Report ─────────────────────────────────────────
    print("\n[Report] Generating admission report...")
    os.makedirs("demo/artifacts", exist_ok=True)
    
    # Track MDN metadata before saving report
    if library.count() > 0:
        print("[Report] Collecting MDN metadata...")
        # Load MDN to get metadata (or use stub)
        mdn_for_metadata = load_mdn_or_stub(
            checkpoint_path=MDN_CHECKPOINT_PATH,
            input_dim=8,
            num_objectives=2,
        )
        
        # Determine MDN source
        if isinstance(mdn_for_metadata, StubMDN):
            mdn_source = "stub"
        else:
            mdn_source = "trained_checkpoint"
        
        # Run inference to get alpha and support values
        with torch.no_grad():
            dummy_obs = torch.tensor([0.0] * 8, dtype=torch.float32)
            alpha, support = mdn_for_metadata.forward_inference(dummy_obs)
            alpha_list = alpha.tolist()
            support_list = support.tolist()
            weights = alpha_to_mean_weights(alpha).tolist()
            
            # Check support geometry feasibility. The W_x conditions come from
            # the shared library helper so there is one definition of
            # feasibility; the alpha positivity check is additional and must be
            # kept -- the helper only covers support values.
            support_geometry_feasible = bool(
                torch.all(alpha > 0).item()
                and support_values_feasible(
                    support.detach().cpu().numpy().reshape(-1)
                )
            )

        report.set_mdn_metadata(
            source=mdn_source,
            checkpoint_path=MDN_CHECKPOINT_PATH,
            alpha_values=alpha_list,
            derived_weights=weights,
            support_values=support_list,
            support_geometry_feasible=support_geometry_feasible,
            infeasible_support_events=library.infeasible_support_events,
        )
        print(f"[Report] MDN source: {mdn_source}")
    
    report.save_json(report_json_path)
    report.save_markdown(report_md_path)
    print(f"[Report] JSON report → {report_json_path}")
    print(f"[Report] MD report   → {report_md_path}")

    # ── 5. Phase 5 — MDN Selection Demo ────────────────────────────────────────
    selection_decisions = []
    if library.count() > 0:
        print("\n" + "=" * 60)
        print("  Phase 5 — MDN-Based Skill Selection Demo")
        print("=" * 60)
        print("\n[MDN] Loading MDN (or stub if checkpoint unavailable)...")
        
        # Load trained MDN or fallback to stub
        mdn_model = load_mdn_or_stub(
            checkpoint_path=MDN_CHECKPOINT_PATH,
            input_dim=8,
            num_objectives=2,
        )
        
        # Create MDN runtime selector
        mdn_selector = MDNRuntimeSelector(mdn_model)
        
        print(f"[MDN] Using SkillLibrary with {library.count()} certified skills")
        print(f"[MDN] Running selection through library.query_admissible()...\n")
        
        # Run MDN selection on 3 different observations
        eval_observations = [
            np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32),
            np.array([-0.1, 0.5, -0.2, 0.3, 0.1, -0.3, 0.4, 0.2], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        ]
        
        for idx, obs in enumerate(eval_observations, 1):
            try:
                result = mdn_selector.select_from_library(
                    obs, library, selection_mode=selection_mode, priority_region=priority_region
                )
                decision = {
                    "observation_index": idx,
                    "observation": [float(value) for value in obs],
                    "status": "selected",
                    **result.to_log_dict(),
                    "alpha": [float(value) for value in result.alpha],
                    "support_values": [float(value) for value in result.support_values],
                }
                selection_decisions.append(decision)
                print(f"  Obs {idx}: Selected skill '{result.selected_skill_id}' "
                      f"(score={result.selected_score:.4f}, "
                      f"alpha=[{result.alpha[0]:.2f}, {result.alpha[1]:.2f}])")
                if selection_mode != "mean" or priority_region is not None:
                    log = result.to_log_dict()
                    print(f"          mode={log['selection_mode']} region={log['priority_region']} "
                          f"scores={ {k: round(v, 4) for k, v in log['scores'].items()} }")
            except Exception as e:
                selection_decisions.append(
                    {
                        "observation_index": idx,
                        "observation": [float(value) for value in obs],
                        "status": "failed",
                        "error": str(e),
                    }
                )
                print(f"  Obs {idx}: Selection failed - {e}")
        
        print("\n[MDN] Selection demo complete")
    else:
        print("\n[MDN] Skipping MDN selection demo (library is empty)")

    selection_results_path = _save_selection_results(
        report_json_path,
        selection_mode,
        priority_region,
        selection_decisions,
    )
    print(f"[Report] Selection results → {selection_results_path}")

    # ── 5. Summary ─────────────────────────────────────────────────────────────
    total = admitted + rejected
    admission_rate = (admitted / total * 100) if total > 0 else 0.0
    rejection_rate = 100.0 - admission_rate

    print("\n" + "=" * 60)
    print("  Pipeline Summary")
    print("=" * 60)
    print(f"  Total Episodes    : {total}")
    print(f"  Admitted          : {admitted} ({admission_rate:.1f}%)")
    print(f"  Rejected          : {rejected} ({rejection_rate:.1f}%)")
    print(f"  CDS Admissions    : {cds_pass_count}")
    print(f"  PDS Admissions    : {pds_pass_count}")
    print(f"  Library Size      : {library.count()}")
    if first_admitted_ep:
        print(f"  First Admission   : Episode {first_admitted_ep}")
    print(f"  Safety Guarantee  : Zero rejected skills entered the library ✅")
    print("=" * 60 + "\n")

    return {
        "total_episodes": total,
        "admitted": admitted,
        "rejected": rejected,
        "admission_rate": admission_rate,
        "rejection_rate": rejection_rate,
        "cds_pass_count": cds_pass_count,
        "pds_pass_count": pds_pass_count,
        "first_admitted_ep": first_admitted_ep,
        "library_size": library.count(),
        "episode_records": episode_records,
    }


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the end-to-end SubRep pipeline demo.")
    parser.add_argument(
        "--selection-mode",
        choices=("mean", "robust"),
        default="mean",
        help="skill-selection rule for the Phase 5 demo (default: mean)",
    )
    parser.add_argument(
        "--priority-region",
        metavar="LO:HI",
        help="fixed range of the weight on objective 0 (safety); default: the MDN's own region",
    )
    parser.add_argument("--cert-file", default=None, help="certificate output path")
    parser.add_argument("--library-file", default=None, help="library output path")
    parser.add_argument("--report-json", default=None, help="JSON report output path")
    parser.add_argument("--report-md", default=None, help="Markdown report output path")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = _parse_args(argv)
    region = None
    if args.priority_region:
        low, _, high = args.priority_region.partition(":")
        region = PriorityRegion.from_weight_interval(float(low), float(high))
    return run_pipeline(
        selection_mode=args.selection_mode,
        priority_region=region,
        cert_file=args.cert_file,
        library_file=args.library_file,
        report_json_path=args.report_json,
        report_md_path=args.report_md,
    )


if __name__ == "__main__":
    main()
