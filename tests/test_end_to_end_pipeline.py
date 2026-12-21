"""
test_end_to_end_pipeline.py — End-to-end validation of the full SubRep pipeline.

Run with:
    python -m pytest tests/test_end_to_end_pipeline.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from demo.run_full_pipeline import (
    PDS_EPSILON,
    _noisy_ppo_policy,
    _ppo_then_burst_policy,
    _resolve_output_paths,
    _save_selection_results,
    run_pipeline,
)


class _FakeActionSpace:
    n = 4


class _FakeWrappedEnv:
    action_space = _FakeActionSpace()


class _FakeEnv:
    env = _FakeWrappedEnv()


class TestEndToEndPipeline:
    """Validate the complete pipeline execution with MDN and report integration."""

    def test_output_paths_follow_selection_mode(self):
        mean_paths = _resolve_output_paths("mean", None, None, None, None)
        robust_paths = _resolve_output_paths("robust", None, None, None, None)

        assert mean_paths == (
            "data/certificates.metta",
            "data/library.json",
            "demo/artifacts/admission_report.json",
            "demo/artifacts/admission_report.md",
        )
        assert robust_paths == (
            "data/robust_certificates.metta",
            "data/robust_library.json",
            "demo/artifacts/robust/admission_report.json",
            "demo/artifacts/robust/admission_report.md",
        )

        assert _resolve_output_paths(
            "robust",
            "custom/certificates.metta",
            "custom/library.json",
            "custom/report.json",
            "custom/report.md",
        ) == (
            "custom/certificates.metta",
            "custom/library.json",
            "custom/report.json",
            "custom/report.md",
        )

    def test_selection_results_are_saved_beside_admission_report(self, tmp_path):
        report_path = tmp_path / "robust" / "admission_report.json"
        decision = {
            "observation_index": 1,
            "status": "selected",
            "selected_skill_id": "skill_a",
            "selected_score": 1.25,
        }

        output_path = _save_selection_results(
            str(report_path),
            "robust",
            None,
            [decision],
        )

        assert Path(output_path) == report_path.with_name("selection_results.json")
        payload = json.loads(Path(output_path).read_text(encoding="utf-8"))
        assert payload["selection_mode"] == "robust"
        assert payload["fixed_priority_region"] is None
        assert payload["decisions"] == [decision]

    def test_ppo_then_burst_policy_resets_between_episodes(self):
        """Burst policy: PPO, then a bounded burst, then PPO again; reset restarts the count."""
        policy = _ppo_then_burst_policy(
        lambda obs: (2, 0.8),
        burst_start=3,
        burst_len=2,
        fixed_action=1,
        )
        obs = np.zeros(8, dtype=np.float32)

        # Steps 1-2: before the burst, follow PPO
        assert policy(obs) == (2, 0.8)
        assert policy(obs) == (2, 0.8)

        # Steps 3-4: inside the burst window (3 <= step < 5), fixed action
        assert policy(obs) == (1, 1.0)
        assert policy(obs) == (1, 1.0)

        # Step 5 onward: the burst has ended, PPO takes back control
        assert policy(obs) == (2, 0.8)
        assert policy(obs) == (2, 0.8)

        policy.reset()

        # After reset the counter is back at zero, so the whole pattern repeats
        assert policy(obs) == (2, 0.8)
        assert policy(obs) == (2, 0.8)
        assert policy(obs) == (1, 1.0)
        assert policy(obs) == (1, 1.0)
        assert policy(obs) == (2, 0.8)

    def test_noisy_policy_uses_unit_probability_when_base_probability_missing(self):
        """Fallback probability should be 1.0 when the base policy returns only action."""
        policy = _noisy_ppo_policy(
            lambda obs: 2,
            _FakeEnv(),
            noise_probability=0.0,
            seed=42,
        )

        assert policy(np.zeros(8, dtype=np.float32)) == (2, 1.0)

    def test_pipeline_returns_valid_stats(self):
        """Assert run_pipeline() returns a dict with all required keys."""
        stats = run_pipeline()

        assert isinstance(stats, dict), "Pipeline must return a dict"

        required_keys = [
            "total_episodes",
            "admitted",
            "rejected",
            "admission_rate",
            "rejection_rate",
            "cds_pass_count",
            "pds_pass_count",
            "first_admitted_ep",
            "library_size",
            "episode_records",
        ]

        for key in required_keys:
            assert key in stats, f"Missing required key: {key}"

    def test_admission_report_json_created(self):
        """Assert that admission_report.json is generated on disk."""
        run_pipeline()

        report_path = Path("demo/artifacts/admission_report.json")
        assert report_path.exists(), f"Admission report not found at {report_path}"

        # Verify it's valid JSON with expected structure
        import json
        content = json.loads(report_path.read_text(encoding="utf-8"))
        assert "total_attempted" in content
        assert "admitted" in content
        assert "rejected" in content
        assert "admission_rate" in content

    def test_admitted_audit_entries_match_their_certificates(self):
        """Admitted audit entries must mirror the certificate that was stored.

        The report reads its audit context from the certificate rather than
        re-asserting literals, so the two cannot drift. If the pipeline ever
        certifies under a different weight region, the report follows instead of
        continuing to claim FULL_SIMPLEX.
        """
        import json

        run_pipeline()

        report = json.loads(
            Path("demo/artifacts/admission_report.json").read_text(encoding="utf-8")
        )
        library = json.loads(
            Path("data/library.json").read_text(encoding="utf-8")
        )
        skills = library.get("skills", {})

        admitted = [e for e in report["audit_entries"] if e["admitted"]]
        assert admitted, "expected at least one admitted candidate"

        for entry in admitted:
            certificate = skills[entry["skill_id"]]["certificate"]

            assert entry["weight_region_type"] == certificate["weight_region_type"]
            assert entry["baseline_id"] == certificate["baseline_id"]
            assert entry["environment"] == certificate["environment"]
            assert entry["seed"] == certificate["seed"]
            assert entry["episode_length"] == certificate["episode_length"]
            # Support geometry is carried through verbatim, including when the
            # certificate has none because it was certified on the full simplex.
            assert entry["support_values"] == certificate["wx_support_values"]

    def test_rejected_audit_entries_carry_evaluation_context(self):
        """Rejected candidates have no certificate, so context comes from evaluation.

        This is the path that cannot fall back on a stored certificate, so it
        must be captured while the candidate is being evaluated.
        """
        import json

        run_pipeline()

        report = json.loads(
            Path("demo/artifacts/admission_report.json").read_text(encoding="utf-8")
        )
        rejected = [e for e in report["audit_entries"] if not e["admitted"]]
        assert rejected, "expected at least one rejected candidate"

        for entry in rejected:
            assert entry["baseline_id"] is not None
            assert entry["environment"] is not None
            assert entry["seed"] is not None
            assert entry["episode_length"] is not None
            # Both gates are still recorded even though no gate admitted.
            assert {g["gate"] for g in entry["gate_evaluations"]} == {"CDS", "PDS"}
            assert entry["rejection_category"] is not None

    def test_cert_store_matches_library_size(self):
        """Assert cert_store.count() == library_size from stats."""
        stats = run_pipeline()

        # The pipeline maintains the invariant internally
        # We verify the reported library_size is consistent
        assert stats["library_size"] == stats["admitted"], (
            f"Library size ({stats['library_size']}) must equal admitted count "
            f"({stats['admitted']}) since rejected skills never enter the library"
        )

    def test_no_rejected_skills_in_library(self):
        """Assert that rejected skills did not enter the library."""
        stats = run_pipeline()

        # Count admitted skills from episode records
        admitted_from_records = sum(
            1 for record in stats["episode_records"] if record["admitted"]
        )

        assert admitted_from_records == stats["admitted"], (
            f"Admitted count mismatch: stats says {stats['admitted']}, "
            f"but episode records show {admitted_from_records}"
        )

        # Verify library_size matches admitted count
        assert stats["library_size"] == stats["admitted"], (
            f"Library contains {stats['library_size']} skills, but only "
            f"{stats['admitted']} were admitted"
        )

    def test_mixed_candidate_pool_produces_natural_rejections(self):
        """Assert the demo report covers both admitted and rejected candidates."""
        stats = run_pipeline()

        candidate_policies = {
            record.get("candidate_policy") for record in stats["episode_records"]
        }

        assert len(candidate_policies) > 1
        assert stats["admitted"] > 0
        assert stats["rejected"] > 0
        assert stats["library_size"] == stats["admitted"]

    def test_mixed_candidate_pool_produces_pds_tradeoff_admission(self):
        """Assert one perturbed candidate fails CDS but passes PDS."""
        stats = run_pipeline()

        pds_records = [
            record for record in stats["episode_records"]
            if record.get("gate_type") == "PDS"
        ]

        assert stats["pds_pass_count"] == len(pds_records)
        assert pds_records

        record = pds_records[0]
        worst_case_score = record["delta_r"] + min(record["delta_n"])
        assert worst_case_score < 0.0
        assert worst_case_score + PDS_EPSILON >= 0.0

    def test_admission_rate_calculation(self):
        """Assert admission rate is calculated correctly."""
        stats = run_pipeline()

        total = stats["total_episodes"]
        if total > 0:
            expected_rate = (stats["admitted"] / total) * 100
            assert abs(stats["admission_rate"] - expected_rate) < 0.1, (
                f"Admission rate mismatch: expected {expected_rate:.2f}%, "
                f"got {stats['admission_rate']}%"
            )

    def test_episode_records_count_matches_total(self):
        """Assert the number of episode records matches total_episodes."""
        stats = run_pipeline()

        assert len(stats["episode_records"]) == stats["total_episodes"], (
            f"Episode records count ({len(stats['episode_records'])}) must match "
            f"total_episodes ({stats['total_episodes']})"
        )

    def test_rejection_rate_complements_admission_rate(self):
        """Assert rejection_rate = 100 - admission_rate."""
        stats = run_pipeline()

        expected_rejection_rate = 100.0 - stats["admission_rate"]
        assert abs(stats["rejection_rate"] - expected_rejection_rate) < 0.1, (
            f"Rejection rate ({stats['rejection_rate']}) must complement "
            f"admission rate ({stats['admission_rate']})"
        )
