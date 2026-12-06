"""Episode cache for the LunarLander loop: every episode any run can need, flown once.

Evaluation and execution are deterministic: the same policy from the same seed
gives the same episode. So flying every candidate once per evaluation seed
(`evaluate_candidates`) and every policy once per execution seed
(`execute_candidate`) gives every outcome any run of the loop can ask for,
whichever skills it selects. Both are the rollout code's own functions, so a
cached run is the live run, looked up instead of flown.

`EpisodeCache` has the two methods `demo.run_lunar_lander_metamo.run_loop`
reads, `evaluate(seed)` and `execute(skill_id, seed)`, like `LiveEpisodes`.
`evaluate` answers only evaluation seeds, so an outcome flown on a held-out
execution seed can be looked up as a flown result but never reaches the gates
or the selection.

A cache records what its flights depended on (`provenance.flight_fingerprint`)
and where it was built (`built_under`: the commit and the working tree). A run
may reuse a cache only when `mismatches()` is empty: the same candidates and
seeds, and the same fingerprint. Older caches, which carry no fingerprint, can
still be read, for example to analyse the run that made them, but are never
reused.

    cache = EpisodeCache.build("tradeoff", evaluation_seeds, execution_seeds)
    cache.save(path)
    cache = EpisodeCache.load(path)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from env.lunar_lander_rollout import NOOP_BASELINE  # noqa: E402
from env.lunar_lander_wrapper import SubRepEnv  # noqa: E402
from experiments.lunar_lander_adaptive.provenance import (  # noqa: E402
    fingerprint_differences,
    flight_fingerprint,
    git_state,
)
from utils.mdn_contracts import CandidateSkillRecord  # noqa: E402

# Format 2 adds the flight fingerprint and the build provenance. Format 1
# caches are still readable, but never reused.
FORMAT = 2
READABLE_FORMATS = (1, 2)


def _plain(value: Any) -> Any:
    """JSON-ready copy: numpy arrays and scalars become lists and floats."""
    if isinstance(value, np.ndarray):
        return [float(v) for v in value.reshape(-1)]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _restore_info(info: Dict[str, Any]) -> Dict[str, Any]:
    """An episode's info as run_episode returns it: start_obs as float32."""
    out = dict(info)
    out["start_obs"] = np.asarray(out["start_obs"], dtype=np.float32)
    return out


class EpisodeCache:
    """Evaluations per evaluation seed and executions per (skill, seed), flown once."""

    def __init__(self, data: Dict[str, Any]) -> None:
        if data.get("format") not in READABLE_FORMATS:
            raise ValueError(f"unsupported cache format {data.get('format')!r}")
        self.data = data
        self.format: int = data["format"]
        self.kind: str = data["kind"]
        self.evaluation_seeds = frozenset(int(s) for s in data["evaluation_seeds"])
        self.execution_seeds = frozenset(int(s) for s in data["execution_seeds"])
        self.fingerprint: Optional[Dict[str, Any]] = data.get("fingerprint")
        self.built_under: Optional[Dict[str, Any]] = data.get("built_under")

    def mismatches(
        self, kind: str, evaluation_seeds: Iterable[int], execution_seeds: Iterable[int]
    ) -> List[str]:
        """Why this cache cannot stand in for flying these episodes now; empty when it can."""
        reasons: List[str] = []
        if self.format != FORMAT:
            reasons.append(f"cache format {self.format} records no flight fingerprint")
        if self.kind != kind:
            reasons.append(f"candidate set {self.kind!r}, not {kind!r}")
        if self.evaluation_seeds != {int(s) for s in evaluation_seeds}:
            reasons.append("different evaluation seeds")
        if self.execution_seeds != {int(s) for s in execution_seeds}:
            reasons.append("different execution seeds")
        if self.format == FORMAT:
            reasons += fingerprint_differences(self.fingerprint, flight_fingerprint())
        return reasons

    # --- building and storing -------------------------------------------------

    @classmethod
    def build(
        cls,
        kind: str,
        evaluation_seeds: Iterable[int],
        execution_seeds: Iterable[int] = (),
    ) -> "EpisodeCache":
        """Fly everything once: each evaluation seed's candidates, and each policy on every seed.

        Execution covers the evaluation seeds too (same-seed replay) and the
        given execution seeds (held-out execution).
        """
        evaluation = sorted({int(s) for s in evaluation_seeds})
        execution = sorted({int(s) for s in execution_seeds})
        if not evaluation:
            raise ValueError("at least one evaluation seed is needed")
        # Taken before flying, so they describe the code and the tree the flights come from.
        fingerprint = flight_fingerprint()
        built_under = git_state()
        env = SubRepEnv(seed=evaluation[0])
        try:
            candidates = lunar_demo.build_candidates(env, kind)
            live = lunar_demo.LiveEpisodes(env, candidates)
            skill_ids = [c.skill_id for c in candidates]
            if NOOP_BASELINE.skill_id not in skill_ids:
                skill_ids.append(NOOP_BASELINE.skill_id)
            evaluations = {}
            for seed in evaluation:
                baseline_stats, records = live.evaluate(seed)
                evaluations[str(seed)] = {
                    "baseline_stats": _plain(baseline_stats),
                    "records": [_plain(_record_dict(r)) for r in records],
                }
            executions: Dict[str, Dict[str, Any]] = {}
            for seed in sorted(set(evaluation) | set(execution)):
                for skill_id in skill_ids:
                    delta_r, delta_n, info = live.execute(skill_id, seed)
                    executions.setdefault(str(seed), {})[skill_id] = {
                        "delta_r": float(delta_r),
                        "delta_n": _plain(np.asarray(delta_n, dtype=np.float64)),
                        "info": _plain(info),
                    }
        finally:
            env.close()
        return cls({
            "format": FORMAT,
            "kind": kind,
            "candidate_ids": [c.skill_id for c in candidates],
            "fingerprint": fingerprint,
            "built_under": built_under,
            "evaluation_seeds": evaluation,
            "execution_seeds": execution,
            "evaluations": evaluations,
            "executions": executions,
        })

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EpisodeCache":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    # --- the two methods run_loop reads ------------------------------------------

    def evaluate(self, seed: int) -> Tuple[Dict[str, Any], List[CandidateSkillRecord]]:
        """The candidates scored on `seed`, exactly as `evaluate_candidates` returned them.

        Refuses any seed that is not an evaluation seed, so a held-out
        execution outcome can never be certified or selected on.
        """
        if int(seed) not in self.evaluation_seeds:
            raise KeyError(f"seed {seed} is not an evaluation seed of this cache")
        entry = self.data["evaluations"][str(int(seed))]
        stats = dict(entry["baseline_stats"])
        stats["baseline_motives"] = np.asarray(stats["baseline_motives"], dtype=np.float32)
        stats["info"] = _restore_info(stats["info"])
        records = [
            CandidateSkillRecord(**{**r, "delta_n": tuple(r["delta_n"])}) for r in entry["records"]
        ]
        return stats, records

    def execute(self, skill_id: str, seed: int) -> Tuple[float, np.ndarray, Dict[str, Any]]:
        """`skill_id` flown from `seed`, exactly as `execute_candidate` returned it."""
        try:
            entry = self.data["executions"][str(int(seed))][skill_id]
        except KeyError:
            raise KeyError(f"no execution of {skill_id!r} from seed {seed} in this cache") from None
        return (
            float(entry["delta_r"]),
            np.asarray(entry["delta_n"], dtype=np.float64),
            _restore_info(entry["info"]),
        )


def _record_dict(record: CandidateSkillRecord) -> Dict[str, Any]:
    """The fields that rebuild an identical `CandidateSkillRecord`."""
    return {
        "skill_id": record.skill_id,
        "delta_r": float(record.delta_r),
        "delta_n": [float(v) for v in record.delta_n],
        "is_certified": bool(record.is_certified),
        "gate_type": record.gate_type,
        "baseline_id": record.baseline_id,
        "metadata": dict(record.metadata),
        "admission_margin": record.admission_margin,
        "epsilon": record.epsilon,
    }


def cached_seeds(evaluation_seeds: Sequence[int], offset: int) -> Tuple[List[int], List[int]]:
    """The evaluation seeds and the held-out execution seeds (each + `offset`)."""
    evaluation = [int(s) for s in evaluation_seeds]
    return evaluation, ([s + offset for s in evaluation] if offset else [])
