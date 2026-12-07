"""What a flown LunarLander episode depends on, and where a run was made.

An episode is fixed by the candidate policies, the PPO pilot's checkpoint, the
rollout code and its constants, the environment wrapper, and the packages and
platform it runs on: flight results differ slightly by platform.
`flight_fingerprint()` records all of them, so an episode cache can be reused
only by a run whose flights would be the same (cache.py).

`git_state()` records the commit and the working tree a run or a cache was
made under. Both degrade to "absent" or "unknown" instead of failing, for
example without the PPO checkpoint (the `ci` candidates do not need it) or
without git.
"""

from __future__ import annotations

import hashlib
import inspect
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]

# Each entry lists the distribution names the package is published under.
PACKAGES = {
    "numpy": ("numpy",),
    "torch": ("torch",),
    "gymnasium": ("gymnasium",),
    "mo-gymnasium": ("mo-gymnasium", "mo_gymnasium"),
    "box2d": ("box2d", "box2d-py", "Box2D"),
}

PILOT_CHECKPOINT = "models/pilot_ppo.pt"

# The code that decides what a flown episode is: the candidate policies, the
# PPO pilot, the rollout and its improvement calculation, the action parsing
# and the environment wrapper.
FLIGHT_SOURCES = (
    "data_collector/collect_candidate_sets.py",
    "env/lunar_lander_candidates.py",
    "pilot/rl_pilot.py",
    "env/lunar_lander_rollout.py",
    "baseline/improvement_calculator.py",
    "env/skill_executor.py",
    "env/lunar_lander_wrapper.py",
)

ABSENT = "absent"
UNKNOWN = "unknown"


def platform_info() -> Dict[str, str]:
    """The interpreter, the operating system and the package versions."""
    info = {"python": platform.python_version(), "os": platform.platform()}
    for name, distributions in PACKAGES.items():
        info[name] = UNKNOWN
        for distribution in distributions:
            try:
                info[name] = metadata.version(distribution)
                break
            except metadata.PackageNotFoundError:
                continue
    return info


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def _sha256_file(path: str) -> str:
    resolved = _resolve(path)
    return hashlib.sha256(resolved.read_bytes()).hexdigest() if resolved.is_file() else ABSENT


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def flight_fingerprint() -> Dict[str, Any]:
    """Everything that shapes a flown episode, hashed where it is code or a model.

    From the demo only the two pieces that fly episodes are hashed
    (`build_candidates` and `LiveEpisodes`), so an edit elsewhere in it, its
    docstring for example, keeps a cache valid.
    """
    import demo.run_lunar_lander_metamo as lunar_demo
    from env import lunar_lander_rollout as rollout

    return {
        "pilot_checkpoint": {"path": PILOT_CHECKPOINT, "sha256": _sha256_file(PILOT_CHECKPOINT)},
        "sources": {path: _sha256_file(path) for path in FLIGHT_SOURCES},
        "demo": {
            "build_candidates": _sha256_text(inspect.getsource(lunar_demo.build_candidates)),
            "LiveEpisodes": _sha256_text(inspect.getsource(lunar_demo.LiveEpisodes)),
        },
        "rollout": {
            "gamma": rollout.DEFAULT_GAMMA,
            "max_steps": rollout.DEFAULT_MAX_STEPS,
            "baseline": rollout.NOOP_BASELINE.skill_id,
        },
        "platform": platform_info(),
    }


def _flatten(value: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def fingerprint_differences(stored: Optional[Dict[str, Any]], current: Dict[str, Any]) -> List[str]:
    """The entries where two fingerprints differ, as dotted names; every entry when none is stored."""
    if not stored:
        return ["no flight fingerprint"]
    a, b = _flatten(stored), _flatten(current)
    return [f"{key} changed" for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)]


def _git(*args: str) -> Optional[str]:
    try:
        result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def git_state() -> Dict[str, Any]:
    """The commit and the working tree's status; "unknown" when git cannot say."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit.strip() if commit else UNKNOWN,
        "git_status": status.splitlines() if status is not None else UNKNOWN,
    }
