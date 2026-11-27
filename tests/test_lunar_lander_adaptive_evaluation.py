"""Tests for the LunarLander adaptive evaluation (experiments/lunar_lander_adaptive/).

They use the `ci` candidates, which need no PPO checkpoint, on development
seeds only (5, 6 and their held-out starts 105, 106).
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

import demo.run_lunar_lander_metamo as lunar_demo
from bridge._loader import is_available
from experiments.lunar_lander_adaptive.cache import EpisodeCache, cached_seeds

pytestmark = pytest.mark.skipif(
    not is_available(),
    reason="MetaMo checkout not found (see bridge/_loader.py for search paths)",
)

SEEDS = [5, 6]
OFFSET = 100
BASE = ["--steps", "2", "--seed", "5", "--candidates", "ci", "--epsilon-scale", "on", "--risk", "task"]


@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> EpisodeCache:
    """The ci episodes for seeds 5-6 and their held-out starts, saved and loaded back."""
    evaluation, execution = cached_seeds(SEEDS, OFFSET)
    path = tmp_path_factory.mktemp("cache") / "episodes.json"
    EpisodeCache.build("ci", evaluation, execution).save(path)
    return EpisodeCache.load(path)


def run_main(argv: List[str], json_path: Path) -> Tuple[str, Dict[str, Any]]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert lunar_demo.main([*argv, "--json-out", str(json_path)]) == 0
    printed = "\n".join(line for line in buffer.getvalue().splitlines() if not line.startswith("saved:"))
    return printed, json.loads(json_path.read_text(encoding="utf-8"))


def _no_live_flight(*args: Any, **kwargs: Any):
    raise AssertionError("a cached run flew a live episode")


@pytest.mark.parametrize("offset", [0, OFFSET])
def test_cached_and_live_episodes_give_the_same_run(tmp_path, monkeypatch, cache, offset):
    argv = BASE + (["--execute-seed-offset", str(offset)] if offset else [])
    live = run_main(argv, tmp_path / "live.json")

    monkeypatch.setattr(lunar_demo, "LiveEpisodes", lambda env, candidates: cache)
    monkeypatch.setattr(lunar_demo, "evaluate_candidates", _no_live_flight)
    monkeypatch.setattr(lunar_demo, "execute_candidate", _no_live_flight)
    cached = run_main(argv, tmp_path / "cached.json")

    assert cached[1] == live[1]
    assert cached[0] == live[0]


def test_the_held_out_cache_never_reaches_the_gate(tmp_path, monkeypatch, cache):
    """In held-out mode, only evaluation seeds are ever certified on."""
    asked: List[int] = []
    real_evaluate = cache.evaluate

    def recording_evaluate(seed: int):
        asked.append(seed)
        return real_evaluate(seed)

    monkeypatch.setattr(cache, "evaluate", recording_evaluate)
    monkeypatch.setattr(lunar_demo, "LiveEpisodes", lambda env, candidates: cache)
    _, data = run_main(BASE + ["--execute-seed-offset", str(OFFSET)], tmp_path / "held_out.json")

    assert set(asked) == set(SEEDS)
    assert [s["execution_seed"] for s in data["steps"]] == [s + OFFSET for s in SEEDS]
    for seed in SEEDS:
        with pytest.raises(KeyError, match="not an evaluation seed"):
            real_evaluate(seed + OFFSET)
