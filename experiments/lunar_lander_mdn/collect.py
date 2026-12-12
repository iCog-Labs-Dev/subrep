"""Collect the MDN's training and validation data: MetaMo's states, weights, and every candidate's outcome.

    python -m experiments.lunar_lander_mdn.collect --settings experiments/lunar_lander_mdn/development_settings.json
        [--splits training,validation] [--workers 6]

For each development split (never the final starts) it builds the episode cache
(every candidate on every start, and every skill on s and s + offset, flown
once; reused when it matches), then runs four motivational regimes over every
sequence of starts with the direct-mapping controller:

  natural            the loop as it is
  varied_goals       initial goals jittered per sequence
  sustained_caution  the noop flies on the first steps whatever is selected
  recovery           fewer forced noop flights, then normal decisions

Forced flights shape MetaMo's feedback only: every row still records SubRep's
own selection, the skill that flew, and `forced`. Writes, under the settings'
`data_dir`, `rows_<split>.json` with the rows and a collection report.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.lunar_lander_adaptive.provenance import git_state  # noqa: E402
from experiments.lunar_lander_mdn import loop  # noqa: E402


def report(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """How much each regime covered: forced steps, Securing, admissions, outcome targets."""
    by_regime: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_regime[row["regime"]].append(row)
    out: Dict[str, Any] = {"rows": len(rows), "regimes": {}}
    for regime, items in sorted(by_regime.items()):
        securing = np.array([r["modulators"]["securing"] for r in items])
        out["regimes"][regime] = {
            "rows": len(items),
            "forced_steps": sum(1 for r in items if r["forced"]),
            "forced_steps_where_subrep_selected_a_skill": sum(
                1 for r in items if r["forced"] and r["selected"] is not None),
            "securing_min": float(securing.min()),
            "securing_mean": float(securing.mean()),
            "securing_max": float(securing.max()),
            "share_securing_above_0_75": float(np.mean(securing > 0.75)),
            "rows_with_an_admitted_skill": sum(1 for r in items if any(c["admitted"] for c in r["candidates"])),
            "flown_results": dict(sorted(Counter(r["result"] for r in items).items())),
        }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--splits", default="training,validation")
    parser.add_argument("--workers", type=int, default=6, help="processes that fly the cache")
    args = parser.parse_args(argv)
    settings = loop.load_settings(args.settings)
    splits = [s for s in args.splits.split(",") if s]
    if any(s not in loop.DEVELOPMENT_SPLITS for s in splits):
        parser.error(f"--splits must be from {loop.DEVELOPMENT_SPLITS}: training data never uses the final starts")

    import json

    names = loop.feature_names(settings)
    out_dir = REPO / settings["data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        start = time.time()
        cache, cache_info = loop.cache_for(settings, split, workers=args.workers)
        print(f"{split}: cache {'reused' if cache_info['reused'] else 'built'} in {time.time() - start:.0f}s", flush=True)
        rows = loop.collect_split(settings, split, cache)
        payload = {
            "split": split,
            "settings": str(args.settings),
            "settings_sha256": loop.settings_digest(args.settings),
            "feature_names": list(names),
            "collected_under": git_state(),
            "cache": cache_info,
            "report": report(rows),
            "rows": rows,
        }
        path = out_dir / f"rows_{split}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        print(f"{split}: {len(rows)} rows -> {path.relative_to(REPO)} ({time.time() - start:.0f}s)", flush=True)
        for regime, summary in payload["report"]["regimes"].items():
            print(f"  {regime:<18} forced {summary['forced_steps']:>4}  securing "
                  f"{summary['securing_min']:.2f}-{summary['securing_max']:.2f}  "
                  f">0.75 {summary['share_securing_above_0_75']:.0%}  {summary['flown_results']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
