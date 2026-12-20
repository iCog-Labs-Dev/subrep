"""Copy the MDN-mode test decisions from the frozen comparison run into lunar_lander_steps.json.

    python integration/metamo_omegaclaw/tests/data/extract_lunar_lander_mdn_steps.py \\
        runs/lunar_lander_mdn/frozen_settings

It keeps the builder's fields of a few held-out steps and replaces the file's
`mdn_arm_records` and `mdn_source`; the direct mapping's records are left as
they are. The steps:

* mdn 300139: the pick was admitted by CVaR alone (the direct mapping abstained there).
* mdn 300000: a PDS pick with skills CVaR alone admitted beside it.
* mdn 300045: an abstention.
* mdn, the first step with a skill PDS admitted over the MDN region whose margin
  over the full simplex is below the negative tolerance.
* mdn_full_simplex, the first step with a CVaR-only admission.
* mdn_selection 300000: the MDN's weights with PDS over the full simplex, no CVaR.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FIXTURES = Path(__file__).with_name("lunar_lander_steps.json")
STEP_FIELDS = (
    "step", "seed", "flight_seed", "signal", "metamo_weights", "pds_tolerance", "modulators",
    "psi", "mdn", "selected",
)
CANDIDATE_FIELDS = (
    "skill_id", "delta_r", "delta_n", "admitted", "task_failure", "admission_route", "gate_verdicts",
)


def _kept(step: dict) -> dict:
    kept = {key: step[key] for key in STEP_FIELDS}
    kept["candidates"] = [{key: c[key] for key in CANDIDATE_FIELDS} for c in step["candidates"]]
    return kept


def _cvar_only(step: dict) -> bool:
    return any(c["admitted"] and c["admission_route"] == "CVAR" for c in step["candidates"])


def _region_only_pds(step: dict) -> bool:
    return any(
        c["admitted"] and c["admission_route"] == "PDS"
        and c["delta_r"] + min(c["delta_n"]) + step["pds_tolerance"] < 0.0
        for c in step["candidates"]
    )


def main(run_dir: str) -> None:
    run = Path(run_dir)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    arms = {arm: json.loads((run / "held_out" / f"{arm}.json").read_text(encoding="utf-8"))
            for arm in ("mdn", "mdn_full_simplex", "mdn_selection")}
    by_seed = {arm: {s["seed"]: s for s in record["steps"]} for arm, record in arms.items()}

    mdn_seeds = [300139, 300000, 300045]
    region = next(s["seed"] for s in arms["mdn"]["steps"] if _region_only_pds(s) and s["seed"] not in mdn_seeds)
    full_simplex = next(s["seed"] for s in arms["mdn_full_simplex"]["steps"] if _cvar_only(s))
    chosen = {"mdn": [*mdn_seeds, region], "mdn_full_simplex": [full_simplex], "mdn_selection": [300000]}

    raw = FIXTURES.read_bytes()
    data = json.loads(raw)
    data["mdn_source"] = {
        "run": run.as_posix(),
        "settings_sha256": info["settings_sha256"],
        "checkpoint_sha256": info["checkpoint_sha256"],
        "cvar_seed": int(info["settings_content"]["torch_seed"]),
        "cvar_samples": int(info["settings_content"]["cvar_samples"]),
        "command": "python integration/metamo_omegaclaw/tests/data/extract_lunar_lander_mdn_steps.py "
                   + run.as_posix(),
    }
    data["mdn_arm_records"] = [
        {"arm": arm, "mode": "held_out", "steps": [_kept(by_seed[arm][seed]) for seed in seeds]}
        for arm, seeds in chosen.items()
    ]
    # The file's own line endings, so the records already in it stay byte for byte.
    newline = "\r\n" if b"\r\n" in raw else "\n"
    FIXTURES.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline=newline)
    print({arm: seeds for arm, seeds in chosen.items()})


if __name__ == "__main__":
    main(sys.argv[1])
