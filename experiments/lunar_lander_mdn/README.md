# MetaMo-conditioned MDN on MO-LunarLander

Trains a Motive Decomposition Network on MetaMo's state, and compares the
direct MetaMo mapping with the MDN mode, which is now the LunarLander demo's default
(`bridge/mdn_controller.py`). The design is in `docs/mdn_metamo_conditioning.md`.

| File | Role |
|---|---|
| `development_settings.json` | Seeds, regimes, training grid, selection rule, coverage thresholds, arms. Development starts only; never frozen |
| `frozen_settings.json` | The same settings, with the final starts as the comparison split and the checkpoint fixed by its SHA-256; committed before the final starts are run |
| `loop.py` | Settings checks, episode caches (built in parallel worker processes), the sequence runner shared by everything below |
| `collect.py` | Training and validation data: four motivational regimes over every sequence of starts |
| `targets.py` | The training targets: MetaMo's weight, adjusted by the weights whose picks held up on unseen starts |
| `train.py` | Trains every (λ, κ), applies the selection rule on the validation sequences, writes the checkpoint |
| `examples.py` | Controlled examples: the Securing and Self-goal sweeps, and five crashes then five landings |
| `run_comparison.py` | The arms over independent sequences, both modes |
| `analyse.py` | Per-sequence comparisons, admissions by gate, coverage, the controlled examples |

## Seeds

| Use | Decision starts | Unseen starts (+10000) |
|---|---|---|
| Training | 100000–100399 | 110000–110399 |
| Validation (λ, κ, early stop, development comparison) | 200000–200099 | 210000–210099 |
| Final comparison (refused unless the settings are frozen) | 300000–300299 | 310000–310299 |

None was used by any earlier run. Splits are by start, never by row, and
`load_settings` refuses settings whose starts, or held-out starts, overlap.

## Reproduce

In WSL, with the venv active and `SUBREP_METAMO_PATH` unset:

```bash
# 1. data: builds data/lunar_lander_mdn/caches/{training,validation}.json (about 35 minutes
#    on 6 worker processes; reused afterwards) and data/lunar_lander_mdn/rows_{split}.json
python -m experiments.lunar_lander_mdn.collect --settings experiments/lunar_lander_mdn/development_settings.json

# 2. the checkpoint: trains the (λ, κ) grid, chooses by the settings' rule,
#    writes models/lunar_metamo_mdn.pth and runs/lunar_lander_mdn/training_report.json
python -m experiments.lunar_lander_mdn.train --settings experiments/lunar_lander_mdn/development_settings.json

# 3. a development comparison on the validation starts
python -m experiments.lunar_lander_mdn.run_comparison \
    --settings experiments/lunar_lander_mdn/development_settings.json --allow-unfrozen
python -m experiments.lunar_lander_mdn.analyse runs/lunar_lander_mdn/development_settings --examples \
    > runs/lunar_lander_mdn/development_settings/summary.md
```

Collection, training and the development comparison read only the training and
validation starts. The final comparison runs from `frozen_settings.json`, which
differs from the development settings only in its purpose, its comparison split
(`final`) and the checkpoint's SHA-256. `run_comparison.py` refuses the final
starts unless that file is committed and unchanged, and refuses a checkpoint
whose hash differs:

```bash
python -m experiments.lunar_lander_mdn.run_comparison --settings experiments/lunar_lander_mdn/frozen_settings.json
python -m experiments.lunar_lander_mdn.analyse runs/lunar_lander_mdn/frozen_settings --examples \
    > runs/lunar_lander_mdn/frozen_settings/summary.md
```

The verdicts are on landed rate and mean flown fuel per sequence. The report
also shows, descriptively, the fuel difference on the starts where both arms
landed, because a crash ends a flight early and spends less fuel. The results
of the frozen run are in `docs/lunar_lander_mdn_comparison.md`.

## What a step records

Each step of a sequence (`loop.run_sequence`) records:
- ψ, read before the decision;
- MetaMo's weights, ε, α and modulators;
- the MDN's prediction, and whether it was refused;
- every candidate's verdict, with its gate verdicts when recorded and its
  measured outcome on the unseen start;
- what SubRep selected, and what flew;
- the feedback MetaMo appraised.

In collection, `forced` marks the steps where the noop flew whatever SubRep
selected (the sustained-caution and recovery regimes). The comparison runner
never forces a flight.
