# Adaptive vs fixed MetaMo settings on LunarLander, against baselines

`run_evaluation.py` runs the MetaMo → SubRep loop on MO-LunarLander in every arm, in two modes,
from one settings file.

**The arms** (`arms.py`). Every MetaMo-driven arm runs the demo's own loop
(`demo/run_lunar_lander_metamo.py`, `run_loop`):

| Arm | Weights and budgets | Selection |
|---|---|---|
| `adaptive` | MetaMo | best Δr + w·Δn among the admitted |
| `fixed` | MetaMo's starting signal, held | same |
| `adaptive_weights_fixed_budgets` | MetaMo's weights; fixed ε, α | same |
| `fixed_weights_adaptive_budgets` | fixed weights; MetaMo's ε, α | same |
| `random_certified` | MetaMo | uniform among the admitted |
| `no_certification` | MetaMo's weights | best score among **all** candidates; no gates, no task-failure guard. The real verdicts are kept as `gate_verdict` |
| `random_candidate` | none | uniform among the candidates |
| `baseline_policy` | none | always the noop baseline |
| `ppo` | none | always the settings' `ppo_skill` |

In the two mixed arms, MetaMo still appraises every flown outcome and is stepped as usual. Only the
signal SubRep certifies and selects with is overridden.

**The modes:**
- `same_seed`: each step certifies on seed s and flies the selected skill from s, so the gate has seen the outcome it admits.
- `held_out`: each step certifies on s and flies the selected skill from s + `held_out_execution_offset`, a start the gates never saw.

**The episode cache** (`cache.py`):
- **It flies everything once:** every candidate on each evaluation seed, and every policy on each evaluation and execution seed. It uses the rollout code's own `evaluate_candidates` and `execute_candidate`, so a cached run equals the live run.
- **Every arm and mode after that is a lookup.**
- **The gates only see evaluation seeds:** the cache's `evaluate()` refuses any other seed, so an outcome flown on a held-out start never reaches the gates or the selection.

**The settings file is the only input.**
- The script refuses to run unless the file is committed and unchanged. `--allow-unfrozen` lifts that for development runs, and the output says `"frozen": false`.
- The seeds reserved for the final evaluation (5000–5049, and 15000–15049 for held-out execution) are refused unless the settings are frozen.
- The script also refuses settings that describe something the code doesn't run, for example another scoring convention or ε unit.
- `development_settings.json` runs the pipeline on development seeds 1–4, with held-out starts 101–104.

```bash
python experiments/lunar_lander_adaptive/run_evaluation.py \
    --settings experiments/lunar_lander_adaptive/development_settings.json
# a subset first, for example the primary comparison:
python experiments/lunar_lander_adaptive/run_evaluation.py \
    --settings experiments/lunar_lander_adaptive/development_settings.json --arms adaptive,fixed
```

Outputs go to `runs/lunar_lander_adaptive/<settings name>/` (untracked):
- `episodes.json`: the cache;
- `<mode>/<arm>.json`: the config, every step and the summary;
- `<mode>/<arm>.txt`: the loop's rows;
- `run_info.json`: the settings, their SHA-256, the commit, the git status and whether they were frozen.

**The analysis** (`analyse.py`) reads a run directory, writes `summary.json`, and prints the same as Markdown:

```bash
python experiments/lunar_lander_adaptive/analyse.py runs/lunar_lander_adaptive/development_settings \
    > runs/lunar_lander_adaptive/development_settings/summary.md
```

**Per mode and arm,** it reports:
- flown results, abstentions and the fallback flown, and mean flown ΔFuel;
- the admission rate;
- the CDS / PDS-only split of the admissions. Every record is labelled PDS, so the split comes from the margin: Δr + min Δn ≥ 0 passes CDS too;
- reuse success on held-out starts: selected skills that land there, and admissions the same gate would also admit there;
- results per Safety-weight band, and the ranges of ε, α, Securing and the Safety weight.

**Paired per-seed comparisons:** the settings' primary comparison first, then the secondary ones.
For landed (0/1) and flown ΔFuel, each gives the mean difference, a 95 % bootstrap interval
(10 000 resamples, fixed seed), the two-sided sign test, and the number of seeds where the two arms
flew different skills.

**Interpretation rules, fixed before any result is read:**
- a difference counts only if its interval excludes 0 **and** the sign test is below 0.05. The bootstrap alone over-claims when only a few seeds differ: four seeds out of fifty that differ in the same direction usually give an interval that excludes 0, at a sign-test p of 0.125;
- "no measurable difference" is a valid result;
- with no seed where the arms flew different skills, the comparison is uninformative.

**Before the first run, the cache flies** 15 episodes per evaluation seed, plus 30 per evaluation and
execution seed: about 300 episodes for the development settings. After that, a run takes seconds.
