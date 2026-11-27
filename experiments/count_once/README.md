# Counting the landing once or twice, under the task-danger risk

`recheck.py` compares the two scoring conventions with `--risk task`:
- **kept:** the landing result counts in both Δr and Δn_Safety, the convention in use;
- **once:** Safety is the shaping only.

With γ = 1, the "once" Safety delta is ΔSafety − Δr on the same records and the same flown outcomes,
so it needs no second set of episodes and no code change. Each convention uses its own ε unit.

The findings are in "Payoff and Safety" in `docs/subrep_metamo_integration.md`.

Run it from the repository root with the project's environment, on Linux: flight results differ
slightly by platform.
- It needs the tracked checkpoints `models/pilot_ppo.pt` and `models/lunar_mdn.pth`, and a MetaMo checkout.
- Outputs go to `runs/count_once/` (untracked).
- Development seeds only: 1–40 offline and 1–16 live. Records from other seeds are refused.

| Part | What it does | Seeds |
|---|---|---|
| Offline | Admissions per ε with each convention's unit; ε sensitivity; selections at Safety weights 0.632, 0.26 and 0.75; switch weights (`experiments/priorities/switch_weights.py`); PDS and CVaR verdicts with the untrained and the trained MDN (`experiments/mdn_cvar/compare_gates.py`) | 1–40, from `experiments/epsilon_scale/collect.py` output |
| Governor | The real MetaMo governor fed median crash, timeout and landing outcomes, with the task danger, in sustained and mixed sequences | 1–20 for the medians |
| Live | The demo, `--epsilon-scale on --risk task`, on `ppo`, `tradeoff` with the trained MDN, and `ci`. "kept" is the demo unchanged; "once" wraps the demo's record evaluation, execution and ε scale for that run only | 1–16 |

```bash
python experiments/epsilon_scale/collect.py
python experiments/count_once/recheck.py
```

It takes about 10 minutes after the records are collected. Measured with MetaMo `4171b1d`. Expected:

- **ε unit:** 300.9 kept (the LunarLander constant; the script stops if this isn't reproduced), 276.0 once.
- **ε sensitivity:** 38 kept vs 31 once records change admission between ε 0 and 0.5; 22 vs 17 of 40 seeds.
- **Selections:** identical on every seed, at every weight and ε checked, and live on all 48 steps; every pick lands.
- **Switch weights:** identical (`ppo` 12, `tradeoff` 41).
- **Governor:** Securing 0.9993 under both after 30 crashes; 3 landings to bring ε back to 0.1 under both; Securing at rest after 30 landings 0.083 kept vs 0.117 once.
- **Trained MDN, ε 0.1, α 0.1:** PDS 191 under both; CVaR 299 kept vs 275 once.
