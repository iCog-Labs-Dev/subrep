# MDN training order

Both `generator.train_mdn_candidate_sets` and
`generator.train_mdn_probability_aware_logs` now train auxiliary features first,
restore the selected auxiliary checkpoint, and train only the alpha head last.
The alpha phase uses evaluation mode so frozen feature behaviour stays unchanged.
Stale auxiliary gradients are cleared before alpha optimization so they cannot
affect its gradient clipping.
The auxiliary checkpoint remains the pre-alpha model; the policy checkpoint is
final. Normalization and calibration (where available) are preserved.

These changes retain existing losses, certification gates, and estimator choices.
The logged-data workflow still supports unweighted, IPS, and doubly-robust
auxiliary training. DR still requires a separate frozen baseline checkpoint.
This fix does not introduce a new alpha objective or promise improved utility.

Python, NumPy, and PyTorch are seeded before model construction. Policy record
shuffling uses a trainer-local seeded random generator. Identical CPU runs with
the same inputs are regression-tested; bitwise agreement across devices or
library versions is not guaranteed.

The candidate-set CLI retains `--legacy-policy-first` for reproducing the old
order. Loaded alpha-protected checkpoints reject auxiliary or joint policy
training: restart from the earlier auxiliary checkpoint when retraining shared
features. Metadata guards do not apply to manually loaded raw state dictionaries.

Run the focused checks from the repository root:

```bash
python -m pytest tests/test_mdn_training_order.py tests/test_train_mdn_candidate_sets.py tests/test_probability_aware_logs.py -q
```
