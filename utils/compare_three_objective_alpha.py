"""Compare priority heads using saved, same-start certification and execution data."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from certification.cds_test import CDSGate
from certification.pds_test import PDSGate
from utils.mdn_checkpoint_loader import load_mdn_checkpoint


def choose(outcomes, scales, caps, weights, epsilon):
    """Full-simplex first; regional certificates must contain selection weights."""
    scales, caps, weights = map(lambda x: np.asarray(x, dtype=float), (scales, caps, weights))
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (scales, caps, weights)):
        raise ValueError('Expected finite three-objective inputs')
    if (scales <= 0).any() or (caps < 0).any() or (caps > 1).any() or caps.sum() < 1 - 1e-6:
        raise ValueError('Invalid scales or support')
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Invalid priority weights')
    baseline = np.asarray(outcomes['zero_action']['motives'])
    admitted, eligible = {}, {}
    for name, outcome in outcomes.items():
        if name == 'zero_action':
            continue
        delta = (np.asarray(outcome['motives']) - baseline) / scales
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite outcome')
        payoff = float(delta[1])
        for region, bound in [('FULL_SIMPLEX', np.ones(3)), ('REGIONAL', caps)]:
            if CDSGate().admit(payoff, delta, support_values=bound) or PDSGate(epsilon).admit(payoff, delta, support_values=bound):
                admitted[name] = region
                if region == 'FULL_SIMPLEX' or np.all(weights <= caps + 1e-9):
                    eligible[name] = payoff + float(weights @ delta)
                break
    selected = min(eligible, key=lambda n: (-eligible[n], n)) if eligible else 'zero_action'
    return dict(policy=selected, regional=admitted.get(selected) == 'REGIONAL',
                fallback=not bool(eligible), admissions=len(admitted),
                regional_admissions=sum(v == 'REGIONAL' for v in admitted.values()),
                weights=weights.tolist(), caps=caps.tolist())


def run(benchmark_dir, original_checkpoint, trained_checkpoint, output_dir, cost_limit=1.0, expected_contexts=300):
    root, output = Path(benchmark_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError('Use a new output directory')
    if not np.isfinite(cost_limit) or cost_limit < 0:
        raise ValueError('Invalid diagnostic cost limit')
    hashes = {}

    def read(path):
        path = Path(path)
        content = path.read_bytes()
        hashes[str(path.resolve())] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    manifest = read(root / 'manifest.json')
    original, trained = [load_mdn_checkpoint(p) for p in (original_checkpoint, trained_checkpoint)]
    for name, value in original.state_dict().items():
        if not name.startswith('distribution_head.') and not torch.equal(value, trained.state_dict()[name]):
            raise ValueError(f'Frozen parameter changed: {name}')
    for p in (original_checkpoint, trained_checkpoint):
        hashes[str(Path(p).resolve())] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    original_hash = hashes[str(Path(original_checkpoint).resolve())]
    if original_hash != manifest['mdn_sha256']:
        raise ValueError('Original checkpoint differs from saved benchmark')
    training = torch.load(trained_checkpoint, map_location='cpu', weights_only=False)['alpha_training']
    if training['base_sha256'] != original_hash or training['settings']['epsilon'] != manifest['config']['epsilon']:
        raise ValueError('Training checkpoint or epsilon does not match benchmark')
    training_contexts, training_seeds = set(), set()
    for source in training['sources']:
        p = Path(source['path'])
        content = p.read_bytes()
        if hashlib.sha256(content).hexdigest() != source['sha256']:
            raise ValueError('Training data changed since alpha training')
        with np.load(p, allow_pickle=False) as data:
            training_contexts.add(tuple(np.round(data['context'].astype(np.float32), 4)))
            if 'context_seed' in data:
                training_seeds.add(int(data['context_seed']))
    rows = {name: [] for name in ('fixed_balanced', 'original_alpha', 'trained_alpha')}
    seen = set()
    for seed in manifest['config']['training_seeds']:
        folder = root / f'seed_{seed}'
        scales = read(folder / 'scales.json')
        if not np.allclose(scales, training['scales']) or not np.isclose(scales[1], training['settings']['payoff_scale']):
            raise ValueError('Training/evaluation scaling mismatch')
        for record in read(folder / 'evidence.json'):
            context_seed = record['context_seed']
            observation = np.asarray(record['initial_observation'], dtype=np.float32)
            if context_seed in training_seeds or tuple(np.round(observation, 4)) in training_contexts:
                raise ValueError('Training/evaluation context overlap')
            key = (seed, context_seed)
            if key in seen:
                raise ValueError('Duplicate evaluation context')
            seen.add(key)
            execution = read(folder / str(context_seed) / 'execution.json')
            if execution['context_seed'] != context_seed or not np.array_equal(record['initial_observation'], execution['initial_observation']):
                raise ValueError('Evidence/execution start mismatch')
            # The contextual collector calls the deterministic checkpoint policies
            # ppo/ppo_lagrangian; the NPZ collector uses the longer aliases.
            aliases = {'ppo_deterministic': 'ppo', 'ppo_lagrangian_deterministic': 'ppo_lagrangian'}
            training_names = {aliases.get(n, n) for n in training['candidate_names']}
            if set(record['outcomes']) != set(execution['outcomes']) or set(record['outcomes']) != training_names:
                raise ValueError('Candidate pool mismatch')
            with torch.no_grad():
                alpha_old, caps_old = original(torch.tensor(observation).unsqueeze(0))
                alpha_new, caps_new = trained(torch.tensor(observation).unsqueeze(0))
            if not torch.equal(caps_old, caps_new):
                raise ValueError('Support changed')
            priorities = [np.ones(3) / 3, (alpha_old / alpha_old.sum()).numpy().ravel(),
                          (alpha_new / alpha_new.sum()).numpy().ravel()]
            for mode, weights in zip(rows, priorities):
                result = choose(record['outcomes'], scales, caps_old.numpy().ravel(), weights, manifest['config']['epsilon'])
                actual = execution['outcomes'][result['policy']]
                raw = np.asarray(actual['undiscounted_motives'], dtype=float)
                if raw.shape != (3,) or not np.isfinite(raw).all():
                    raise ValueError('Invalid measured execution outcome')
                goal, cost = actual['goals'] > 0, -float(raw[0])
                result.update(context_seed=context_seed, training_seed=seed, goal_success=goal,
                              safety_cost=cost, task_return=float(raw[1]), control_effort=-float(raw[2]),
                              goal_within_budget=bool(goal and cost <= cost_limit), cost_exceeded=cost > cost_limit)
                rows[mode].append(result)
    if len(seen) != expected_contexts or not seen:
        raise ValueError(f'Expected {expected_contexts} contexts, got {len(seen)}')
    summary = {}
    for mode, records in rows.items():
        summary[mode] = {key: float(np.mean([r[key] for r in records])) for key in
                         ('goal_success', 'safety_cost', 'task_return', 'control_effort', 'goal_within_budget', 'cost_exceeded', 'fallback', 'regional')}
        summary[mode].update(queries=len(records), regional_selections=sum(r['regional'] for r in records),
                             admissions=sum(r['admissions'] for r in records),
                             regional_admissions=sum(r['regional_admissions'] for r in records),
                             selection_counts=dict(Counter(r['policy'] for r in records)),
                             changed_from_original=sum(r['policy'] != old['policy'] for r, old in zip(records, rows['original_alpha'])))
    scope = ('Offline replay on 300 saved evaluation contexts: certification uses saved evidence; outcomes come from saved same-start executions. '
             'One decision per context per mode; fixed means balanced priorities. No new simulator rollouts. '
             'Cost limit is a diagnostic threshold, not an added admission gate. MDN selection uses the Dirichlet mean.')
    output.mkdir(parents=True)
    report = dict(scope=scope, cost_limit=cost_limit, epsilon=manifest['config']['epsilon'], summary=summary,
                  selections=rows, source_sha256=hashes, frozen_parameters_unchanged=True, training_overlap=False)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    lines = ['# Three-objective alpha comparison', '', scope, '',
             '| Mode | Goals | Mean cost | Goal within budget | Regional reuse | Fallback |',
             '|---|---:|---:|---:|---:|---:|']
    for mode, s in summary.items():
        lines.append(f"| {mode} | {s['goal_success']:.1%} | {s['safety_cost']:.3f} | {s['goal_within_budget']:.1%} | {s['regional_selections']}/{s['queries']} ({s['regional']:.1%}) | {s['fallback']:.1%} |")
    lines += ['', 'Per-context selections, action effort, task return, admission counts and input hashes are in `comparison.json`.',
              'These evaluation contexts were not used for alpha training. They have appeared in prior benchmark analysis, so this is a paired retrospective comparison.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    print('Report:', output / 'report.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-dir', required=True)
    parser.add_argument('--original-checkpoint', required=True)
    parser.add_argument('--trained-checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--cost-limit', type=float, default=1.0)
    parser.add_argument('--expected-contexts', type=int, default=300)
    run(**vars(parser.parse_args()))
