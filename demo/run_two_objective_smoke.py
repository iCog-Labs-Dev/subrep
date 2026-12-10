"""Small real-simulator collect/train/certify/baseline check, not benchmark evidence."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--ppo-checkpoint', default='models/safety_ppo_monitored_seed42_v1.pt')
    parser.add_argument('--lagrangian-checkpoint', default='models/safety_ppo_lagrangian_episodecost_seed42_v3.pt')
    args = parser.parse_args()
    root = Path(args.output).resolve()
    if root.exists():
        parser.error('Use a new output directory')
    for value in (args.ppo_checkpoint, args.lagrangian_checkpoint):
        if not Path(value).is_file():
            parser.error(f'Missing checkpoint: {value}')
    commands = [
        ['demo.run_two_objective_mdn', '--output', str(root/'training'),
         '--checkpoint', args.ppo_checkpoint, '--checkpoint', args.lagrangian_checkpoint,
         '--contexts', '20', '--scale-contexts', '10', '--context-seed', '910000',
         '--max-steps', '20', '--auxiliary-epochs', '2', '--support-epochs', '2'],
        ['demo.compare_two_objective_support', '--run-dir', str(root/'training'),
         '--output', str(root/'comparison'), '--contexts', '3', '--seed', '920000'],
        ['utils.analyze_two_objective_baselines', '--benchmark-dir', str(root/'comparison'),
         '--output-dir', str(root/'baselines'), '--ppo-policy', 'ppo',
         '--lagrangian-policy', 'ppo_lagrangian', '--bootstrap-samples', '100'],
    ]
    for command in commands:
        subprocess.run([sys.executable, '-m', *command], check=True)
    print('Smoke test completed:', root/'baselines/report.md')
    print('Short episodes and two training epochs: workflow check only, not policy-quality evidence.')


if __name__ == '__main__':
    main()
