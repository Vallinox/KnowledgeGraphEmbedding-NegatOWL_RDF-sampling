#!/usr/bin/env python3
"""Run paired-seed sampler experiments with the same negative filter."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from negative_sample_log import read_log


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--reasoner_cache_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--negative_filter', choices=['train', 'train_valid', 'all'], default='train')
    parser.add_argument('--reasoner_assume_distinct_entities', action='store_true')
    parser.add_argument('--model', choices=['RotatE', 'pRotatE', 'TransE', 'DistMult', 'ComplEx'], default='RotatE')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--countries', action='store_true')
    parser.add_argument('--max_steps', type=int, default=1000)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--negative_sample_size', type=int, default=64)
    parser.add_argument('--test_batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--gamma', type=float, default=12.0)
    parser.add_argument('--negative_sample_log_limit', type=int, default=10000)
    return parser.parse_args(args)


def main(args):
    output = Path(args.output_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('--seeds must be distinct')
    directories = [output / ('%s_seed%d' % (sampler, seed))
                   for seed in args.seeds for sampler in ('uniform', 'reasoner')]
    if any(path.exists() for path in directories):
        raise ValueError('Experiment directories already exist; choose a new --output_path')
    records = []
    for seed in args.seeds:
        for sampler in ('uniform', 'reasoner'):
            run_path = output / ('%s_seed%d' % (sampler, seed))
            log_path = run_path / 'negatives.tsv'
            command = [
                sys.executable, '-u', str(Path(__file__).with_name('run.py')),
                '--do_train', '--do_valid', '--do_test',
                '--data_path', str(Path(args.data_path).resolve()),
                '--save_path', str(run_path), '--model', args.model,
                '--negative_sampling', sampler, '--negative_filter', args.negative_filter,
                '--seed', str(seed), '--max_steps', str(args.max_steps),
                '--hidden_dim', str(args.hidden_dim), '--batch_size', str(args.batch_size),
                '--negative_sample_size', str(args.negative_sample_size),
                '--test_batch_size', str(args.test_batch_size),
                '--learning_rate', str(args.learning_rate), '--gamma', str(args.gamma),
                '--cpu_num', '0', '--negative_sample_log_path', str(log_path),
                '--negative_sample_log_limit', str(args.negative_sample_log_limit),
            ]
            if args.model in ('RotatE', 'ComplEx'):
                command.append('--double_entity_embedding')
            if args.model == 'ComplEx':
                command.append('--double_relation_embedding')
            if args.device != 'cpu':
                command.append('--' + args.device)
            if args.countries:
                command.append('--countries')
            if sampler == 'reasoner':
                command += ['--reasoner_cache_path', str(Path(args.reasoner_cache_path).resolve())]
                if args.reasoner_assume_distinct_entities:
                    command.append('--reasoner_assume_distinct_entities')
            started = time.perf_counter()
            subprocess.run(command, check=True)
            elapsed = time.perf_counter() - started
            record = json.loads((run_path / 'metrics.json').read_text(encoding='utf-8'))
            log = read_log(str(log_path))
            total = len(log['rows'])
            record.update(wall_seconds=elapsed, command=command,
                          logged_samples=total, logged_source_counts=dict(log['sources']),
                          logged_source_fractions={key: value / total
                                                   for key, value in log['sources'].items()}
                          if total else {})
            records.append(record)
            # Preserve completed runs if a later seed fails.
            (output / 'results.json').write_text(json.dumps(records, indent=2), encoding='utf-8')

    summary = {}
    for sampler in ('uniform', 'reasoner'):
        runs = [record for record in records if record['negative_sampling'] == sampler]
        measurements = {'wall_seconds': [record['wall_seconds'] for record in runs]}
        for split in ('valid', 'test'):
            for metric in runs[0]['metrics'].get(split, {}):
                measurements[split + '_' + metric] = [record['metrics'][split][metric]
                                                       for record in runs]
        summary[sampler] = {key: {'mean': statistics.mean(values),
                                  'stdev': statistics.stdev(values) if len(values) > 1 else 0.0}
                            for key, values in measurements.items()}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Saved experiment results to %s' % output)


if __name__ == '__main__':
    main(parse_args())
