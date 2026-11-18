import contextlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'codes'))
from run import (configure_sampling, initialize_negative_log, main,
                 override_config, parse_args, select_negative_filter)
from dataloader import TrainDataset


class TrainingTest(unittest.TestCase):
    def test_both_samplers_use_the_selected_filter(self):
        train, valid, test = [(0, 0, 1)], [(0, 0, 2)], [(0, 0, 3)]
        for sampler in ('uniform', 'reasoner'):
            args = parse_args(['--negative_sampling', sampler])
            configure_sampling(args)
            self.assertEqual(train, select_negative_filter(args, train, valid, test))
            args.negative_filter = 'train_valid'
            self.assertEqual(train + valid, select_negative_filter(args, train, valid, test))
            args.negative_filter = 'all'
            selected = select_negative_filter(args, train, valid, test)
            self.assertEqual(train + valid + test, selected)
            dataset = TrainDataset(train, 5, 1, 32, 'tail-batch',
                                   sampler, filter_triples=selected)
            self.assertEqual({0, 4}, set(dataset[0][1].tolist()))

    def test_nested_log_directory_and_resume_preserve_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'negatives.tsv'
            initialize_negative_log(str(path))
            with path.open('a', encoding='utf-8') as out:
                out.write('sentinel\n')
            initialize_negative_log(str(path), resume=True)
            text = path.read_text(encoding='utf-8')
            self.assertIn('sentinel', text)
            self.assertEqual(1, text.count('mode\tsource'))

    def test_resume_restores_sampling_protocol_unless_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(countries=False, data_path='dataset', model='RotatE',
                          double_entity_embedding=True, double_relation_embedding=False,
                          hidden_dim=4, test_batch_size=2, negative_sampling='reasoner',
                          negative_filter='train_valid', seed=7, reasoner_cache_path='cache',
                          reasoner_assume_distinct_entities=True)
            (Path(directory) / 'config.json').write_text(json.dumps(config))
            args = parse_args(['--do_train', '-init', directory])
            override_config(args)
            configure_sampling(args)
            self.assertEqual('reasoner', args.negative_sampling)
            self.assertEqual('train_valid', args.negative_filter)
            self.assertTrue(args.reasoner_assume_distinct_entities)
            args = parse_args(['--do_train', '-init', directory,
                               '--negative_sampling', 'uniform', '--negative_filter', 'train',
                               '--no-reasoner_assume_distinct_entities'])
            override_config(args)
            self.assertEqual('uniform', args.negative_sampling)
            self.assertEqual('train', args.negative_filter)
            self.assertFalse(args.reasoner_assume_distinct_entities)

    def test_cpu_training_reproducible_and_empty_validation_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name, text in {
                'entities.dict': '0\talice\n1\tbob\n2\tacme\n3\tother\n',
                'relations.dict': '0\tworksFor\n',
                'train.txt': 'alice\tworksFor\tacme\nbob\tworksFor\tother\n',
                'valid.txt': '', 'test.txt': 'alice\tworksFor\tother\n',
            }.items():
                (data / name).write_text(text)
            embeddings = []
            for index in range(2):
                output = data / ('model%d' % index)
                args = parse_args([
                    '--do_train', '--do_valid', '--do_test', '--data_path', str(data),
                    '-save', str(output), '--seed', '17', '--max_steps', '2',
                    '--model', 'RotatE', '-de', '-d', '4', '-b', '2', '-n', '2',
                    '-cpu', '0', '--negative_sample_log_path',
                    str(output / 'nested' / 'negatives.tsv'),
                ])
                with contextlib.redirect_stderr(io.StringIO()):
                    main(args)
                embeddings.append(np.load(output / 'entity_embedding.npy'))
                self.assertTrue((output / 'checkpoint').exists())
                self.assertTrue((output / 'metrics.json').exists())
            np.testing.assert_array_equal(*embeddings)
            # A checkpoint resumes at the next update, not the saved update.
            resume = parse_args(['--do_train', '--do_test', '-init', str(output),
                                 '-save', str(output), '--max_steps', '3', '-cpu', '0'])
            with contextlib.redirect_stderr(io.StringIO()):
                main(resume)
            import torch
            self.assertEqual(2, torch.load(output / 'checkpoint', map_location='cpu')['step'])

            # Evaluation of a reasoner-trained checkpoint needs no Jena cache.
            config_path = output / 'config.json'
            config = json.loads(config_path.read_text())
            config.update(negative_sampling='reasoner', reasoner_cache_path='missing-cache')
            config_path.write_text(json.dumps(config))
            with patch('run.JenaMaterializedReasoner') as reasoner:
                with contextlib.redirect_stderr(io.StringIO()):
                    main(parse_args(['--do_test', '-init', str(output), '-cpu', '0']))
                reasoner.assert_not_called()
            logging.shutdown()
