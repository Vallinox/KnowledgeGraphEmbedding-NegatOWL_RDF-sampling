"""Real Java integration: RONS_RUN_JENA_TESTS=1 python -m unittest discover -s tests -v."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'codes'))
from generate_ontology import generate_ontology
from reasoner import JenaMaterializedReasoner
from materialize_with_jena import main as materialize, parse_args


@unittest.skipUnless(os.environ.get('RONS_RUN_JENA_TESTS') == '1',
                     'Set RONS_RUN_JENA_TESTS=1 to run Java/Maven integration')
class JenaIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mvn = shutil.which('mvn.cmd' if os.name == 'nt' else 'mvn')
        if cls.mvn is None:
            raise RuntimeError('Jena integration was requested but Maven is unavailable')
        command = [cls.mvn, '-B', '-q']
        if os.environ.get('RONS_MAVEN_OFFLINE') == '1':
            command.append('-o')
        subprocess.run(command + ['compile'], cwd=ROOT / 'jena-materializer',
                       check=True, capture_output=True, text=True, timeout=180)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='rons integration ')
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name) / 'data with spaces'
        self.data.mkdir()

    def write_data(self, prefix='', relation='worksFor'):
        self.names = [prefix + value for value in ('alice', 'bob', 'acme', 'other')]
        self.relation = prefix + relation
        (self.data / 'entities.dict').write_text(''.join(
            '%d\t%s\n' % (i, name) for i, name in enumerate(self.names)), encoding='utf-8')
        (self.data / 'relations.dict').write_text('0\t%s\n' % self.relation, encoding='utf-8')
        (self.data / 'train.txt').write_text(
            '%s\t%s\t%s\n%s\t%s\t%s\n' % (
                self.names[0], self.relation, self.names[2],
                self.names[1], self.relation, self.names[3]), encoding='utf-8')

    def execute(self, ontology):
        ontology_path = self.data / 'ontology.ttl'
        ontology_path.write_text(ontology, encoding='utf-8')
        output = self.data / 'jena cache'
        command = [self.mvn, '-B', '-q']
        if os.environ.get('RONS_MAVEN_OFFLINE') == '1':
            command.append('-o')
        environment = os.environ.copy()
        environment.update(RONS_DATA_PATH=str(self.data),
                           RONS_ONTOLOGY_PATH=str(ontology_path), RONS_OUTPUT_PATH=str(output))
        result = subprocess.run(command + ['exec:java'], env=environment,
                                cwd=ROOT / 'jena-materializer', capture_output=True,
                                text=True, timeout=90)
        return result, output

    def assert_candidates(self, output):
        reasoner = JenaMaterializedReasoner(
            str(output), [(0, 0, 2), (1, 0, 3)],
            {name: i for i, name in enumerate(self.names)}, {self.relation: 0})
        self.assertEqual({0, 1}, set(reasoner.negative_entities(0, 0, 2, 'tail-batch')))
        self.assertEqual({2, 3}, set(reasoner.negative_entities(0, 0, 2, 'head-batch')))

    def test_external_ontology_preserves_dataset_iris(self):
        self.write_data('http://example.org/')
        result, output = self.execute('''
@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Person owl:disjointWith ex:Organization .
ex:worksFor rdfs:domain ex:Person ; rdfs:range ex:Organization .
''')
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assert_candidates(output)
        # Exercise the entire external ontology -> Java -> TSV -> trainer path.
        (self.data / 'valid.txt').write_text('', encoding='utf-8')
        (self.data / 'test.txt').write_text(
            '%s\t%s\t%s\n' % (self.names[0], self.relation, self.names[3]),
            encoding='utf-8')
        model = self.data / 'trained model'
        command = [sys.executable, str(ROOT / 'codes' / 'run.py'), '--do_train',
                   '--do_valid', '--do_test', '--data_path', str(self.data),
                   '--negative_sampling', 'reasoner', '--reasoner_cache_path', str(output),
                   '--negative_filter', 'train', '--model', 'RotatE', '-de',
                   '-d', '4', '-b', '2', '-n', '2', '--max_steps', '2', '-cpu', '0',
                   '-save', str(model), '--negative_sample_log_path',
                   str(model / 'logs' / 'negatives.tsv')]
        trained = subprocess.run(command, capture_output=True, text=True, timeout=90)
        self.assertEqual(0, trained.returncode, trained.stdout + trained.stderr)
        metrics = json.loads((model / 'metrics.json').read_text())
        self.assertIn('MRR', metrics['metrics']['test'])
        self.assertEqual('reasoner', metrics['negative_sampling'])
        negative_log = (model / 'logs' / 'negatives.tsv').read_text()
        self.assertIn('\treasoner\t', negative_log)

    def test_generated_ontology_percent_encoding_matches_java(self):
        self.write_data(relation='works*~ café')
        ontology = generate_ontology([self.relation], [
            (self.names[0], self.relation, self.names[2]),
            (self.names[1], self.relation, self.names[3])])
        result, output = self.execute(ontology)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assert_candidates(output)

    def test_unmatched_ontology_fails_with_alignment_diagnostic(self):
        self.write_data('http://example.org/')
        result, _ = self.execute('''
@prefix ex: <http://unrelated.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:worksFor rdfs:domain ex:Person .
''')
        self.assertNotEqual(0, result.returncode)
        self.assertIn('No dataset relations match', result.stdout + result.stderr)

    def test_inconsistent_graph_is_rejected(self):
        self.write_data('http://example.org/')
        result, _ = self.execute('''
@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Person owl:disjointWith ex:Organization .
ex:worksFor rdfs:domain ex:Person ; rdfs:range ex:Organization .
ex:alice a ex:Organization .
''')
        self.assertNotEqual(0, result.returncode)
        self.assertIn('inconsistent', result.stdout + result.stderr)

    def test_python_wrapper_handles_paths_with_spaces(self):
        self.write_data()
        ontology = self.data / 'ontology.ttl'
        ontology.write_text(generate_ontology([self.relation], [
            (self.names[0], self.relation, self.names[2])]), encoding='utf-8')
        output = self.data / 'wrapper cache'
        materialize(parse_args(['--data_path', str(self.data), '--ontology_path',
                                str(ontology), '--output_path', str(output)]))
        self.assertTrue((output / 'relation_domain.tsv').exists())
