"""Numerical, dataset, observation and exact-resume contracts for lot A."""
import copy
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from torch.nn import functional as F
from education import engine
from education.engine import EducationError, VisualMLP, graph_spec, predict, prepare_dataset, preview_dataset, dataset_examples, run_training


def graph(features=2, classes=2, hidden=()):
    nodes = [dict(id='input', kind='input', params=dict(features=features))]
    size = features
    for number, next_size in enumerate((*hidden, classes)):
        nodes.append(dict(id=f'linear-{number}', kind='linear', params=dict(in_features=size, out_features=next_size, bias=True)))
        if number < len(hidden):
            nodes.append(dict(id=f'activation-{number}', kind='activation', params=dict(name='relu')))
        size = next_size
    return dict(nodes=nodes, edges=[dict(source=a['id'], target=b['id']) for a, b in zip(nodes, nodes[1:])])


def configuration(dataset='circles', hidden=(16,), epochs=2):
    return dict(graph=graph(64 if dataset == 'digits' else 2, 10 if dataset == 'digits' else 2, hidden),
                task=dict(dataset=dataset, normalization='unit', noise=0, train_fraction=.7, validation_fraction=.15, personal_samples=[]),
                training=dict(epochs=epochs, batch_size=32, learning_rate=.01, optimizer='adam', seed=42, weight_decay=0, device='cpu'))


class EducationEngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix='llmlab-education-engine-')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def run_model(self, request, name='run', stop=lambda: False):
        events = []
        directory = self.directory / name
        result = run_training(request, directory, events.append, stop)
        return result, events, directory

    def test_graph_requires_explicit_connected_dimensions_and_allows_large_architecture(self):
        for value in (dict(nodes=[], edges=[]), dict(nodes=[dict(id='x', kind='input', params=dict(features=2))], edges=[])):
            with self.assertRaises(EducationError):
                graph_spec(value)
        value = graph(hidden=(128, 64, 16))
        self.assertEqual(graph_spec(value)['output_features'], 2)
        large = graph(64, 10, (1024, 1024, 1024, 1024))
        self.assertGreater(graph_spec(large)['parameter_count'], 3_000_000)
        invalid = copy.deepcopy(value)
        invalid['nodes'][1]['params']['in_features'] = 7
        with self.assertRaises(EducationError) as error:
            graph_spec(invalid)
        self.assertEqual(error.exception.code, 'dimension_mismatch')
        self.assertEqual(error.exception.node_id, 'linear-0')
        cycle = copy.deepcopy(value)
        cycle['edges'].append(dict(source=cycle['nodes'][-1]['id'], target=cycle['nodes'][1]['id']))
        with self.assertRaises(EducationError):
            graph_spec(cycle)
        disconnected = copy.deepcopy(value)
        disconnected['edges'] = disconnected['edges'][1:]
        with self.assertRaises(EducationError):
            graph_spec(disconnected)

    def test_real_digits_preview_and_prediction_use_identical_normalization(self):
        request = configuration('digits', hidden=(8,), epochs=1)
        preview = preview_dataset(request['task'], 42)
        self.assertEqual(sum(preview['splits'].values()), 1797)
        self.assertEqual(preview['examples'], [])
        page = dataset_examples(request['task'], 42)
        self.assertEqual(len(page['examples'][0]['inputs']), 64)
        self.assertEqual({dataset_examples(request['task'], 42, limit=1, label=label)['examples'][0]['label'] for label in range(10)}, set(range(10)))
        self.assertTrue(all(0 <= value <= 16 for value in page['examples'][0]['inputs']))
        raw = torch.tensor(page['examples'][0]['inputs'])
        normalized = torch.tensor(page['examples'][0]['normalized_inputs'])
        torch.testing.assert_close(normalized, raw / 16)
        self.assertEqual(preview_dataset(request['task'], 42)['fingerprint'], preview['fingerprint'])
        self.assertNotEqual(preview_dataset(request['task'], 43)['fingerprint'], preview['fingerprint'])
        result, _, directory = self.run_model(request)
        prediction = predict(directory / 'checkpoint.pt', [raw.tolist()])['predictions'][0]
        torch.testing.assert_close(torch.tensor(prediction['normalized_inputs']), normalized)
        self.assertAlmostEqual(sum(prediction['probabilities']), 1, places=6)
        self.assertEqual(len(prediction['probabilities']), 10)
        self.assertEqual(result['evaluation']['test']['count'], preview['splits']['test'])

    def test_personal_labels_and_explicit_splits_are_preserved_and_private_in_checkpoint(self):
        request = configuration('digits', hidden=(), epochs=1)
        request['task'].update(only_personal=True, personal_samples=[
            dict(inputs=[float(label)] * 64, label=label, split=split)
            for label, split in [(2, 'train'), (2, 'train'), (7, 'train'), (7, 'validation'), (2, 'test')]])
        preview = preview_dataset(request['task'], 42)
        self.assertEqual(preview['splits'], dict(train=3, validation=1, test=1))
        self.assertEqual(preview['class_counts']['train']['2'], 2)
        self.assertEqual(preview['class_counts']['train']['7'], 1)
        result, _, directory = self.run_model(request)
        saved = torch.load(directory / 'checkpoint.pt', weights_only=True)
        self.assertNotIn('personal_samples', saved['task'])
        self.assertNotIn('inputs', saved)
        self.assertEqual(result['evaluation']['validation']['count'], 1)
        self.assertEqual(sum(map(sum, result['evaluation']['test']['confusion_matrix'])), 1)
        bad = copy.deepcopy(request)
        bad['task']['personal_samples'][0]['label'] = 10
        with self.assertRaises(EducationError):
            preview_dataset(bad['task'], 42)

    def test_observation_matches_exact_pytorch_sgd_update_on_real_batch(self):
        request = configuration(hidden=(), epochs=1)
        request['training'].update(optimizer='sgd', learning_rate=.05, batch_size=512)
        torch.manual_seed(42)
        reference = VisualMLP(request['graph'])
        before = reference.layers[0].weight.detach().clone()
        data = prepare_dataset(request['task'], 42)
        indexes = data['indices']['train']
        order = torch.randperm(len(indexes), generator=torch.Generator().manual_seed(43))
        batch = indexes[order]
        logits = reference(data['inputs'][batch])
        logits.retain_grad()
        F.cross_entropy(logits, data['targets'][batch]).backward()
        expected_gradient = reference.layers[0].weight.grad.clone()
        expected_output_gradient = logits.grad[0].clone()
        result, events, directory = self.run_model(request)
        observation_event = next(event for event in events if event['type'] == 'observation')
        observation = json.loads((directory / observation_event['artifact']).read_text())
        layer = observation['layers'][0]
        torch.testing.assert_close(torch.tensor(layer['weights_before']), before)
        torch.testing.assert_close(torch.tensor(layer['weight_gradients']), expected_gradient)
        torch.testing.assert_close(torch.tensor(layer['weights_after']), before - .05 * expected_gradient)
        torch.testing.assert_close(torch.tensor(layer['gradients']), expected_output_gradient)
        self.assertEqual(observation['gradient_scope'], 'batch')
        torch.testing.assert_close(torch.tensor(observation['sample']['probabilities']), logits[0].detach().softmax(-1))
        self.assertEqual(observation['batch_size'], len(batch))
        self.assertEqual(observation['sample']['index'], int(batch[0]))
        self.assertEqual(result['step'], 1)
        self.assertEqual(len([event for event in events if event['type'] == 'observation']), 1)

    def test_stop_and_resume_with_dropout_equals_uninterrupted_training(self):
        request = configuration(hidden=(12,), epochs=3)
        # Insert dropout explicitly into the existing chain.
        last = request['graph']['nodes'][-1]['id']
        previous = request['graph']['nodes'][-2]['id']
        request['graph']['nodes'].append(dict(id='drop', kind='dropout', params=dict(p=.25)))
        request['graph']['edges'][-1] = dict(source=previous, target='drop')
        request['graph']['edges'].append(dict(source='drop', target=last))
        complete, _, full_dir = self.run_model(request, 'complete')
        calls = 0
        def stop():
            nonlocal calls
            calls += 1
            return calls >= 7
        partial, _, stopped_dir = self.run_model(request, 'stopped', stop)
        self.assertEqual(partial['status'], 'stopped')
        resumed_request = copy.deepcopy(request)
        resumed_request['resume_from'] = str(stopped_dir / 'checkpoint.pt')
        # Moving a visual node does not change the computation or invalidate resume.
        resumed_request['graph']['nodes'][1]['position'] = dict(x=300, y=100)
        resumed, _, resumed_dir = self.run_model(resumed_request, 'resumed')
        self.assertEqual(resumed['status'], 'completed')
        self.assertEqual(resumed['step'], complete['step'])
        full = torch.load(full_dir / 'checkpoint.pt', weights_only=True)
        resumed_checkpoint = torch.load(resumed_dir / 'checkpoint.pt', weights_only=True)
        for name in full['model_state']:
            torch.testing.assert_close(resumed_checkpoint['model_state'][name], full['model_state'][name], rtol=0, atol=0)
        self.assertEqual(resumed['evaluation'], complete['evaluation'])
        bad = copy.deepcopy(resumed_request)
        bad['task']['noise'] = .01
        with self.assertRaises(EducationError) as error:
            self.run_model(bad, 'bad-resume')
        self.assertEqual(error.exception.code, 'resume_mismatch')

    def test_real_learning_on_digits_and_2d_boundary(self):
        request = configuration('digits', hidden=(128, 64, 16), epochs=12)
        request['training']['learning_rate'] = .001
        result, events, directory = self.run_model(request, 'digits-learning')
        self.assertGreater(result['evaluation']['test']['accuracy'], .85)
        metrics = [event for event in events if event['type'] == 'metric']
        self.assertLess(metrics[-1]['train_loss'], metrics[0]['train_loss'])
        circle_request = configuration(hidden=(16, 8), epochs=15)
        circle_result, _, _ = self.run_model(circle_request, 'circle-learning')
        self.assertGreater(circle_result['evaluation']['test']['accuracy'], .9)
        self.assertEqual(len(circle_result['decision_boundary']['points']), 41 * 41)
        self.assertEqual(len(circle_result['decision_boundary']['predictions']), 41 * 41)
        self.assertIsNone(result['decision_boundary'])

    def test_dataset_fingerprint_changes_when_real_pixels_change_without_relabeling(self):
        request = configuration('digits', hidden=(), epochs=1)
        original = preview_dataset(request['task'], 42)['fingerprint']
        with gzip.open(engine.DIGITS_FILE, 'rt') as source:
            rows = list(csv.reader(source))
        rows[0][0] = '1' if float(rows[0][0]) == 0 else '0'
        changed = self.directory / 'changed-digits.csv.gz'
        with gzip.open(changed, 'wt') as destination:
            csv.writer(destination).writerows(rows)
        with patch.object(engine, 'DIGITS_FILE', changed):
            mutated = preview_dataset(request['task'], 42)['fingerprint']
        self.assertNotEqual(original, mutated)

    def test_cpu_checkpoint_never_requests_cuda_rng_state_on_cuda_capable_host(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'get_rng_state_all', side_effect=AssertionError('CPU initialized CUDA')):
            result, _, _ = self.run_model(configuration(hidden=(), epochs=1), 'cpu-only')
        self.assertEqual(result['status'], 'completed')

    def test_nonfinite_values_are_reported_and_previous_checkpoint_kept(self):
        request = configuration(hidden=(), epochs=2)
        request['training']['learning_rate'] = 1e38
        events = []
        directory = self.directory / 'nonfinite'
        with self.assertRaises(EducationError) as error:
            run_training(request, directory, events.append, lambda: False)
        self.assertEqual(error.exception.code, 'nonfinite')
        self.assertTrue((directory / 'checkpoint.pt').exists())
        self.assertTrue(any(event['type'] == 'nonfinite' for event in events))
        json.dumps(events, allow_nan=False)
        for observation in directory.glob('observations/*.json'):
            json.loads(observation.read_text())


if __name__ == '__main__':
    unittest.main()
