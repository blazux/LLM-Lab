"""An exact-resume achievement requires saved numerical proof, not a resume click."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch

from education.engine import run_training as train_classification
from education.language_training import run_training as train_language
from education.verification import verify_resume_equivalence
from test_education_engine import configuration
from test_education_language import request, mlp_graph


class EducationVerificationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='resume-proof-')))

    def records(self, family='language'):
        trainer = train_language if family == 'language' else train_classification
        value = request(mlp_graph(dropout=True), epochs=3) if family == 'language' else configuration(hidden=(8,), epochs=2)
        if family == 'language':
            value['training'].update(batch_size=3, optimizer='adamw', accumulation_steps=2, max_steps=6, checkpoint_interval=1)
        else:
            value['training']['batch_size'] = 128
        full_events, part_events, resumed_events = [], [], []
        full_result = trainer(value, self.directory/'full', full_events.append, lambda: False)
        count = 0
        def stop():
            nonlocal count
            count += 1
            return count >= 2
        part_result = trainer(value, self.directory/'part', part_events.append, stop)
        self.assertEqual(part_result['status'], 'stopped')
        resumed_value = {**copy.deepcopy(value), 'resume_from':str(self.directory/'part'/'checkpoint.pt')}
        resumed_result = trainer(resumed_value, self.directory/'resumed', resumed_events.append, lambda: False)
        self.assertEqual(full_result['status'], 'completed')
        self.assertEqual(resumed_result['status'], 'completed')
        metric = 'language_cross_entropy_v1' if family == 'language' else 'classification_cross_entropy_accuracy_v1'
        def record(id, value, result, events):
            return dict(id=id, project_id='project', family=family, metric_definition=metric,
                        request=copy.deepcopy(value), result=result, events=events, status=result['status'])
        a = record('continuous', value, full_result, full_events)
        parent = record('partial', value, part_result, part_events)
        b = record('resumed', {**value, 'resume_run_id':parent['id']}, resumed_result, resumed_events)
        b['_verification_lineage'] = [parent]
        return a, b

    def verify(self, a, b, file_b='resumed/checkpoint.pt'):
        return verify_resume_equivalence(self.directory/'full/checkpoint.pt', self.directory/file_b, a, b)

    def change_checkpoint(self, mutation):
        checkpoint = torch.load(self.directory/'resumed/checkpoint.pt', map_location='cpu', weights_only=True)
        mutation(checkpoint)
        torch.save(checkpoint, self.directory/'changed.pt')

    def test_real_dropout_accumulated_adamw_resume_matches_model_optimizer_rng_and_counters(self):
        a, b = self.records()
        proof = self.verify(a, b)
        self.assertTrue(proof['passed'], proof)
        for field in ('model_state', 'optimizer_state', 'rng_state', 'cuda_rng_state', 'tokens', 'microbatches', 'scaler_state'):
            self.assertEqual(proof['checks'][field]['status'], 'equal')
        self.assertGreater(proof['tensors_compared'], 10)
        self.assertGreater(proof['tensor_elements_compared'], 0)
        self.assertEqual(proof['differences'], [])
        self.assertNotIn('abababababa', json.dumps(proof, allow_nan=False))
        self.assertNotIn(str(self.directory), json.dumps(proof))

    def test_classification_schema_one_and_canvas_changes_are_supported(self):
        a, b = self.records('classification')
        b['request']['graph']['nodes'].reverse()
        b['request']['graph']['edges'].reverse()
        for node in b['request']['graph']['nodes']:
            node['position'] = dict(x=55, y=99)
        proof = self.verify(a, b)
        self.assertTrue(proof['passed'], proof)
        self.assertNotIn('tokens', proof['checks'])

    def test_equal_metrics_do_not_replace_actual_weight_and_optimizer_comparisons(self):
        a, b = self.records()
        def alter(saved):
            next(iter(saved['model_state'].values())).reshape(-1)[0] += .001
        self.change_checkpoint(alter)
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['model_state']['status'], 'different')
        self.change_checkpoint(lambda saved: next(iter(saved['optimizer_state']['state'].values()))['exp_avg'].add_(.01))
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['optimizer_state']['status'], 'different')

    def test_missing_legacy_runtime_lineage_and_incomplete_attempts_never_prove_equality(self):
        a, b = self.records()
        self.change_checkpoint(lambda saved: saved.pop('runtime'))
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['tokens']['status'], 'unknown')
        no_lineage = copy.deepcopy(b)
        no_lineage.pop('_verification_lineage')
        proof = self.verify(a, no_lineage)
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['resume_lineage']['status'], 'unknown')
        wrong_lineage = copy.deepcopy(b)
        wrong_lineage['_verification_lineage'][0]['project_id'] = 'another-project'
        self.assertEqual(self.verify(a, wrong_lineage)['checks']['resume_lineage']['status'], 'different')
        wrong_lineage = copy.deepcopy(b)
        wrong_lineage['_verification_lineage'][0]['request']['resume_run_id'] = b['id']
        self.assertFalse(self.verify(a, wrong_lineage)['passed'])
        incomplete = copy.deepcopy(b)
        incomplete['status'] = 'running'
        self.assertFalse(self.verify(a, incomplete)['passed'])

    def test_rng_mismatch_and_nonfinite_final_state_are_rejected(self):
        a, b = self.records()
        self.change_checkpoint(lambda saved: saved['rng_state'].__setitem__(0, saved['rng_state'][0] ^ 1))
        proof = self.verify(a, b, 'changed.pt')
        self.assertEqual(proof['checks']['rng_state']['status'], 'different')
        self.assertFalse(proof['passed'])
        self.change_checkpoint(lambda saved: next(iter(saved['model_state'].values())).reshape(-1).__setitem__(0, float('nan')))
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['model_state']['status'], 'different')
        json.dumps(proof, allow_nan=False)

    def test_same_run_or_another_continuous_run_is_not_a_resume_proof(self):
        a, b = self.records()
        b['id'] = a['id']
        self.assertFalse(self.verify(a, b)['passed'])
        a, b = self.records()
        b['request'].pop('resume_run_id')
        b['events'] = [event for event in b['events'] if event.get('type') != 'resumed']
        self.assertFalse(self.verify(a, b)['passed'])

    def test_equal_saved_weights_do_not_hide_different_protocol_or_settings(self):
        a, b = self.records()
        self.change_checkpoint(lambda saved: saved.update(protocol='another-target-protocol'))
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['protocol']['status'], 'different')
        changed_record = copy.deepcopy(b)
        changed_record['request']['training']['seed'] = 999
        self.change_checkpoint(lambda saved: saved['training'].update(seed=999))
        proof = self.verify(a, changed_record, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['training_settings']['status'], 'different')
        self.change_checkpoint(lambda saved: saved.pop('optimizer_state'))
        proof = self.verify(a, b, 'changed.pt')
        self.assertFalse(proof['passed'])
        self.assertEqual(proof['checks']['optimizer_state']['status'], 'unknown')


if __name__ == '__main__':
    unittest.main()
