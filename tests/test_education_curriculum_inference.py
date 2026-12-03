"""Numerical sampling and actual preserved before/after model states."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from education.engine import EducationError
from education.language_inference import predict, profile_checkpoint
from education.language_training import load_checkpoint, run_training
from education.sampling import distributions
from test_education_language import request


class CurriculumInferenceTests(unittest.TestCase):
    def test_temperature_top_k_top_p_are_normalized_and_do_not_draw(self):
        values = torch.tensor([.55, .25, .15, .05]).log()
        random_before = torch.get_rng_state().clone()
        result = distributions(values, temperature=1., top_k=3, top_p=.7)
        self.assertTrue(torch.equal(random_before, torch.get_rng_state()))
        for key in ('base', 'temperature', 'top_k', 'final'):
            self.assertAlmostEqual(float(result[key].sum()), 1., places=6)
        self.assertTrue(torch.equal(result['final'].ne(0), torch.tensor([True, True, False, False])))
        torch.testing.assert_close(result['final'], torch.tensor([.6875, .3125, 0, 0]))
        for settings in [dict(temperature=0, top_k=1), dict(temperature=1e-300, top_k=1), dict(temperature=0, top_k=1, top_p=.001)]:
            with self.subTest(settings=settings):
                tied = distributions(torch.zeros(8), **settings)
                self.assertTrue(torch.isfinite(tied['final']).all())
                self.assertEqual(int(tied['final'].argmax()), 0)
                self.assertAlmostEqual(float(tied['final'].sum()), 1.)
        for value in (0, -1, 1.01, float('nan'), True):
            with self.assertRaises(EducationError):
                distributions(values, top_p=value)

    def test_saved_initial_is_real_immutable_and_not_created_for_a_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configuration = request(epochs=2)
            events = []
            result = run_training(configuration, root/'trained', events.append, lambda:False)
            initial, final = root/'trained/checkpoints/initial.pt', root/'trained/checkpoint.pt'
            initial_saved, final_saved = load_checkpoint(initial), load_checkpoint(final)
            self.assertEqual(initial_saved['step'], 0)
            self.assertEqual(initial_saved['checkpoint_role'], 'initial')
            self.assertGreater(final_saved['step'], 0)
            self.assertTrue(any(event.get('role') == 'initial' and event['artifact'] == 'checkpoints/initial.pt' for event in events))
            self.assertTrue(any(not torch.equal(initial_saved['model_state'][name], value) for name,value in final_saved['model_state'].items()))
            initial_hash = hashlib.sha256(initial.read_bytes()).hexdigest()
            options = dict(prompt='a', temperature=.8, top_k=4, top_p=.9, max_new_tokens=8, seed=7, device='cpu')
            before = predict(initial, dict(options, checkpoint='initial'))
            after = predict(final, dict(options, checkpoint='final'))
            preview = predict(initial, dict(options, checkpoint='initial', max_new_tokens=0))
            repeated = predict(initial, dict(options, checkpoint='initial'))
            self.assertEqual(before['generated_ids'], repeated['generated_ids'])
            self.assertEqual(before['sampling'], preview['sampling'])
            self.assertEqual(preview['steps'], [])
            self.assertEqual(before['checkpoint_source']['step'], 0)
            self.assertEqual(before['checkpoint_source']['weights_fingerprint'], result['initial_weights_fingerprint'])
            self.assertNotEqual(before['checkpoint_source']['weights_fingerprint'], after['checkpoint_source']['weights_fingerprint'])
            self.assertEqual(initial_hash, hashlib.sha256(initial.read_bytes()).hexdigest())
            self.assertTrue(all(step['sampling']['settings']['top_p'] == .9 for step in before['steps']))
            resumed = copy.deepcopy(configuration)
            resumed.update(resume_from=str(final))
            resumed['training']['epochs'] = 3
            resume_events = []
            run_training(resumed, root/'resumed', resume_events.append, lambda:False)
            self.assertFalse((root/'resumed/checkpoints/initial.pt').exists())
            self.assertFalse(any(event.get('role') == 'initial' for event in resume_events))

    def test_profiler_refuses_cross_checkpoint_scenarios(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            run_training(request(epochs=1), root, lambda event:None, lambda:False)
            result=profile_checkpoint(root/'checkpoint.pt', dict(prompt='a', max_new_tokens=2, seed=42,
                scenarios=[dict(name='wrong_checkpoint', options=dict(checkpoint='initial'))]))
            self.assertEqual(result['checkpoint_source']['selection'], 'final')
            self.assertEqual(result['scenarios'][0]['error']['code'], 'input_error')
