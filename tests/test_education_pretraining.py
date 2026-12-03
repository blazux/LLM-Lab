"""Corpus provenance and numerical pretraining contracts for chapters 12–14."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch

from education.comparison import compare_runs
from education.engine import EducationError, _training_config
from education.language_data import LanguageDataError, prepare_language_data
from education.language_model import LanguageGraph
from education.language_training import language_loss, learning_rate_at, load_checkpoint, run_training
from test_education_language import mlp_graph, transformer_graph, request


class EducationPretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix='education-pretraining-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def train(self, value, name='run', stop=lambda: False):
        events = []
        result = run_training(value, self.folder/name, events.append, stop)
        return result, events, load_checkpoint(self.folder/name/'checkpoint.pt')

    def test_analysis_precedes_explicit_filters_and_reports_cross_split_duplicates(self):
        task = request()['task']
        task['documents'] = [dict(text=' A  B ', source='one', language='en', license='MIT', split='train'),
                             dict(text='a b', source='two', language='fr', license='CC0', split='validation'),
                             dict(text=' A  B ', split='test'), dict(text='short', split='train')]
        preview = prepare_language_data(task, 4)['preview']
        self.assertEqual(preview['corpus_analysis']['document_count'], 4)
        self.assertEqual(preview['corpus_analysis']['exact_duplicates'][0]['document_ids'], [0, 2])
        self.assertEqual(preview['corpus_analysis']['normalized_duplicates'][0]['document_ids'], [0, 1, 2])
        self.assertTrue(preview['corpus_analysis']['exact_duplicates'][0]['cross_split'])
        self.assertEqual(preview['corpus_analysis']['languages'], dict(en=1, fr=1, und=2))
        self.assertEqual(preview['corpus_analysis']['licenses']['unspecified'], 2)
        self.assertEqual(preview['preparation_report']['removed'], [])
        task['corpus'] = dict(deduplicate=True, deduplication='normalized', languages=['en', 'fr'], min_characters=3)
        preview = prepare_language_data(task, 4)['preview']
        self.assertEqual(preview['corpus_analysis']['document_count'], 4)
        self.assertEqual(preview['document_counts'], dict(train=1, validation=0, test=0))
        removed = preview['preparation_report']['removed']
        self.assertEqual(removed[0], dict(document_id=1, reason='duplicate', duplicate_of=0))
        self.assertEqual({row['document_id'] for row in removed}, {1, 2, 3})
        self.assertNotIn('text', preview['source_manifest'][0])
        self.assertEqual(len(preview['source_manifest'][0]['text_sha256']), 64)

    def test_mixture_uses_explicit_weights_only_on_training_and_is_reproducible(self):
        value = request(epochs=1)
        value['task']['documents'][0].update(source='one', weight=2)
        value['task']['documents'][1].update(source='two')
        value['task']['corpus'] = dict(source_weights=dict(one=9, two=1))
        value['training'].update(batch_size=4, max_steps=3)
        data = prepare_language_data(value['task'], 42)
        self.assertAlmostEqual(data['preview']['mixture']['desired_probabilities']['one'], .9)
        self.assertAlmostEqual(data['preview']['mixture']['desired_probabilities']['two'], .1)
        self.assertEqual(data['preview']['document_counts'], dict(train=2, validation=1, test=1))
        a, _, _ = self.train(value, 'a')
        b, _, _ = self.train(value, 'b')
        self.assertEqual(a['source_counts'], b['source_counts'])
        self.assertEqual(sum(a['source_counts'].values()), 12)
        self.assertEqual(a['evaluation']['test']['count'], len(data['indices']['test']))
        value['task']['corpus']['source_weights'] = dict(one=1)
        with self.assertRaises(LanguageDataError):
            prepare_language_data(value['task'], 42)

    def test_blocks_keep_boundaries_and_budget_counts_real_targets(self):
        value = request(transformer_graph(), epochs=2)
        value['task']['example_mode'] = 'blocks'
        data = prepare_language_data(value['task'], 42)
        for document in data['preview']['documents']:
            examples = [row for row in data['preview']['examples'] if row['document_id'] == document['id']]
            self.assertEqual([target for row in examples for target in row['targets'] if target != -100], document['ids'][1:])
        value['training'].update(batch_size=2, accumulation_steps=2, max_tokens=16)
        result, events, saved = self.train(value)
        self.assertLessEqual(result['tokens'], 16)
        self.assertEqual(result['budget_reason'], 'max_tokens')
        self.assertEqual(result['tokens'], sum(row['active_targets'] for row in events if row.get('phase') == 'training'))
        self.assertEqual(saved['runtime']['tokens'], result['tokens'])
        self.assertNotIn('documents', saved['task'])
        self.assertNotIn('text', saved['source_manifest'][0])
        value['graph'] = mlp_graph()
        with self.assertRaises(EducationError):
            self.train(value, 'mlp')

    def test_adamw_accumulation_matches_active_target_weighted_reference(self):
        value = request(transformer_graph(), epochs=1)
        value['training'].update(optimizer='adamw', betas=[.8, .95], weight_decay=.03,
                                 batch_size=3, accumulation_steps=3, max_steps=1)
        torch.manual_seed(42)
        reference = LanguageGraph(value['graph'])
        data = prepare_language_data(value['task'], 42)
        indexes = data['indices']['train']
        indexes = indexes[torch.randperm(len(indexes), generator=torch.Generator().manual_seed(43))][:9]
        optimizer = torch.optim.AdamW(reference.parameters(), lr=.03, betas=(.8, .95), weight_decay=.03)
        language_loss(reference(data['inputs'][indexes]), data['targets'][indexes]).backward()
        optimizer.step()
        result, _, saved = self.train(value)
        self.assertEqual(result['step'], 1)
        self.assertEqual(result['microbatches'], 3)
        self.assertEqual(result['tokens'], int((data['targets'][indexes] != -100).sum()))
        for key, tensor in reference.state_dict().items():
            torch.testing.assert_close(saved['model_state'][key], tensor, rtol=2e-5, atol=2e-7)
        # Lot A retains its original optimizer contract.
        with self.assertRaises(EducationError):
            _training_config(value['training'])

    def test_final_partial_accumulation_is_not_divided_by_requested_window_size(self):
        value = request(epochs=1)
        value['training'].update(optimizer='sgd', learning_rate=.05, batch_size=8, accumulation_steps=9)
        torch.manual_seed(42)
        reference = LanguageGraph(value['graph'])
        data = prepare_language_data(value['task'], 42)
        indexes = data['indices']['train']
        indexes = indexes[torch.randperm(len(indexes), generator=torch.Generator().manual_seed(43))]
        language_loss(reference(data['inputs'][indexes]), data['targets'][indexes]).backward()
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.add_(parameter.grad, alpha=-.05)
        result, _, saved = self.train(value)
        self.assertEqual(result['step'], 1)
        self.assertEqual(result['microbatches'], 3)
        for key, tensor in reference.state_dict().items():
            torch.testing.assert_close(saved['model_state'][key], tensor, rtol=1e-5, atol=1e-7)

    def test_budget_stops_before_update_and_checkpoint_intervals_follow_updates(self):
        value = request(epochs=4)
        value['training'].update(batch_size=4, accumulation_steps=2, max_steps=3,
                                 checkpoint_interval=2, evaluation_interval=2)
        result, events, _ = self.train(value)
        self.assertEqual(result['step'], 3)
        self.assertEqual(result['microbatches'], 6)
        periodic = [row for row in events if row['type'] == 'checkpoint' and row['artifact'].startswith('checkpoints/') and row.get('role') != 'initial']
        self.assertEqual([row['step'] for row in periodic], [2])
        self.assertTrue((self.folder/'run'/periodic[0]['artifact']).exists())
        value['training'].update(max_tokens=7)
        result, _, saved = self.train(value, 'too-small')
        self.assertEqual((result['tokens'], result['step']), (0, 0))
        self.assertEqual(saved['next_batch'], 0)
        self.assertEqual(result['budget_reason'], 'max_tokens')

    def test_schedule_is_by_optimizer_update_and_resume_preserves_dropout_and_budgets(self):
        config = dict(learning_rate=1, lr_schedule='linear', warmup_steps=2, min_lr_ratio=.1)
        self.assertEqual([learning_rate_at(config, step, 6) for step in (1, 2, 3, 6)], [.5, 1, 1, .1])
        config.update(lr_schedule='cosine')
        self.assertAlmostEqual(learning_rate_at(config, 6, 6), .1)
        value = request(mlp_graph(dropout=True), epochs=4)
        value['task']['documents'][0]['weight'] = 2
        value['training'].update(optimizer='adamw', batch_size=3, accumulation_steps=2,
                                 max_steps=7, max_tokens=50, lr_schedule='cosine', warmup_steps=2,
                                 checkpoint_interval=1)
        full, _, full_saved = self.train(value, 'full')
        calls = 0
        def stop():
            nonlocal calls
            calls += 1
            return calls >= 4
        part, _, part_saved = self.train(value, 'partial', stop)
        self.assertEqual(part['status'], 'stopped')
        self.assertEqual(part_saved['runtime']['pending_microbatches'], 0)
        self.assertNotIn('test', part['evaluation'])
        resumed = copy.deepcopy(value)
        resumed['resume_from'] = str(self.folder/'partial'/'checkpoint.pt')
        result, _, resumed_saved = self.train(resumed, 'resumed')
        self.assertEqual((result['step'], result['tokens'], result['microbatches']),
                         (full['step'], full['tokens'], full['microbatches']))
        for key in full_saved['model_state']:
            torch.testing.assert_close(full_saved['model_state'][key], resumed_saved['model_state'][key], rtol=0, atol=0)

    def test_cpu_precision_is_real_and_does_not_initialize_cuda(self):
        value = request(epochs=1)
        value['training'].update(precision='bfloat16', max_steps=1)
        with patch('torch.cuda.get_rng_state_all', side_effect=AssertionError('CPU initialized CUDA')):
            result, events, saved = self.train(value)
        self.assertEqual(result['precision'], 'bfloat16')
        observation = json.loads((self.folder/'run'/next(row['artifact'] for row in events if row['type'] == 'observation')).read_text())
        linear = next(row for row in observation['layers'] if row['kind'] == 'linear')
        self.assertEqual(linear['dtype'], 'bfloat16')
        self.assertEqual(saved['runtime']['precision'], 'bfloat16')
        value['training']['precision'] = 'float16'
        with self.assertRaises(EducationError) as error:
            self.train(value, 'fp16')
        self.assertEqual(error.exception.code, 'precision_error')

    def test_comparison_requires_proven_metadata_and_reports_actual_differences(self):
        a, _, _ = self.train(request(epochs=1), 'a')
        b, _, _ = self.train(request(epochs=2), 'b')
        comparison = compare_runs(dict(id='a', request=request(epochs=1), result=a), dict(id='b', request=request(epochs=2), result=b))
        self.assertTrue(comparison['perplexity_comparable'])
        self.assertEqual(comparison['checks']['requested_budget']['status'], 'different')
        self.assertTrue(any(row['path'] == 'training.epochs' for row in comparison['config_differences']))
        self.assertIsNotNone(comparison['metrics']['test']['values']['perplexity']['delta'])
        del b['tokenizer_fingerprint']
        comparison = compare_runs(dict(result=a), dict(result=b))
        self.assertFalse(comparison['perplexity_comparable'])
        self.assertEqual(comparison['checks']['tokenizer_fingerprint']['status'], 'unknown')
        self.assertIsNone(comparison['metrics']['test']['values']['perplexity']['delta'])
        empty = compare_runs({}, {})
        self.assertFalse(empty['perplexity_comparable'])
        self.assertEqual(empty['checks']['seed']['status'], 'unknown')

    def test_existing_lot_b_fingerprint_and_checkpoint_resume_remain_supported(self):
        value = request(epochs=1)
        data = prepare_language_data(value['task'], 42)
        identity = dict(schema_version=1,
                        documents=[{key: row[key] for key in ('id', 'text', 'split')} for row in data['preview']['documents']],
                        tokenizer=data['tokenizer'], context_length=4,
                        protocol='document-prefix-left-pad-next-token-v1')
        old_fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        self.assertEqual(old_fingerprint, data['fingerprint'])
        _, _, saved = self.train(value, 'old')
        for key in ('runtime', 'source_manifest', 'source_fingerprint', 'protocol'):
            saved.pop(key, None)
        torch.save(saved, self.folder/'old'/'legacy.pt')
        full, _, full_saved = self.train(request(epochs=2), 'full')
        resumed = request(epochs=2)
        resumed['resume_from'] = str(self.folder/'old'/'legacy.pt')
        result, _, resumed_saved = self.train(resumed, 'resumed')
        self.assertEqual(result['tokens'], full['tokens'])
        self.assertEqual(result['microbatches'], full['microbatches'])
        for key in full_saved['model_state']:
            torch.testing.assert_close(full_saved['model_state'][key], resumed_saved['model_state'][key], rtol=0, atol=0)

    def test_resume_can_extend_total_budgets_without_rewriting_schedule_history(self):
        for schedule in ('constant', 'cosine'):
            value = request(epochs=3)
            value['training'].update(batch_size=3, max_steps=3, max_tokens=20,
                                     lr_schedule=schedule, min_lr_ratio=.1, checkpoint_interval=1)
            _, _, _ = self.train(value, schedule)
            extended = copy.deepcopy(value)
            extended['training'].update(max_steps=4, max_tokens=30)
            extended['resume_from'] = str(self.folder/schedule/'checkpoints'/'step-2.pt')
            result, events, saved = self.train(extended, schedule+'-extended')
            self.assertEqual(result['step'], 4)
            if schedule == 'cosine':
                self.assertEqual(result['scheduler_horizon'], 3)
                self.assertAlmostEqual(result['learning_rate'], .003)
            else:
                uninterrupted = copy.deepcopy(extended)
                uninterrupted.pop('resume_from')
                _, _, direct = self.train(uninterrupted, schedule+'-direct')
                for key in saved['model_state']:
                    torch.testing.assert_close(saved['model_state'][key], direct['model_state'][key], rtol=0, atol=0)
            bad = copy.deepcopy(extended)
            bad['training']['max_steps'] = 1
            with self.assertRaises(EducationError) as error:
                self.train(bad, schedule+'-bad')
            self.assertIn('precedes', str(error.exception))
            bad = copy.deepcopy(extended)
            bad['training']['max_tokens'] = 1
            with self.assertRaises(EducationError) as error:
                self.train(bad, schedule+'-bad-tokens')
            self.assertIn('active targets', str(error.exception))

    def test_oom_preserves_the_last_successful_periodic_checkpoint_and_event(self):
        value = request(epochs=1)
        value['training'].update(batch_size=3, checkpoint_interval=1)
        class ExhaustedGraph(LanguageGraph):
            calls = 0
            def forward(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError('CPU allocator: out of memory (synthetic failure)')
                return super().forward(*args, **kwargs)
        events = []
        with patch('education.language_training.LanguageGraph', ExhaustedGraph):
            with self.assertRaises(RuntimeError):
                run_training(value, self.folder/'oom', events.append, lambda: False)
        saved = load_checkpoint(self.folder/'oom'/'checkpoint.pt')
        self.assertEqual(saved['step'], 1)
        self.assertTrue(any(row['type'] == 'oom' and row['step'] == 1 for row in events))
        self.assertTrue((self.folder/'oom'/'checkpoints'/'step-1.pt').exists())


if __name__ == '__main__':
    unittest.main()
