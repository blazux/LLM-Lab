"""Comparisons must respect post-training objectives and evaluation sampling."""
import copy
import unittest

from education.comparison import compare_runs


def record(stage, **training):
    metric = {'sft': 'assistant_cross_entropy_v1', 'dpo': 'preference_dpo_v1', 'grpo': 'arithmetic_grpo_v1'}[stage]
    measured = {'sft': dict(loss=1., cross_entropy=1., perplexity=2.718, accuracy=.5),
                'dpo': dict(loss=.4, preference_accuracy=.75),
                'grpo': dict(loss=.1, verified_reward_mean=.25, kl_estimate=.02)}[stage]
    return dict(family='language', result=dict(family='language', metric_definition=metric,
        dataset_fingerprint='rows', source_fingerprint='source', tokenizer_fingerprint='tokenizer',
        output_mode='sequence', protocol='assistant_v1', training=dict(stage=stage, seed=42, **training),
        evaluation=dict(test=dict(count=8, **measured))))


class PostComparisonTests(unittest.TestCase):
    def test_preference_accuracy_without_perplexity(self):
        a = record('dpo', dpo_beta=.1)
        b = copy.deepcopy(a)
        b['result']['evaluation']['test']['preference_accuracy'] = 1.
        result = compare_runs(a, b)
        self.assertTrue(result['metrics_comparable'])
        self.assertFalse(result['perplexity_comparable'])
        self.assertEqual(result['metrics']['test']['values']['preference_accuracy']['delta'], .25)
        b['result']['training']['dpo_beta'] = .2
        self.assertFalse(compare_runs(a, b)['metrics_comparable'])

    def test_reward_comparison_requires_same_sampling_conditions(self):
        a = record('grpo', grpo_group_size=4, grpo_max_new_tokens=3, grpo_temperature=1., grpo_kl_beta=.01)
        b = copy.deepcopy(a)
        self.assertTrue(compare_runs(a, b)['metrics_comparable'])
        b['result']['training']['seed'] = 43
        result = compare_runs(a, b)
        self.assertFalse(result['metrics_comparable'])
        self.assertIsNone(result['metrics']['test']['values']['verified_reward_mean']['delta'])

    def test_assistant_cross_entropy_remains_comparable(self):
        a = record('sft')
        self.assertTrue(compare_runs(a, copy.deepcopy(a))['perplexity_comparable'])
