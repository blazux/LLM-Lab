"""Generation must preserve SFT's BPE segment boundaries and role headers."""
from pathlib import Path
import tempfile
import unittest

import torch
from education.engine import EducationError
from education.language_model import LanguageGraph
from education.language_training import predict
from education.language_inference import profile_checkpoint
from education.post_data import response_tokens, fixed_context
from education.tokenizer import fit_tokenizer, encode, BOS_ID
from test_education_post_training import graph


class AssistantPromptTests(unittest.TestCase):
    def test_assistant_generation_uses_the_same_context_as_supervised_training(self):
        torch.set_num_threads(1)
        text = 'user:\n2+3=\nassistant:\n5'
        tokenizer = fit_tokenizer([text] * 8, dict(type='bpe', vocab_size=290, min_frequency=2))
        prefix, _ = response_tokens('2+3=', '5', tokenizer)
        self.assertNotEqual(prefix, [BOS_ID] + encode('user:\n2+3=\nassistant:\n', tokenizer))
        architecture = graph(tokenizer['vocab_size'], context=32)
        model = LanguageGraph(architecture)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checkpoint.pt'
            torch.save(dict(schema_version=2, family='language', graph=architecture, tokenizer=tokenizer,
                            model_state=model.state_dict(), task={}, training={}, step=0), path)
            result = predict(path, dict(prompt='2+3=', prompt_mode='assistant', max_new_tokens=1, temperature=0))
            self.assertEqual(result['prompt_mode'], 'assistant')
            self.assertEqual(result['observation']['sample']['input_ids'], fixed_context(prefix, 32))
            raw = predict(path, dict(prompt='2+3=', prompt_mode='raw', max_new_tokens=1, temperature=0))
            self.assertEqual(raw['observation']['sample']['input_ids'], fixed_context([BOS_ID]+encode('2+3=',tokenizer), 32))
            with self.assertRaises(EducationError):
                predict(path, dict(prompt='2+3=', prompt_mode='other', max_new_tokens=1))
            profile = profile_checkpoint(path, dict(prompt='2+3=', prompt_mode='assistant',
                max_new_tokens=1, seed=42, scenarios=[dict(name='same', options={}), dict(name='wrong_format', options=dict(prompt_mode='raw'))]))
            self.assertEqual(profile['baseline']['options']['prompt_mode'], 'assistant')
            self.assertEqual(profile['scenarios'][0]['generated_ids'], result['generated_ids'])
            self.assertEqual(profile['scenarios'][1]['error']['code'], 'input_error')
