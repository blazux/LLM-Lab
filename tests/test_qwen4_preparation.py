"""Qwen4 preparation stays offline, train-only, explicit and untrained."""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
spec = importlib.util.spec_from_file_location('qwen4_preparation_example', ROOT/'examples/qwen4_small_pretraining.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class Qwen4PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='llmlab-qwen4-prepare-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.root/'train.jsonl'
        self.validation = self.root/'validation.jsonl'
        self.train.write_text(json.dumps(dict(text='Training words only.'))+'\n',encoding='utf-8')
        self.validation.write_text(json.dumps(dict(text='A held-out English story.'))+'\n'+
            json.dumps(dict(text='Une histoire française réservée à la validation.'))+'\n',encoding='utf-8')

    def args(self,**changes):
        values = dict(train=self.train,validation=self.validation,output_dir=self.root/'prepared',
            validation_en=None,validation_fr=None,train_documents=None,validation_documents=None,
            steps=200,sequence_length=512,batch_size=1,accumulation=1,seed=42,device='cuda',license='other')
        return argparse.Namespace(**{**values,**changes})

    def test_checked_in_recipe_preserves_exact_graph_and_bilingual_prompts(self):
        from experiments.recipe import dumps_recipe,load_recipe
        recipe = tomllib.loads((ROOT/'recipes/qwen4-small-model.toml').read_text())
        self.assertEqual(recipe['model'],example.architecture(1))
        self.assertEqual(recipe['tokenizer']['vocab_size'],8192)
        self.assertTrue(any("L'enfant" in prompt for prompt in recipe['evaluation']['prompts']))
        recipe['data'].update(train=str(self.train),validation=str(self.validation))
        path = self.root/'recipe.toml'
        path.write_text(dumps_recipe(recipe))
        loaded = load_recipe(path)
        self.assertTrue(loaded['training']['use_doc_masks'])
        self.assertFalse(loaded['training']['use_8bit_optimizer'])
        self.assertEqual(loaded['training']['max_steps'],200)
        self.assertEqual(loaded['model']['n_layers'],16)

    def test_virtual_model_has_the_declared_parameter_count_and_uses_actual_eos(self):
        if importlib.metadata.version('transformers') != '5.20.1':
            self.skipTest('Exact modern-model construction requires the pinned Transformers 5.20.1 runtime.')
        import torch
        from config import ModelConfig
        from model.factory import build_model
        config=ModelConfig(**example.architecture(37),vocab_size=8192,tokenizer_name='local-only')
        with torch.device('meta'):
            model=build_model(config)
        self.assertEqual(model.count_parameters(),204629744)
        self.assertTrue(all(parameter.device.type=='meta' for parameter in model.parameters()))
        ngram=[node for container in config.assembly['nodes']
            for node in container.get('body',{}).get('nodes',[]) if node['kind']=='ngram']
        self.assertEqual([node['params']['eos_id'] for node in ngram],[37])

    def test_preparation_fits_shared_tokenizer_only_on_train_and_writes_registered_request_without_training(self):
        from config import ModelConfig
        rng=random.Random(41)
        words=[''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=10)) for _ in range(12000)]
        # Repeated synthetic words supply enough merge candidates for an 8K vocabulary.
        self.train.write_text(''.join(json.dumps(dict(text=' '.join(words[start:start+200]*2)))+'\n'
            for start in range(0,len(words),200)),encoding='utf-8')
        english=self.root/'en.jsonl'
        french=self.root/'fr.jsonl'
        lines=self.validation.read_text().splitlines()
        english.write_text(lines[0]+'\n')
        french.write_text(lines[1]+'\n')
        with patch.object(example,'prepare_tokenizer',wraps=example.prepare_tokenizer) as fit, \
             patch.object(ModelConfig,'count_params',return_value=example.EXPECTED_PARAMETERS):
            result=example.prepare(self.args(validation_en=english,validation_fr=french))
        self.assertEqual(Path(fit.call_args.args[1]),Path(result['output_dir'])/'data/train.jsonl')
        self.assertFalse(result['training_started'])
        self.assertEqual(result['status'],'prepared')
        self.assertEqual(result['tokenizer']['vocabulary_size'],8192)
        self.assertEqual(result['tokenizer']['eos_token_id'],1)
        self.assertEqual(result['planned_training_tokens'],102200)
        self.assertEqual(result['language_validation']['en']['documents'],1)
        self.assertEqual(result['language_validation']['fr']['documents'],1)
        root=Path(result['output_dir'])
        request=json.loads((root/'training_request.json').read_text())
        self.assertEqual(request['model_cfg']['vocab_size'],8192)
        self.assertEqual(request['training_cfg']['max_steps'],200)
        self.assertEqual(request['training_cfg']['datasets'][0]['data_files'],str(root/'data/train.jsonl'))
        recipe=tomllib.loads((root/'recipe.toml').read_text())
        self.assertEqual(recipe['tokenizer'],dict(type='existing',path=str(root/'tokenizer')))
        self.assertEqual(recipe['model'],example.architecture(1))
        self.assertIn('data/train.jsonl',result['files'])
        self.assertIn('tokenizer/tokenizer.json',result['files'])
        self.assertFalse((root/'checkpoints').exists())
        self.assertFalse((root/'metrics.jsonl').exists())
        self.assertFalse((root/'state.json').exists())
        with self.assertRaises(FileExistsError):
            example.prepare(self.args())

    def test_underfilled_vocabulary_fails_without_claiming_a_prepared_model(self):
        with self.assertRaisesRegex(ValueError,'below the required 8192'):
            example.prepare(self.args())
        saved=json.loads((self.root/'prepared/preparation.json').read_text())
        self.assertEqual(saved['status'],'failed')
        self.assertFalse(saved['training_started'])
        self.assertFalse((self.root/'prepared/model_config.json').exists())

    def test_language_evaluation_must_be_a_subset_of_held_out_documents(self):
        source=self.root/'bad-validation.jsonl'
        source.write_text(self.train.read_text())
        with self.assertRaisesRegex(ValueError,'merged validation split'):
            example.language_validation(source,self.validation,self.root/'evaluation.jsonl')


if __name__=='__main__':
    unittest.main()
