"""Initial recipe evaluation honors the same packed-document policy as training."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


class RecipeBaselineMaskTests(unittest.TestCase):
    def test_baseline_passes_document_ids_and_blocks_cross_document_attention_only_when_enabled(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from config import ModelConfig, TrainingConfig
        from experiments import runner
        from model.attention_observer import observe_attention, observing_attention
        from training import train

        with tempfile.TemporaryDirectory(prefix='llmlab-baseline-masks-') as temporary:
            root=Path(temporary)
            (root/'data').mkdir()
            train_path=root/'data/train.jsonl'
            validation_path=root/'data/validation.jsonl'
            train_path.write_text(json.dumps(dict(text='training document'))+'\n')
            validation_path.write_text(''.join(json.dumps(dict(text=text))+'\n' for text in ['a b','c d','a c','b d']))
            runner.write_json(root/'manifest.json',dict(data=dict(train=dict(documents=1),validation=dict(documents=4))))
            words=['[UNK]','[EOS]','[PAD]','a','b','c','d']
            backend=Tokenizer(models.WordLevel(dict(zip(words,range(len(words)))),unk_token='[UNK]'))
            backend.pre_tokenizer=pre_tokenizers.Whitespace()
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]')
            tokenizer.save_pretrained(root/'tokenizer')
            model_config=ModelConfig(tokenizer_name=str(root/'tokenizer'),vocab_size=len(tokenizer),
                d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,d_ff=32,max_seq_len=8)
            recipe=dict(experiment=dict(seed=42,device='cpu'),evaluation=dict(prompts=['a'],max_new_tokens=1,temperature=.8,top_p=.9))
            real_evaluate=train.evaluate_model

            for enabled in [False,True]:
                with self.subTest(use_doc_masks=enabled):
                    config=TrainingConfig(max_steps=1,batch_size=1,gradient_accumulation_steps=1,warmup_steps=0,
                        eval_every=1,eval_steps=1,use_doc_masks=enabled,
                        datasets=[dict(name='json',data_files=str(train_path))],
                        validation_datasets=[dict(name='json',data_files=str(validation_path))])
                    captured={}

                    def evaluate(model,loader,training,vocab_size):
                        batch=next(iter(loader))
                        captured['batch']=batch
                        with observe_attention(model.transformer_blocks[0].attention,0) as observation:
                            result=real_evaluate(model,loader,training,vocab_size)
                        captured['allowed']=observation.allowed
                        captured['matrix']=observation.matrix
                        return result

                    with patch.object(train,'evaluate_model',side_effect=evaluate), patch.object(runner,'samples',return_value=[]):
                        result=runner.baseline(root,recipe,model_config,config,tokenizer)
                    self.assertEqual(len(captured['batch']),3 if enabled else 2)
                    if enabled:
                        docs=captured['batch'][2][0]
                        self.assertGreater(len(docs.unique()),1)
                        self.assertNotEqual(int(docs[3]),int(docs[0]))
                        self.assertFalse(captured['allowed'][3,0])
                        self.assertEqual(float(captured['matrix'][3,0]),0.)
                    else:
                        # Key0 is in the causal past of query3 and remains readable
                        # when isolation across packed documents is disabled.
                        self.assertTrue(captured['allowed'][3,0])
                        self.assertGreater(float(captured['matrix'][3,0]),0.)
                    self.assertFalse(captured['allowed'].triu(1).any())
                    torch.testing.assert_close(captured['matrix'].sum(-1),torch.ones(7))
                    self.assertTrue(math.isfinite(result['metrics']['val_language_loss']))
                    self.assertEqual(json.loads((root/'before.json').read_text())['metrics'],result['metrics'])
                    self.assertFalse(observing_attention())


if __name__=='__main__':
    unittest.main()
