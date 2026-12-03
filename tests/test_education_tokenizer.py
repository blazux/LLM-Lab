"""Tokenizer construction, held-out isolation and document-scoped causal data."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from education.tokenizer import (PAD_ID, UNK_ID, BOS_ID, EOS_ID, TokenizerError,
    fit_tokenizer, encode, decode, token_pieces, tokenizer_inspection)
from education.language_data import LanguageDataError, prepare_language_data, preview_language_dataset


def task(documents=None, tokenizer=None, context=4):
    return dict(dataset='custom_text' if documents is not None else 'names',
                documents=documents or [], tokenizer=tokenizer or dict(type='character'),
                context_length=context, train_fraction=.7, validation_fraction=.15)


class EducationTokenizerTests(unittest.TestCase):
    def test_character_unicode_roundtrip_and_explicit_unknown_never_extend_vocabulary(self):
        state = fit_tokenizer(['été 😀', 'été!', '\n'], dict(type='character'))
        before = json.dumps(state, sort_keys=True)
        ids = encode('été 😀\n', state, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], BOS_ID)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertEqual(decode(ids, state), 'été 😀\n')
        self.assertEqual(encode('Ω', state), [UNK_ID])
        self.assertEqual(decode([UNK_ID], state), '<unk>')
        self.assertEqual(decode([PAD_ID, BOS_ID, EOS_ID], state, skip_special=False), '<pad><bos><eos>')
        self.assertEqual(json.dumps(state, sort_keys=True), before)
        self.assertEqual(state['vocab_size'], len(state['vocab']))
        self.assertEqual(len(set(state['vocab'][:4])), 4)

    def test_byte_tokenizer_covers_unseen_unicode_and_keeps_real_utf8_bytes(self):
        state = fit_tokenizer(['plain'], dict(type='byte'))
        text = 'Été 🌴\n日本語\x00'
        ids = encode(text, state)
        self.assertEqual(ids, [value+4 for value in text.encode('utf-8')])
        self.assertEqual(decode(ids, state), text)
        self.assertEqual(state['vocab_size'], 260)
        self.assertEqual(len(token_pieces(ids, state)), len(ids))
        with self.assertRaises(TokenizerError):
            fit_tokenizer(['plain'], dict(type='byte', vocab_size=10))
        with self.assertRaises(TokenizerError):
            fit_tokenizer(['plain'], dict(type='bpe', vocab_size=259))

    def test_bpe_records_actual_pair_counts_and_preserves_utf8_roundtrip(self):
        documents = ['banana banana', 'banana bandana', 'été été', '😀😀']
        config = dict(type='bpe', vocab_size=280, min_frequency=2)
        state = fit_tokenizer(documents, config)
        self.assertGreater(state['vocab_size'], 260)
        self.assertLessEqual(state['vocab_size'], 280)
        self.assertEqual(state, fit_tokenizer(documents, config))
        base_count = sum(len(text.encode('utf-8')) for text in documents)
        self.assertEqual(state['build_trace'][0]['tokens_before'], base_count)
        first = state['build_trace'][0]
        self.assertEqual(first['pair_count'], 8)  # Three "banana" and one "bandana": two "an" pairs each.
        self.assertEqual(first['left_piece'] + first['right_piece'], 'an')
        for trace in state['build_trace']:
            self.assertLess(trace['tokens_after'], trace['tokens_before'])
            self.assertGreaterEqual(trace['pair_count'], 2)
        for text in documents + ['a never-seen Ω 🌴 sequence']:
            self.assertEqual(decode(encode(text, state), state), text)
        self.assertLess(sum(len(encode(text, state)) for text in documents), base_count)
        inspected = tokenizer_inspection(state, 'banana')
        self.assertEqual(inspected['decoded'], 'banana')
        self.assertEqual(inspected['ids'], encode('banana', state))
        self.assertEqual(inspected['build_trace'], state['build_trace'])

    def test_pairs_never_cross_documents_and_character_budget_is_reported(self):
        state = fit_tokenizer(['a', 'b', 'a', 'b'], dict(type='bpe', vocab_size=270, min_frequency=1))
        self.assertEqual(state['merges'], [])
        self.assertEqual(state['vocab_size'], 260)
        reduced = fit_tokenizer(['aaabc'], dict(type='character', vocab_size=6))
        self.assertEqual(reduced['vocab_size'], 6)
        self.assertEqual(reduced['requested_vocab_size'], 6)
        self.assertEqual(encode('c', reduced), [UNK_ID])
        self.assertEqual(encode('a', reduced), [reduced['vocab'].index('a')])

    def test_serialized_tokenizer_is_sufficient_and_invalid_ids_are_rejected(self):
        original = fit_tokenizer(['echo echo', 'echo'], dict(type='bpe', vocab_size=268))
        saved = json.loads(json.dumps(original))
        self.assertEqual(encode('echo 🌴', saved), encode('echo 🌴', original))
        self.assertEqual(decode(encode('echo 🌴', saved), saved), 'echo 🌴')
        for bad in (-1, saved['vocab_size'], True):
            with self.assertRaises(TokenizerError):
                decode([bad], saved)


class EducationLanguageDataTests(unittest.TestCase):
    def test_personal_documents_augment_the_selected_offline_corpus(self):
        value = dict(dataset='names', context_length=4, train_fraction=.7, validation_fraction=.15,
                     tokenizer=dict(type='character'), documents=[dict(text='Ω personal example',split='train')])
        data = prepare_language_data(value,42)
        self.assertEqual(len(data['preview']['documents']),257)
        self.assertEqual(data['preview']['documents'][-1]['text'],'Ω personal example')
        self.assertEqual(data['preview']['documents'][-1]['split'],'train')
        self.assertIn('Ω',data['tokenizer']['vocab'])

    def test_tokenizer_fits_only_training_documents_and_split_assignments_are_kept(self):
        request = task([dict(text='abba', split='train'), dict(text='ΩΩ', split='validation'), dict(text='Ж', split='test')])
        data = prepare_language_data(request, 42)
        self.assertNotIn('Ω', data['tokenizer']['vocab'])
        self.assertNotIn('Ж', data['tokenizer']['vocab'])
        self.assertEqual(data['preview']['tokenizer_fit_split'], 'train')
        self.assertEqual(data['preview']['document_counts'], dict(train=1, validation=1, test=1))
        for name, indexes in data['indices'].items():
            for index in indexes.tolist():
                document = data['preview']['documents'][int(data['example_documents'][index])]
                self.assertEqual(document['split'], name)
        self.assertIn(UNK_ID, data['inputs'][data['indices']['validation']].flatten().tolist())
        self.assertEqual(set(data['indices']['train'].tolist()) & set(data['indices']['test'].tolist()), set())

    def test_every_example_stays_inside_one_document_and_masks_only_left_padding(self):
        request = task([dict(text='ab', split='train'), dict(text='xy', split='test')], context=3)
        data = prepare_language_data(request, 0)
        vocabulary = data['tokenizer']['vocab']
        a, b = vocabulary.index('a'), vocabulary.index('b')
        self.assertEqual(data['inputs'][:3].tolist(), [[PAD_ID, PAD_ID, BOS_ID], [PAD_ID, BOS_ID, a], [BOS_ID, a, b]])
        self.assertEqual(data['targets'][:3].tolist(), [[-100, -100, a], [-100, a, b], [a, b, EOS_ID]])
        self.assertTrue(torch.all(data['targets'][:, -1] >= 0))
        self.assertTrue(torch.equal(data['targets'] == -100, data['inputs'] == PAD_ID))
        for example in data['preview']['examples']:
            ids = data['preview']['documents'][example['document_id']]['ids']
            p = example['position']
            valid_inputs = [id for id in example['input_ids'] if id != PAD_ID]
            self.assertEqual(valid_inputs, ids[max(0,p-3):p])
            self.assertEqual(example['last_target'], ids[p])
            self.assertEqual(example['loss_mask'], [id != -100 for id in example['target_ids']])

    def test_fingerprints_are_deterministic_and_include_real_content_split_and_context(self):
        request = task([dict(text='ababa', split='train'), dict(text='baba', split='validation'), dict(text='abba', split='test')])
        first = prepare_language_data(request, 42)
        second = prepare_language_data(copy.deepcopy(request), 42)
        self.assertEqual(first['fingerprint'], second['fingerprint'])
        torch.testing.assert_close(first['inputs'], second['inputs'])
        changed = copy.deepcopy(request)
        changed['documents'][2]['text'] = 'bbaa'
        self.assertNotEqual(first['fingerprint'], prepare_language_data(changed, 42)['fingerprint'])
        changed = copy.deepcopy(request)
        changed['documents'][1]['split'] = 'test'
        self.assertNotEqual(first['fingerprint'], prepare_language_data(changed, 42)['fingerprint'])
        changed = copy.deepcopy(request)
        changed['context_length'] = 5
        self.assertNotEqual(first['fingerprint'], prepare_language_data(changed, 42)['fingerprint'])

    def test_offline_corpora_have_train_validation_test_and_inspectable_examples(self):
        for name in ('names', 'sentences'):
            request = task()
            request['dataset'] = name
            data = prepare_language_data(request, 42)
            preview = data['preview']
            self.assertTrue(all(preview['document_counts'][split] > 0 for split in ('train','validation','test')))
            self.assertTrue(all(len(data['indices'][split]) > 0 for split in ('train','validation','test')))
            self.assertEqual(data['inputs'].shape, data['targets'].shape)
            self.assertEqual(data['inputs'].shape[1], 4)
            self.assertEqual(len(preview['examples']), data['inputs'].shape[0])
            self.assertIn('MIT', preview['source'])
        invalid = task([dict(text='only heldout', split='test')])
        with self.assertRaises(LanguageDataError):
            prepare_language_data(invalid, 42)


if __name__ == '__main__':
    unittest.main()
