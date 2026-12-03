"""Tokenizer loading only: local fixed vocabularies, no training or model weights."""
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from data import load_tokenizer
import data.data as tokenizer_loader


class TokenizerLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def save_tokenizer(self, directory, vocabulary, pad_token=None):
        backend = Tokenizer(WordLevel(vocabulary, unk_token='[UNK]'))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token='[UNK]', eos_token='[EOS]',
            pad_token=pad_token, model_input_names=['input_ids', 'attention_mask'])
        tokenizer.save_pretrained(directory)
        return tokenizer

    def source(self, name='source', word_id=2, pad_token=None):
        directory = self.root / name
        self.save_tokenizer(directory, {'[UNK]': 0, '[EOS]': 1,
                                       'bonjour': word_id, 'hello': 5 - word_id}, pad_token)
        return directory

    def test_legacy_class_pickle_is_never_executed_or_overwritten(self):
        source = self.source()
        cache = self.root / 'cache'
        cache.mkdir()
        # Importing this removed Transformers module caused the real failure,
        # even when the cached tokenizer belonged to a different source.
        legacy = b'ctransformers.models.llama.tokenization_llama_fast\nLlamaTokenizerFast\n.'
        saved = cache / 'tokenizer.pkl'
        saved.write_bytes(legacy)
        with patch.object(pickle, 'load', side_effect=AssertionError('pickle executed')), \
             patch.object(pickle, 'loads', side_effect=AssertionError('pickle executed')):
            loaded = load_tokenizer(str(source), cache_dir=str(cache))
        self.assertEqual(loaded.encode('bonjour hello'), [2, 3])
        self.assertEqual(saved.read_bytes(), legacy)

    def test_two_sources_do_not_share_an_object_cache(self):
        a, b = self.source('a', 2), self.source('b', 3)
        cache = self.root / 'shared-cache'
        self.assertEqual(load_tokenizer(str(a), str(cache)).encode('bonjour hello'), [2, 3])
        self.assertEqual(load_tokenizer(str(b), str(cache)).encode('bonjour hello'), [3, 2])
        self.assertFalse(cache.exists())

    def test_local_files_are_reread_after_vocabulary_change(self):
        source = self.source()
        self.assertEqual(load_tokenizer(str(source)).encode('bonjour'), [2])
        self.save_tokenizer(source, {'[UNK]': 0, '[EOS]': 1, 'bonjour': 3, 'hello': 2})
        self.assertEqual(load_tokenizer(str(source)).encode('bonjour'), [3])

    def test_relative_paths_follow_the_current_directory(self):
        a, b = self.root / 'first', self.root / 'second'
        self.save_tokenizer(a / 'tokenizer', {'[UNK]': 0, '[EOS]': 1, 'bonjour': 2, 'hello': 3})
        self.save_tokenizer(b / 'tokenizer', {'[UNK]': 0, '[EOS]': 1, 'bonjour': 3, 'hello': 2})
        previous = Path.cwd()
        try:
            os.chdir(a)
            first = load_tokenizer('tokenizer').encode('bonjour')
            os.chdir(b)
            second = load_tokenizer('tokenizer').encode('bonjour')
        finally:
            os.chdir(previous)
        self.assertEqual(first, [2])
        self.assertEqual(second, [3])

    def test_missing_padding_uses_the_existing_eos_without_adding_tokens(self):
        source = self.source()
        loaded = load_tokenizer(str(source))
        self.assertEqual(loaded.pad_token_id, loaded.eos_token_id)
        self.assertEqual(len(loaded), 4)

    def test_existing_padding_is_preserved(self):
        source = self.root / 'padded'
        self.save_tokenizer(source, {'[UNK]': 0, '[EOS]': 1, '[PAD]': 2, 'bonjour': 3}, '[PAD]')
        loaded = load_tokenizer(str(source))
        self.assertEqual(loaded.pad_token_id, 2)
        self.assertEqual(loaded.eos_token_id, 1)
        self.assertEqual(len(loaded), 4)

    def test_hub_identifier_is_delegated_to_the_native_file_cache(self):
        # No Hub request occurs: verify the existing public call contract only.
        sentinel = Mock(pad_token='[PAD]')
        with patch.object(tokenizer_loader.AutoTokenizer, 'from_pretrained', return_value=sentinel) as factory:
            self.assertIs(load_tokenizer('example/model', str(self.root / 'legacy-cache')), sentinel)
            factory.assert_called_once_with('example/model')


if __name__ == '__main__':
    unittest.main()
