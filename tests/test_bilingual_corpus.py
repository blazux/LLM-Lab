"""Bounded bilingual corpus selection keeps held-out text out of training."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('bilingual_corpus', ROOT / 'examples/prepare_bilingual_web.py')
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)


class BilingualCorpusTests(unittest.TestCase):
    def test_selection_keeps_whole_unicode_documents_and_normalized_deduplication(self):
        seen = set()
        rows = iter([{'text': None}, {'text': ' '}, {'text': 'école   française'},
                     {'text': 'école française'}, {'text': 'English paragraph\n\nSecond paragraph'}])
        selected, scanned = corpus.select_documents(rows, 2, seen, 0, 100)
        self.assertEqual(scanned, 5)
        self.assertEqual(selected[0]['text'], 'école   française')
        self.assertEqual(selected[1]['text'], 'English paragraph\n\nSecond paragraph')
        with self.assertRaisesRegex(ValueError, 'Only 0 eligible'):
            corpus.select_documents(iter([{'text': 'école française'}]), 1, seen, 0, 100)

    def test_validation_prefix_native_french_test_and_training_are_disjoint(self):
        closed = []
        calls = []
        def loader(name, subset, **kwargs):
            language = 'en' if name == corpus.SOURCES['en']['name'] else 'fr'
            split = kwargs['split']
            calls.append((language, split, kwargs['revision'], kwargs['streaming']))
            values = {('en', 'train'): ['Held out English', 'English training one', 'English training two'],
                      ('fr', 'test'): ['Français réservé'],
                      ('fr', 'train'): ['Held out English', 'Français réservé', 'Français train un', 'Français train deux']}[(language, split)]
            try:
                yield from ({'text': text} for text in values)
            finally:
                closed.append((language, split))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'corpus'
            report = corpus.prepare(output, 2, 1, 0, 100, loader)
            rows = lambda name: [json.loads(line)['text'] for line in (output / name).read_text().splitlines()]
            self.assertEqual(rows('train.jsonl'), ['English training one', 'Français train un', 'English training two', 'Français train deux'])
            self.assertEqual(rows('validation.jsonl'), ['Held out English', 'Français réservé'])
            self.assertFalse(set(rows('train.jsonl')) & set(rows('validation.jsonl')))
            self.assertEqual(report['sources']['fr']['validation']['source_rows_read'], 1)
            self.assertCountEqual(closed, [('en', 'train'), ('fr', 'train'), ('fr', 'test')])
            self.assertEqual([x[:2] for x in calls], [('en', 'train'), ('fr', 'test'), ('fr', 'train')])
            for language, _, revision, streaming in calls:
                self.assertEqual(revision, corpus.SOURCES[language]['revision'])
                self.assertTrue(streaming)
            for name, digest in report['sha256'].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            self.assertEqual(json.loads((output / 'corpus.json').read_text()), report)
            with self.assertRaises(FileExistsError):
                corpus.prepare(output, 2, 1, 0, 100, loader)

    def test_incomplete_selection_fails_and_closes_streams(self):
        closed = []
        def loader(*args, **kwargs):
            try:
                yield {'text': 'only eligible row'}
            finally:
                closed.append(True)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'corpus'
            with self.assertRaisesRegex(ValueError, 'requested 2'):
                corpus.prepare(output, 1, 2, 0, 100, loader)
            self.assertFalse((output / 'corpus.json').exists())
        self.assertTrue(closed)

    def test_invalid_counts_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'corpus'
            with self.assertRaises(ValueError):
                corpus.prepare(output, 0, 1)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
