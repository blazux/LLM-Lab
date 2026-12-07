"""Model exports also work from reproducible source archives dated at the Unix epoch."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from api import education


class ReproducibleSourceExportTests(unittest.TestCase):
    def test_epoch_dated_checkpoint_and_sources_keep_their_contents_in_zip(self):
        with tempfile.TemporaryDirectory(prefix='education-archive-export-') as temporary:
            root = Path(temporary)
            source = root / 'src/education/__init__.py'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'"""Standalone education runtime."""\n')
            checkpoint = root / 'saved.pt'
            checkpoint.write_bytes(b'Checkpoint content is preserved without reserialization.')
            for path in (source, checkpoint):
                os.utime(path, (0, 0))
            destination = root / 'model.zip'
            record = dict(id='epoch-source', metric_definition='classification_cross_entropy',
                          request=dict(graph={}, task={}, training={}))
            with patch.object(education, 'ROOT', root):
                education.build_export(destination, checkpoint, record)
            with zipfile.ZipFile(destination) as archive:
                self.assertEqual(archive.read('checkpoint.pt'), checkpoint.read_bytes())
                self.assertEqual(archive.read('education/__init__.py'), source.read_bytes())
                self.assertEqual(json.loads(archive.read('manifest.json'))['run_id'], 'epoch-source')
                for name in ('checkpoint.pt', 'education/__init__.py'):
                    self.assertEqual(archive.getinfo(name).date_time, (1980, 1, 1, 0, 0, 0))


if __name__ == '__main__':
    unittest.main()
