"""An explicit inference device must be honored even without other runtime options."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
import torch
from education.engine import EducationError
from education.language_training import predict
from test_education_dense import checkpoint


class EducationInferenceDeviceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_device_only_cpu_uses_and_records_cpu_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            checkpoint(path)
            result=predict(path,dict(prompt='a',max_new_tokens=1,temperature=0,seed=42,device='cpu'))
            self.assertEqual(result['runtime']['device'],'cpu')
            self.assertEqual(result['runtime']['precision'],'float32')
            self.assertTrue(all(torch.isfinite(torch.tensor(result['next_token_probabilities']))))

    def test_unavailable_explicit_cuda_cannot_silently_run_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            checkpoint(path)
            with patch('torch.cuda.is_available',return_value=False):
                with self.assertRaises(EducationError) as error:
                    predict(path,dict(prompt='a',max_new_tokens=1,temperature=0,seed=42,device='cuda'))
            self.assertEqual(error.exception.code,'device_unavailable')


if __name__ == '__main__':
    unittest.main()
