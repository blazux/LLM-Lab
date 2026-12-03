"""Bounded numerical example pages preserve the existing worker boundary."""
import unittest
from unittest.mock import patch

import test_education_language_api as legacy


class ImagePageApiTests(unittest.TestCase):
    def setUp(self):
        legacy.EducationLanguageApiTests.setUp(self)

    def test_numeric_pages_pass_only_validated_filters_to_the_worker(self):
        task=dict(dataset='mnist',normalization='unit',noise=0,train_fraction=.9,validation_fraction=.1)
        expected=dict(examples=[],offset=12,limit=12,total=6000,next_offset=24)
        with patch.object(self.processes,'examples',return_value=expected) as page:
            response=self.client.post('/api/education/dataset-examples',json=dict(task=task,seed=42,offset=12,limit=12,split='validation',label=3))
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json(),expected)
            page.assert_called_once_with(task,42,offset=12,limit=12,split='validation',label=3)
        for invalid in [dict(limit=65),dict(limit=0),dict(offset=-1),dict(split='other'),dict(label=-1),dict(path='/tmp/private')]:
            response=self.client.post('/api/education/dataset-examples',json=dict(task=task,seed=42,**invalid))
            self.assertEqual(response.status_code,422,response.text)
        response=self.client.post('/api/education/dataset-examples',json=dict(task=dict(dataset='names'),seed=42))
        self.assertEqual(response.status_code,422)

    def test_page_worker_errors_remain_reviewable_api_errors(self):
        with patch.object(self.processes,'examples',side_effect=ValueError('Checksum mismatch in fixed resource')):
            response=self.client.post('/api/education/dataset-examples',json=dict(task=dict(dataset='fashion_mnist'),seed=42))
        self.assertEqual(response.status_code,422)
        self.assertIn('Checksum mismatch',response.json()['detail'])
