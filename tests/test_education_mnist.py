"""MNIST storage, held-out tests, bounded pages and saved preprocessing."""
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from education import engine, image_data
from education.engine import EducationError, dataset_examples, predict, prepare_dataset, preview_dataset, run_training
from test_education_engine import graph


def tiny_corpus(dataset):
    # Ten labels, ten source-training and two source-test examples per label.
    pixels = torch.arange(120*784, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(120, 784)
    labels = torch.tensor([label for label in range(10) for _ in range(10)] + [label for label in range(10) for _ in range(2)])
    return pixels, labels, 100


def task(dataset='mnist', **changes):
    return dict(dataset=dataset, normalization='unit', noise=0, train_fraction=.9, validation_fraction=.1, **changes)


class ImageDataTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix='education-mnist-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.enterContext(patch('education.image_data.read_corpus', side_effect=tiny_corpus))

    def test_summary_has_no_images_and_pages_filter_on_the_backend(self):
        for dataset in ('mnist', 'fashion_mnist'):
            value = task(dataset)
            summary = preview_dataset(value, 42)
            self.assertEqual(summary['examples'], [])
            self.assertEqual(summary['total_examples'], 120)
            self.assertEqual(summary['splits'], dict(train=90, validation=10, test=20))
            self.assertEqual(summary['official_splits'], dict(train=100, test=20))
            self.assertEqual(summary['image'], dict(width=28, height=28, pixel_max=255))
            self.assertEqual(summary['input_features'], 784)
            self.assertEqual(len(summary['class_labels']), 10)
            self.assertLess(len(json.dumps(summary)), 5000)
            data = prepare_dataset(value, 42)
            self.assertEqual(data['raw'].dtype, torch.uint8)
            self.assertIsInstance(data['inputs'], image_data.ImageValues)
            first = dataset_examples(value, 42, limit=1, split='test', label=9)
            self.assertEqual(first['total'], 2)
            self.assertEqual(first['next_offset'], 1)
            self.assertEqual(first['examples'][0]['label'], 9)
            self.assertEqual(first['examples'][0]['split'], 'test')
            second = dataset_examples(value, 42, offset=1, limit=1, split='test', label=9)
            self.assertIsNone(second['next_offset'])
            self.assertNotEqual(first['examples'][0]['index'], second['examples'][0]['index'])
            raw = torch.tensor(first['examples'][0]['inputs'], dtype=torch.float32)
            normalized = torch.tensor(first['examples'][0]['normalized_inputs'])
            torch.testing.assert_close(normalized, raw/255)
            self.assertEqual(first['fingerprint'], summary['fingerprint'])
            self.assertEqual(dataset_examples(value, 42, offset=200)['examples'], [])

    def test_test_source_is_held_out_across_seeds_and_noise_is_page_independent(self):
        value = task(); value['noise'] = 4
        data = prepare_dataset(value, 42)
        other_seed = prepare_dataset(value, 43)
        self.assertEqual(data['indices']['test'].tolist(), list(range(100, 120)))
        self.assertEqual(other_seed['indices']['test'].tolist(), list(range(100, 120)))
        self.assertNotEqual(data['indices']['train'].tolist(), other_seed['indices']['train'].tolist())
        original, _, _ = tiny_corpus('mnist')
        torch.testing.assert_close(data['raw'][data['indices']['test']], original[100:].float())
        index = int(data['indices']['train'][0])
        first = dataset_examples(value, 42, offset=index, limit=1)['examples'][0]
        page = dataset_examples(value, 42, offset=max(0,index-2), limit=5)
        same = next(row for row in page['examples'] if row['index'] == index)
        self.assertEqual(first, same)
        torch.testing.assert_close(torch.tensor(first['normalized_inputs']), data['inputs'][index])
        torch.testing.assert_close(torch.tensor(first['inputs']), data['raw'][index])
        self.assertTrue(bool((data['raw'][index] != original[index].float()).any()))

    def test_personal_splits_are_separate_from_official_images(self):
        value = task(only_personal=True, personal_samples=[dict(inputs=[1.5]*784, label=label, split=split)
            for label,split in [(0,'train'),(1,'train'),(0,'validation'),(1,'test')]])
        summary = preview_dataset(value, 42)
        self.assertEqual(summary['splits'], dict(train=2, validation=1, test=1))
        self.assertEqual(summary['official_splits'], dict(train=0, test=0))
        self.assertEqual(summary['protocol'], 'personal_explicit_splits_v1')
        self.assertEqual(dataset_examples(value,42,split='test')['examples'][0]['inputs'], [1.5]*784)
        mixed = task(personal_samples=value['personal_samples'])
        mixed_summary = preview_dataset(mixed,42)
        self.assertEqual(mixed_summary['official_splits'], dict(train=100,test=20))
        self.assertEqual(mixed_summary['splits'], dict(train=92,validation=11,test=21))

    def test_invalid_page_and_input_values_are_rejected(self):
        value = task()
        for page in [dict(limit=65),dict(limit=0),dict(offset=-1),dict(offset=True),dict(label=10),dict(split='other')]:
            with self.assertRaises(EducationError):
                dataset_examples(value,42,**page)
        for overrides in [dict(train_fraction=.9,validation_fraction=.2),dict(train_fraction=.7,validation_fraction=.15),dict(normalization=''),dict(noise=-1)]:
            invalid = dict(value,**overrides)
            with self.assertRaises(EducationError):
                preview_dataset(invalid,42)

    def test_training_prepares_once_and_exported_prediction_needs_no_corpus(self):
        value = task('fashion_mnist'); value['noise'] = 2
        request = dict(graph=graph(784,10,(8,)),task=value,
            training=dict(epochs=1,batch_size=32,learning_rate=.01,optimizer='sgd',seed=42,weight_decay=0,device='cpu'))
        events = []
        with patch.object(engine,'prepare_dataset',wraps=engine.prepare_dataset) as prepare:
            result = run_training(request,self.folder/'train',events.append,lambda:False)
            self.assertEqual(prepare.call_count,1)
        summary = json.loads((self.folder/'train'/'dataset.json').read_text())
        self.assertEqual(summary['examples'],[])
        self.assertLess((self.folder/'train'/'dataset.json').stat().st_size,5000)
        self.assertEqual(result['evaluation']['test']['count'],20)
        self.assertEqual(result['class_labels'][9],'Ankle boot')
        observation = json.loads((self.folder/'train'/next(row['artifact'] for row in events if row['type']=='observation')).read_text())
        sample = observation['sample']
        example = dataset_examples(value,42,offset=sample['index'],limit=1)['examples'][0]
        self.assertEqual(sample['inputs'],example['inputs'])
        self.assertEqual(sample['normalized_inputs'],example['normalized_inputs'])
        checkpoint = self.folder/'train'/'checkpoint.pt'
        saved = torch.load(checkpoint,weights_only=True)
        self.assertEqual(saved['image'],dict(width=28,height=28,pixel_max=255))
        raw = tiny_corpus('fashion_mnist')[0][101].float().tolist()
        with patch.object(image_data,'read_corpus',side_effect=AssertionError('Prediction must not load a dataset')):
            prediction = predict(checkpoint,[raw])
        torch.testing.assert_close(torch.tensor(prediction['predictions'][0]['normalized_inputs']),torch.tensor(raw)/255)
        self.assertEqual(prediction['class_labels'],saved['class_labels'])
        with self.assertRaises(EducationError):
            predict(checkpoint,[[256]*784])

    def test_resume_with_noise_equals_continuous_training(self):
        value=task();value['noise']=3
        request=dict(graph=graph(784,10,(8,)),task=value,
            training=dict(epochs=2,batch_size=32,learning_rate=.01,optimizer='adam',seed=42,weight_decay=0,device='cpu'))
        run_training(request,self.folder/'continuous',lambda event:None,lambda:False)
        first=copy.deepcopy(request);first['training']['epochs']=1
        run_training(first,self.folder/'first',lambda event:None,lambda:False)
        resumed=copy.deepcopy(request);resumed['resume_from']=str(self.folder/'first'/'checkpoint.pt')
        run_training(resumed,self.folder/'resumed',lambda event:None,lambda:False)
        a=torch.load(self.folder/'continuous'/'checkpoint.pt',weights_only=True)
        b=torch.load(self.folder/'resumed'/'checkpoint.pt',weights_only=True)
        self.assertEqual(a['step'],b['step'])
        for name,value in a['model_state'].items():
            torch.testing.assert_close(value,b['model_state'][name],rtol=0,atol=0)


class IdxIntegrityTests(unittest.TestCase):
    def test_idx_unsigned_bytes_and_invalid_lengths(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'images.gz'
            with gzip.open(path,'wb') as stream:
                stream.write(struct.pack('>IIII',2051,2,2,2)+bytes(range(8)))
            actual=image_data._idx(path,3)
            self.assertEqual(actual.tolist(),[[[0,1],[2,3]],[[4,5],[6,7]]])
            with gzip.open(path,'wb') as stream:
                stream.write(struct.pack('>IIII',2051,2,2,2)+bytes(range(7)))
            with self.assertRaises(EducationError):
                image_data._idx(path,3)

    def test_downloads_are_fixed_checksum_verified_atomic_and_reused(self):
        contents=b'ordinary fixed data resource'
        expected=hashlib.md5(contents).hexdigest()
        resource=dict(image_data.RESOURCES['mnist'],base='https://example.invalid/fixed/',md5=(expected,)*4)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,LLMLAB_IMAGE_DATA_DIR=folder), patch.dict(image_data.RESOURCES,mnist=resource):
            with patch.object(image_data,'urlopen',side_effect=lambda *a,**k:io.BytesIO(contents)) as download:
                directory=image_data.ensure_corpus('mnist')
                self.assertEqual(download.call_count,4)
                image_data.ensure_corpus('mnist')
                self.assertEqual(download.call_count,4)
                self.assertTrue(all((directory/name).read_bytes()==contents for name in image_data.FILES))
                self.assertFalse(list(directory.glob('*.download')))
            for name in image_data.FILES:
                (directory/name).unlink()
            with patch.object(image_data,'urlopen',return_value=io.BytesIO(b'corrupted')):
                with self.assertRaises(EducationError) as error:
                    image_data.ensure_corpus('mnist')
                self.assertEqual(error.exception.code,'dataset_integrity')
                self.assertFalse(list(directory.glob('*.download')))
