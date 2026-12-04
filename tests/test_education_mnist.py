"""MNIST storage, held-out tests, bounded pages and saved preprocessing."""
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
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


def affine(**changes):
    return {**dict(translate_pixels=4,rotation_degrees=15,scale_min=.7,scale_max=1.2),**changes}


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

    def test_float_personal_image_indexing_never_mutates_source_values(self):
        for normalization in ('unit','none'):
            for noise in (0,3):
                raw=torch.full((2,784),127.5)
                original=raw.clone()
                values=image_data.ImageValues(raw,['train','test'],42,noise,normalization)
                for index in (0,slice(0,1),[0],torch.tensor([0]),torch.tensor(0)):
                    values[index]
                    torch.testing.assert_close(raw,original,rtol=0,atol=0)

    def test_disabled_affine_preserves_existing_fingerprint_pages_and_inputs(self):
        value=task()
        original=prepare_dataset(value,42)
        baseline=dataset_examples(value,42,split='train',limit=3)
        for augmentation in (None,{},dict(translate_pixels=0,rotation_degrees=0,scale_min=1,scale_max=1)):
            changed=copy.deepcopy(value);changed['augmentation']=augmentation
            data=prepare_dataset(changed,42)
            self.assertEqual(data['fingerprint'],original['fingerprint'])
            self.assertIsNone(data['augmentation'])
            self.assertIsNone(data['inputs'].augmentation)
            self.assertEqual(dataset_examples(changed,42,split='train',limit=3),baseline)
            with patch.object(image_data.F,'grid_sample',side_effect=AssertionError('identity is not resampled')):
                batch=data['inputs'].training_batch(data['indices']['train'][:3],0)
            torch.testing.assert_close(batch['inputs'],original['inputs'][original['indices']['train'][:3]],rtol=0,atol=0)

    def test_affine_validation_and_fingerprint_record_effective_policy(self):
        value=task(augmentation=affine())
        before=copy.deepcopy(value)
        data=prepare_dataset(value,42)
        self.assertEqual(value,before)
        self.assertNotEqual(data['fingerprint'],prepare_dataset(task(),42)['fingerprint'])
        self.assertEqual(data['augmentation']['protocol'],image_data.AFFINE_PROTOCOL)
        self.assertEqual(data['augmentation']['scope'],'training_updates_only')
        self.assertEqual(data['augmentation']['parameters'],value['augmentation'])
        changed=copy.deepcopy(value);changed['augmentation']['translate_pixels']=3
        self.assertNotEqual(data['fingerprint'],prepare_dataset(changed,42)['fingerprint'])
        invalid=[[],True,'affine',dict(translate_pixels=1),{**affine(),'unknown':1}]
        for key,bad in [('translate_pixels',-1),('translate_pixels',True),('rotation_degrees',float('nan')),('scale_min',0),('scale_max',float('inf')),('scale_max',.5)]:
            item=affine();item[key]=bad;invalid.append(item)
        for augmentation in invalid:
            with self.assertRaises(EducationError,msg=str(augmentation)):
                prepare_dataset(task(augmentation=augmentation),42)
        for dataset in ('digits','circles'):
            with self.assertRaises(EducationError):
                prepare_dataset(dict(dataset=dataset,augmentation=affine()),42)

    def test_affine_is_per_image_per_epoch_batch_independent_and_rng_local(self):
        data=prepare_dataset(task(augmentation=affine()),42)
        indexes=data['indices']['train'][:5]
        rng=torch.get_rng_state().clone()
        first=data['inputs'].training_batch(indexes,0)
        reordered=data['inputs'].training_batch(indexes.flip(0),0)
        one=data['inputs'].training_batch(indexes[2:3],0)
        torch.testing.assert_close(first['inputs'],reordered['inputs'].flip(0),rtol=0,atol=0)
        torch.testing.assert_close(first['inputs'][2:3],one['inputs'],rtol=0,atol=0)
        self.assertEqual(first['augmentation']['sample_parameters'][2],one['augmentation']['sample_parameters'][0])
        second=data['inputs'].training_batch(indexes,1)
        self.assertFalse(torch.equal(first['inputs'],second['inputs']))
        again=data['inputs'].training_batch(indexes,0)
        torch.testing.assert_close(first['inputs'],again['inputs'],rtol=0,atol=0)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)

    def test_affine_never_changes_evaluation_pages_test_or_personal_sources(self):
        added=[dict(inputs=[127.5]*784,label=label,split=split) for label,split in [(0,'train'),(1,'validation'),(2,'test')]]
        base=task(personal_samples=added);base['noise']=3
        value=copy.deepcopy(base);value['augmentation']=affine()
        data=prepare_dataset(value,42);reference=prepare_dataset(base,42)
        source=data['inputs'].raw.clone()
        mixed=torch.cat([data['indices']['train'][:2],data['indices']['validation'][:2],data['indices']['test'][:2]])
        batch=data['inputs'].training_batch(mixed,2)
        torch.testing.assert_close(batch['inputs'][2:],reference['inputs'][mixed[2:]],rtol=0,atol=0)
        self.assertEqual(batch['augmentation']['applied'],[True,True,False,False,False,False])
        for split in ('train','validation','test'):
            indexes=data['indices'][split]
            torch.testing.assert_close(data['inputs'][indexes],reference['inputs'][indexes],rtol=0,atol=0)
            a=dataset_examples(base,42,split=split,limit=3)
            b=dataset_examples(value,42,split=split,limit=3)
            self.assertEqual(a['examples'],b['examples'])
        torch.testing.assert_close(data['inputs'].raw,source,rtol=0,atol=0)
        self.assertEqual(value['personal_samples'],added)

    def test_evaluation_never_calls_the_affine_training_hook(self):
        value=task(augmentation=affine())
        data=prepare_dataset(value,42)
        reference=prepare_dataset(task(),42)
        model=engine.VisualMLP(graph(784,10,(8,)))
        with patch.object(data['inputs'],'training_batch',side_effect=AssertionError('Evaluation must not augment')):
            measured=engine._evaluate(model,data,torch.device('cpu'))
        self.assertEqual(measured,engine._evaluate(model,reference,torch.device('cpu')))

    def test_affine_object_translation_matches_a_one_pixel_shift(self):
        raw=torch.zeros((1,784));raw[0,14*28+14]=255
        config=dict(translate_pixels=1,rotation_degrees=0,scale_min=1,scale_max=1)
        values=image_data.ImageValues(raw,['train'],42,0,'none',config)
        with patch.object(values,'_parameters',return_value=torch.tensor([[0.,1.,1.,0.]])):
            batch=values.training_batch(torch.tensor([0]),0)
        expected=torch.zeros_like(raw);expected[0,14*28+15]=255
        torch.testing.assert_close(batch['raw_inputs'],expected,rtol=0,atol=.001)
        torch.testing.assert_close(batch['original_inputs'],raw,rtol=0,atol=0)

    def test_affine_captures_actual_pixels_policy_and_original_without_changing_inference(self):
        value=task(augmentation=affine());value['noise']=2
        request=dict(graph=graph(784,10,(8,)),task=value,
            training=dict(epochs=1,batch_size=32,learning_rate=.01,optimizer='adam',seed=42,weight_decay=0,device='cpu'))
        events=[]
        result=run_training(request,self.folder/'affine',events.append,lambda:False)
        data=prepare_dataset(value,42)
        capture=next(row['artifact'] for row in events if row['type']=='observation')
        observation=json.loads((self.folder/'affine'/capture).read_text())
        sample=observation['sample']
        expected=data['inputs'].training_batch(torch.tensor([sample['index']]),0)
        torch.testing.assert_close(torch.tensor(sample['inputs']),expected['raw_inputs'][0],rtol=0,atol=0)
        torch.testing.assert_close(torch.tensor(sample['normalized_inputs']),expected['inputs'][0],rtol=0,atol=0)
        torch.testing.assert_close(torch.tensor(sample['original_inputs']),data['raw'][sample['index']],rtol=0,atol=0)
        self.assertNotEqual(sample['inputs'],sample['original_inputs'])
        self.assertEqual(sample['augmentation']['epoch'],0)
        self.assertTrue(sample['augmentation']['applied'])
        self.assertEqual(observation['augmentation']['protocol'],image_data.AFFINE_PROTOCOL)
        summary=json.loads((self.folder/'affine'/'dataset.json').read_text())
        saved=torch.load(self.folder/'affine'/'checkpoint.pt',weights_only=True)
        self.assertEqual(saved['augmentation'],summary['augmentation'])
        self.assertEqual(result['augmentation'],summary['augmentation'])
        self.assertEqual(saved['task']['augmentation'],value['augmentation'])
        raw=tiny_corpus('mnist')[0][101].float().tolist()
        with patch.object(image_data.ImageValues,'training_batch',side_effect=AssertionError('No inference augmentation')),patch.object(image_data,'read_corpus',side_effect=AssertionError('No inference dataset')):
            prediction=predict(self.folder/'affine'/'checkpoint.pt',[raw])
            inspected=engine.inspect_neuron(self.folder/'affine'/'checkpoint.pt',dict(inputs=raw,node_id='input',neuron_index=0))
        self.assertEqual(prediction['predictions'][0]['inputs'],raw)
        torch.testing.assert_close(torch.tensor(prediction['predictions'][0]['normalized_inputs']),torch.tensor(raw)/255,rtol=0,atol=0)
        self.assertEqual(inspected['raw_input'],raw[0])

    def test_affine_resume_mid_epoch_with_dropout_matches_continuous_weights_optimizer_and_rng(self):
        value=task(augmentation=affine());value['noise']=2
        construction=graph(784,10,(8,))
        construction['nodes'].insert(3,dict(id='dropout',kind='dropout',params=dict(p=.25)))
        construction['edges']=[dict(source=a['id'],target=b['id']) for a,b in zip(construction['nodes'],construction['nodes'][1:])]
        request=dict(graph=construction,task=value,
            training=dict(epochs=2,batch_size=32,learning_rate=.01,optimizer='adam',seed=42,weight_decay=0,device='cpu'))
        run_training(request,self.folder/'continuous-affine',lambda event:None,lambda:False)
        events=[]
        stopped=run_training(request,self.folder/'partial-affine',events.append,lambda:any(event['type']=='observation' for event in events))
        self.assertEqual(stopped['status'],'stopped')
        self.assertEqual((stopped['epoch'],stopped['next_batch']),(0,1))
        resumed={**request,'resume_from':str(self.folder/'partial-affine'/'checkpoint.pt')}
        run_training(resumed,self.folder/'resumed-affine',lambda event:None,lambda:False)
        a=torch.load(self.folder/'continuous-affine'/'checkpoint.pt',weights_only=True)
        b=torch.load(self.folder/'resumed-affine'/'checkpoint.pt',weights_only=True)
        def exact(aa,bb):
            if isinstance(aa,torch.Tensor):torch.testing.assert_close(aa,bb,rtol=0,atol=0)
            elif isinstance(aa,dict):
                self.assertEqual(set(aa),set(bb))
                for key in aa:exact(aa[key],bb[key])
            elif isinstance(aa,(list,tuple)):
                self.assertEqual(len(aa),len(bb))
                for av,bv in zip(aa,bb):exact(av,bv)
            else:self.assertEqual(aa,bb)
        for key in ('model_state','optimizer_state','rng_state','cuda_rng_state','epoch','next_batch','step'):
            exact(a[key],b[key])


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
