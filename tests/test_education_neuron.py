"""Targeted neuron evaluation exposes actual complete rows through bounded windows."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from torch.nn import functional as F

from education.engine import EducationError, VisualMLP, inspect_neuron


def saved_model(path, activation='relu', bias=True):
    graph = dict(nodes=[
        dict(id='pixels',kind='input',params=dict(features=64)),
        dict(id='hidden',kind='linear',params=dict(in_features=64,out_features=130,bias=bias)),
        dict(id='activation',kind='activation',params=dict(name=activation)),
        dict(id='dropout',kind='dropout',params=dict(p=.9)),
        dict(id='output',kind='linear',params=dict(in_features=130,out_features=10,bias=bias)),
    ],edges=[dict(source=a,target=b) for a,b in [('pixels','hidden'),('hidden','activation'),('activation','dropout'),('dropout','output')]])
    torch.manual_seed(8)
    model = VisualMLP(graph).eval()
    task = dict(dataset='digits',normalization='unit',noise=0,train_fraction=.7,validation_fraction=.15)
    torch.save(dict(schema_version=1,graph=graph,model_state=model.state_dict(),task=task,epoch=3,step=19),path)
    return model


class EducationNeuronTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.enterContext(torch.no_grad())
        self.temp = self.enterContext(tempfile.TemporaryDirectory(prefix='neuron-inspection-'))
        self.path = Path(self.temp)/'checkpoint.pt'
        self.model = saved_model(self.path)
        self.raw = [float(i%17) for i in range(64)]

    def inspect(self,node='hidden',neuron=0,**options):
        return inspect_neuron(self.path,dict(inputs=self.raw,node_id=node,neuron_index=neuron,**options))

    def test_linear_row_matches_torch_and_uses_saved_preprocessing_and_checkpoint_provenance(self):
        value = self.inspect(neuron=129,input_count=64)
        raw = torch.tensor([self.raw])
        inputs = raw/16
        module = self.model.layers[0]
        expected = F.linear(inputs,module.weight,module.bias)[0,129]
        self.assertEqual(value['total_neurons'],130)
        self.assertEqual(value['total_inputs'],64)
        torch.testing.assert_close(torch.tensor(value['inputs']),inputs[0])
        torch.testing.assert_close(torch.tensor(value['weights']),module.weight[129])
        torch.testing.assert_close(torch.tensor(value['products']),inputs[0]*module.weight[129])
        self.assertAlmostEqual(value['weighted_sum'],float((inputs[0]*module.weight[129]).sum()),places=6)
        self.assertAlmostEqual(value['bias'],float(module.bias[129]),places=6)
        self.assertAlmostEqual(value['preactivation'],float(expected),places=6)
        self.assertAlmostEqual(value['output'],float(expected),places=6)
        self.assertEqual((value['phase'],value['source'],value['device'],value['step'],value['epoch']),('evaluation','checkpoint','cpu',19,3))
        self.assertFalse(value['update_applied'])
        self.assertIsNone(value['gradients'])
        json.dumps(value,allow_nan=False)

    def test_later_input_windows_cover_indices_above_64_and_sum_is_always_complete(self):
        all_windows = [self.inspect('output',neuron=7,input_start=start,input_count=64) for start in (0,64,128)]
        self.assertEqual([row['input_count'] for row in all_windows],[64,64,2])
        self.assertEqual([index for row in all_windows for index in row['input_indices']],list(range(130)))
        with torch.no_grad():
            previous = self.model.layers[2](self.model.layers[1](self.model.layers[0](torch.tensor([self.raw])/16)))[0]
        weights = self.model.layers[3].weight[7].detach()
        torch.testing.assert_close(torch.tensor([x for row in all_windows for x in row['inputs']]),previous)
        torch.testing.assert_close(torch.tensor([x for row in all_windows for x in row['weights']]),weights)
        self.assertEqual({row['weighted_sum'] for row in all_windows},{float((previous*weights).sum())})
        self.assertEqual({row['output'] for row in all_windows},{float(F.linear(previous,self.model.layers[3].weight,self.model.layers[3].bias)[7])})
        self.assertTrue(all(row['weighted_sum_scope']=='all_inputs' for row in all_windows))

    def test_input_activation_and_dropout_are_elementwise_and_do_not_invent_weights(self):
        pixel = self.inspect('pixels',neuron=17)
        self.assertEqual(pixel['raw_input'],self.raw[17])
        self.assertEqual(pixel['output'],self.raw[17]/16)
        self.assertEqual(pixel['inputs'],[self.raw[17]/16])
        for kind,index in [('activation',129),('dropout',129)]:
            value = self.inspect(kind,neuron=index)
            self.assertEqual((value['total_inputs'],value['input_count']), (1,1))
            self.assertIsNone(value['weights']);self.assertIsNone(value['products']);self.assertIsNone(value['bias'])
            if kind=='activation':
                self.assertEqual(value['activation'],'relu')
                self.assertEqual(value['output'],max(0,value['preactivation']))
            else:
                self.assertEqual(value['output'],value['preactivation'])
                self.assertFalse(value['dropout_applied'])
                self.assertEqual(value['dropout_probability'],.9)

    def test_bias_absence_is_distinct_from_zero_and_operations_use_evaluation(self):
        self.model = saved_model(self.path,activation='tanh',bias=False)
        value = self.inspect()
        self.assertIsNone(value['bias'])
        self.assertFalse(value['bias_applied'])
        nonlinear = self.inspect('activation',neuron=101)
        self.assertAlmostEqual(nonlinear['output'],float(torch.tanh(torch.tensor(nonlinear['preactivation']))),places=7)

    def test_invalid_indices_windows_missing_nodes_and_bad_raw_values_are_rejected(self):
        invalids = [dict(neuron_index=True),dict(neuron_index=-1),dict(neuron_index=130),
                    dict(input_start=True),dict(input_start=-1),dict(input_start=64),
                    dict(input_count=True),dict(input_count=0),dict(input_count=65),
                    dict(node_id='not-in-model'),dict(inputs=[0]*63),dict(inputs=[0]*63+[True]),
                    dict(inputs=[0]*63+[float('nan')]),dict(inputs=[0]*63+[17])]
        for extra in invalids:
            with self.subTest(extra=extra),self.assertRaises(EducationError):
                inspect_neuron(self.path,{**dict(inputs=self.raw,node_id='hidden',neuron_index=0),**extra})
        with self.assertRaises(EducationError):
            self.inspect('activation',input_start=1)

    def test_nonfinite_selected_calculation_never_serializes_null_or_a_fake_number(self):
        saved = torch.load(self.path,weights_only=True)
        saved['model_state']['layers.0.weight'][129,2] = float('nan')
        torch.save(saved,self.path)
        with self.assertRaises(EducationError) as error:
            self.inspect(neuron=129)
        self.assertEqual(error.exception.code,'nonfinite')


if __name__=='__main__':
    unittest.main()
