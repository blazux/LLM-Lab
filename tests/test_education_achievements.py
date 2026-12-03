"""Achievement criteria require durable measurements and hide locked secrets."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gui/backend'))
from education_achievements import CATALOG_VERSION, DEFINITIONS, evaluate_achievements, public_achievements


def run(id='a', *, family='language', seed=42, chapter='12', project='project', sequence=0):
    value = dict(id=id, project_id=project, chapter_id=chapter, family=family,
        created_at=f'2026-12-02T18:{sequence:02}:00+00:00', finished_at=f'2026-12-02T18:{sequence:02}:30+00:00', status='completed',
        metric_definition='language_cross_entropy_v1' if family == 'language' else 'classification_cross_entropy_accuracy_v1',
        request=dict(graph=dict(nodes=[dict(id='x',kind='embedding',params=dict(vocab_size=7,embedding_dim=8)),
                                          dict(id='activation',kind='activation',params=dict(name='gelu'))], edges=[dict(source='x',target='activation')]),
                     task=dict(dataset='sentences',context_length=8),
                     training=dict(epochs=3,batch_size=8,optimizer='adam',learning_rate=.01,weight_decay=0,device='cpu',seed=seed)),
        result=dict(status='completed',step=20,epoch=3,tokens=400,microbatches=20,parameter_count=1000,
                    dataset_fingerprint='data-known',tokenizer_fingerprint='tokenizer-known',source_fingerprint='sources-known',
                    output_mode='all_real_positions',protocol='document-prefix-left-pad-next-token-v1',metric_definition='language_cross_entropy_v1',
                    evaluation={split:dict(count=count,loss=loss,accuracy=.96) for split,count,loss in [('train',300,1.),('validation',100,1.1),('test',200,1.2)]}),
        events=[dict(type='graph',parameter_count=1000,operations=[])])
    if family == 'classification':
        value['request']['task'] = dict(dataset='digits',normalization='unit',noise=0,train_fraction=.7,validation_fraction=.15)
        for key in ('tokenizer_fingerprint','source_fingerprint','output_mode','protocol'):
            value['result'].pop(key)
    return value


def oom(id, *, sequence=0, device='cuda', message='RuntimeError: CUDA out of memory.', project='project', code='out_of_memory'):
    value = run(id,sequence=sequence,project=project)
    value['status'] = 'error'
    value['request']['training']['device'] = device
    value['error'] = dict(code=code,message=message)
    return value


def profile():
    options = dict(precision='float32',quantization='none',use_cache=False,padding_protocol='compact_causal',device='cpu')
    return dict(baseline=dict(options=options,generated_ids=[4,5,6]),scenarios=[dict(
        options={**options,'use_cache':True},runtime=dict(cache=dict(actual_bytes=128,decode_calls=2)),
        generated_ids=[4,5,6],decoded_token_match=True,compared_logit_steps=3,compared_tokens=3,
        logit_max_abs_difference=1e-6)])


class EducationAchievementTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = {}

    def attach(self, value, type, data, **metadata):
        name = f'{type}/{len(value["events"])}.json'
        value['events'].append(dict(type=type,artifact=name,**metadata))
        self.artifacts[(value['id'],name)] = data
        return name

    def evaluate(self, *values):
        return evaluate_achievements(list(values), lambda id,path:self.artifacts.get((id,path)))

    def earned(self, *values):
        return {row['achievement_id']:row for row in self.evaluate(*values)['candidates']}

    def test_catalogue_is_bilingual_versioned_and_majority_visible(self):
        self.assertEqual(len(DEFINITIONS),22)
        self.assertEqual(len({definition['id'] for definition in DEFINITIONS}),22)
        self.assertEqual(sum(definition['secret'] for definition in DEFINITIONS),3)
        self.assertTrue(CATALOG_VERSION)
        self.assertEqual(CATALOG_VERSION,'2')
        for definition in DEFINITIONS:
            for field in ('title','description','condition'):
                self.assertEqual(set(definition[field]),{'fr','en'})
                self.assertTrue(all(definition[field].values()))
            self.assertTrue(definition['rule_version'])

    def test_locked_secrets_do_not_leak_names_conditions_progress_or_categories(self):
        internal = self.evaluate()
        public = public_achievements(internal,[])
        secrets = [item for item in public if item['secret']]
        self.assertEqual(len(secrets),3)
        for item in secrets:
            self.assertEqual(set(item),{'id','secret','unlocked'})
            self.assertFalse(item['unlocked'])
            self.assertRegex(item['id'],r'^s-[a-f0-9]+$')
        serialized = json.dumps(public,ensure_ascii=False)
        self.assertNotIn('CUDA OOM streak',serialized)
        self.assertNotIn('Ça rentrait',serialized)
        self.assertNotIn('nonfinite',serialized)

    def test_awards_reveal_secrets_preserve_durable_receipts_and_ack_state(self):
        value = run(chapter='01')
        value['events'][0]['parameter_count'] = 1_000_000
        evaluation = self.evaluate(value)
        candidate = next(row for row in evaluation['candidates'] if row['achievement_id']=='s-a7f3c9')
        receipt = dict(candidate,id='award',awarded_at='2026-12-02T18:00:00Z',sources=[dict(run_id='a',chapter_id='01',project_id='project')])
        original = copy.deepcopy(receipt)
        public = public_achievements(evaluation,[receipt])
        item = next(row for row in public if row['id']=='s-a7f3c9')
        self.assertTrue(item['unlocked'])
        self.assertEqual(item['title']['fr'],'Ça rentrait dans ma tête')
        self.assertEqual(item['award']['sources'],receipt['sources'])
        self.assertTrue(item['award']['notification_pending'])
        receipt['acknowledged_at'] = '2026-12-02T18:01:00Z'
        item = next(row for row in public_achievements(evaluation,[receipt]) if row['id']=='s-a7f3c9')
        self.assertFalse(item['award']['notification_pending'])
        self.assertNotIn('notification_pending',original)

    def test_receipt_keeps_the_conditions_that_were_earned_across_catalogue_revisions(self):
        evaluation=self.evaluate(run())
        receipt=next(row for row in evaluation['candidates'] if row['achievement_id']=='first-training')
        original=copy.deepcopy(receipt['definition'])
        revised=next(row for row in evaluation['definitions'] if row['id']=='first-training')
        revised.update(rule_version='2',title=dict(fr='Nouveau titre',en='New title'),condition=dict(fr='Nouvelle règle',en='New rule'))
        item=next(row for row in public_achievements(evaluation,[receipt]) if row['id']=='first-training')
        self.assertEqual(item['rule_version'],'1')
        self.assertEqual(item['condition'],original['condition'])
        self.assertEqual(item['title'],original['title'])

    def test_first_training_requires_actual_updates_and_finite_evaluated_loss(self):
        value = run()
        self.assertIn('first-training',self.earned(value))
        for field,bad in [('step',0),('step',True)]:
            changed = copy.deepcopy(value);changed['result'][field]=bad
            self.assertNotIn('first-training',self.earned(changed))
        for loss in (None,float('nan'),float('inf'),True):
            changed=copy.deepcopy(value);changed['result']['evaluation']['train']['loss']=loss
            self.assertNotIn('first-training',self.earned(changed))
        changed=copy.deepcopy(value);changed['status']='error'
        self.assertNotIn('first-training',self.earned(changed))

    def test_prediction_and_generation_need_saved_computations_not_flags_or_inspection(self):
        classifier = run('classifier',family='classification')
        classifier['achievements']=['used-model']
        self.assertNotIn('used-model',self.earned(classifier))
        self.attach(classifier,'inference',dict(predictions=[dict(label=1,probabilities=[.1,.9])]),mode='predict')
        self.assertIn('used-model',self.earned(classifier))
        generator=run('generator')
        data=dict(generated_ids=[4],steps=[dict(token_id=4,probability=.5)])
        self.attach(generator,'inference',data,mode='inspect')
        self.assertNotIn('used-language-model',self.earned(generator))
        self.attach(generator,'inference',data,mode='generate')
        self.assertIn('used-language-model',self.earned(generator))
        generator['result']['step']=0
        self.assertNotIn('used-language-model',self.earned(generator))

    def test_bad_probabilities_and_empty_generation_do_not_unlock_usage(self):
        for probabilities in ([.7,.7],[float('nan'),.5],[True,False],[]):
            value=run('classifier',family='classification')
            self.attach(value,'inference',dict(predictions=[dict(probabilities=probabilities)]),mode='predict')
            self.assertNotIn('used-model',self.earned(value))
        value=run('generator')
        self.attach(value,'inference',dict(generated_ids=[],steps=[]),mode='generate')
        self.assertNotIn('used-language-model',self.earned(value))

    def test_held_out_progress_and_digit_challenge_keep_strict_conditions(self):
        value=run(family='classification')
        earned=self.earned(value)
        self.assertIn('held-out-evaluation',earned)
        self.assertIn('digits-95',earned)
        public=next(row for row in public_achievements(self.evaluate(value),[]) if row['id']=='digits-95')
        self.assertEqual(public['progress'],dict(current=95,target=95,unit='accuracy_percent'))
        for key,bad in [('noise',False),('normalization','none'),('train_fraction',.8),('personal_samples',[dict(inputs=[0]*64,label=0)])]:
            changed=copy.deepcopy(value);changed['request']['task'][key]=bad
            self.assertNotIn('digits-95',self.earned(changed))
        value['result']['evaluation']['test']['count']=199
        self.assertNotIn('digits-95',self.earned(value))
        value['result']['evaluation']['test']['count']=50
        evaluation=self.evaluate(value)
        self.assertEqual(evaluation['progress']['held-out-evaluation'],dict(current=50,target=100,unit='evaluation_items'))
        self.assertNotIn('held-out-evaluation',self.earned(value))

    def mnist(self):
        value=run(family='classification',chapter='01')
        value['request']['task'].update(dataset='mnist',train_fraction=.9,validation_fraction=.1)
        splits=dict(train=54000,validation=6000,test=10000)
        for split,count in splits.items():
            value['result']['evaluation'][split]['count']=count
        data=dict(dataset='mnist',protocol='official_test_held_out_stratified_training_validation_v1',
                  official_splits=dict(train=60000,test=10000),splits=splits,
                  fingerprint=value['result']['dataset_fingerprint'])
        value['events'].append(dict(type='dataset',artifact='dataset.json'))
        self.artifacts[(value['id'],'dataset.json')]=data
        return value,data

    def test_mnist_requires_complete_matching_official_data_evidence(self):
        value,data=self.mnist()
        candidate=self.earned(value)['mnist-95']
        self.assertEqual(candidate['rule_version'],'1')
        self.assertEqual(candidate['artifact_refs'],[dict(run_id=value['id'],artifact='dataset.json')])
        self.assertEqual(candidate['evidence']['test_count'],10000)
        self.assertEqual(candidate['evidence']['dataset_fingerprint'],data['fingerprint'])
        self.assertNotIn('digits-95',self.earned(value))
        value['result']['evaluation']['test']['accuracy']=.9499
        self.assertNotIn('mnist-95',self.earned(value))
        self.assertAlmostEqual(self.evaluate(value)['progress']['mnist-95']['current'],94.99)
        value['result']['evaluation']['test']['accuracy']=.95
        self.assertIn('mnist-95',self.earned(value))
        self.artifacts.pop((value['id'],'dataset.json'))
        self.assertNotIn('mnist-95',self.earned(value))

    def test_mnist_rejects_fashion_personal_or_changed_protocols(self):
        value,data=self.mnist()
        for key,bad in [('dataset','fashion_mnist'),('only_personal',True),('personal_samples',[dict(inputs=[0]*784,label=0)]),
                        ('noise',False),('normalization','none'),('train_fraction',.7),('validation_fraction',.15)]:
            changed=copy.deepcopy(value);changed['request']['task'][key]=bad
            self.assertNotIn('mnist-95',self.earned(changed))
        for seed in (0,43,42.0):
            changed=copy.deepcopy(value);changed['request']['training']['seed']=seed
            self.assertNotIn('mnist-95',self.earned(changed))
        for key,bad in [('dataset','fashion_mnist'),('protocol','personal_explicit_splits_v1'),
                        ('official_splits',dict(train=54000,test=10000)),('splits',dict(train=54000,validation=6000,test=9999)),
                        ('fingerprint','different'),('protocol',None)]:
            self.artifacts[(value['id'],'dataset.json')]=dict(data,**{key:bad})
            self.assertNotIn('mnist-95',self.earned(value))
        self.artifacts[(value['id'],'dataset.json')]=data
        changed=copy.deepcopy(value);changed['result']['evaluation']['test']['count']=9999
        self.assertNotIn('mnist-95',self.earned(changed))
        changed=copy.deepcopy(value);changed['result']['evaluation']['train']['count']=53999
        self.assertNotIn('mnist-95',self.earned(changed))
        changed=copy.deepcopy(value);changed['events'][-1]['artifact']='unregistered.json'
        self.artifacts[(value['id'],'unregistered.json')]=data
        self.assertNotIn('mnist-95',self.earned(changed))

    def test_legacy_digit_rule_and_receipt_conditions_are_unchanged(self):
        value=run(family='classification')
        candidate=self.earned(value)['digits-95']
        self.assertEqual(candidate['rule_version'],'1')
        self.assertEqual(candidate['evidence']['challenge_protocol'],'bundled-digits-seed42-unit-noise0-splits70-15-v1')
        self.assertNotIn('mnist-95',self.earned(value))
        definition=next(row for row in DEFINITIONS if row['id']=='digits-95')
        self.assertEqual(definition['rule_version'],'1')
        self.assertIn('8×8',definition['condition']['fr'])
        self.assertIn('200',definition['condition']['fr'])

    def corpus(self):
        value=run()
        docs=[dict(text=f'PRIVATE document {i}',source='source',language='fr',license='CC0',split=split) for i,split in enumerate(('train','validation','test'))]
        value['request']['task'].update(dataset='custom_text',documents=docs)
        manifest=[dict(document_id=i,source='source',language='fr',license='CC0',split=doc['split']) for i,doc in enumerate(docs)]
        data=dict(source_manifest=manifest,preparation_report=dict(after_preparation=dict(document_count=3,cross_split_duplicates=dict(exact=[],normalized=[]))))
        self.attach(value,'dataset',data)
        return value,data

    def test_personal_corpus_requires_declared_metadata_three_splits_and_actual_clean_analysis(self):
        value,data=self.corpus()
        self.assertIn('documented-corpus',self.earned(value))
        for key,bad in [('language','und'),('license','unspecified')]:
            original=data['source_manifest'][0][key]
            data['source_manifest'][0][key]=bad
            self.assertNotIn('documented-corpus',self.earned(value))
            data['source_manifest'][0][key]=original
        data['preparation_report']['after_preparation']['cross_split_duplicates']['normalized']=[dict(document_ids=[0,1])]
        self.assertNotIn('documented-corpus',self.earned(value))
        data['preparation_report']['after_preparation']['cross_split_duplicates']['normalized']=[]
        del value['request']['task']['documents'][0]['source']
        self.assertNotIn('documented-corpus',self.earned(value))

    def test_missing_corpus_analysis_is_unknown_and_receipts_omit_personal_text(self):
        value,data=self.corpus()
        encoded=json.dumps(self.earned(value),ensure_ascii=False)
        self.assertNotIn('PRIVATE',encoded)
        self.assertNotIn('CC0',encoded)
        del data['preparation_report']['after_preparation']['cross_split_duplicates']['exact']
        self.assertNotIn('documented-corpus',self.earned(value))

    def test_bpe_badge_requires_actual_merges_and_train_only_data_proof(self):
        value=run()
        value['result']['tokenizer']=dict(type='bpe',merges=[['a','b']])
        data=dict(tokenizer_fit_split='validation')
        self.attach(value,'dataset',data)
        self.assertNotIn('bpe-builder',self.earned(value))
        data['tokenizer_fit_split']='train'
        self.assertIn('bpe-builder',self.earned(value))
        value['result']['tokenizer']['merges']=[]
        self.assertNotIn('bpe-builder',self.earned(value))

    def test_exploration_requires_completed_models_and_compiled_head_sharing(self):
        value=run(chapter='08')
        value['request']['graph']['nodes'] += [dict(id='norm',kind='rms_norm',params=dict(features=8)),
            dict(id='mask1',kind='causal_mask',params={}),dict(id='mask2',kind='causal_mask',params=dict(window_size=4))]
        value['events'][0]['operations']=[
            dict(id='q',kind='split_heads',shape=[None,4,8,2]),
            dict(id='k',kind='repeat_kv',params=dict(repeats=2),shape=[None,4,8,2]),
            dict(id='v',kind='repeat_kv',params=dict(repeats=2),shape=[None,4,8,2]),
            dict(id='scores',kind='attention_scores',inputs=dict(q='q',k='k')),
            dict(id='mask',kind='causal_mask',inputs=dict(input='scores')),
            dict(id='softmax',kind='softmax',inputs=dict(input='mask')),
            dict(id='mix',kind='attention_mix',inputs=dict(weights='softmax',v='v'))]
        earned=self.earned(value)
        self.assertIn('beyond-chapter',earned)
        self.assertIn('attention-calendar',earned)
        self.assertIn('shared-kv',earned)
        value['events'][0]['operations'][-1]['inputs']['v']='q'
        self.assertNotIn('shared-kv',self.earned(value))
        value['status']='error'
        self.assertFalse({'beyond-chapter','attention-calendar','shared-kv'} & set(self.earned(value)))

    def test_cache_badge_requires_complete_trajectory_actual_decode_and_float32(self):
        value=run()
        data=profile()
        self.attach(value,'profile',data)
        self.assertIn('cache-verified',self.earned(value))
        changes=[('compared_logit_steps',2),('decoded_token_match',False),('logit_max_abs_difference',float('nan')),('logit_max_abs_difference',.01),('generated_ids',[4,5])]
        for key,bad in changes:
            previous=data['scenarios'][0][key];data['scenarios'][0][key]=bad
            self.assertNotIn('cache-verified',self.earned(value),key)
            data['scenarios'][0][key]=previous
        data['scenarios'][0]['runtime']['cache']['decode_calls']=1
        self.assertNotIn('cache-verified',self.earned(value))
        data['scenarios'][0]['runtime']['cache']['decode_calls']=2
        data['scenarios'][0]['options']['precision']='bfloat16'
        self.assertNotIn('cache-verified',self.earned(value))

    def comparison(self,a,b):
        return self.attach(b,'comparison',dict(run_a=a['id'],run_b=b['id'],perplexity_comparable=True))

    def test_comparison_requires_two_successful_runs_with_known_matching_data(self):
        a,b=run('a'),run('b',sequence=1)
        self.comparison(a,b)
        self.assertIn('compared-runs',self.earned(a,b))
        b['result']['source_fingerprint']=None
        self.assertNotIn('compared-runs',self.earned(a,b))
        b['result']['source_fingerprint']='other'
        self.assertNotIn('compared-runs',self.earned(a,b))

    def test_ablation_counts_actual_configuration_field_changes_and_ignores_canvas(self):
        a,b=run('a'),run('b',sequence=1)
        b['request']['graph']['nodes'][1]['params']['name']='relu'
        b['request']['graph']['nodes'][0]['position']=dict(x=20,y=30)
        self.comparison(a,b)
        self.assertIn('one-factor',self.earned(a,b))
        b['request']['training']['learning_rate']=.02
        self.assertNotIn('one-factor',self.earned(a,b))

    def test_ignored_extra_request_fields_are_not_computational_ablations(self):
        a,b=run('a'),run('b',sequence=1)
        b['request']['training']['my_note']='PRIVATE'
        self.comparison(a,b)
        self.assertNotIn('one-factor',self.earned(a,b))
        del b['request']['training']['my_note']
        b['request']['graph']['nodes'][0]['params']['unused']=5
        self.assertNotIn('one-factor',self.earned(a,b))

    def test_classification_ignores_language_only_training_knobs_for_ablation(self):
        for field in ('lr_schedule','initialization','gradient_clip','warmup_steps','min_lr_ratio','betas'):
            a,b=run('a',family='classification'),run('b',family='classification',sequence=1)
            b['request']['training'][field]=.1
            self.comparison(a,b)
            self.assertNotIn('one-factor',self.earned(a,b),field)

    def test_unused_constant_schedule_floor_is_not_an_ablation(self):
        a,b=run('a'),run('b',sequence=1)
        b['request']['training']['min_lr_ratio']=.1
        self.comparison(a,b)
        self.assertNotIn('one-factor',self.earned(a,b))

    def test_absent_and_explicit_runtime_defaults_are_the_same_calculation(self):
        cases=[('linear',dict(in_features=8,out_features=8),'bias',True),
               ('layer_norm',dict(features=8),'eps',1e-5),
               ('rms_norm',dict(features=8),'eps',1e-6)]
        for kind,params,key,default in cases:
            a,b=run('a'),run('b',sequence=1)
            for value in (a,b):
                value['request']['graph']['nodes'].append(dict(id='norm',kind=kind,params=copy.deepcopy(params)))
            b['request']['graph']['nodes'][-1]['params'][key]=default
            self.comparison(a,b)
            self.assertNotIn('one-factor',self.earned(a,b),(kind,key))
        a,b=run('a'),run('b',sequence=1)
        b['request']['training']['lr_schedule']='constant'
        self.comparison(a,b)
        self.assertNotIn('one-factor',self.earned(a,b))
        b['request']['training'].update(initialization='default',warmup_steps=0,precision='float32',betas=[.9,.999])
        self.assertNotIn('one-factor',self.earned(a,b))

    def test_shape_dependent_rope_defaults_come_from_compiled_operations(self):
        a,b=run('a'),run('b',sequence=1)
        for value in (a,b):
            value['request']['graph']['nodes'].append(dict(id='rotary',kind='rope',params={}))
            value['events'][0]['operations'].append(dict(id='rotary',kind='rope',params=dict(rotary_dim=4,base=10000),shape=[None,2,8,4]))
        b['request']['graph']['nodes'][-1]['params']['rotary_dim']=4
        self.comparison(a,b)
        self.assertNotIn('one-factor',self.earned(a,b))

    def test_size_tradeoff_requires_matching_budgets_and_validation_counts(self):
        a,b=run('a'),run('b',sequence=1)
        a['result']['parameter_count']=2000
        b['result']['parameter_count']=1000
        a['result']['evaluation']['validation']['loss']=1
        b['result']['evaluation']['validation']['loss']=1.05
        self.comparison(a,b)
        self.assertIn('half-size',self.earned(a,b))
        b['result']['evaluation']['validation']['loss']=1.051
        self.assertNotIn('half-size',self.earned(a,b))
        b['result']['evaluation']['validation']['loss']=1
        b['result']['tokens']=399
        self.assertNotIn('half-size',self.earned(a,b))

    def test_three_seeds_require_fixed_actual_splits_settings_and_budgets(self):
        values=[run(str(seed),seed=seed,sequence=i) for i,seed in enumerate((41,42,43))]
        self.assertIn('three-seeds',self.earned(*values))
        self.assertEqual(self.evaluate(*values[:2])['progress']['three-seeds'],dict(current=2,target=3,unit='seeds'))
        values[2]['result']['dataset_fingerprint']='different_split'
        self.assertNotIn('three-seeds',self.earned(*values))
        values[2]['result']['dataset_fingerprint']='data-known'
        values[2]['result']['microbatches']+=1
        self.assertNotIn('three-seeds',self.earned(*values))

    def test_resuming_without_an_additional_update_does_not_count(self):
        a,b=run('a'),run('b',sequence=1)
        b['request']['resume_run_id']='a'
        b['events'].append(dict(type='resumed',step=20))
        self.assertNotIn('resumed-run',self.earned(a,b))
        b['result']['step']=21
        self.assertIn('resumed-run',self.earned(a,b))

    def test_exact_resume_requires_independent_complete_tensor_verification(self):
        a,b=run('a'),run('b',sequence=1)
        b['request']['resume_run_id']='a'
        data=dict(kind='resume_equivalence',passed=True,run_a='a',run_b='b')
        self.attach(b,'verification',data)
        self.assertNotIn('resume-exact',self.earned(a,b))
        data.update(tensors_compared=10,checks={key:dict(status='equal') for key in ('completed_attempts','continuous_reference','resumed_attempt','resume_lineage','model_state','optimizer_state','rng_state','cuda_rng_state','model_has_parameters')})
        self.assertIn('resume-exact',self.earned(a,b))
        data['checks']['optimizer_state']['status']='different'
        self.assertNotIn('resume-exact',self.earned(a,b))

    def test_cuda_oom_streak_is_project_local_and_broken_by_any_other_terminal_outcome(self):
        values=[oom(str(i),sequence=i) for i in range(3)]
        self.assertIn('s-d2e8b1',self.earned(*reversed(values)))
        values[1]['request']['training']['device']='cpu'
        self.assertNotIn('s-d2e8b1',self.earned(*values))
        values[1]['request']['training']['device']='cuda'
        values[1]['error']['code']='device_error'
        values[1]['error']['message']='CUDA is unavailable.'
        self.assertNotIn('s-d2e8b1',self.earned(*values))
        values[1]=oom('1',sequence=1,project='another')
        self.assertNotIn('s-d2e8b1',self.earned(*values))

    def test_missing_terminal_times_do_not_prove_a_streak(self):
        values=[oom(str(i),sequence=i) for i in range(3)]
        for value in values:
            value.pop('finished_at')
        self.assertNotIn('s-d2e8b1',self.earned(*values))
        values=[oom(str(i),sequence=i) for i in range(3)]
        unknown=oom('unknown',message='CPU allocation failed',device='cpu')
        unknown.pop('finished_at')
        self.assertNotIn('s-d2e8b1',self.earned(*values,unknown))

    def test_concurrent_jobs_use_finish_order_and_terminal_status_fallback(self):
        a,b,c=[oom(id,sequence=i) for i,id in enumerate(('a','b','c'))]
        success=run('success',sequence=3)
        for value,minute in ((a,10),(success,11),(b,12),(c,13)):
            value['finished_at']=f'2026-12-02T18:{minute:02}:00+00:00'
        self.assertNotIn('s-d2e8b1',self.earned(a,b,c,success))
        success['project_id']='other'
        a['events'].append(dict(type='status',status='error',recorded_at=a.pop('finished_at')))
        self.assertIn('s-d2e8b1',self.earned(a,b,c,success))

    def test_success_started_before_oom_is_not_recovery(self):
        failed=oom('failed',sequence=0)
        completed=run('completed',sequence=1)
        failed['finished_at']='2026-12-02T18:02:00+00:00'
        completed['finished_at']='2026-12-02T18:03:00+00:00'
        completed['request']['training']['batch_size']=4
        self.assertNotIn('oom-recovery',self.earned(failed,completed))

    def test_oom_recovery_requires_changed_configuration_and_completed_updates(self):
        failed=oom('failed',sequence=0)
        completed=run('completed',sequence=1)
        completed['request']['training']['device']='cuda'
        self.assertNotIn('oom-recovery',self.earned(failed,completed))
        completed['request']['task']['a_note']='PRIVATE'
        self.assertNotIn('oom-recovery',self.earned(failed,completed))
        completed['request']['training']['batch_size']=4
        earned=self.earned(failed,completed)
        self.assertEqual(earned['oom-recovery']['run_ids'],['failed','completed'])

    def test_secret_events_are_actual_nonfinite_or_validated_parameter_counts(self):
        value=run(chapter='01')
        value['events'][0]['parameter_count']=999_999
        value['error']=dict(code='calculation_error',message='I like NaN jokes')
        self.assertNotIn('s-a7f3c9',self.earned(value))
        self.assertNotIn('s-f4c6a0',self.earned(value))
        value['events'].append(dict(type='nonfinite',stage='loss',loss=None))
        self.assertIn('s-f4c6a0',self.earned(value))

    def test_incomplete_legacy_records_and_missing_artifacts_remain_unproven(self):
        values=[None,{},dict(id='old',status='completed',achievements=['used-model']),dict(id='empty',status='error',events=[dict(type='profile',artifact='missing.json')])]
        evaluation=self.evaluate(*values)
        self.assertEqual(evaluation['candidates'],[])
        json.dumps(evaluation,allow_nan=False)
        value=run()
        value['events'].append(dict(type='profile',artifact='missing.json'))
        evaluation=evaluate_achievements([value],lambda id,path:(_ for _ in ()).throw(FileNotFoundError(path)))
        self.assertNotIn('cache-verified',{row['achievement_id'] for row in evaluation['candidates']})


if __name__ == '__main__':
    unittest.main()
