"""Advanced chapters share the existing project/worker boundary without client file paths."""
import json
from pathlib import Path
import sys
import unittest
import zipfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'gui/backend'))
sys.path.insert(0,str(ROOT/'tests'))
import test_education_language_api as legacy


class EducationAdvancedApiTests(unittest.TestCase):
    def setUp(self):
        legacy.EducationLanguageApiTests.setUp(self)

    def project(self,chapter):
        return legacy.EducationLanguageApiTests.project(self,chapter)

    def base(self):
        project=self.project('10')
        run=self.store.create_run(dict(project_id=project['id'],graph=dict(nodes=[],edges=[]),task=dict(dataset='names'),training={}))
        self.store.update_run(run['id'],status='completed')
        checkpoint=self.store.output(run['id'])/'checkpoint.pt'
        checkpoint.write_bytes(b'API boundary fixture: no model is loaded in this test')
        return run,checkpoint

    def test_all_new_chapters_save_empty_workshops_without_injected_settings(self):
        for number in range(21,45):
            value=self.project(f'{number:02}')
            self.assertEqual(value['graph'],dict(nodes=[],edges=[]))
            self.assertEqual(value['task'],{})
            self.assertEqual(value['training'],{})
            run=self.store.create_run(dict(project_id=value['id'],graph=value['graph'],task={},training={}))
            self.assertEqual(run['family'],'language')
        self.assertEqual(self.client.post('/api/education/projects',json=dict(chapter_id='45')).status_code,422)

    def test_post_preview_missing_or_unknown_base_does_not_read_arbitrary_files(self):
        for body in [dict(task=dict(dataset='conversations'),seed=42),
                     dict(task=dict(dataset='conversations'),seed=42,base_run_id='../../checkpoint.pt')]:
            response=self.client.post('/api/education/dataset-preview',json=body)
            self.assertEqual(response.status_code,422,response.text)

    def test_post_checkpoint_is_resolved_from_a_finished_language_attempt(self):
        base,checkpoint=self.base()
        project=self.project('39')
        request=dict(project_id=project['id'],graph=dict(nodes=[],edges=[]),task=dict(dataset='conversations'),
                     training=dict(stage='lora',base_run_id=base['id']))
        with patch.object(self.processes,'_supervise',lambda id:self.processes._finish(id,dict(status='completed'))):
            response=self.client.post('/api/education/runs',json=request)
            self.assertEqual(response.status_code,200,response.text)
            run=response.json()
        thread=self.processes.active.get(run['id'],{}).get('thread')
        if thread:thread.join(2)
        worker=json.loads((self.store.output(run['id'])/'request.json').read_text())
        self.assertEqual(worker['_post_checkpoints'],dict(base=str(checkpoint.resolve())))
        self.assertNotIn('_post_checkpoints',self.store.run(run['id'])['request'])
        self.assertEqual(run['metric_definition'],'assistant_cross_entropy_v1')
        self.assertEqual(self.client.post('/api/education/runs',json={**request,'_post_checkpoints':{'base':'/tmp/other.pt'}}).status_code,422)

    def test_active_sources_are_not_used_as_model_bases(self):
        base,_=self.base()
        self.store.update_run(base['id'],status='running')
        with self.assertRaisesRegex(ValueError,'Stop'):
            self.processes.language_checkpoint(base['id'])

    def test_post_export_includes_ready_to_run_options_and_redacted_configuration(self):
        from api.education import build_export
        base, checkpoint = self.base()
        base['request']['training']['stage'] = 'sft'
        base['request']['task'].update(conversations=[dict(messages=[dict(role='assistant', content='private fixture')])])
        path = checkpoint.parent/'fixture-export.zip'
        build_export(path, checkpoint, base)
        with zipfile.ZipFile(path) as archive:
            options = json.loads(archive.read('options.json'))
            self.assertEqual(options['prompt_mode'], 'assistant')
            self.assertEqual(options['prompt'], '2+3=')
            self.assertNotIn('private fixture', archive.read('manifest.json').decode())
            self.assertIn('options.json', archive.read('README.txt').decode())

    def test_speculation_rejects_client_checkpoint_paths_and_keeps_saved_trace(self):
        base,_=self.base()
        body=dict(draft_run_id=base['id'],prompt='a',max_new_tokens=3,draft_tokens=2,seed=42)
        result=dict(generated_ids=[4,5],text='ab',rounds=[dict(accepted=1,rejected=1)],exactness=dict(passed=True))
        with patch.object(self.processes,'speculate',return_value=result) as calculate:
            response=self.client.post(f'/api/education/runs/{base["id"]}/speculate',json=body)
            self.assertEqual(response.status_code,200,response.text)
            calculate.assert_called_once_with(base['id'],base['id'],dict(prompt='a',max_new_tokens=3,draft_tokens=2,seed=42,device='cpu'))
        value=response.json()
        saved=json.loads((self.store.output(base['id'])/value['saved_artifact']).read_text())
        self.assertEqual(saved['rounds'],result['rounds'])
        self.assertEqual(saved['inference_mode'],'speculate')
        self.assertTrue(any(event.get('mode')=='speculate' for event in self.store.run(base['id'])['events']))
        self.assertEqual(self.client.post(f'/api/education/runs/{base["id"]}/speculate',json={**body,'draft_checkpoint':'/tmp/model.pt'}).status_code,422)


if __name__=='__main__':unittest.main()
