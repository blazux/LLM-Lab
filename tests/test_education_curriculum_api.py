"""Checkpoint selection is a registry-bound enum, never a client file path."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_education_language_api as legacy


class CurriculumInferenceApiTests(unittest.TestCase):
    def setUp(self):
        legacy.EducationLanguageApiTests.setUp(self)

    def base(self):
        project = legacy.EducationLanguageApiTests.project(self, '13')
        run = self.store.create_run(dict(project_id=project['id'], graph=dict(nodes=[],edges=[]), task=dict(dataset='names'),training={}))
        self.store.update_run(run['id'], status='completed')
        path=self.store.output(run['id'])/'checkpoint.pt';path.write_bytes(b'API boundary fixture only')
        return run,path

    def test_selected_initial_is_resolved_inside_the_registered_attempt(self):
        run,path=self.base();initial=path.parent/'checkpoints/initial.pt';initial.parent.mkdir();initial.write_bytes(b'Initial API boundary fixture')
        self.store.append(run['id'],dict(type='checkpoint',role='initial',artifact='checkpoints/initial.pt',step=0))
        seen=[]
        def execute(command,**kwargs):
            seen.append((Path(command[4]),json.loads(Path(command[5]).read_text())))
            return SimpleNamespace(returncode=0,stdout=json.dumps(dict(generated_ids=[4],checkpoint_source=dict(selection='initial',step=0))),stderr='')
        options=dict(prompt='a',max_new_tokens=2,temperature=.8,top_p=.9,seed=42,checkpoint='initial')
        with patch('education_process.subprocess.run',side_effect=execute):
            response=self.client.post('/api/education/runs/'+run['id']+'/generate',json=options)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(seen[0][0],initial.resolve())
        self.assertEqual(seen[0][1]['checkpoint'],'initial')
        self.assertEqual(seen[0][1]['top_p'],.9)
        saved=json.loads((path.parent/response.json()['saved_artifact']).read_text())
        self.assertEqual(saved['options']['checkpoint'],'initial')
        self.assertEqual(saved['checkpoint_source']['step'],0)

    def test_old_attempts_and_arbitrary_paths_never_fall_back_to_final(self):
        run,_=self.base()
        options=dict(prompt='a',max_new_tokens=2,temperature=.8,seed=42)
        for checkpoint in ('initial','../../other.pt','/tmp/model.pt'):
            response=self.client.post('/api/education/runs/'+run['id']+'/generate',json=dict(options,checkpoint=checkpoint))
            self.assertEqual(response.status_code,422,response.text)
        for top_p in (0,-.1,1.1):
            response=self.client.post('/api/education/runs/'+run['id']+'/generate',json=dict(options,top_p=top_p))
            self.assertEqual(response.status_code,422,response.text)
        self.assertFalse(any(event.get('type')=='inference' for event in self.store.run(run['id'])['events']))

    def test_initial_symlink_outside_run_is_refused(self):
        run,path=self.base();initial=path.parent/'checkpoints/initial.pt';initial.parent.mkdir()
        outside=path.parent.parent/'outside.pt';outside.write_bytes(b'outside')
        initial.symlink_to(outside)
        self.store.append(run['id'],dict(type='checkpoint',role='initial',artifact='checkpoints/initial.pt',step=0))
        with self.assertRaises(ValueError):
            self.processes.language_checkpoint(run['id'],'initial')
