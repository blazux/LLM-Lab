import { beforeEach, describe, expect, it, vi } from 'vitest'
import axios from 'axios'
import { previewLanguageDataset, listLanguageRuns, speculateEducationLanguage, generateEducationLanguage, inspectEducationLanguage } from './education'
vi.mock('axios',()=>({default:{get:vi.fn(),post:vi.fn()}}))
beforeEach(()=>{vi.clearAllMocks();vi.mocked(axios.get).mockResolvedValue({data:{runs:[]}});vi.mocked(axios.post).mockResolvedValue({data:{}})})
describe('advanced education API bindings',()=>{
 it('prepares frozen-tokenizer adaptation data with an explicit base identity',async()=>{await previewLanguageDataset({dataset:'preferences'},42,'base/a');expect(axios.post).toHaveBeenCalledWith('/api/education/dataset-preview',{task:{dataset:'preferences'},seed:42,family:'language',base_run_id:'base/a'})})
 it('lists saved candidates across projects without adding a fake project filter',async()=>{await listLanguageRuns();expect(axios.get).toHaveBeenCalledWith('/api/education/runs',{params:{}})})
 it('sends actual speculation options and preserves the draft identity',async()=>{const options={draft_run_id:'draft',prompt:'Ada',max_new_tokens:8,draft_tokens:3,seed:42};await speculateEducationLanguage('target/id',options);expect(axios.post).toHaveBeenCalledWith('/api/education/runs/target%2Fid/speculate',options)})
 it('passes assistant formatting to generation and inspection without changing raw defaults',async()=>{await generateEducationLanguage('base',{prompt:'2+3=',prompt_mode:'assistant',max_new_tokens:4,temperature:0,seed:42});await inspectEducationLanguage('base','2+3=',{prompt_mode:'assistant'});expect(axios.post).toHaveBeenCalledWith('/api/education/runs/base/generate',expect.objectContaining({prompt:'2+3=',prompt_mode:'assistant'}));expect(axios.post).toHaveBeenCalledWith('/api/education/runs/base/inspect',{prompt:'2+3=',prompt_mode:'assistant'})})
})

it('normalizes missing registry events before summaries reach workshop controls',async()=>{vi.mocked(axios.get).mockResolvedValue({data:{runs:[{id:'failed',family:'language',status:'error'}]}});expect(await listLanguageRuns()).toEqual([{id:'failed',family:'language',status:'error',events:[]}])})
