import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import LanguageInvestigations, { inferenceComparisonWarnings } from '../LanguageInvestigations'
import * as api from '../../services/education'
import type { LanguageRun } from '../../services/education'

vi.mock('../../services/education',()=>({generateEducationLanguage:vi.fn(),inspectEducationLanguage:vi.fn(),getEducationArtifact:vi.fn(),educationError:(error:Error)=>error.message}))

const run=(initial=false):LanguageRun=>({id:'model',status:'completed',events:[{type:'checkpoint',artifact:'checkpoint.pt',step:4},...(initial?[{type:'checkpoint',role:'initial',artifact:'checkpoints/initial.pt',step:0}]:[])],request:{graph:{nodes:[],edges:[]},task:{},training:{}},result:{checkpoint:'checkpoint.pt'}})
const result=(options:Record<string,any>={}):Record<string,any>=>({prompt:'Ada',seed:42,requested_new_tokens:3,generated_ids:[4,3],continuation:'a',
  checkpoint_source:{selection:'final',artifact:'checkpoint.pt',step:4,weights_fingerprint:'weights'},
  runtime:{device:'cpu',precision:'float32',quantization:'none',attention_backend:'manual',padding_protocol:'fixed_left_padding'},
  tokenizer:{type:'character',vocab:['<pad>','<unk>','<bos>','<eos>','a']},next_token_probabilities:[0,0,0,.4,.6],
  observation:{phase:'evaluation',sample:{input_ids:[2,4],input_tokens:['<bos>','a'],probabilities:[0,0,0,.4,.6]},layers:[]},
  sampling:{settings:{temperature:1,top_k:0,top_p:1},vocabulary_size:5,retained_count:5,candidates:[{token_id:4,text:'a',piece:'a',logit:1,base_probability:.6,temperature_probability:.6,top_k_probability:.6,probability:1,retained:true},{token_id:3,text:'<eos>',piece:'<eos>',logit:.5,base_probability:.4,temperature_probability:.4,top_k_probability:.4,probability:0,retained:false,removed_by:'top_p'}]},...options})
const fill=(label:string,value:string)=>fireEvent.change(screen.getByLabelText(label),{target:{value}})
const common=()=>{fill('Starting text to compare (optional)','Ada');fill('Shared token budget','3');fill('Shared comparison seed','42')}
const saved=vi.fn<()=>Promise<void>>()

beforeEach(()=>{vi.clearAllMocks();saved.mockResolvedValue();vi.mocked(api.generateEducationLanguage).mockResolvedValue(result());vi.mocked(api.inspectEducationLanguage).mockResolvedValue(result({generated_ids:[],requested_new_tokens:0}));vi.mocked(api.getEducationArtifact).mockResolvedValue(result())})

describe('Native curriculum investigations',()=>{
  it('starts empty and compares two generations with shared model, prompt, seed and budget',async()=>{
    render(<LanguageInvestigations run={run()} chapterId="05" locale="en" disabled={false} onSaved={saved}/>)
    expect((screen.getByLabelText('Shared token budget') as HTMLInputElement).value).toBe('')
    expect((screen.getByRole('button',{name:'Compare generations'}) as HTMLButtonElement).disabled).toBe(true)
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
    common();fill('Temperature A','1');fill('Temperature B','.7');fill('Top-p A (optional)','.5');fill('Top-p B (optional)','.9')
    fireEvent.click(screen.getByRole('button',{name:'Compare generations'}))
    await screen.findByText('Two inferences computed and saved.')
    expect(api.generateEducationLanguage).toHaveBeenNthCalledWith(1,'model',{checkpoint:'final',prompt:'Ada',seed:42,max_new_tokens:3,temperature:1,top_p:.5})
    expect(api.generateEducationLanguage).toHaveBeenNthCalledWith(2,'model',{checkpoint:'final',prompt:'Ada',seed:42,max_new_tokens:3,temperature:.7,top_p:.9})
    expect(screen.getAllByRole('columnheader',{name:'Final'})).toHaveLength(2)
    expect(saved).toHaveBeenCalledWith('model')
  })

  it('previews filtering without requesting a draw or requiring a generation budget',async()=>{
    render(<LanguageInvestigations run={run()} chapterId="07" locale="en" disabled={false} onSaved={saved}/>)
    fill('Temperature A','1');fill('Temperature B','0');fill('Top-p A (optional)','.8')
    fireEvent.click(screen.getByRole('button',{name:'Inspect distributions without sampling'}))
    await waitFor(()=>expect(api.inspectEducationLanguage).toHaveBeenCalledTimes(2))
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
    expect(api.inspectEducationLanguage).toHaveBeenNthCalledWith(1,'model','',{checkpoint:'final',temperature:1,top_p:.8})
    expect(api.inspectEducationLanguage).toHaveBeenNthCalledWith(2,'model','',{checkpoint:'final',temperature:0})
  })

  it('inspects two contexts on the same checkpoint and exposes their actual token inputs',async()=>{
    render(<LanguageInvestigations run={run()} chapterId="08" locale="en" disabled={false} onSaved={saved}/>)
    fill('Context A','Ada finds a');fill('Context B','Ada finds a blue')
    fireEvent.click(screen.getByRole('button',{name:'Inspect both contexts'}))
    await screen.findByText('Same saved model and settings; only the texts change.')
    expect(api.inspectEducationLanguage).toHaveBeenNthCalledWith(1,'model','Ada finds a',{checkpoint:'final'})
    expect(api.inspectEducationLanguage).toHaveBeenNthCalledWith(2,'model','Ada finds a blue',{checkpoint:'final'})
    expect(screen.getByLabelText('A · Effective tokens')).toBeTruthy()
    expect(screen.getAllByText('Activations, positions and attention')).toHaveLength(2)
  })

  it('requires a preserved initial checkpoint and uses the same sampling settings before and after',async()=>{
    const view=render(<LanguageInvestigations run={run()} chapterId="13" locale="en" disabled={false} onSaved={saved}/>)
    expect(screen.getByText(/This attempt has no preserved initial checkpoint/)).toBeTruthy()
    common();fill('Shared comparison temperature','1')
    expect((screen.getByRole('button',{name:'Compute before and after'}) as HTMLButtonElement).disabled).toBe(true)
    view.unmount()
    vi.mocked(api.generateEducationLanguage).mockResolvedValueOnce(result({checkpoint_source:{selection:'initial',step:0,weights_fingerprint:'initial-weights'}})).mockResolvedValueOnce(result())
    render(<LanguageInvestigations run={run(true)} chapterId="13" locale="en" disabled={false} onSaved={saved}/>)
    common();fill('Shared comparison temperature','1');fireEvent.click(screen.getByRole('button',{name:'Compute before and after'}))
    await screen.findByText('Model before and after this training run, using the same settings.')
    expect(api.generateEducationLanguage).toHaveBeenNthCalledWith(1,'model',{checkpoint:'initial',prompt:'Ada',seed:42,max_new_tokens:3,temperature:1})
    expect(api.generateEducationLanguage).toHaveBeenNthCalledWith(2,'model',{checkpoint:'final',prompt:'Ada',seed:42,max_new_tokens:3,temperature:1})
  })

  it('does not start the second calculation or display stale results after controls change',async()=>{
    let resolve!:(value:Record<string,any>)=>void
    vi.mocked(api.generateEducationLanguage).mockImplementationOnce(()=>new Promise(done=>{resolve=done}))
    render(<LanguageInvestigations run={run()} chapterId="05" locale="en" disabled={false} onSaved={saved}/>)
    common();fill('Temperature A','1');fill('Temperature B','1');fireEvent.click(screen.getByRole('button',{name:'Compare generations'}))
    fill('Starting text to compare (optional)','Changed')
    await act(async()=>resolve(result()))
    expect(api.generateEducationLanguage).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('Two inferences computed and saved.')).toBeNull()
    expect(saved).toHaveBeenCalledWith('model')
  })

  it('reopens two stored calculations without inference and refuses to attribute changed weights to sampling',async()=>{
    const value=run();value.events.push({type:'inference',mode:'generate',artifact:'inferences/a.json',prompt:'Ada'},{type:'inference',mode:'generate',artifact:'inferences/b.json',prompt:'Ada'})
    vi.mocked(api.getEducationArtifact).mockResolvedValueOnce(result({checkpoint_source:{selection:'initial',step:0,weights_fingerprint:'initial'}})).mockResolvedValueOnce(result())
    render(<LanguageInvestigations run={value} chapterId="05" locale="en" disabled={false} onSaved={saved}/>)
    fireEvent.click(screen.getByText('Review two saved calculations'))
    fill('Calculation A saved','inferences/a.json');fill('Calculation B saved','inferences/b.json')
    fireEvent.click(screen.getByRole('button',{name:'Review these calculations'}))
    await screen.findByText('Saved calculations reviewed without new inference.')
    expect(screen.getByRole('alert').textContent).toContain('saved weights')
    expect(screen.queryByText('Raw next-token probability differences')).toBeNull()
    expect(api.generateEducationLanguage).not.toHaveBeenCalled();expect(api.inspectEducationLanguage).not.toHaveBeenCalled()
    expect(within(screen.getByRole('article',{name:'A'})).getByText(/Update/)).toBeTruthy()
  })

  it('requires provenance, matching budgets and matching context sampling options',()=>{
    expect(inferenceComparisonWarnings(result(),result(),'sampling')).toEqual([])
    expect(inferenceComparisonWarnings(result(),result({seed:43}),'sampling')).toContain('seed')
    expect(inferenceComparisonWarnings(result(),result({requested_new_tokens:4}),'sampling')).toContain('budget')
    expect(inferenceComparisonWarnings(result(),result({tokenizer:undefined}),'sampling')).toContain('tokenizer')
    expect(inferenceComparisonWarnings(result(),result({sampling:undefined}),'sampling')).toContain('sampling')
    expect(inferenceComparisonWarnings(result(),result({sampling:{settings:{temperature:.5}}}),'context')).toContain('sampling')
    expect(inferenceComparisonWarnings(result(),result(),'training')).toContain('initial_final')
  })
})
