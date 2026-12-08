import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { resetCurriculumTestStore } from '../../test-curriculum-store'
import { LanguageTensor } from '../LanguageObservations'
import { CURRICULUM_VERSION } from '../../content/curriculum'
import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { LanguageProject, LanguageRun } from '../../services/education'

let LanguageWorkshop: typeof import('../LanguageWorkshop')['default']

const canvas = vi.hoisted(() => ({ callbacks: [] as { onNodesChange: (changes:any[])=>void; onEdgesChange:(changes:any[])=>void }[] }))
vi.mock('../../services/education', () => ({
  listEducationProjects:vi.fn(),listLanguageProjects:vi.fn(),saveLanguageProject:vi.fn(),listLanguageRuns:vi.fn(),getLanguageRun:vi.fn(),startLanguageRun:vi.fn(),stopEducationRun:vi.fn(),
  getEducationArtifact:vi.fn(),previewLanguageDataset:vi.fn(),generateEducationLanguage:vi.fn(),inspectEducationLanguage:vi.fn(),compareEducationLanguage:vi.fn(),profileEducationLanguage:vi.fn(),speculateEducationLanguage:vi.fn(),
  getEducationProject:vi.fn(),getEducationRun:vi.fn(),verifyEducationResume:vi.fn(),
  educationError:(error:any)=>error?.response?.data?.detail?.message||error.message,
  educationExportUrl:(id:string)=>`/api/education/runs/${id}/export`,educationLogUrl:(id:string)=>`/api/education/runs/${id}/log`,
}))
vi.mock('../../services/achievements',()=>({getEducationAchievements:vi.fn(),acknowledgeEducationAchievements:vi.fn()}))
vi.mock('../FlowControls',()=>({default:()=>null}))
vi.mock('reactflow',()=>({
  default:({nodes,edges,nodeTypes,onNodeClick,onNodesChange,onEdgesChange,onEdgeClick}:any)=>{
    canvas.callbacks.push({onNodesChange,onEdgesChange})
    return <div>{nodes.map((node:any)=>{const Node=nodeTypes[node.type];return <div role="group" aria-label={node.data.title} key={node.id} onClick={event=>onNodeClick?.(event,node)}><Node data={node.data} selected={node.selected}/></div>})}{edges.map((edge:any)=><button key={edge.id} onClick={event=>onEdgeClick?.(event,edge)}>Connection {edge.source} to {edge.target}</button>)}</div>
  },
  Handle:()=>null,Background:()=>null,Controls:()=>null,Position:{Left:'left',Right:'right'},
}))

const project=(chapter='05'):LanguageProject=>({id:'language-project',revision:1,chapter_id:chapter,curriculum_version:CURRICULUM_VERSION,name:'Generator',graph:{nodes:[
  {id:'tokens',kind:'tokens',params:{context_length:2}},{id:'onehot',kind:'one_hot',params:{vocab_size:6}},{id:'flat',kind:'flatten',params:{}},
  {id:'hidden',kind:'linear',params:{in_features:12,out_features:8}},{id:'relu',kind:'activation',params:{name:'relu'}},{id:'out',kind:'linear',params:{in_features:8,out_features:6}},
],edges:[{source:'tokens',target:'onehot',targetHandle:'input'}]},task:{dataset:'names',tokenizer:{type:'character'},context_length:2,train_fraction:.7,validation_fraction:.15},training:{epochs:2,batch_size:2,learning_rate:.003,optimizer:'adamw',seed:42,weight_decay:0,initialization:'default',device:'cpu'}})
const recorded=(id='language-run',chapter='05'):LanguageRun=>({id,project_id:project(chapter).id,chapter_id:chapter,status:'completed',family:'language',request:{graph:project(chapter).graph,task:project(chapter).task,training:project(chapter).training},events:[
  {type:'checkpoint',artifact:'checkpoint.pt',epoch:2,step:4},{type:'observation',artifact:'observations/epoch-1-step-1.json',step:1},{type:'metric',step:4,train_loss:1.2,validation_loss:1.4},
],result:{evaluation:{train:{loss:1.2,perplexity:3.32,count:20},validation:{loss:1.4,perplexity:4.05,count:4}}}})
const observation={phase:'training',sample:{input_ids:[2,4],input_tokens:['<bos>','a'],target_ids:[4,3],target_tokens:['a','<eos>'],loss_mask:[true,true]},layers:[{node_id:'hidden',kind:'linear',activation_shape:[1,8],activations:[.1,.2],weights_before:[[.2]],weights_after:[[.19]],weight_gradients:[[.1]],gradient_norm:.1}]}
const preview={vocab_size:6,context_length:2,vocabulary:['<pad>','<unk>','<bos>','<eos>','a','b'],tokenizer_state:{type:'character',vocab:['<pad>','<unk>','<bos>','<eos>','a','b']},documents:[{id:0,text:'ab'}],examples:[{document_id:0,input_ids:[2,4],pieces:['<bos>','a'],target_ids:[4,5],target_pieces:['a','b'],last_target:5}]}
function draft(chapter:string,p=project(chapter)){
  localStorage.setItem('llmlab-language-draft:'+chapter,JSON.stringify(p))
  vi.mocked(api.listEducationProjects).mockResolvedValue([p as unknown as api.EducationProject])
  vi.mocked(api.getEducationProject).mockResolvedValue(p as unknown as api.EducationProject)
}
async function openChapter(chapter='05'){await act(async()=>{render(<LanguageWorkshop chapterId={chapter} locale="en"/>)})}
function stored(chapter='05'):LanguageProject{return JSON.parse(localStorage.getItem('llmlab-language-draft:'+chapter)!)}
function edit(label:string,value:string){fireEvent.change(screen.getByLabelText(label),{target:{value}})}
function defer<T>(){let resolve!:(value:T)=>void;const promise=new Promise<T>(done=>{resolve=done});return {promise,resolve}}
async function openSaved(chapter='05',runs=[recorded('language-run',chapter)]){
  draft(chapter);vi.mocked(api.listLanguageRuns).mockResolvedValue(runs)
  vi.mocked(api.getLanguageRun).mockImplementation(async id=>runs.find(run=>run.id===id)!)
  await openChapter(chapter);await waitFor(()=>expect(screen.getByRole('status',{name:'Training status'}).textContent).toMatch(/Model ready|model unavailable/))
}
const generate=()=>fireEvent.click(screen.getByRole('button',{name:'Generate'}))

beforeEach(async()=>{
  localStorage.clear();vi.resetAllMocks();canvas.callbacks=[];window.history.replaceState(null,'','/')
  await resetCurriculumTestStore()
  LanguageWorkshop=(await import('../LanguageWorkshop')).default
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({catalog_version:'1',achievements:[],totals:{unlocked:0,total:0,secret:0}})
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockResolvedValue([]);vi.mocked(api.listLanguageProjects).mockResolvedValue([]);vi.mocked(api.listLanguageRuns).mockResolvedValue([])
  vi.mocked(api.getEducationProject).mockResolvedValue(project() as unknown as api.EducationProject)
  vi.mocked(api.previewLanguageDataset).mockResolvedValue(preview)
  vi.mocked(api.getEducationArtifact).mockResolvedValue(observation)
  vi.mocked(api.getLanguageRun).mockResolvedValue(recorded())
  vi.mocked(api.saveLanguageProject).mockImplementation(async value=>({...structuredClone(value),id:value.id||'saved',revision:(value.revision||0)+1}))
  vi.mocked(api.startLanguageRun).mockImplementation(async value=>({id:'failed',status:'error',events:[],request:{graph:value.graph,task:value.task,training:value.training},error:{message:'The graph is empty',code:'empty_graph'}}))
  vi.mocked(api.generateEducationLanguage).mockResolvedValue({text:'generated continuation',steps:[]})
  vi.mocked(api.inspectEducationLanguage).mockResolvedValue({observation})
})

describe('Guided language workshops',()=>{
  it('prepares reading defaults without adding a graph or starting training',async()=>{
    await openChapter('05');
    expect(stored().graph).toEqual({nodes:[],edges:[]});expect(stored().task).toMatchObject({dataset:'names',context_length:8,tokenizer:{type:'character'}})
    expect(stored().training).toMatchObject({optimizer:'adamw',seed:42,weight_decay:0})
    expect(screen.queryByLabelText('Language project name')).toBeNull();expect(screen.queryByLabelText('Language connection source')).toBeNull()
    await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalled());expect(api.startLanguageRun).not.toHaveBeenCalled()
  })
  it('shows concrete vocabulary and flattened dimensions after preparation',async()=>{
    await openChapter('05');
    expect(await screen.findByText(/enter 6 in “Vocabulary size”/)).toBeTruthy()
    expect(screen.getByText(/2 × 6 = 12 values/)).toBeTruthy()
  })
  it('selects a brick by its body and persists manually entered dimensions',async()=>{
    draft('05');await openChapter('05');
    fireEvent.click(screen.getByRole('group',{name:'Tokens'}));fireEvent.change(within(screen.getByRole('complementary')).getByLabelText('Context length'),{target:{value:'7'}})
    expect(stored().graph.nodes[0].params.context_length).toBe(7)
    expect(stored().task.context_length).toBe(2)
  })
  it('adds only the chosen operation and preserves empty connections',async()=>{
    await openChapter('05');fireEvent.click(screen.getByRole('button',{name:'+ Linear'}))
    edit('Input dimension','17');edit('Output dimension','9')
    expect(stored().graph.nodes).toHaveLength(1);expect(stored().graph.nodes[0]).toMatchObject({kind:'linear',params:{in_features:17,out_features:9}})
    expect(stored().graph.edges).toEqual([])
  })
  it('connects graph ports directly without changing entered dimensions',async()=>{
    const p=project();p.graph.edges=[];draft('05',p);await openChapter('05');
    fireEvent.click(within(screen.getByRole('group',{name:'Tokens'})).getByRole('button',{name:/Output/}))
    fireEvent.click(within(screen.getByRole('group',{name:'One-hot'})).getByRole('button',{name:/Input/}))
    expect(stored().graph.edges).toEqual([{source:'tokens',target:'onehot',targetHandle:'input'}]);expect(stored().graph.nodes[1].params.vocab_size).toBe(6)
  })
  it('clears optional mask bounds instead of storing an empty numerical value',async()=>{
    const p=project('18');p.graph.nodes=[{id:'mask',kind:'causal_mask',params:{window_size:4,block_size:8}}];p.graph.edges=[];draft('18',p)
    await openChapter('18');fireEvent.click(screen.getByRole('group',{name:'Causal mask'}));edit('Local window (optional)','');edit('Block size (optional)','')
    expect(stored('18').graph.nodes[0].params).toEqual({})
  })
  it('keeps entered training budgets and precision while preserving guided defaults',async()=>{
    draft('13');await openChapter('13');
    for(const [label,value] of [['Update budget','17'],['Token budget','123'],['Batches per update','3'],['Gradual rate increase (updates)','2'],['Final learning rate fraction','.2'],['Updates between checkpoints','4'],['Compute precision','bfloat16'],['Learning rate schedule','cosine']])edit(label,value)
    fireEvent.click(screen.getByRole('button',{name:'Train'}));await waitFor(()=>expect(api.startLanguageRun).toHaveBeenCalled())
    expect(vi.mocked(api.startLanguageRun).mock.calls[0][0].training).toMatchObject({max_steps:17,max_tokens:123,accumulation_steps:3,warmup_steps:2,min_lr_ratio:.2,checkpoint_interval:4,precision:'bfloat16',lr_schedule:'cosine',seed:42})
  })
  it('adds text with an explicit split and prepares it without another inspector action',async()=>{
    await openChapter('12');edit('Document to add','New training sentence');edit('Document split','validation')
    fireEvent.click(screen.getByRole('button',{name:'Add document'}));fireEvent.click(screen.getByLabelText('Remove duplicates'))
    await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalledWith(expect.objectContaining({documents:[{text:'New training sentence',split:'validation'}],corpus:{deduplicate:true}}),42))
    expect(screen.queryByRole('button',{name:'Build tokenizer and inspect data'})).toBeNull()
  })
  it('keeps tokenizer study separate from training and generation',async()=>{
    await openChapter('07');edit('Tokenizer type','bpe');edit('BPE target size','300')
    await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalledWith(expect.objectContaining({tokenizer:expect.objectContaining({type:'bpe',vocab_size:300})}),42))
    expect(screen.queryByRole('button',{name:'Train'})).toBeNull();expect(screen.queryByRole('button',{name:'Generate'})).toBeNull();expect(stored('07').graph.nodes).toEqual([])
  })
  it('ignores a delayed dataset preview after the selected texts change',async()=>{
    const first=defer<Record<string,any>>();vi.mocked(api.previewLanguageDataset).mockReturnValueOnce(first.promise).mockResolvedValue({...preview,vocab_size:9})
    await openChapter('05');await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalledTimes(1));edit('Training texts','sentences')
    await screen.findByText(/enter 9 in “Vocabulary size”/);await act(async()=>first.resolve({...preview,vocab_size:99}))
    expect(screen.queryByText(/enter 99 in “Vocabulary size”/)).toBeNull();expect(screen.getByText(/enter 9 in “Vocabulary size”/)).toBeTruthy()
  })
  it('surfaces a training error and saves exactly the submitted graph',async()=>{
    draft('05');await openChapter('05');edit('Learning rate','.004');fireEvent.click(screen.getByRole('button',{name:'Train'}))
    expect(await screen.findByText('The graph is empty')).toBeTruthy();expect(api.saveLanguageProject).toHaveBeenCalledTimes(1)
    expect(vi.mocked(api.startLanguageRun).mock.calls[0][0].graph).toEqual(project().graph)
  })
  it('loads the first recorded capture without requiring a slider movement or inference',async()=>{
    await openSaved('06');await waitFor(()=>expect(api.getEducationArtifact).toHaveBeenCalledWith('language-run','observations/epoch-1-step-1.json'))
    expect(screen.getByRole('slider',{name:'Training capture'})).toBeTruthy();expect(api.inspectEducationLanguage).not.toHaveBeenCalled();expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })
  it('sends explicit generation options only when requested',async()=>{
    await openSaved();edit('Prompt','ab');edit('New tokens','5');edit('Temperature','0');generate()
    expect(await screen.findByText('generated continuation')).toBeTruthy()
    expect(api.generateEducationLanguage).toHaveBeenCalledWith('language-run',expect.objectContaining({prompt:'ab',max_new_tokens:5,temperature:0,seed:42,device:'cpu'}))
  })
  it('clears a displayed generation when the input changes',async()=>{
    await openSaved();edit('Prompt','ab');generate();await screen.findByText('generated continuation');edit('Prompt','ba')
    expect(screen.queryByText('generated continuation')).toBeNull()
  })
  it('discards a late generation after its input changes',async()=>{
    const result=defer<Record<string,any>>();vi.mocked(api.generateEducationLanguage).mockReturnValue(result.promise)
    await openSaved();edit('Prompt','ab');generate();edit('Prompt','ba');await act(async()=>result.resolve({text:'stale answer',steps:[]}))
    expect(screen.queryByText('stale answer')).toBeNull()
  })
  it('keeps inspection and generation disabled without a saved model',async()=>{
    const run={...recorded('no-model'),events:[],result:{}};await openSaved('05',[run])
    expect((screen.getByRole('button',{name:'Generate'}) as HTMLButtonElement).disabled).toBe(true)
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })
  it('inspects a prefix without requiring generation controls and can return to training captures',async()=>{
    await openSaved('06');edit('Prompt','ab');fireEvent.click(screen.getByRole('button',{name:'Inspect computation'}))
    await waitFor(()=>expect(api.inspectEducationLanguage).toHaveBeenCalledWith('language-run','ab',expect.objectContaining({device:'cpu'})))
    fireEvent.click(await screen.findByRole('button',{name:'Review training captures'}));expect(screen.getByRole('slider',{name:'Training capture'})).toBeTruthy()
    expect(screen.getByRole('button',{name:'View computation for the entered text'})).toBeTruthy()
    expect(api.inspectEducationLanguage).toHaveBeenCalledTimes(1)
  })
  it('compares selected models explicitly and retains the actual comparability report',async()=>{
    const runs=[recorded('run-A','14'),recorded('run-B','14')];vi.mocked(api.compareEducationLanguage).mockResolvedValue({metrics_comparable:false,compatibility:{unknown:['data']},metric_deltas:{}})
    await openSaved('14',runs);expect(api.compareEducationLanguage).not.toHaveBeenCalled();edit('Baseline to compare','run-B');fireEvent.click(screen.getByRole('button',{name:'Compare'}))
    await waitFor(()=>expect(api.compareEducationLanguage).toHaveBeenCalledWith('run-A','run-B'));expect(screen.getByLabelText('Displayed training')).toBeTruthy()
  })
  it('does not attach a late comparison to a newly selected training',async()=>{
    const result=defer<Record<string,any>>();vi.mocked(api.compareEducationLanguage).mockReturnValue(result.promise)
    const runs=[recorded('run-A','14'),recorded('run-B','14')];await openSaved('14',runs);edit('Baseline to compare','run-B');fireEvent.click(screen.getByRole('button',{name:'Compare'}))
    // Choosing another run while a comparison is pending invalidates its result.
    fireEvent.change(screen.getByLabelText('Displayed training'),{target:{value:'run-B'}})
    await act(async()=>result.resolve({metrics_comparable:false,message:'obsolete report',compatibility:{},metric_deltas:{}}))
    expect(screen.queryByText('obsolete report')).toBeNull()
  })
  it('preserves edits made while automatic project saving is pending',async()=>{
    const saved=defer<LanguageProject>();vi.mocked(api.saveLanguageProject).mockReturnValueOnce(saved.promise)
    draft('05');await openChapter('05');edit('Learning rate','.004');fireEvent.click(screen.getByRole('button',{name:'Train'}));await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalledTimes(1));fireEvent.click(screen.getByRole('button',{name:'+ Linear'}));edit('Output dimension','17')
    await act(async()=>saved.resolve({...vi.mocked(api.saveLanguageProject).mock.calls[0][0],revision:2}));expect(stored().revision).toBeGreaterThanOrEqual(2);expect(stored().graph.nodes).toHaveLength(project().graph.nodes.length+1)
    expect(stored().graph.nodes.slice(-1)[0]?.params.out_features).toBe(17)
  })
  it('keeps added bricks when an older position callback arrives',async()=>{
    draft('05');await openChapter('05');const previous=canvas.callbacks[0]
    fireEvent.click(screen.getByRole('button',{name:'+ Linear'}));const edge=screen.getByRole('button',{name:'Connection tokens to onehot'});fireEvent.click(edge);fireEvent.keyDown(edge,{key:'Delete'});expect(stored().graph.edges).toEqual([]);act(()=>previous.onNodesChange([{id:'tokens',type:'position',position:{x:120,y:180}}]))
    expect(stored().graph.nodes).toHaveLength(project().graph.nodes.length+1);expect(stored().graph.nodes[0].position).toEqual({x:120,y:180});expect(stored().graph.edges).toEqual([])
  })
  it('does not let the diagram delete every operation through ReactFlow removal events',async()=>{
    draft('05');await openChapter('05');act(()=>canvas.callbacks[canvas.callbacks.length-1].onNodesChange([{id:'tokens',type:'remove'}]))
    expect(stored().graph.nodes).toHaveLength(project().graph.nodes.length)
  })
  it('measures cached and uncached generation with identical explicit inputs',async()=>{
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded('base','18')]);vi.mocked(api.getLanguageRun).mockResolvedValue(recorded('base','18'));vi.mocked(api.profileEducationLanguage).mockResolvedValue({scenarios:[]})
    await openChapter('19');await screen.findByRole('option',{name:/base/});edit('Trained model','base');await waitFor(()=>expect((screen.getByLabelText('Trained model') as HTMLSelectElement).value).toBe('base'));fireEvent.change(screen.getByRole('textbox'),{target:{value:'ab'}});fireEvent.click(screen.getByRole('button',{name:'Run experiment'}))
    await waitFor(()=>expect(api.profileEducationLanguage).toHaveBeenCalledWith('base',expect.objectContaining({prompt:'ab',seed:42,padding_protocol:'compact_causal',scenarios:[expect.objectContaining({name:'without_cache',options:expect.objectContaining({use_cache:false})}),expect.objectContaining({name:'with_cache',options:expect.objectContaining({use_cache:true})})]})))
  })
  it('keeps runtime-only chapters free of graph construction and retraining controls',async()=>{
    await openChapter('20');expect(screen.queryByRole('button',{name:'+ RMSNorm'})).toBeNull();expect(screen.queryByRole('button',{name:'Train'})).toBeNull();expect(stored('20').graph.nodes).toEqual([])
  })
  it('requires a larger total budget before resuming the saved training',async()=>{
    await openSaved('13');fireEvent.click(screen.getByRole('button',{name:'Continue training'}));expect((await screen.findByRole('alert')).textContent).toContain('increase the total budget');expect(api.startLanguageRun).not.toHaveBeenCalled()
    edit('Epochs','3');fireEvent.click(screen.getByRole('button',{name:'Continue training'}));await waitFor(()=>expect(api.startLanguageRun).toHaveBeenCalledWith(expect.objectContaining({training:expect.objectContaining({epochs:3})}),'language-run',undefined))
  })
  it('binds supervised adaptation to the explicitly selected base model',async()=>{
    const base=recorded('base','37');vi.mocked(api.listLanguageRuns).mockResolvedValue([base]);vi.mocked(api.getLanguageRun).mockResolvedValue(base)
    await openChapter('38');expect(stored('38').training.stage).toBe('sft');expect(stored('38').training.base_run_id).toBeUndefined()
    await screen.findByRole('option',{name:/base/});edit('Base model','base');await waitFor(()=>expect(stored('38').training.base_run_id).toBe('base'))
    await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalledWith(expect.objectContaining({dataset:'conversations'}),42,'base'))
  })
  it('exports the selected saved model and keeps assistant prompt formatting explicit',async()=>{
    const base=recorded('base','38');base.request!.training.stage='sft';vi.mocked(api.listLanguageRuns).mockResolvedValue([base]);vi.mocked(api.getLanguageRun).mockResolvedValue(base)
    await openChapter('43');await screen.findByRole('option',{name:/base/});edit('Trained model','base');await screen.findByRole('link',{name:'Download model'})
    edit('Question','2+2=');generate();await waitFor(()=>expect(api.generateEducationLanguage).toHaveBeenCalledWith('base',expect.objectContaining({prompt:'2+2=',prompt_mode:'assistant',temperature:0})))
    expect(screen.getByRole('link',{name:'Download model'}).getAttribute('href')).toBe('/api/education/runs/base/export')
  })
  it('clears a previous generation when another export model is loaded',async()=>{
    const models=[recorded('base-A','38'),recorded('base-B','39')];vi.mocked(api.listLanguageRuns).mockResolvedValue(models);vi.mocked(api.getLanguageRun).mockImplementation(async id=>models.find(model=>model.id===id)!)
    await openChapter('43');await screen.findByRole('option',{name:/base-A/});edit('Trained model','base-A');await screen.findByRole('link',{name:'Download model'});edit('Question','a');generate();await screen.findByText('generated continuation')
    edit('Trained model','base-B');await waitFor(()=>expect(screen.queryByText('generated continuation')).toBeNull());expect(screen.getByRole('link',{name:'Download model'}).getAttribute('href')).toContain('base-B')
  })
  it('distinguishes an uncaptured value from a masked or zero value',()=>{
    render(<LanguageTensor value={[null,0,.2]} label="Weights" t={(_,en)=>en}/>)
    expect(screen.getByRole('button',{name:'Weights 0: null'})).toBeTruthy();expect(screen.getByRole('button',{name:'Weights 1: 0'})).toBeTruthy();expect(screen.getByText(/masked \/ non-finite/)).toBeTruthy()
  })
})
