import { CURRICULUM_VERSION } from '../../content/curriculum'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import LanguageWorkshop from '../LanguageWorkshop'
import { LanguageTensor } from '../LanguageObservations'
import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { LanguageProject, LanguageRun } from '../../services/education'

const canvas = vi.hoisted(() => ({ callbacks: [] as { onNodesChange: (changes:any[])=>void; onEdgesChange:(changes:any[])=>void }[] }))

vi.mock('../../services/education', () => ({
  listLanguageProjects: vi.fn(), saveLanguageProject: vi.fn(), listLanguageRuns: vi.fn(), getLanguageRun: vi.fn(), startLanguageRun: vi.fn(),
  stopEducationRun: vi.fn(), getEducationArtifact: vi.fn(), previewLanguageDataset: vi.fn(), generateEducationLanguage: vi.fn(), inspectEducationLanguage: vi.fn(), compareEducationLanguage: vi.fn(), profileEducationLanguage: vi.fn(),
  getEducationProject: vi.fn(), getEducationRun: vi.fn(), verifyEducationResume: vi.fn(),
  educationError: (error:any) => error?.response?.data?.detail?.message || error.message,
  educationExportUrl: (id:string) => `/api/education/runs/${id}/export`, educationLogUrl: (id:string) => `/api/education/runs/${id}/log`,
}))
vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))
vi.mock('../FlowControls', () => ({ default: () => null }))
vi.mock('reactflow', () => ({
  default: ({nodes,onNodeClick,onNodesChange,onEdgesChange}:any) => {canvas.callbacks.push({onNodesChange,onEdgesChange});return <div>{nodes.map((node:any) => <button key={node.id} onClick={event => onNodeClick(event,node)}>{node.data.title} {node.data.summary}</button>)}</div>},
  Handle: () => null, Background: () => null, Controls: () => null, Position:{Left:'left',Right:'right'},
  applyNodeChanges: (changes:any[],nodes:any[]) => nodes.filter(node=>!changes.some(change=>change.type==='remove'&&change.id===node.id)).map(node=>{const change=changes.filter(item=>item.type==='position'&&item.id===node.id).slice(-1)[0];return change?.position?{...node,position:change.position}:node}),
  applyEdgeChanges: (changes:any[],edges:any[]) => edges.filter(edge=>!changes.some(change=>change.type==='remove'&&change.id===edge.id)),
}))

const project = (): LanguageProject => ({ id:'language-project',revision:1,chapter_id:'05',curriculum_version:'2',name:'My generator',graph:{nodes:[
  {id:'tokens',kind:'tokens',params:{context_length:2}},
  {id:'q',kind:'linear',params:{in_features:4,out_features:4}},
  {id:'k',kind:'linear',params:{in_features:4,out_features:4}},
  {id:'scores',kind:'attention_scores',params:{}},
  {id:'mask',kind:'causal_mask',params:{}},
  {id:'weights',kind:'softmax',params:{}},
 ],edges:[{source:'mask',target:'weights',targetHandle:'input'}]},task:{dataset:'names',tokenizer:{type:'character'},context_length:2,train_fraction:.7,validation_fraction:.15},training:{epochs:2,batch_size:32,learning_rate:.01,optimizer:'adam',seed:42,weight_decay:0,device:'cpu'} })
const recorded = (): LanguageRun => ({ id:'language-run',status:'completed',request:{graph:project().graph,task:project().task,training:project().training},events:[
  {type:'checkpoint',artifact:'checkpoint.pt',epoch:2,step:4},
  {type:'observation',artifact:'observations/epoch-1-step-1.json',step:1},
  {type:'metric',step:4,train_loss:1.2,validation_loss:1.4},
 ],result:{evaluation:{train:{loss:1.2,perplexity:3.32,count:20},validation:{loss:1.4,perplexity:4.05,count:4},test:{loss:1.5,perplexity:4.48,count:4}}} })
const observation = { phase:'training',batch_size:2,update_applied:true,output_mode:'all_real_positions',sample:{input_ids:[2,4],input_tokens:['<bos>','a'],target_ids:[4,3],target_tokens:['a','<eos>'],loss_mask:[true,true],token_losses:[1.2,.7]},layers:[
  {node_id:'mask',kind:'causal_mask',activation_shape:[2,2,2,2],activations:[[[1,null],[1,1]],[[2,null],[2,2]]],allowed:[[true,false],[true,true]]},
  {node_id:'weights',kind:'softmax',activation_shape:[2,2,2,2],activations:[[[1,0],[.2,.8]],[[1,0],[.7,.3]]]},
  {node_id:'q',kind:'linear',activation_shape:[2,2,4],activations:[[.1,.2,.3,.4],[.4,.3,.2,.1]],gradients:[[.01,.02]],weights_before:[[.2]],weights_after:[[.19]],weight_gradients:[[.1]],gradient_norm:.1},
 ] }


function openDisclosure(name: string | RegExp) {
  const summary=screen.getByText(name,{exact:true}).closest('summary')
  const details=summary?.closest('details')
  if(summary&&details&&!details.open)fireEvent.click(summary)
}

beforeEach(() => {
  localStorage.clear();vi.clearAllMocks();canvas.callbacks=[]
  window.history.replaceState(null,'','/')
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({catalog_version:'1',achievements:[],totals:{unlocked:0,total:0,secret:0}})
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listLanguageProjects).mockResolvedValue([])
  vi.mocked(api.listLanguageRuns).mockResolvedValue([])
  vi.mocked(api.saveLanguageProject).mockImplementation(async value => ({...structuredClone(value),id:value.id||'saved',revision:(value.revision||0)+1}))
  vi.mocked(api.startLanguageRun).mockImplementation(async value => ({id:'failed',status:'error',events:[],request:{graph:value.graph,task:value.task,training:value.training},error:{message:'The graph is empty',code:'empty_graph'}}))
  vi.mocked(api.getLanguageRun).mockResolvedValue(recorded())
  vi.mocked(api.getEducationArtifact).mockResolvedValue(observation)
})

describe('Open language workshops', () => {
  it('keeps chapter 20 empty and saves manually connected RMSNorm, gates, RoPE and K/V parameters', async () => {
    render(<LanguageWorkshop chapterId="20" locale="en"/>)
    expect(screen.getByText('The workshop is empty. Build the path from tokens to logits.')).toBeTruthy()
    expect((screen.getByLabelText('Active token budget (optional)') as HTMLInputElement).value).toBe('')
    fireEvent.click(screen.getByRole('button',{name:'+ RMSNorm'}))
    fireEvent.change(screen.getByLabelText('Normalized dimension'),{target:{value:'12'}})
    fireEvent.change(screen.getByLabelText('Epsilon'),{target:{value:'0.000002'}})
    fireEvent.click(screen.getByRole('button',{name:'+ RoPE'}))
    fireEvent.change(screen.getByLabelText('Rotary dimension'),{target:{value:'6'}})
    fireEvent.change(screen.getByLabelText('RoPE frequency base'),{target:{value:'7000'}})
    fireEvent.click(screen.getByRole('button',{name:'+ Repeat K/V'}))
    fireEvent.change(screen.getByLabelText('K/V head repetitions'),{target:{value:'3'}})
    fireEvent.click(screen.getByRole('button',{name:'+ Gated product'}))
    fireEvent.click(screen.getByRole('button',{name:'+ Activation'}))
    fireEvent.change(screen.getByLabelText('Activation function'),{target:{value:'silu'}})
    fireEvent.click(screen.getByRole('button',{name:'+ Causal mask'}))
    fireEvent.change(screen.getByLabelText('Local window (optional)'),{target:{value:'17'}})
    fireEvent.change(screen.getByLabelText('Block size (optional)'),{target:{value:'8'}})
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalledTimes(1))
    let saved=vi.mocked(api.saveLanguageProject).mock.calls[0][0]
    expect(saved.graph.edges).toEqual([])
    expect(saved.task).toEqual({});expect(saved.training).toEqual({})
    expect(saved.curriculum_version).toBe(CURRICULUM_VERSION)
    expect(saved.graph.nodes.map(node=>[node.kind,node.params])).toEqual([
      ['rms_norm',{features:12,eps:.000002}],['rope',{rotary_dim:6,base:7000}],['repeat_kv',{repeats:3}],['multiply',{}],['activation',{name:'silu'}],['causal_mask',{window_size:17,block_size:8}],
    ])
    const [norm,rope,,gate]=saved.graph.nodes
    fireEvent.change(screen.getByLabelText('Language connection source'),{target:{value:norm.id}})
    fireEvent.change(screen.getByLabelText('Language connection target'),{target:{value:gate.id}})
    expect(Array.from((screen.getByLabelText('Target port') as HTMLSelectElement).options).map(option=>option.value)).toEqual(['a','b'])
    fireEvent.click(screen.getByRole('button',{name:'Connect'}))
    fireEvent.change(screen.getByLabelText('Language connection source'),{target:{value:rope.id}})
    fireEvent.change(screen.getByLabelText('Target port'),{target:{value:'b'}})
    fireEvent.click(screen.getByRole('button',{name:'Connect'}))
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalledTimes(2))
    saved=vi.mocked(api.saveLanguageProject).mock.calls[1][0]
    expect(saved.graph.edges).toEqual([{source:norm.id,target:gate.id,targetHandle:'a'},{source:rope.id,target:gate.id,targetHandle:'b'}])
  })

  it('sends explicit corpus metadata, filters and blocks and displays the actual preparation counts', async () => {
    vi.mocked(api.previewLanguageDataset).mockResolvedValue({vocab_size:23,example_mode:'blocks',corpus_analysis:{document_count:3,characters:42,sources:{local:3},languages:{fr:3},licenses:{'CC0':3},length_histogram:[{minimum:0,maximum:16,count:3}],exact_duplicates:[{document_ids:['d1','d2'],splits:['train','test'],cross_split:true}],normalized_duplicates:[],cross_split_duplicates:{exact:[{document_ids:['d1','d2'],cross_split:true}],normalized:[]}},preparation_report:{input_count:3,retained_count:2,removed:[{document_id:'d2',reason:'duplicate',duplicate_of:'d1'}]},mixture:{enabled:false,observed_train_documents:{local:1},observed_train_examples:{local:7}}})
    render(<LanguageWorkshop chapterId="12" locale="fr"/>)
    openDisclosure('Documents et préparation avancée (facultatif)')
    fireEvent.change(screen.getByLabelText('Nouveau document'),{target:{value:'Bonjour corpus'}})
    for(const [label,value] of [['Source du document','local'],['Langue du document','fr'],['Licence du document','CC0'],['Poids du document (facultatif)','2']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.click(screen.getByRole('button',{name:'Ajouter au corpus'}))
    fireEvent.change(screen.getByLabelText('Déduplication'),{target:{value:'true'}})
    fireEvent.change(screen.getByLabelText('Critère de doublon'),{target:{value:'normalized'}})
    fireEvent.change(screen.getByLabelText('Longueur minimale (caractères)'),{target:{value:'5'}})
    fireEvent.change(screen.getByLabelText('Construction des exemples'),{target:{value:'blocks'}})
    fireEvent.change(screen.getByLabelText('Seed d’entraînement'),{target:{value:'9'}})
    fireEvent.click(screen.getByRole('button',{name:'Construire le tokenizer et inspecter les données'}))
    await screen.findByText('Provenance et préparation observées')
    expect(api.previewLanguageDataset).toHaveBeenCalledWith({documents:[{text:'Bonjour corpus',source:'local',language:'fr',license:'CC0',weight:2}],corpus:{deduplicate:true,deduplication:'normalized',min_characters:5},example_mode:'blocks'},9)
    expect(screen.getByText('Documents retenus').nextElementSibling?.textContent).toBe('2')
    expect(screen.getByText('Documents retirés').nextElementSibling?.textContent).toBe('1')
    expect(screen.getByText('Contamination mesurée entre découpages')).toBeTruthy()
    expect(screen.getByText('Retraits appliqués')).toBeTruthy()
    expect(screen.getByText('L’atelier est vide. Construire le chemin des tokens vers les logits.')).toBeTruthy()
  })

  it('retains the chosen AdamW budgets, betas and precision without filling other training settings', async () => {
    render(<LanguageWorkshop chapterId="13" locale="en"/>)
    for(const [label,value] of [['Update budget (optional)','17'],['Active token budget (optional)','123'],['Microbatches per update (optional)','3'],['Warmup updates (optional)','2'],['Final learning rate ratio (optional)','.2'],['Adam beta 1','.8'],['Adam beta 2','.95'],['Checkpoint interval (updates)','4'],['Evaluation interval (updates)','5']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.change(screen.getByLabelText('Language optimizer'),{target:{value:'adamw'}})
    fireEvent.change(screen.getByLabelText('Learning rate schedule'),{target:{value:'cosine'}})
    fireEvent.change(screen.getByLabelText('Training precision'),{target:{value:'bfloat16'}})
    fireEvent.click(screen.getByRole('button',{name:'Run the experiment'}))
    await waitFor(()=>expect(api.startLanguageRun).toHaveBeenCalled())
    expect(vi.mocked(api.startLanguageRun).mock.calls[0][0].training).toEqual({max_steps:17,max_tokens:123,accumulation_steps:3,warmup_steps:2,min_lr_ratio:.2,betas:[.8,.95],checkpoint_interval:4,evaluation_interval:5,optimizer:'adamw',lr_schedule:'cosine',precision:'bfloat16'})
  })

  it('requests comparisons on click and preserves unknown provenance and noncomparable deltas', async () => {
    const a=recorded(),b={...recorded(),id:'other-run'}
    localStorage.setItem('llmlab-language-draft:14',JSON.stringify({...project(),chapter_id:'14'}))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([a,b])
    vi.mocked(api.getLanguageRun).mockImplementation(async id=>id===b.id?b:a)
    vi.mocked(api.compareEducationLanguage).mockResolvedValue({checks:{source_fingerprint:{status:'unknown',a:null,b:null,required_for_perplexity:true}},config_differences:[{path:'training.seed',a:1,b:2}],perplexity_comparable:false,metrics:{test:{comparable:false,count_a:10,count_b:20,values:{perplexity:{a:2,b:3,delta:null}}}}})
    render(<LanguageWorkshop chapterId="14" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:a.id}})
    await screen.findByRole('heading',{name:'Use the generator'})
    expect(api.compareEducationLanguage).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Compare language attempt'),{target:{value:b.id}})
    fireEvent.click(screen.getByRole('button',{name:'Overlay and compare'}))
    await screen.findByText('Recorded comparison of both attempts')
    expect(api.compareEducationLanguage).toHaveBeenCalledWith(a.id,b.id)
    expect(screen.getByText('unknown')).toBeTruthy()
    expect(screen.getByText('training.seed')).toBeTruthy()
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })

  it('profiles only explicitly chosen scenarios and replays a saved profile after reopening without computation', async () => {
    const saved=recorded()
    saved.events.push({type:'profile',artifact:'profiles/measured.json',prompt:'al'})
    saved.events.push({type:'checkpoint',artifact:'checkpoints/step-4.pt',step:4,tokens:128,microbatches:8})
    const profile={saved_artifact:'profiles/measured.json',environment:{device:'cpu'},baseline:{runtime:{device:'cpu',padding_protocol:'compact_causal',timings:{prefill_seconds:.2,decode_seconds:.3},cache:{enabled:false}}},scenarios:[{name:'cached',runtime:{device:'cpu',padding_protocol:'compact_causal',cache:{enabled:true,actual_bytes:96},timings:{prefill_seconds:.1,decode_seconds:.05}},logit_max_abs_difference:.000001,token_matches:3}]}
    vi.mocked(api.listLanguageRuns).mockResolvedValue([saved]);vi.mocked(api.getLanguageRun).mockResolvedValue(saved)
    vi.mocked(api.profileEducationLanguage).mockResolvedValue(profile)
    vi.mocked(api.getEducationArtifact).mockResolvedValue(profile)
    localStorage.setItem('llmlab-language-draft:20',JSON.stringify({...project(),chapter_id:'20'}))
    const view=render(<LanguageWorkshop chapterId="20" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:saved.id}})
    await screen.findByRole('heading',{name:'Use the generator'})
    expect((screen.getByLabelText('Checkpoint to resume') as HTMLSelectElement).value).toBe('')
    expect(api.profileEducationLanguage).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Prompt'),{target:{value:'al'}})
    fireEvent.change(screen.getByLabelText('New tokens'),{target:{value:'3'}})
    fireEvent.change(screen.getByLabelText('Generation seed'),{target:{value:'7'}})
    fireEvent.change(screen.getByLabelText('Position protocol'),{target:{value:'compact_causal'}})
    fireEvent.change(screen.getByLabelText('Inference device'),{target:{value:'cpu'}})
    openDisclosure(/^Runtime options/)
    fireEvent.click(screen.getByText('Profile this model'))
    fireEvent.click(screen.getByRole('button',{name:'Add a scenario'}))
    fireEvent.change(screen.getByLabelText('Scenario name 1'),{target:{value:'cached'}})
    fireEvent.change(screen.getByLabelText('1. K/V cache'),{target:{value:'true'}})
    fireEvent.change(screen.getByLabelText('1. Position protocol'),{target:{value:'compact_causal'}})
    fireEvent.change(screen.getByLabelText('1. Inference device'),{target:{value:'cpu'}})
    fireEvent.click(screen.getByRole('button',{name:'Measure scenarios'}))
    await screen.findByText('Reference and measured differences')
    expect(api.profileEducationLanguage).toHaveBeenCalledWith(saved.id,{prompt:'al',max_new_tokens:3,seed:7,padding_protocol:'compact_causal',device:'cpu',scenarios:[{name:'cached',options:{use_cache:true,padding_protocol:'compact_causal',device:'cpu'}}]})
    expect(screen.getByText('K/V cache (bytes)').nextElementSibling?.textContent).toBe('96')
    view.unmount()
    render(<LanguageWorkshop chapterId="20" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:saved.id}})
    await screen.findByRole('heading',{name:'Use the generator'})
    openDisclosure(/^Runtime options/)
    fireEvent.click(screen.getByText('Profile this model'))
    fireEvent.change(screen.getByLabelText('Saved profile'),{target:{value:'profiles/measured.json'}})
    expect(await screen.findByText('Replay of saved profiling, without new computation.')).toBeTruthy()
    expect(api.profileEducationLanguage).toHaveBeenCalledTimes(1)
    expect(api.getEducationArtifact).toHaveBeenCalledWith(saved.id,'profiles/measured.json')
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })

  it('distinguishes absent gradients from masked entries in an observed tensor', () => {
    const t = (_fr:string,en:string) => en
    const view = render(<LanguageTensor value={null} label="Activation gradient" t={t}/>)
    expect(screen.queryByText('Activation gradient')).toBeNull()
    view.rerender(<LanguageTensor value={[[1,null]]} label="Scores" t={t}/>)
    fireEvent.click(screen.getByRole('button',{name:'Scores 1: null'}))
    expect(screen.getByText(/masked \/ non-finite/)).toBeTruthy()
  })
  it('sends an explicitly incompatible cache protocol unchanged and keeps its real error visible', async () => {
    localStorage.setItem('llmlab-language-draft:19',JSON.stringify({...project(),chapter_id:'19'}))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    vi.mocked(api.generateEducationLanguage).mockRejectedValue(new Error('Cache requires compact_causal; fixed_left_padding is incompatible.'))
    render(<LanguageWorkshop chapterId="19" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('heading',{name:'Use the generator'})
    for(const [label,value] of [['New tokens','5'],['Generation seed','0'],['Temperature','0']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.change(screen.getByLabelText('K/V cache'),{target:{value:'true'}})
    fireEvent.change(screen.getByLabelText('Position protocol'),{target:{value:'fixed_left_padding'}})
    fireEvent.change(screen.getByLabelText('Inference precision'),{target:{value:'float32'}})
    fireEvent.change(screen.getByLabelText('Quantization'),{target:{value:'none'}})
    fireEvent.change(screen.getByLabelText('Attention computation'),{target:{value:'manual'}})
    fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}))
    expect((await screen.findByRole('alert')).textContent).toContain('Cache requires compact_causal')
    expect(api.generateEducationLanguage).toHaveBeenCalledWith('language-run',{prompt:'',max_new_tokens:5,seed:0,temperature:0,use_cache:true,padding_protocol:'fixed_left_padding',precision:'float32',quantization:'none',attention_backend:'manual'})
    expect((screen.getByLabelText('Position protocol') as HTMLSelectElement).value).toBe('fixed_left_padding')
  })
  it('inspects with explicit compact prefix, bfloat16 and device without requiring generation settings', async () => {
    localStorage.setItem('llmlab-language-draft:16',JSON.stringify({...project(),chapter_id:'16'}))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    vi.mocked(api.inspectEducationLanguage).mockResolvedValue({prompt:'a',runtime:{device:'cpu',precision:'bfloat16',padding_protocol:'compact_causal'},observation:{phase:'evaluation',sample:{input_ids:[2,4]},layers:[]}})
    render(<LanguageWorkshop chapterId="16" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('heading',{name:'Use the generator'})
    fireEvent.change(screen.getByLabelText('Prompt'),{target:{value:'a'}})
    fireEvent.change(screen.getByLabelText('Position protocol'),{target:{value:'compact_causal'}})
    fireEvent.change(screen.getByLabelText('Inference precision'),{target:{value:'bfloat16'}})
    fireEvent.change(screen.getByLabelText('Inference device'),{target:{value:'cpu'}})
    fireEvent.change(screen.getByLabelText('K/V cache'),{target:{value:'false'}})
    fireEvent.click(screen.getByRole('button',{name:'Inspect this context'}))
    await screen.findByText('Measurements from this execution')
    expect(api.inspectEducationLanguage).toHaveBeenCalledWith('language-run','a',{padding_protocol:'compact_causal',precision:'bfloat16',device:'cpu',use_cache:false})
    expect((screen.getByLabelText('New tokens') as HTMLInputElement).value).toBe('')
    expect((screen.getByLabelText('Generation seed') as HTMLInputElement).value).toBe('')
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })

  it('keeps a delayed profile result attached to its original attempt after the selected attempt changes', async () => {
    const a=recorded(),b={...recorded(),id:'other-run',events:[]}
    localStorage.setItem('llmlab-language-draft:20',JSON.stringify({...project(),chapter_id:'20'}))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([a,b])
    vi.mocked(api.getLanguageRun).mockImplementation(async id=>id===b.id?b:a)
    let finish: ((result:Record<string,any>)=>void) | undefined
    vi.mocked(api.profileEducationLanguage).mockImplementation(()=>new Promise(resolve=>{finish=resolve}))
    render(<LanguageWorkshop chapterId="20" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:a.id}})
    await screen.findByRole('heading',{name:'Use the generator'})
    fireEvent.change(screen.getByLabelText('New tokens'),{target:{value:'3'}})
    fireEvent.change(screen.getByLabelText('Generation seed'),{target:{value:'7'}})
    openDisclosure(/^Runtime options/)
    fireEvent.click(screen.getByText('Profile this model'))
    fireEvent.click(screen.getByRole('button',{name:'Add a scenario'}))
    fireEvent.click(screen.getByRole('button',{name:'Measure scenarios'}))
    await waitFor(()=>expect(api.profileEducationLanguage).toHaveBeenCalledTimes(1))
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:b.id}})
    await screen.findByText('Status: completed · other-run')
    await act(async()=>{finish?.({baseline:{runtime:{device:'cpu'}},scenarios:[{name:'old attempt profile'}]});await Promise.resolve()})
    expect(screen.queryByText('old attempt profile')).toBeNull()
    expect(screen.queryByText('Reference and measured differences')).toBeNull()
    expect(screen.getByText('Status: completed · other-run')).toBeTruthy()
  })
  it('starts chapter 11 with no model, tokenizer or training configuration and keeps the full palette available', async () => {
    const {container}=render(<LanguageWorkshop chapterId="11" locale="fr"/>)
    expect(Array.from(container.querySelectorAll('h2')).slice(0,4).map(heading=>heading.textContent)).toEqual(['Étape 1 — Préparation des données et du tokenizer','Étape 2 — Préparation du modèle','Étape 3 — Entraînement','Étape 4 — Tests'])
    expect(screen.getByText('L’atelier est vide. Construire le chemin des tokens vers les logits.')).toBeTruthy()
    expect((screen.getByLabelText('Corpus') as HTMLSelectElement).value).toBe('')
    expect((screen.getByLabelText('Type de tokenizer') as HTMLSelectElement).value).toBe('')
    expect((screen.getByLabelText('Époques') as HTMLInputElement).value).toBe('')
    expect(screen.getByRole('button',{name:'+ Scores QK'})).toBeTruthy()
    expect(screen.getByRole('button',{name:'+ Séparer les têtes'})).toBeTruthy()
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    expect(await screen.findByText('The graph is empty')).toBeTruthy()
    const submitted=vi.mocked(api.startLanguageRun).mock.calls[0][0]
    expect(submitted.graph).toEqual({nodes:[],edges:[]})
    expect(submitted.task).toEqual({})
    expect(submitted.training).toEqual({})
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })

  it('retains explicit Q/K ports and arbitrary layer dimensions without inserting connections', async () => {
    const draft=project();draft.graph.edges=[]
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(draft))
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    fireEvent.change(screen.getByLabelText('Language connection source'),{target:{value:'q'}})
    fireEvent.change(screen.getByLabelText('Language connection target'),{target:{value:'scores'}})
    fireEvent.change(screen.getByLabelText('Target port'),{target:{value:'q'}})
    fireEvent.click(screen.getByRole('button',{name:'Connect'}))
    fireEvent.change(screen.getByLabelText('Language connection source'),{target:{value:'k'}})
    fireEvent.change(screen.getByLabelText('Target port'),{target:{value:'k'}})
    fireEvent.click(screen.getByRole('button',{name:'Connect'}))
    fireEvent.click(screen.getByRole('button',{name:'+ Linear'}))
    fireEvent.change(screen.getByLabelText('Input dimension'),{target:{value:'4096'}})
    fireEvent.change(screen.getByLabelText('Output dimension'),{target:{value:'8192'}})
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalled())
    const saved=vi.mocked(api.saveLanguageProject).mock.calls[0][0]
    expect(saved.graph.edges).toEqual([{source:'q',target:'scores',targetHandle:'q'},{source:'k',target:'scores',targetHandle:'k'}])
    expect(saved.graph.nodes[saved.graph.nodes.length-1]?.params).toEqual({in_features:4096,out_features:8192})
  })

  it('fits a tokenizer only on explicit request and displays actual vocabulary and learned merges without filling the graph', async () => {
    vi.mocked(api.previewLanguageDataset).mockResolvedValue({vocab_size:295,context_length:8,tokenizer_state:{requested_vocab_size:300},splits:{train:100,validation:20,test:20},tokenizer:{type:'bpe',vocabulary:[{id:260,piece:'al'}],build_trace:[{left_piece:'a',right_piece:'l',piece:'al',id:260,pair_count:12}]},examples:[{input_ids:[0,2,4],pieces:['<pad>','<bos>','a'],target_ids:[-100,4,3],target_pieces:['—','a','<eos>'],loss_mask:[false,true,true]}]})
    render(<LanguageWorkshop chapterId="07" locale="fr"/>)
    fireEvent.change(screen.getByLabelText('Corpus'),{target:{value:'names'}})
    fireEvent.change(screen.getByLabelText('Type de tokenizer'),{target:{value:'bpe'}})
    fireEvent.change(screen.getByLabelText('Taille cible BPE'),{target:{value:'300'}})
    fireEvent.change(screen.getByLabelText('Fréquence minimale BPE'),{target:{value:'2'}})
    fireEvent.change(screen.getByLabelText('Contexte des exemples'),{target:{value:'8'}})
    fireEvent.change(screen.getByLabelText('Fraction entraînement'),{target:{value:'.7'}})
    fireEvent.change(screen.getByLabelText('Fraction validation'),{target:{value:'.15'}})
    fireEvent.change(screen.getByLabelText('Seed d’entraînement'),{target:{value:'42'}})
    expect(api.previewLanguageDataset).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Construire le tokenizer et inspecter les données'}))
    expect(await screen.findByText('295')).toBeTruthy()
    expect(screen.getByText(/cible demandée.*300/)).toBeTruthy()
    expect(screen.getByText('a + l → al')).toBeTruthy()
    expect(screen.getByText('L’atelier est vide. Construire le chemin des tokens vers les logits.')).toBeTruthy()
    expect(api.previewLanguageDataset).toHaveBeenCalledWith({dataset:'names',tokenizer:{type:'bpe',vocab_size:300,min_frequency:2},context_length:8,train_fraction:.7,validation_fraction:.15},42)
  })

  it('replays actual multihead attention and distinguishes masked future entries from allowed zero weights without executing inference', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    render(<LanguageWorkshop chapterId="05" locale="fr"/>)
    await screen.findByRole('option',{name:'language · terminé'})
    fireEvent.change(screen.getByLabelText('Tentative langage'),{target:{value:'language-run'}})
    await screen.findByRole('option',{name:'Capture 1 · mise à jour 1'})
    fireEvent.change(screen.getByLabelText('Capture langage'),{target:{value:'1'}})
    expect(await screen.findByRole('button',{name:'Requête 0, clé 1: masquée'})).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Tête d’attention'),{target:{value:'1'}})
    expect(screen.getByRole('button',{name:'Requête 1, clé 0: 0.7'})).toBeTruthy()
    expect(api.getEducationArtifact).toHaveBeenCalledWith('language-run','observations/epoch-1-step-1.json')
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
    expect(api.inspectEducationLanguage).not.toHaveBeenCalled()
  })

  it('uses the selected checkpoint only on explicit generation and refreshes evidence without inventing an award', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    vi.mocked(api.generateEducationLanguage).mockResolvedValue({prompt:'a',text:'ala',continuation:'la',seed:7,steps:[{token_id:8,token:'l',probability:.6,candidates:[{id:8,token:'l',probability:.6}],context_ids:[2,4],context_tokens:['<bos>','a']}],observation:{phase:'evaluation',sample:{input_ids:[2,4],input_tokens:['<bos>','a']},layers:[]}})
    vi.mocked(achievements.getEducationAchievements).mockResolvedValue({catalog_version:'1',achievements:[{id:'used-language-model',secret:false,unlocked:false,category:'foundations',title:{fr:'Premier générateur utilisé',en:'First generator used'},condition:{fr:'Une génération enregistrée doit être vérifiable.',en:'A saved generation must be verifiable.'},progress:{current:0,target:1,unit:'runs'}}],totals:{unlocked:0,total:1,secret:0}})
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('heading',{name:'Use the generator'})
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Prompt'),{target:{value:'a'}})
    fireEvent.change(screen.getByLabelText('New tokens'),{target:{value:'5'}})
    fireEvent.change(screen.getByLabelText('Temperature'),{target:{value:'.8'}})
    fireEvent.change(screen.getByLabelText('Generation seed'),{target:{value:'7'}})
    const catalogueReadsBeforeGeneration=vi.mocked(achievements.getEducationAchievements).mock.calls.length
    fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}))
    expect(await screen.findByText('ala')).toBeTruthy()
    expect(api.generateEducationLanguage).toHaveBeenCalledWith('language-run',{prompt:'a',max_new_tokens:5,temperature:.8,seed:7})
    expect(api.getLanguageRun).toHaveBeenCalledTimes(2)
    await waitFor(()=>expect(vi.mocked(achievements.getEducationAchievements).mock.calls.length).toBeGreaterThan(catalogueReadsBeforeGeneration))
    expect(screen.getByText('0 / 1 unlocked')).toBeTruthy()
    expect(screen.queryByText('Achievement unlocked')).toBeNull()
    expect(achievements.acknowledgeEducationAchievements).not.toHaveBeenCalled()
    expect(localStorage.getItem('llmlab-education-achievements')).toBeNull()
    expect(screen.getByLabelText('Generation step')).toBeTruthy()
    expect(api.inspectEducationLanguage).not.toHaveBeenCalled()
  })

  it('reopens a persisted generation after reload without a new forward pass or token draw', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    const saved=recorded()
    saved.events.push({type:'inference',mode:'generate',artifact:'inferences/saved-generation.json',prompt:'al',generated_tokens:2})
    saved.events.push({type:'inference',mode:'inspect',artifact:'inferences/saved-inspection.json',prompt:'xy',generated_tokens:0})
    vi.mocked(api.listLanguageRuns).mockResolvedValue([saved])
    vi.mocked(api.getLanguageRun).mockResolvedValue(saved)
    vi.mocked(api.getEducationArtifact).mockImplementation(async (_id,name)=>name==='inferences/saved-generation.json'?{prompt:'al',text:'alba',continuation:'ba',seed:42,temperature:.8,steps:[{token_id:5,token:'b',probability:.7,candidates:[{id:5,token:'b',probability:.7}],context_ids:[4,6],context_tokens:['a','l']}],observation:{phase:'evaluation',sample:{input_ids:[4,6],input_tokens:['a','l']},layers:[]}}:name==='inferences/saved-inspection.json'?{prompt:'xy',observation:{phase:'evaluation',sample:{input_ids:[6,7],input_tokens:['x','y']},layers:[]}}:observation)
    const first=render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('option',{name:'1. Generation · al · 2 tokens'})
    expect(screen.queryByText('alba')).toBeNull()
    first.unmount()
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('option',{name:'1. Generation · al · 2 tokens'})
    fireEvent.change(screen.getByLabelText('Saved language computation'),{target:{value:'inferences/saved-generation.json'}})
    expect(await screen.findByText('alba')).toBeTruthy()
    expect(screen.getByText('Replay of a saved computation. No new model forward pass or token sampling.')).toBeTruthy()
    expect(screen.getByText('Saved evaluation capture: no new computation or weight update.')).toBeTruthy()
    expect(api.getEducationArtifact).toHaveBeenCalledWith('language-run','inferences/saved-generation.json')
    fireEvent.change(screen.getByLabelText('Saved language computation'),{target:{value:'inferences/saved-inspection.json'}})
    await waitFor(()=>expect((screen.getByLabelText('Prompt') as HTMLTextAreaElement).value).toBe('xy'))
    expect(screen.queryByText('alba')).toBeNull()
    expect(api.getEducationArtifact).toHaveBeenCalledWith('language-run','inferences/saved-inspection.json')
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
    expect(api.inspectEducationLanguage).not.toHaveBeenCalled()
  })

  it('saves immutable named block versions and keeps inserted construction editable', async () => {
    render(<LanguageWorkshop chapterId="06" locale="en"/>)
    fireEvent.click(screen.getByRole('button',{name:'+ Embedding'}))
    fireEvent.change(screen.getByLabelText('Vocabulary size'),{target:{value:'25'}})
    fireEvent.change(screen.getByLabelText('Embedding dimension'),{target:{value:'16'}})
    openDisclosure('Reusable blocks (optional)')
    fireEvent.change(screen.getByLabelText('Language block name'),{target:{value:'My representation'}})
    fireEvent.click(screen.getByRole('button',{name:'Save a version'}))
    fireEvent.click(screen.getByRole('button',{name:'Insert'}))
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalled())
    const saved=vi.mocked(api.saveLanguageProject).mock.calls[0][0]
    expect(saved.graph.nodes).toHaveLength(2)
    expect(new Set(saved.graph.nodes.map(node=>node.id)).size).toBe(2)
    expect(JSON.parse(localStorage.getItem('llmlab-language-blocks')!)[0].graph.nodes).toHaveLength(1)
    expect(saved.graph.edges).toEqual([])
  })

  it('retains edits made while a server save is in flight and adopts its revision', async () => {
    let resolve!: (value:LanguageProject)=>void
    vi.mocked(api.saveLanguageProject).mockImplementation(()=>new Promise(value=>{resolve=value}))
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    fireEvent.change(screen.getByLabelText('Language project name'),{target:{value:'Before request'}})
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    fireEvent.change(screen.getByLabelText('Language project name'),{target:{value:'Edited while saving'}})
    await act(async()=>resolve({...emptyFixture(),id:'server-id',revision:2,name:'Before request'}))
    expect((screen.getByLabelText('Language project name') as HTMLInputElement).value).toBe('Edited while saving')
    const draft=JSON.parse(localStorage.getItem('llmlab-language-draft:05')!)
    expect(draft.id).toBe('server-id')
    expect(draft.revision).toBe(2)
    expect(draft.name).toBe('Edited while saving')
  })

  it('keeps new bricks and deleted connections when an older canvas position callback arrives', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    const previousCanvas=canvas.callbacks[0]
    fireEvent.click(screen.getByRole('button',{name:'+ Dropout'}))
    openDisclosure('Saved connections')
    fireEvent.click(screen.getByRole('button',{name:'Delete language connection 1'}))
    act(()=>previousCanvas.onNodesChange([{id:'mask',type:'position',position:{x:120,y:180}}]))
    openDisclosure('Project')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(()=>expect(api.saveLanguageProject).toHaveBeenCalled())
    const saved=vi.mocked(api.saveLanguageProject).mock.calls[0][0]
    expect(saved.graph.nodes.some(node=>node.kind==='dropout')).toBe(true)
    expect(saved.graph.edges).toEqual([])
    expect(saved.graph.nodes.find(node=>node.id==='mask')?.position).toEqual({x:120,y:180})
  })

  it('discards a delayed generation after the prompt changes and clears a displayed generation on editing', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    let finish!: (value:Record<string,any>)=>void
    vi.mocked(api.generateEducationLanguage).mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve})).mockResolvedValue({prompt:'new',text:'new result',steps:[]})
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('heading',{name:'Use the generator'})
    for(const [label,value] of [['Prompt','old'],['New tokens','5'],['Temperature','.8'],['Generation seed','42']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}))
    await waitFor(()=>expect(api.generateEducationLanguage).toHaveBeenCalledTimes(1))
    fireEvent.change(screen.getByLabelText('Prompt'),{target:{value:'new'}})
    await act(async()=>finish({prompt:'old',text:'obsolete result',steps:[]}))
    expect(screen.queryByText('obsolete result')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}))
    expect(await screen.findByText('new result')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Prompt'),{target:{value:'another'}})
    expect(screen.queryByText('new result')).toBeNull()
  })

  it('does not attach a late comparison report to a newly selected attempt', async () => {
    const a=recorded(),b={...recorded(),id:'other-run'}
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([a,b])
    vi.mocked(api.getLanguageRun).mockImplementation(async id=>id===b.id?b:a)
    let finish!: (value:Record<string,any>)=>void
    vi.mocked(api.compareEducationLanguage).mockImplementation(()=>new Promise(resolve=>{finish=resolve}))
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:a.id}})
    await screen.findByRole('heading',{name:'Use the generator'})
    fireEvent.change(screen.getByLabelText('Compare language attempt'),{target:{value:b.id}})
    fireEvent.click(screen.getByRole('button',{name:'Overlay and compare'}))
    await waitFor(()=>expect(api.compareEducationLanguage).toHaveBeenCalledTimes(1))
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:b.id}})
    await screen.findByText('Status: completed · other-run')
    await act(async()=>finish({checks:{},config_differences:[],perplexity_comparable:true,metrics:{}}))
    expect(screen.queryByText('Recorded comparison of both attempts')).toBeNull()
    expect(screen.getByText('Status: completed · other-run')).toBeTruthy()
  })

  it('keeps generation and inspection inactive when an attempt has no saved checkpoint', async () => {
    const saved=recorded();saved.events=saved.events.filter(event=>event.type!=='checkpoint')
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([saved]);vi.mocked(api.getLanguageRun).mockResolvedValue(saved)
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:saved.id}})
    await screen.findByText('This attempt has no usable saved model. Existing captures remain available.')
    expect((screen.getByRole('button',{name:'Generate continuation'}) as HTMLButtonElement).disabled).toBe(true)
    expect((screen.getByRole('button',{name:'Inspect this context'}) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.queryByRole('link',{name:'Export model and tokenizer'})).toBeNull()
    expect(screen.getByLabelText('Language capture')).toBeTruthy()
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })

  it('requires a larger total epoch budget before continuing the saved model', async () => {
    localStorage.setItem('llmlab-language-draft:05',JSON.stringify(project()))
    vi.mocked(api.listLanguageRuns).mockResolvedValue([recorded()])
    render(<LanguageWorkshop chapterId="05" locale="en"/>)
    await screen.findByRole('option',{name:'language · completed'})
    fireEvent.change(screen.getByLabelText('Language attempt'),{target:{value:'language-run'}})
    await screen.findByRole('button',{name:'Continue training'})
    fireEvent.click(screen.getByRole('button',{name:'Continue training'}))
    expect(await screen.findByText('To continue, increase the total budget beyond the saved work: epochs')).toBeTruthy()
    expect(api.startLanguageRun).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Epochs'),{target:{value:'3'}})
    fireEvent.click(screen.getByRole('button',{name:'Continue training'}))
    await waitFor(()=>expect(api.startLanguageRun).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.startLanguageRun).mock.calls[0][0].training.epochs).toBe(3)
    expect(vi.mocked(api.startLanguageRun).mock.calls[0][1]).toBe('language-run')
  })
})

describe('advanced chapter integration',()=>{
  it('keeps chapter38 data and bindings empty and prepares with the explicitly chosen base',async()=>{
    const base=recorded();base.chapter_id='37';vi.mocked(api.listLanguageRuns).mockResolvedValue([base]);vi.mocked(api.previewLanguageDataset).mockResolvedValue({counts:{}})
    render(<LanguageWorkshop chapterId="38" locale="en"/>);expect(screen.getByText('The workshop is empty. Build the path from tokens to logits.')).toBeTruthy();expect((screen.getByLabelText('Learning stage') as HTMLSelectElement).value).toBe('');expect((screen.getByLabelText('Base model') as HTMLSelectElement).value).toBe('');expect(screen.queryByLabelText('Tokenizer type')).toBeNull()
    await screen.findByRole('option',{name:'language · 37 · completed'});fireEvent.change(screen.getByLabelText('Learning stage'),{target:{value:'sft'}});fireEvent.change(screen.getByLabelText('Base model'),{target:{value:base.id}});fireEvent.change(screen.getByLabelText('Adaptation dataset'),{target:{value:'conversations'}});for(const [label,value] of [['Training fraction','.7'],['Validation fraction','.15'],['Training seed','42']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    expect(api.getLanguageRun).not.toHaveBeenCalled();fireEvent.click(screen.getByRole('button',{name:'Build tokenizer and inspect data'}));await waitFor(()=>expect(api.previewLanguageDataset).toHaveBeenCalledWith({dataset:'conversations',train_fraction:.7,validation_fraction:.15},42,base.id));expect(screen.getByText('The workshop is empty. Build the path from tokens to logits.')).toBeTruthy()
  })
  it('loads a saved model for chapter43 and sends assistant formatting explicitly',async()=>{
    const base=recorded();base.chapter_id='38';vi.mocked(api.listLanguageRuns).mockResolvedValue([base]);vi.mocked(api.getLanguageRun).mockResolvedValue(base);vi.mocked(api.generateEducationLanguage).mockResolvedValue({text:'5',steps:[]})
    render(<LanguageWorkshop chapterId="43" locale="en"/>);await screen.findByRole('option',{name:'language · 38 · completed'});fireEvent.change(screen.getByLabelText('Base model'),{target:{value:base.id}});expect(screen.queryByRole('heading',{name:'Use the generator'})).toBeNull();fireEvent.click(screen.getByRole('button',{name:'Load the base model construction'}));await screen.findByRole('heading',{name:'Use the generator'});expect(api.startLanguageRun).not.toHaveBeenCalled();expect((screen.getByLabelText('Text format') as HTMLSelectElement).value).toBe('');expect(screen.getByRole('link',{name:'Export the selected model'}).getAttribute('href')).toContain(base.id)
    for(const [label,value] of [['Question or text','2+3='],['New tokens','4'],['Temperature','0'],['Generation seed','42']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}));await screen.findByText('Choose the format of text sent to the model.');expect(api.generateEducationLanguage).not.toHaveBeenCalled();fireEvent.change(screen.getByLabelText('Text format'),{target:{value:'assistant'}});fireEvent.click(screen.getByRole('button',{name:'Generate continuation'}));await waitFor(()=>expect(api.generateEducationLanguage).toHaveBeenCalledWith(base.id,expect.objectContaining({prompt:'2+3=',prompt_mode:'assistant',temperature:0})))
  })
})

describe('selected saved-model consistency',()=>{
 it('clears the loaded generator when another base is chosen in chapter43',async()=>{const a={...recorded(),id:'base-A',chapter_id:'38'},b={...recorded(),id:'base-B',chapter_id:'39'};vi.mocked(api.listLanguageRuns).mockResolvedValue([a,b]);vi.mocked(api.getLanguageRun).mockImplementation(async id=>id===a.id?a:b);render(<LanguageWorkshop chapterId="43" locale="en"/>);await screen.findByRole('option',{name:'base-A · 38 · completed'});fireEvent.change(screen.getByLabelText('Base model'),{target:{value:a.id}});fireEvent.click(screen.getByRole('button',{name:'Load the base model construction'}));await screen.findByRole('heading',{name:'Use the generator'});fireEvent.change(screen.getByLabelText('Base model'),{target:{value:b.id}});expect(screen.queryByRole('heading',{name:'Use the generator'})).toBeNull();expect(screen.getByRole('link',{name:'Export the selected model'}).getAttribute('href')).toContain(b.id);expect(api.generateEducationLanguage).not.toHaveBeenCalled()})
})

function emptyFixture():LanguageProject{return{chapter_id:'05',name:'',graph:{nodes:[],edges:[]},task:{},training:{}}}
