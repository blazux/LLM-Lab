import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import CurriculumLab from '../CurriculumLab'
import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { EducationProject, EducationRun } from '../../services/education'
import { grayscaleImageUrl, imageMetadata } from '../../utils/image-datasets'
import { RECOMMENDED_IMAGE_AUGMENTATION } from '../../utils/image-augmentation'

vi.mock('../../services/education', () => ({
  listEducationProjects: vi.fn(), saveEducationProject: vi.fn(), listEducationRuns: vi.fn(), getEducationRun: vi.fn(), startEducationRun: vi.fn(),
  stopEducationRun: vi.fn(), predictEducationRun: vi.fn(), inspectEducationNeuron: vi.fn(), getEducationArtifact: vi.fn(), educationExportUrl: (id:string) => `/api/education/runs/${id}/export`,
  compareEducationRuns: vi.fn(), getEducationProject: vi.fn(), verifyEducationResume: vi.fn(),
  educationLogUrl: (id:string) => `/api/education/runs/${id}/log`, previewEducationDataset: vi.fn(), educationDatasetExamples:vi.fn(), educationError: (error:any) => error?.response?.data?.detail?.message || error.message,
}))
vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))
const flowCallbacks=vi.hoisted(()=>({onNodesChange:undefined as undefined|((changes:any[])=>void)}))
vi.mock('../FlowControls', () => ({ default: () => null }))
vi.mock('reactflow', () => ({
  default: ({ nodes, onNodeClick, onNodesChange }: any) => {flowCallbacks.onNodesChange=onNodesChange;return <div>{nodes.map((node:any) => <button key={node.id} onClick={(event) => onNodeClick(event,node)}>{node.data.title} {node.data.summary}</button>)}</div>},
  Handle: () => null, Background: () => null, Controls: () => null, Position: { Left:'left',Right:'right' },
  applyNodeChanges: (_:any,nodes:any) => nodes, applyEdgeChanges: (_:any,edges:any) => edges,
}))
beforeEach(() => {
  localStorage.clear()
  window.history.replaceState(null, '', '/')
  vi.clearAllMocks()
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({catalog_version:'1',achievements:[],totals:{unlocked:0,total:0,secret:0}})
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockResolvedValue([])
  vi.mocked(api.listEducationRuns).mockResolvedValue([])
  vi.mocked(api.saveEducationProject).mockReset().mockImplementation(async project => ({ ...structuredClone(project), id: project.id || 'project-1', revision: (project.revision || 0)+1 }))
  vi.mocked(api.startEducationRun).mockReset().mockImplementation(async project => ({id:'run-1',status:'failed',request: {graph:project.graph,task:project.task,training:project.training},events:[],error:{message:'Graph has no input',code:'compile_error'}}))
  vi.mocked(api.inspectEducationNeuron).mockReset()
  vi.mocked(api.predictEducationRun).mockReset()
  vi.mocked(api.previewEducationDataset).mockReset()
})

const neuronProject = ():EducationProject => ({id:'neuron-project',revision:1,chapter_id:'01',name:'Neuron study',
  graph:{nodes:[{id:'pixels',kind:'input',params:{features:64}},
    {id:'hidden',kind:'linear',params:{in_features:64,out_features:130}},
    {id:'relu',kind:'activation',params:{name:'relu'}},
    {id:'output',kind:'linear',params:{in_features:130,out_features:10}}],
    edges:[{source:'pixels',target:'hidden'},{source:'hidden',target:'relu'},{source:'relu',target:'output'}]},
  task:{dataset:'digits',normalization:'unit'},training:{seed:42}})
const configuredProject = ():EducationProject => ({id:'configured-project',revision:3,chapter_id:'01',name:'My first recognizer',
  graph:{nodes:[{id:'pixels',kind:'input',params:{features:64}},
    {id:'hidden-1',kind:'linear',params:{in_features:64,out_features:128}},
    {id:'relu-1',kind:'activation',params:{name:'relu'}},
    {id:'hidden-2',kind:'linear',params:{in_features:128,out_features:64}},
    {id:'relu-2',kind:'activation',params:{name:'relu'}},
    {id:'hidden-3',kind:'linear',params:{in_features:64,out_features:16}},
    {id:'relu-3',kind:'activation',params:{name:'relu'}},
    {id:'scores',kind:'linear',params:{in_features:16,out_features:10}}],
    edges:[['pixels','hidden-1'],['hidden-1','relu-1'],['relu-1','hidden-2'],['hidden-2','relu-2'],['relu-2','hidden-3'],['hidden-3','relu-3'],['relu-3','scores']].map(([source,target])=>({source,target}))},
  task:{dataset:'digits',normalization:'unit',noise:0,train_fraction:.7,validation_fraction:.15},
  training:{seed:42,epochs:20,batch_size:32,learning_rate:.001,weight_decay:1,optimizer:'adam',device:'cuda'}})
const neuronRun = (id='neuron-run'):EducationRun => {
  const project=neuronProject()
  return {id,status:'completed',project_id:project.id,chapter_id:'01',request:{graph:project.graph,task:project.task,training:project.training},
    events:[{type:'checkpoint',artifact:'checkpoint.pt'},{type:'observation',step:1,artifact:'observations/neuron.json'}]}
}
const neuronCapture = () => ({phase:'training',step:1,sample:{label:4,inputs:Array.from({length:64},(_,i)=>i===3?16:0),normalized_inputs:Array.from({length:64},(_,i)=>i===3?1:0)},
  layers:[{node_id:'hidden',kind:'linear',activations:Array(64).fill(.25)},
    {node_id:'relu',kind:'activation',activations:Array(64).fill(.25)},
    {node_id:'output',kind:'linear',activations:Array(10).fill(.5),weights_before:Array.from({length:10},()=>Array(2).fill(.1)),bias_before:Array(10).fill(.01)}]})
const neuronResult = () => ({node_id:'output',kind:'linear',neuron_index:7,total_neurons:10,total_inputs:130,input_start:128,input_count:2,
  inputs:[.2,.3],weights:[2,3],products:[.4,.9],bias:.1,weighted_sum:12.245,preactivation:12.345,output:12.345,
  phase:'evaluation',source:'checkpoint',step:9,epoch:2,device:'cpu',saved_artifact:'inferences/neuron.json'})

async function openNeuronStudy(records=[neuronRun()]) {
  localStorage.setItem('llmlab-education-draft:01',JSON.stringify(neuronProject()))
  vi.mocked(api.listEducationRuns).mockResolvedValue(records)
  vi.mocked(api.getEducationRun).mockImplementation(async id=>records.find(run=>run.id===id)!)
  vi.mocked(api.getEducationArtifact).mockImplementation(async (_id,name)=>name==='inferences/neuron.json'?neuronResult():neuronCapture())
  render(<CurriculumLab chapterId="01"/>)
  const controls=within(screen.getByLabelText('Vue neuronale du réseau'))
  await within(screen.getByLabelText('Tentative')).findByRole('option',{name:new RegExp(`^${records[0].id.slice(0,8)} ·`)})
  fireEvent.change(screen.getByLabelText('Tentative'),{target:{value:records[0].id}})
  await screen.findByText(`État: terminé · ${records[0].id}`)
  fireEvent.change(screen.getByLabelText('Observation enregistrée'),{target:{value:'1'}})
  fireEvent.click(await screen.findByText('Explorer les valeurs et les gradients',{selector:'summary'}))
  await screen.findByLabelText('Activations 0: 0.25')
  fireEvent.change(screen.getByLabelText('Source des valeurs neuronales'),{target:{value:'capture'}})
  fireEvent.click(controls.getByLabelText('Sélectionner la couche 4. Couche linéaire'))
  fireEvent.change(controls.getByLabelText('Indice du neurone'),{target:{value:'7'}})
  fireEvent.change(controls.getByLabelText('Première entrée affichée'),{target:{value:'128'}})
  return controls
}

const predictionProject = ():EducationProject => ({...configuredProject(),id:'prediction-project',
  graph:{nodes:[{id:'pixels',kind:'input',params:{features:64}},{id:'scores',kind:'linear',params:{in_features:64,out_features:10}}],edges:[{source:'pixels',target:'scores'}]}})
const checkpointRun = (project:EducationProject,status='completed'):EducationRun => ({id:`prediction-${status}`,status,chapter_id:'01',project_id:project.id,
  request:{graph:structuredClone(project.graph),task:structuredClone(project.task),training:structuredClone(project.training)},events:[{type:'checkpoint',artifact:'checkpoint.pt'}]})
const drawing = (pixel:number) => Array.from({length:64},(_,i)=>i===pixel-1?16:0)
const predicted = (inputs:number[],label:number) => ({phase:'evaluation',normalization:'unit',predictions:[{inputs:[...inputs],label,probabilities:Array.from({length:10},(_,i)=>i === label ? .91 : .01)}]})

function openProjectControls(locale:'fr'|'en'='fr') {
  const summary=screen.getByText(locale==='fr'?'Projet':'Project',{selector:'summary'})
  if(!summary.closest('details')!.open)fireEvent.click(summary)
}

async function openCheckpointStudy(project=predictionProject(),record=checkpointRun(project)) {
  localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
  vi.mocked(api.listEducationRuns).mockResolvedValue([record])
  vi.mocked(api.getEducationRun).mockResolvedValue(record)
  render(<CurriculumLab chapterId="01"/>)
  const attempts=screen.getByLabelText('Tentative') as HTMLSelectElement
  await within(attempts).findByRole('option',{name:new RegExp(`^${record.id.slice(0,8)} ·`)})
  fireEvent.change(attempts,{target:{value:record.id}})
  await waitFor(()=>expect(attempts.value).toBe(record.id))
  return {project,record}
}

// Full-page neuron interactions measured about 6.5 s of synchronous DOM work.
// Allow that total integration budget; individual async query limits stay unchanged.
describe('Open classification workshops', {timeout:10_000}, () => {
  it('keeps the MNIST drawing format in an empty chapter-three workshop without choosing settings or rewriting an explicit 8x8 dataset',async()=>{
    render(<CurriculumLab chapterId="03"/>)
    const drawingElement=()=>screen.getByRole('group',{name:'Exemple à prédire'})
    const drawing=()=>within(drawingElement())
    const pixelCount=()=>drawingElement().querySelectorAll('button[aria-label^="Exemple à prédire "]').length
    expect(pixelCount()).toBe(784)
    expect((screen.getByLabelText('Jeu de données') as HTMLSelectElement).value).toBe('')
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:03')!).task).toEqual({})
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:03')!).training).toEqual({})
    fireEvent.change(screen.getByLabelText('Jeu de données'),{target:{value:'digits'}})
    expect(pixelCount()).toBe(64)
    fireEvent.change(screen.getByLabelText('Jeu de données'),{target:{value:'mnist'}})
    expect(pixelCount()).toBe(784)
    openProjectControls()
    for(let i=0;i<2;i++){
      fireEvent.click(drawing().getByLabelText('Exemple à prédire 784'))
      fireEvent.click(screen.getByRole('button',{name:'Nouvel atelier vide'}))
      expect(pixelCount()).toBe(784)
      expect(drawing().getByLabelText('Exemple à prédire 784').getAttribute('title')).toBe('784: 0')
      expect((screen.getByLabelText('Jeu de données') as HTMLSelectElement).value).toBe('')
    }
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('keeps a removed connection when an older canvas callback reports node movement',async()=>{
    const project=configuredProject()
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    render(<CurriculumLab chapterId="01"/>)
    const priorCanvasCallback=flowCallbacks.onNodesChange!
    fireEvent.click(screen.getByRole('button',{name:'Supprimer connexion 3'}))
    act(()=>priorCanvasCallback([{type:'position',id:'scores',position:{x:20,y:80}}]))
    openProjectControls()
    fireEvent.click(screen.getByText('Enregistrer',{selector:'button'}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    const saved=vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(saved.graph.edges).toHaveLength(6)
    expect(saved.graph.edges.some(edge=>edge.source==='relu-1'&&edge.target==='hidden-2')).toBe(false)
  })

  it('edits an identified personal drawing in place and keeps the remaining examples after removal',async()=>{
    const project=predictionProject()
    project.chapter_id='03'
    project.task.personal_samples=[{inputs:drawing(5),label:2,split:'train'},{inputs:drawing(9),label:8,split:'test'}]
    localStorage.setItem('llmlab-education-draft:03',JSON.stringify(project))
    render(<CurriculumLab chapterId="03"/>)
    fireEvent.click(screen.getByRole('button',{name:'Modifier l’exemple 1'}))
    expect((screen.getByLabelText('Étiquette réelle') as HTMLInputElement).value).toBe('2')
    expect(screen.getByLabelText('Dessiner un chiffre 5').getAttribute('title')).toBe('5: 16')
    fireEvent.change(screen.getByLabelText('Étiquette réelle'),{target:{value:'4'}})
    fireEvent.change(screen.getByLabelText('Groupe de l’exemple'),{target:{value:'validation'}})
    fireEvent.click(screen.getByRole('button',{name:'Enregistrer la correction'}))
    expect(screen.getByText('Correction enregistrée.').getAttribute('role')).toBe('status')
    fireEvent.click(screen.getByRole('button',{name:'Retirer l’exemple 2'}))
    openProjectControls()
    fireEvent.click(screen.getByText('Enregistrer',{selector:'button'}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.saveEducationProject).mock.calls[0][0].task.personal_samples).toEqual([{inputs:drawing(5),label:4,split:'validation'}])
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('predicts two independently drawn examples with clearing between them while preserving the personal-data drawing',async()=>{
    const project=predictionProject()
    const existing={inputs:drawing(33),label:8,split:'train' as const}
    project.task.personal_samples=[existing]
    vi.mocked(api.predictEducationRun).mockResolvedValueOnce(predicted(drawing(2),7)).mockResolvedValueOnce(predicted(drawing(9),3))
    const {record}=await openCheckpointStudy(project)
    const personalPixel=screen.getByLabelText('Dessiner un chiffre 17')
    const optionalData=personalPixel.closest('details')
    if(optionalData)fireEvent.click(optionalData.querySelector('summary')!)
    fireEvent.click(personalPixel)
    fireEvent.change(screen.getByLabelText('Étiquette réelle'),{target:{value:'4'}})
    const tryModel=within(screen.getByRole('heading',{name:'Test du modèle'}).parentElement!)
    fireEvent.click(tryModel.getByLabelText('Exemple à prédire 2'))
    fireEvent.click(tryModel.getByText('Prédire l’exemple',{selector:'button'}))
    await waitFor(()=>expect(api.predictEducationRun).toHaveBeenNthCalledWith(1,record.id,[drawing(2)]))
    await tryModel.findByText(/Chiffre reconnu:\s*7/)
    fireEvent.click(tryModel.getByLabelText('Effacer le dessin · Exemple à prédire'))
    expect(tryModel.queryByText(/Chiffre reconnu:/)).toBeNull()
    expect(tryModel.queryByText('91.0%')).toBeNull()
    fireEvent.click(tryModel.getByLabelText('Exemple à prédire 9'))
    fireEvent.click(tryModel.getByText('Prédire l’exemple',{selector:'button'}))
    await waitFor(()=>expect(api.predictEducationRun).toHaveBeenNthCalledWith(2,record.id,[drawing(9)]))
    await tryModel.findByText(/Chiffre reconnu:\s*3/)
    // Adding the pending personal drawing proves prediction clearing did not
    // erase that independent drawing or change a stored training sample.
    fireEvent.click(screen.getByText('Ajouter aux données',{selector:'button'}))
    openProjectControls()
    fireEvent.click(screen.getByText('Enregistrer',{selector:'button'}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    const saved=vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(saved.task.personal_samples).toEqual([existing,{inputs:drawing(17),label:4,split:'train'}])
    expect(saved.training).toEqual(project.training)
    expect(saved.graph).toEqual(project.graph)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['success','error'] as const)('ignores a late prediction %s after clearing and restoring the same drawing',async outcome=>{
    let finish!:(value:Record<string,any>)=>void,fail!:(error:Error)=>void
    vi.mocked(api.predictEducationRun).mockImplementation(()=>new Promise<Record<string,any>>((resolve,reject)=>{finish=resolve;fail=reject}))
    await openCheckpointStudy()
    const tryModel=within(screen.getByRole('heading',{name:'Test du modèle'}).parentElement!)
    fireEvent.click(tryModel.getByLabelText('Exemple à prédire 2'))
    fireEvent.click(tryModel.getByText('Prédire l’exemple',{selector:'button'}))
    await waitFor(()=>expect(api.predictEducationRun).toHaveBeenCalledTimes(1))
    expect((tryModel.getByText('Prédiction en cours…',{selector:'button'}) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(tryModel.getByLabelText('Effacer le dessin · Exemple à prédire'))
    fireEvent.click(tryModel.getByLabelText('Exemple à prédire 2'))
    await act(async()=>{if(outcome==='success')finish(predicted(drawing(2),7));else fail(new Error('Obsolete prediction error'))})
    expect(tryModel.queryByText(/Chiffre reconnu:/)).toBeNull()
    expect(tryModel.queryByText('91.0%')).toBeNull()
    expect(screen.queryByText('Obsolete prediction error')).toBeNull()
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['error','failed','completed','queued','starting','running','stopping'])('offers no model actions for a %s attempt without an available finished checkpoint',async status=>{
    const project=predictionProject(),record=checkpointRun(project,status)
    // Active runs can already have an initial checkpoint; it is still in use.
    if(['error','failed','completed'].includes(status))record.events=[]
    if(status==='error'||status==='failed')record.error={code:'configuration_error',message:'No checkpoint was created'}
    await openCheckpointStudy(project,record)
    expect(screen.queryByText('Prédire l’exemple',{selector:'button'})).toBeNull()
    expect(screen.queryByText('Continuer l’entraînement',{selector:'button'})).toBeNull()
    expect(screen.queryByText('Calculer ce neurone',{selector:'button'})).toBeNull()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['stopped','interrupted','error','completed'])('keeps an explicitly saved checkpoint usable for a %s attempt',async status=>{
    const project=predictionProject(),record=checkpointRun(project,status)
    if(status==='completed'){record.events=[];record.result={checkpoint:'checkpoint.pt'}}
    await openCheckpointStudy(project,record)
    const predict=screen.getByText('Prédire l’exemple',{selector:'button'}) as HTMLButtonElement
    expect(predict.disabled).toBe(false)
    expect(screen.getByText('Continuer l’entraînement',{selector:'button'})).toBeTruthy()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['noise','seed','project'] as const)('discards an old data preview after changing and restoring its %s context',async field=>{
    const project=predictionProject(),other={...predictionProject(),id:'other-project',name:'Other project'}
    let finish!:(value:Record<string,any>)=>void
    vi.mocked(api.previewEducationDataset).mockImplementation(()=>new Promise<Record<string,any>>(resolve=>{finish=resolve}))
    vi.mocked(api.listEducationProjects).mockResolvedValue([project,other])
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    render(<CurriculumLab chapterId="01"/>)
    openProjectControls()
    const openProject=screen.getByLabelText('Ouvrir un projet enregistré')
    await within(openProject).findByRole('option',{name:'Other project · 01'})
    fireEvent.click(screen.getByText('Préparer et inspecter les données',{selector:'button'}))
    await waitFor(()=>expect(api.previewEducationDataset).toHaveBeenCalledWith(project.task,42))
    if(field==='project'){
      // Project switching is available once preparation finishes. Its old
      // preview must not reappear after returning to the same project.
      await act(async()=>finish({fingerprint:'obsolete-preview',splits:{train:70,validation:15,test:15},examples:[]}))
      await screen.findByRole('heading',{name:'Inspecter les données'})
      fireEvent.change(openProject,{target:{value:other.id}})
      fireEvent.change(openProject,{target:{value:project.id}})
    }else{
      const input=screen.getByLabelText(field==='noise'?'Bruit ajouté':'Graine aléatoire')
      fireEvent.change(input,{target:{value:field==='noise'?'.5':'43'}})
      fireEvent.change(input,{target:{value:field==='noise'?'0':'42'}})
      await act(async()=>finish({fingerprint:'obsolete-preview',splits:{train:70,validation:15,test:15},examples:[]}))
    }
    expect(screen.queryByRole('heading',{name:'Inspecter les données'})).toBeNull()
    expect(screen.queryByText(/obsolete-preview/)).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.saveEducationProject).not.toHaveBeenCalled()
  })

  it('connects directly through the neuron diagram without a separate connector panel, changing settings or executing the model',async()=>{
    const project=neuronProject()
    project.graph.edges=[]
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    render(<CurriculumLab chapterId="01"/>)
    expect(screen.queryByRole('heading',{name:'Connecter les briques'})).toBeNull()
    expect(screen.queryByLabelText('Source de connexion')).toBeNull()
    expect(screen.queryByLabelText('Cible de connexion')).toBeNull()
    await screen.findByText('4 briques · 0 connexions')
    fireEvent.click(screen.getByRole('button',{name:'Choisir la sortie de 1. Entrée'}))
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Relier à l’entrée de 2. Couche linéaire'}))
    expect(screen.getByText('4 briques · 1 connexions')).toBeTruthy()
    openProjectControls()
    fireEvent.click(screen.getByRole('button',{name:'Enregistrer'}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    const saved=vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(saved.graph.edges).toEqual([{source:'pixels',target:'hidden'}])
    expect(saved.graph.nodes).toEqual(project.graph.nodes)
    expect(saved.task).toEqual(project.task)
    expect(saved.training).toEqual(project.training)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
  })

  it('only evaluates a selected neuron on explicit request using the saved capture raw inputs and selected row window',async()=>{
    const record=neuronRun()
    vi.mocked(api.inspectEducationNeuron).mockResolvedValue(neuronResult())
    const controls=await openNeuronStudy([record])
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    // The displayed training example is used, rather than the independent
    // demonstrator drawing. Its bright pixel is index 3.
    fireEvent.click(screen.getByLabelText('Exemple à prédire 2'))
    fireEvent.click(controls.getByText('Calculer ce neurone',{selector:'button'}))
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledWith(record.id,{inputs:neuronCapture().sample.inputs,node_id:'output',neuron_index:7,input_start:128,input_count:16}))
    expect(await screen.findByText('Calcul avec le modèle sauvegardé · étape 9')).toBeTruthy()
    expect(screen.getByText('12,345')).toBeTruthy()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('replays a saved neuron inspection at its exact index and input window without executing the model',async()=>{
    const record=neuronRun()
    record.events.push({type:'inference',mode:'inspect-neuron',artifact:'inferences/neuron.json'})
    const controls=await openNeuronStudy([record])
    fireEvent.change(controls.getByLabelText('Indice du neurone'),{target:{value:'0'}})
    fireEvent.change(controls.getByLabelText('Première entrée affichée'),{target:{value:'0'}})
    fireEvent.change(screen.getByLabelText('Inspection neuronale enregistrée'),{target:{value:'inferences/neuron.json'}})
    expect(await screen.findByText('Inspection enregistrée · relecture, aucun nouveau calcul · étape 9')).toBeTruthy()
    expect((controls.getByLabelText('Indice du neurone') as HTMLInputElement).value).toBe('7')
    expect((controls.getByLabelText('Première entrée affichée') as HTMLInputElement).value).toBe('128')
    expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id,'inferences/neuron.json')
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('does not attach a late neuron evaluation to another selected attempt',async()=>{
    let finish!:(value:Record<string,any>)=>void
    vi.mocked(api.inspectEducationNeuron).mockImplementation(()=>new Promise<Record<string,any>>(resolve=>{finish=resolve}))
    const first=neuronRun('neuron-first'),second=neuronRun('neuron-second')
    const controls=await openNeuronStudy([first,second])
    fireEvent.click(controls.getByText('Calculer ce neurone',{selector:'button'}))
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledTimes(1))
    fireEvent.change(screen.getByLabelText('Tentative'),{target:{value:second.id}})
    await screen.findByText(`État: terminé · ${second.id}`)
    await act(async()=>finish(neuronResult()))
    expect(screen.queryByText('Calcul avec le modèle sauvegardé · étape 9')).toBeNull()
    expect(api.getEducationRun).toHaveBeenCalledTimes(2)
  })

  it('does not display an old evaluation after editing a graph and restoring its previous dimensions',async()=>{
    let finish!:(value:Record<string,any>)=>void
    vi.mocked(api.inspectEducationNeuron).mockImplementation(()=>new Promise<Record<string,any>>(resolve=>{finish=resolve}))
    const controls=await openNeuronStudy()
    fireEvent.click(controls.getByText('Calculer ce neurone',{selector:'button'}))
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledTimes(1))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'11'}})
    await act(async()=>finish(neuronResult()))
    expect(screen.queryByText('Calcul avec le modèle sauvegardé · étape 9')).toBeNull()
    expect(controls.queryByText('Calculer ce neurone',{selector:'button'})).toBeNull()
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'10'}})
    expect(screen.queryByText('Calcul avec le modèle sauvegardé · étape 9')).toBeNull()
  })

  it('waits for the newly selected capture before inspecting its own raw example',async()=>{
    let finishCapture!:(value:Record<string,any>)=>void
    const record=neuronRun()
    record.events.push({type:'observation',step:2,artifact:'observations/new-example.json'})
    vi.mocked(api.inspectEducationNeuron).mockResolvedValue(neuronResult())
    const controls=await openNeuronStudy([record])
    vi.mocked(api.getEducationArtifact).mockImplementation(async(_id,name)=>name==='observations/new-example.json'?new Promise<Record<string,any>>(resolve=>{finishCapture=resolve}):neuronCapture())
    fireEvent.change(screen.getByLabelText('Observation enregistrée'),{target:{value:'2'}})
    await waitFor(()=>expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id,'observations/new-example.json'))
    const pendingButton=controls.queryByText('Calculer ce neurone',{selector:'button'}) as HTMLButtonElement|null
    expect(pendingButton===null||pendingButton.disabled).toBe(true)
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
    const next=neuronCapture()
    next.step=2;next.sample.inputs=Array.from({length:64},(_,i)=>i===5?16:0)
    next.sample.normalized_inputs=Array.from({length:64},(_,i)=>i===5?1:0)
    await act(async()=>finishCapture(next))
    fireEvent.click(await controls.findByText('Calculer ce neurone',{selector:'button'}))
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledWith(record.id,{inputs:next.sample.inputs,node_id:'output',neuron_index:7,input_start:128,input_count:16}))
  })

  it('keeps an empty workshop unchanged and marks all missing settings without saving or starting an attempt', async () => {
    render(<CurriculumLab chapterId="04" />)
    await screen.findByText(/L’atelier est vide/)
    expect(screen.getByText('0 briques · 0 connexions')).toBeTruthy()
    expect((screen.getByLabelText('Jeu de données') as HTMLSelectElement).value).toBe('')
    for (const setting of ['Époques','Taille de batch','Taux d’apprentissage','Graine aléatoire','Régularisation des poids']) expect((screen.getByLabelText(setting) as HTMLInputElement).value).toBe('')
    for (const radio of within(screen.getByRole('group',{name:'Normalisation'})).getAllByRole('radio')) expect((radio as HTMLInputElement).checked).toBe(false)
    const before=JSON.parse(localStorage.getItem('llmlab-education-draft:04')!)
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    expect(await screen.findByText('Compléter les réglages signalés avant de continuer.')).toBeTruthy()
    expect(screen.getByText('Choisir une normalisation.')).toBeTruthy()
    expect(screen.getByText('Choisir un optimiseur.')).toBeTruthy()
    await waitFor(()=>expect(document.activeElement).toBe(screen.getByLabelText('Jeu de données')))
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:04')!)).toEqual(before)
    expect(before.graph).toEqual({nodes:[],edges:[]})
    expect(before.task).toEqual({})
    expect(before.training).toEqual({})
  })

  it('focuses a missing normalization and submits only the explicitly selected unit scale with all other settings unchanged',async()=>{
    const project=configuredProject()
    delete project.task.normalization
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.startEducationRun).mockImplementation(async submitted=>({id:'configured-run',status:'completed',project_id:submitted.id,
      request:{graph:submitted.graph,task:submitted.task,training:submitted.training},events:[]}))
    render(<CurriculumLab chapterId="01"/>)
    const normalization=screen.getByRole('group',{name:'Normalisation'})
    const unit=within(normalization).getByRole('radio',{name:'Échelle unité (0 à 1)'}) as HTMLInputElement
    const none=within(normalization).getByRole('radio',{name:'Sans normalisation'}) as HTMLInputElement
    expect(unit.checked).toBe(false);expect(none.checked).toBe(false)
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    expect(within(normalization).getByText('Choisir une normalisation.')).toBeTruthy()
    expect(normalization.getAttribute('aria-invalid')).toBe('true')
    await waitFor(()=>expect(document.activeElement).toBe(unit))
    expect(unit.checked).toBe(false)
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:01')!)).toEqual(project)
    fireEvent.click(unit)
    expect(unit.checked).toBe(true)
    expect(within(normalization).queryByText('Choisir une normalisation.')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    expect(api.saveEducationProject).toHaveBeenCalledTimes(1)
    const saved=vi.mocked(api.saveEducationProject).mock.calls[0][0]
    const submitted=vi.mocked(api.startEducationRun).mock.calls[0][0]
    expect(saved).toEqual({...project,task:{...project.task,normalization:'unit'}})
    expect(submitted.task).toEqual({...project.task,normalization:'unit'})
    expect(submitted.training).toEqual(project.training)
    expect(submitted.training.weight_decay).toBe(1)
    expect(submitted.graph).toEqual(project.graph)
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
  })

  it('prepares data with its explicit seed before any training settings are entered',async()=>{
    const project=configuredProject()
    project.training={seed:0}
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.previewEducationDataset).mockResolvedValue({splits:{train:70,validation:15,test:15},examples:[]})
    render(<CurriculumLab chapterId="01"/>)
    const seed=screen.getByLabelText('Graine aléatoire')
    const dataPanel=seed.closest('#numeric-data')!
    const prepare=screen.getByRole('button',{name:'Préparer et inspecter les données'})
    const launch=screen.getByRole('button',{name:'Lancer l’expérience'})
    expect(dataPanel.contains(prepare)).toBe(true)
    expect(seed.compareDocumentPosition(prepare)&Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(prepare.compareDocumentPosition(launch)&Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    fireEvent.click(prepare)
    await waitFor(()=>expect(api.previewEducationDataset).toHaveBeenCalledWith(project.task,0))
    expect(await screen.findByRole('heading',{name:'Inspecter les données'})).toBeTruthy()
    for(const label of ['Époques','Taille de batch','Taux d’apprentissage','Régularisation des poids']) expect((screen.getByLabelText(label) as HTMLInputElement).value).toBe('')
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:01')!)).toEqual(project)
  })

  it.each([
    ['fr','Le problème','Comprendre le MLP','Réseau','Normalisation','Graine aléatoire','Préparer et inspecter les données','Lancer l’expérience',/diviser par 255/],
    ['en','The problem','Understand the MLP','Network','Normalization','Random seed','Prepare and inspect data','Run the experiment',/dividing by 255/],
  ] as const)('places each explanation beside its controls in reading order in %s',async(locale,problem,concepts,network,normalization,seedLabel,prepareLabel,launchLabel,hint)=>{
    localStorage.setItem('llmlab-education-locale',locale)
    render(<CurriculumLab chapterId="01"/>)
    expect(screen.getAllByRole('heading',{name:problem})).toHaveLength(1)
    expect(screen.getAllByRole('heading',{name:concepts})).toHaveLength(1)
    const introduction=document.getElementById('chapter-introduction')!
    expect(introduction.contains(screen.getByRole('heading',{name:problem}))).toBe(true)
    expect(introduction.contains(screen.getByRole('heading',{name:concepts}))).toBe(true)
    const networkPanel=screen.getByRole('heading',{name:network}).closest('section')!
    const normalizationGroup=screen.getByRole('group',{name:normalization})
    const normalizationHint=document.getElementById(normalizationGroup.getAttribute('aria-describedby')!.split(' ')[0])!
    expect(normalizationHint.textContent).toMatch(hint)
    const dataPanel=normalizationGroup.closest('#numeric-data')!
    expect(dataPanel.contains(normalizationHint)).toBe(true)
    expect(normalizationGroup.contains(normalizationHint)).toBe(true)
    expect(networkPanel.contains(normalizationHint)).toBe(false)
    expect(within(networkPanel).queryByRole('group',{name:normalization})).toBeNull()
    const seed=screen.getByLabelText(seedLabel)
    expect(dataPanel.contains(seed)).toBe(true)
    expect(seed.compareDocumentPosition(screen.getByRole('button',{name:prepareLabel}))&Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(dataPanel.compareDocumentPosition(screen.getByRole('button',{name:launchLabel}))&Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it.each(['fr','en'] as const)('groups chapter 1 into an introduction, four ordered steps and a conclusion in %s',async locale=>{
    localStorage.setItem('llmlab-education-locale',locale)
    const onChapter=vi.fn()
    render(<CurriculumLab chapterId="01" onChapter={onChapter}/>)
    const headings=screen.getAllByRole('heading',{level:2}).map(heading=>heading.textContent)
    expect(headings.slice(0,6)).toEqual(locale==='fr'?[
      'Introduction','Étape 1 — Préparation du modèle','Étape 2 — Préparation des données d’entraînement','Étape 3 — Entraînement','Étape 4 — Tests','Conclusion',
    ]:[
      'Introduction','Step 1 — Model preparation','Step 2 — Training data preparation','Step 3 — Training','Step 4 — Tests','Conclusion',
    ])
    const stage=(number:number)=>document.getElementById(`chapter-step-${number}`)!
    const label=(fr:string,en:string)=>locale==='fr'?fr:en
    openProjectControls(locale)
    expect(stage(1).contains(screen.getByLabelText(label('Nom du projet','Project name')))).toBe(true)
    expect(stage(1).contains(screen.getByRole('button',{name:label('+ Entrée','+ Input')}))).toBe(true)
    expect(stage(2).contains(screen.getByLabelText(label('Jeu de données','Dataset')))).toBe(true)
    expect(stage(3).contains(screen.getByRole('button',{name:label('Lancer l’expérience','Run the experiment')}))).toBe(true)
    expect(stage(3).contains(screen.getByLabelText(label('Tentative','Attempt')))).toBe(true)
    expect(stage(4).contains(screen.getByLabelText(label('Exemple à prédire','Example to predict')))).toBe(true)
    const conclusion=document.getElementById('chapter-conclusion')!
    const extension=screen.getByText(label('Extension : reconnaître des vêtements','Extension: recognize clothing'),{selector:'summary'})
    expect(conclusion.contains(extension)).toBe(true)
    expect(stage(4).contains(extension)).toBe(false)
    expect(conclusion.contains(screen.getByText(label('Pistes à essayer','Things to try'),{selector:'summary'}))).toBe(true)
    expect(screen.getByRole('navigation',{name:label('Parcours du chapitre','Chapter journey')}).querySelectorAll('a')).toHaveLength(6)
    fireEvent.click(within(conclusion).getByRole('button',{name:/^(Chapitre|Chapter) 2 —/}))
    expect(onChapter).toHaveBeenLastCalledWith('02')
    expect(document.getElementById('chapter-step-1')).toBeTruthy()
    expect(screen.getByRole('heading',{name:label('Étape 2 — Entraînement','Step 2 — Training')})).toBeTruthy()
    expect(document.getElementById('chapter-conclusion')).toBeTruthy()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('allows four explicit layers of 1024 neurons and saves an incomplete graph unchanged', async () => {
    const view = render(<CurriculumLab chapterId="01" />)
    const construction=within(document.getElementById('chapter-step-1')!)
    for (let i=0;i<4;i++) {
      fireEvent.click(construction.getByRole('button',{name:'+ Linéaire'}))
      fireEvent.change(construction.getByLabelText('Dimension d’entrée'),{target:{value:'1024'}})
      fireEvent.change(construction.getByLabelText('Nombre de neurones'),{target:{value:'1024'}})
    }
    expect(screen.getByText('4 briques · 0 connexions')).toBeTruthy()
    openProjectControls()
    fireEvent.click(construction.getByRole('button',{name:'Enregistrer'}))
    await waitFor(() => expect(api.saveEducationProject).toHaveBeenCalled())
    const draft = vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(draft.graph.nodes).toHaveLength(4)
    expect(draft.graph.edges).toEqual([])
    expect(draft.graph.nodes.every(node => node.params.in_features === 1024 && node.params.out_features === 1024)).toBe(true)
    view.unmount()
    render(<CurriculumLab chapterId="01" />)
    expect(screen.getByText('4 briques · 0 connexions')).toBeTruthy()
    expect((screen.getByLabelText('Époques') as HTMLInputElement).value).toBe('')
  })

  it('switches the full workshop language and retains named editable block versions as independent copies', async () => {
    render(<CurriculumLab chapterId="01" />)
    fireEvent.change(screen.getByLabelText('Language / Langue'),{target:{value:'en'}})
    expect(screen.getByRole('heading',{name:'Network'})).toBeTruthy()
    expect(localStorage.getItem('llmlab-education-locale')).toBe('en')
    fireEvent.click(screen.getByRole('button',{name:'+ Linear'}))
    fireEvent.change(screen.getByLabelText('Input dimension'),{target:{value:'64'}})
    fireEvent.change(screen.getByLabelText('Number of neurons'),{target:{value:'16'}})
    fireEvent.click(screen.getByText('Reusable blocks (optional)',{selector:'summary'}))
    fireEvent.change(screen.getByLabelText('Block name'),{target:{value:'My projection'}})
    fireEvent.click(screen.getByRole('button',{name:'Save a version'}))
    fireEvent.click(screen.getByRole('button',{name:'Insert'}))
    fireEvent.change(screen.getByLabelText('Number of neurons'),{target:{value:'32'}})
    const blocks = JSON.parse(localStorage.getItem('llmlab-education-blocks')!)
    expect(blocks[0].version).toBe(1)
    expect(blocks[0].graph.nodes[0].params.out_features).toBe(16)
    openProjectControls('en')
    fireEvent.click(screen.getByRole('button',{name:'Save'}))
    await waitFor(() => expect(api.saveEducationProject).toHaveBeenCalled())
    const project = vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(project.graph.nodes).toHaveLength(2)
    expect(new Set(project.graph.nodes.map(node => node.id)).size).toBe(2)
  })

  it('shows revision conflicts without overwriting the unsaved graph', async () => {
    const current: EducationProject = {id:'server',revision:4,chapter_id:'01',name:'Saved elsewhere',graph:{nodes:[],edges:[]},task:{},training:{}}
    vi.mocked(api.saveEducationProject).mockRejectedValue({response:{status:409,data:{detail:{message:'A newer saved version exists',current}}}})
    render(<CurriculumLab chapterId="01" />)
    fireEvent.click(screen.getByRole('button',{name:'+ Entrée'}))
    openProjectControls()
    fireEvent.click(screen.getByRole('button',{name:'Enregistrer'}))
    expect(await screen.findByText('A newer saved version exists')).toBeTruthy()
    expect(screen.getByText('1 briques · 0 connexions')).toBeTruthy()
    fireEvent.click(screen.getByRole('button',{name:'Recharger la version enregistrée'}))
    expect(screen.getByText('0 briques · 0 connexions')).toBeTruthy()
    expect((screen.getByLabelText('Nom du projet') as HTMLInputElement).value).toBe('Saved elsewhere')
  })

  it('keeps edits made while an earlier save request is still in flight', async () => {
    let finish!: (project: EducationProject) => void
    vi.mocked(api.saveEducationProject).mockImplementation(() => new Promise(resolve => { finish=resolve }))
    render(<CurriculumLab chapterId="01" />)
    openProjectControls()
    fireEvent.change(screen.getByLabelText('Nom du projet'),{target:{value:'Before request'}})
    fireEvent.click(screen.getByRole('button',{name:'Enregistrer'}))
    await waitFor(() => expect(api.saveEducationProject).toHaveBeenCalled())
    fireEvent.change(screen.getByLabelText('Nom du projet'),{target:{value:'Edited during request'}})
    await act(async () => finish({...vi.mocked(api.saveEducationProject).mock.calls[0][0],id:'project-1',revision:1}))
    expect((screen.getByLabelText('Nom du projet') as HTMLInputElement).value).toBe('Edited during request')
    const local = JSON.parse(localStorage.getItem('llmlab-education-draft:01')!)
    expect(local.name).toBe('Edited during request')
    expect(local.id).toBe('project-1')
    expect(local.revision).toBe(1)
  })

  it('renders persisted computed observations and preserves raw drawing inputs for checkpoint prediction', async () => {
    const project: EducationProject = {id:'project-1',revision:1,chapter_id:'01',name:'Digits',graph:{nodes:[{id:'linear-1',kind:'linear',params:{in_features:64,out_features:10}}],edges:[]},task:{dataset:'digits'},training:{seed:42}}
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    const record: EducationRun = {id:'run-recorded',status:'completed',request:{graph:project.graph,task:project.task,training:project.training},events:[
      {type:'checkpoint',artifact:'checkpoint.pt'},
      {type:'dataset',artifact:'dataset.json',splits:{train:1,validation:1,test:1},class_counts:{train:{'4':1},validation:{'4':1},test:{'4':1}}},
      {type:'metric',step:1,train_loss:1.5,validation_loss:2.5},
      {type:'observation',step:1,artifact:'observations/epoch-1-step-1.json'},
    ],result:{evaluation:{test:{accuracy:.5,loss:2.5,confusion_matrix:[[1,0],[1,0]]}}}}
    vi.mocked(api.listEducationRuns).mockResolvedValue([record])
    vi.mocked(api.getEducationRun).mockResolvedValue(record)
    vi.mocked(api.getEducationArtifact).mockImplementation(async (_id,name) => name === 'dataset.json' ? {examples:[{label:4,inputs:Array.from({length:64},(_,i) => i===1?16:0),split:'train'}],splits:{train:1,validation:1,test:1},class_counts:{train:{'4':1}}} : {gradient_scope:'batch',batch_size:32,update_applied:true,sample:{label:4,inputs:Array.from({length:64},(_,i) => i===1?16:0),probabilities:[.05,.05,.05,.05,.55,.05,.05,.05,.05,.05]},layers:[{node_id:'linear-1',kind:'linear',activations:[.5,-.25],activation_shape:[32,10],gradients:[.125,-.5],weight_gradients:[[.01,.02]],weight_shape:[10,64],weights_before:[1,2],weights_after:[.99,2.01]}]})
    vi.mocked(api.predictEducationRun).mockResolvedValue({phase:'evaluation',normalization:'unit',predictions:[{label:4,probabilities:[.05,.05,.05,.05,.55,.05,.05,.05,.05,.05],layers:[{node_id:'linear-1',kind:'linear',activations:[.2,.9]}]}]})
    render(<CurriculumLab chapterId="01" />)
    await screen.findByRole('option',{name:/^run-reco ·/})
    fireEvent.change(screen.getByLabelText('Tentative'),{target:{value:record.id}})
    await screen.findByText('État: terminé · run-recorded')
    fireEvent.change(screen.getByLabelText('Observation enregistrée'),{target:{value:'1'}})
    fireEvent.click(await screen.findByText('Explorer les valeurs et les gradients',{selector:'summary'}))
    expect(await screen.findByLabelText('Activations 0: 0.5')).toBeTruthy()
    expect(screen.getByLabelText('Poids avant la mise à jour 0: 1')).toBeTruthy()
    expect(screen.getByLabelText('Poids après la mise à jour 0: 0.99')).toBeTruthy()
    fireEvent.click(screen.getByLabelText('Exemple à prédire 2'))
    const catalogueReadsBeforePrediction=vi.mocked(achievements.getEducationAchievements).mock.calls.length
    fireEvent.click(screen.getByRole('button',{name:'Prédire l’exemple'}))
    await waitFor(() => expect(api.predictEducationRun).toHaveBeenCalled())
    const [runId,inputs] = vi.mocked(api.predictEducationRun).mock.calls[0]
    expect(runId).toBe(record.id)
    expect(inputs[0]).toHaveLength(64)
    expect(inputs[0][1]).toBe(16)
    expect((await screen.findAllByText('55.0%')).length).toBe(2)
    fireEvent.click(screen.getByText('Voir les activations de ce dessin',{selector:'summary'}))
    expect(screen.getByLabelText('Activations de l’exemple prédit 0: 0.2')).toBeTruthy()
    expect(vi.mocked(api.getEducationArtifact).mock.calls.some(([,name]) => name === 'dataset.json')).toBe(true)
    expect(vi.mocked(api.getEducationArtifact).mock.calls.some(([,name]) => name === 'observations/epoch-1-step-1.json')).toBe(true)
    await waitFor(()=>expect(vi.mocked(achievements.getEducationAchievements).mock.calls.length).toBeGreaterThan(catalogueReadsBeforePrediction))
    expect(localStorage.getItem('llmlab-education-achievements')).toBeNull()
    expect(achievements.acknowledgeEducationAchievements).not.toHaveBeenCalled()
  })

  it('opens a saved achievement attempt from its hash without launching training or prediction', async () => {
    const project:EducationProject={id:'proof-project',revision:2,chapter_id:'01',name:'Saved proof',graph:{nodes:[{id:'linear-proof',kind:'linear',params:{in_features:64,out_features:10}}],edges:[]},task:{dataset:'digits'},training:{seed:42}}
    const run:EducationRun={id:'proof-run',project_id:project.id,chapter_id:'01',status:'completed',request:{graph:project.graph,task:project.task,training:project.training},events:[{type:'checkpoint',artifact:'checkpoint.pt'},{type:'observation',step:4,artifact:'observations/proof.json'}]}
    vi.mocked(api.getEducationRun).mockResolvedValue(run)
    vi.mocked(api.getEducationProject).mockResolvedValue(project)
    vi.mocked(api.getEducationArtifact).mockResolvedValue({phase:'training',sample:{label:4,probabilities:[.1,.9]},layers:[{node_id:'linear-proof',kind:'linear',activations:[.123,.456]}]})
    window.history.replaceState(null,'','/#view=curriculum&chapter=01&attempt=proof-run')
    render(<CurriculumLab chapterId="01"/>)
    await screen.findByText('État: terminé · proof-run')
    openProjectControls()
    expect((screen.getByLabelText('Nom du projet') as HTMLInputElement).value).toBe('Saved proof')
    fireEvent.click(await screen.findByText('Explorer les valeurs et les gradients',{selector:'summary'}))
    expect(await screen.findByLabelText('Activations 0: 0.123')).toBeTruthy()
    expect(api.getEducationProject).toHaveBeenCalledWith('proof-project')
    expect(api.getEducationArtifact).toHaveBeenCalledWith('proof-run','observations/proof.json')
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })
})


describe('numeric training failure visibility',{timeout:15_000},()=>{
  it('brings a polled dimension failure beside launch controls while retaining checkpoint metrics',async()=>{
    const project=configuredProject(),request={graph:configuredProject().graph,task:configuredProject().task,training:configuredProject().training}
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.startEducationRun).mockResolvedValue({id:'broken-dimensions',status:'running',request,events:[]})
    vi.mocked(api.getEducationRun).mockResolvedValue({id:'broken-dimensions',status:'error',request,
      error:{code:'dimension_mismatch',message:'EducationError: Layer expects 512 inputs; its predecessor outputs 784.',node_id:'hidden-1'},
      events:[{type:'checkpoint',artifact:'checkpoint.pt'},{type:'metric',step:3000,epoch:1,train_loss:.13,validation_loss:.179}]})
    render(<CurriculumLab chapterId="01"/>)
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    const alert=await screen.findByRole('alert',{name:'Erreur de cette tentative'})
    expect(alert.closest('#numeric-training')).toBeTruthy()
    expect(within(alert).getByText('Cette couche attend 512 valeurs, mais la précédente en produit 784.')).toBeTruthy()
    expect(within(alert).getByRole('button',{name:'Sélectionner la brique'})).toBeTruthy()
    expect(within(alert).getByRole('link',{name:'Journal du processus'}).getAttribute('href')).toBe('/api/education/runs/broken-dimensions/log')
    expect(document.activeElement).toBe(alert)
    expect(screen.getByRole('img',{name:'Courbes de perte'})).toBeTruthy()
  })

  it.each([
    [{code:'out_of_memory',message:'RuntimeError: CUDA out of memory. Tried to allocate 2 GiB.'},'Mémoire GPU CUDA insuffisante.'],
    [undefined,'Le processus de calcul s’est interrompu sans fournir de message. Consulter le journal.'],
  ] as const)('shows terminal errors without requiring an error detail disclosure',async(error,message)=>{
    const project=configuredProject()
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.startEducationRun).mockResolvedValue({id:'failed-at-start',status:'error',events:[],error})
    render(<CurriculumLab chapterId="01"/>)
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    const alert=await screen.findByRole('alert',{name:'Erreur de cette tentative'})
    const explanation=within(alert).getAllByText(message,{selector:'p'}).find(element=>!element.closest('details'))
    expect(explanation).toBeTruthy()
    expect(alert.closest('#numeric-training')).toBeTruthy()
    expect(document.activeElement).toBe(alert)
  })

  it('reports a rejected launch beside its button',async()=>{
    const project=configuredProject()
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.startEducationRun).mockRejectedValue(new Error('Training service unavailable'))
    render(<CurriculumLab chapterId="01"/>)
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    const alert=await screen.findByRole('alert',{name:'Erreur de cette tentative'})
    expect(within(alert).getByText('Impossible de lancer l’entraînement')).toBeTruthy()
    expect(within(alert).getAllByText('Training service unavailable').length).toBeGreaterThan(0)
    expect(alert.closest('#numeric-training')).toBeTruthy()
    expect(document.activeElement).toBe(alert)
  })
})

describe('MNIST and Fashion-MNIST integration',{timeout:15_000},()=>{
  const metadata={dataset:'fashion_mnist',fingerprint:'fashion-real-splits',image:{width:28,height:28,pixel_max:255},classes:10,total_examples:70000,examples:[],splits:{train:54000,validation:6000,test:10000}}
  it('submits explicitly enabled variations while preserving the chosen graph and training settings',async()=>{
    const project=configuredProject();project.task={...project.task,dataset:'mnist',train_fraction:.9,validation_fraction:.1}
    project.graph.nodes[0].params.features=784;project.graph.nodes[1].params.in_features=784
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.startEducationRun).mockImplementation(async submitted=>({id:'augmented-model',status:'completed',events:[],request:{graph:submitted.graph,task:submitted.task,training:submitted.training}}))
    render(<CurriculumLab chapterId="01"/>)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('checkbox',{name:'Varier les images pendant l’entraînement'}))
    fireEvent.change(screen.getByLabelText('Échelle minimale'),{target:{value:'.8'}})
    expect(api.startEducationRun).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Lancer l’expérience'}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    const submitted=vi.mocked(api.startEducationRun).mock.calls[0][0]
    expect(submitted.task).toEqual({...project.task,augmentation:{...RECOMMENDED_IMAGE_AUGMENTATION,scale_min:.8}})
    expect(submitted.graph).toEqual(project.graph)
    expect(submitted.training).toEqual(project.training)
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })
  it('tests a held-out MNIST image without transforming its pixels or passing the expected answer to the model',async()=>{
    const project=predictionProject();project.task={dataset:'mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1}
    project.graph.nodes[0].params.features=784;project.graph.nodes[1].params.in_features=784
    const run=checkpointRun(project);run.events.push({type:'dataset',artifact:'dataset.json'})
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.listEducationRuns).mockResolvedValue([run]);vi.mocked(api.getEducationRun).mockResolvedValue(run)
    vi.mocked(api.getEducationArtifact).mockResolvedValue({...metadata,dataset:'mnist'})
    const inputs=Array.from({length:784},(_,i)=>i===70?255:0)
    vi.mocked(api.educationDatasetExamples).mockResolvedValue({examples:[{index:60001,inputs,label:0,split:'test'}],offset:0,limit:12,total:1})
    vi.mocked(api.predictEducationRun).mockResolvedValue(predicted(inputs,9))
    render(<CurriculumLab chapterId="01"/>)
    await within(screen.getByLabelText('Tentative')).findByRole('option',{name:new RegExp(`^${run.id.slice(0,8)} ·`)})
    fireEvent.change(screen.getByLabelText('Tentative'),{target:{value:run.id}})
    const demo=within(screen.getByRole('heading',{name:'Test du modèle'}).closest('section')!)
    fireEvent.click(demo.getByText('Choisir une image du test MNIST'))
    fireEvent.click(await demo.findByRole('button',{name:'Charger des exemples'}))
    expect(api.educationDatasetExamples).toHaveBeenLastCalledWith(project.task,42,{offset:0,limit:12,split:'test'})
    fireEvent.click(await demo.findByRole('button',{name:'Charger cet exemple à prédire'}))
    expect(demo.getByRole('img',{name:'Pixels envoyés au modèle'}).getAttribute('src')).toBe(grayscaleImageUrl(inputs,imageMetadata('mnist')))
    expect(demo.getByText('Étiquette attendue: 0')).toBeTruthy()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    fireEvent.click(demo.getByRole('button',{name:'Prédire l’exemple'}))
    await demo.findByText('Chiffre reconnu: 9')
    expect(demo.getByText('Réponse incorrecte · attendu 0')).toBeTruthy()
    expect(api.predictEducationRun).toHaveBeenLastCalledWith(run.id,[inputs])
    expect(demo.getByRole('img',{name:'Image utilisée pour cette prédiction'}).getAttribute('src')).toBe(grayscaleImageUrl(inputs,imageMetadata('mnist')))
    fireEvent.click(demo.getByLabelText('Effacer le dessin · Exemple à prédire'))
    expect(demo.queryByText('Chiffre reconnu: 9')).toBeNull()
    expect(demo.queryByText('Réponse incorrecte · attendu 0')).toBeNull()
    expect(demo.getByRole('img',{name:'Pixels envoyés au modèle'}).getAttribute('src')).toBe(grayscaleImageUrl(Array(784).fill(0),imageMetadata('mnist')))
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('sends a freehand MNIST drawing unchanged and uses its manual label only to read the result',async()=>{
    const project=predictionProject();project.task={...project.task,dataset:'mnist',train_fraction:.9,validation_fraction:.1,augmentation:{...RECOMMENDED_IMAGE_AUGMENTATION}}
    project.graph.nodes[0].params.features=784;project.graph.nodes[1].params.in_features=784
    vi.mocked(api.predictEducationRun).mockImplementation(async(_id,inputs)=>predicted(inputs[0],9))
    const {record}=await openCheckpointStudy(project)
    const demo=within(screen.getByRole('heading',{name:'Test du modèle'}).closest('section')!)
    fireEvent.click(demo.getByLabelText('Exemple à prédire 100'))
    const input=Array.from(demo.getByRole('group',{name:'Exemple à prédire'}).querySelectorAll('[data-pixel]')).map(element=>Number(element.getAttribute('title')?.split(': ')[1]))
    expect(input[99]).toBe(255)
    fireEvent.change(demo.getByLabelText('Chiffre dessiné (facultatif)'),{target:{value:'0'}})
    fireEvent.click(demo.getByRole('button',{name:'Prédire l’exemple'}))
    await demo.findByText('Chiffre reconnu: 9')
    expect(api.predictEducationRun).toHaveBeenCalledExactlyOnceWith(record.id,[input])
    expect(demo.getByText('Réponse incorrecte · attendu 0')).toBeTruthy()
    fireEvent.click(demo.getByLabelText('Effacer le dessin · Exemple à prédire'))
    expect((demo.getByLabelText('Chiffre dessiné (facultatif)') as HTMLSelectElement).value).toBe('')
    fireEvent.click(demo.getByRole('button',{name:'Prédire l’exemple'}))
    await waitFor(()=>expect(api.predictEducationRun).toHaveBeenNthCalledWith(2,record.id,[Array(784).fill(0)]))
  })
  it('prepares MNIST metadata without changing the construction or fetching images',async()=>{
    const project=configuredProject();project.task={dataset:'mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1}
    project.graph.nodes[0].params.features=784;project.graph.nodes[1].params.in_features=784
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.previewEducationDataset).mockResolvedValue({...metadata,dataset:'mnist'})
    render(<CurriculumLab chapterId="01"/>)
    fireEvent.click(screen.getByRole('button',{name:'Préparer et inspecter les données'}))
    await screen.findByRole('button',{name:'Charger des exemples'})
    expect(api.previewEducationDataset).toHaveBeenCalledWith(project.task,42)
    expect(api.educationDatasetExamples).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:01')!).graph).toEqual(project.graph)
    expect(screen.getByText('Test officiel séparé : 10 000 images')).toBeTruthy()
  })
  it('loads one official Fashion test image and predicts the same784raw values with clothing names',async()=>{
    const project=predictionProject();project.task={dataset:'fashion_mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1}
    project.graph.nodes[0].params.features=784;project.graph.nodes[1].params.in_features=784
    const run=checkpointRun(project);run.events.push({type:'dataset',artifact:'dataset.json'})
    localStorage.setItem('llmlab-education-draft:01',JSON.stringify(project))
    vi.mocked(api.listEducationRuns).mockResolvedValue([run]);vi.mocked(api.getEducationRun).mockResolvedValue(run)
    vi.mocked(api.getEducationArtifact).mockResolvedValue(metadata)
    const inputs=Array.from({length:784},(_,i)=>i===70?255:0)
    vi.mocked(api.educationDatasetExamples).mockResolvedValue({examples:[{index:60001,inputs,label:9,split:'test'}],offset:0,limit:12,total:1})
    vi.mocked(api.predictEducationRun).mockResolvedValue({predictions:[{label:9,inputs,probabilities:Array.from({length:10},(_,i)=>i===9?1:0),layers:[{node_id:'scores',kind:'linear',activations:Array(10).fill(0)}]}]})
    render(<CurriculumLab chapterId="01"/>)
    await within(screen.getByLabelText('Tentative')).findByRole('option',{name:new RegExp(`^${run.id.slice(0,8)} ·`)})
    fireEvent.change(screen.getByLabelText('Tentative'),{target:{value:run.id}})
    const demo=within(screen.getByRole('heading',{name:'Test du modèle'}).closest('section')!)
    const load=await demo.findByRole('button',{name:'Charger des exemples'})
    expect((demo.getByRole('button',{name:'Prédire l’exemple'}) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(load)
    const choose=await demo.findByRole('button',{name:'Charger cet exemple à prédire'})
    expect(api.educationDatasetExamples).toHaveBeenLastCalledWith(project.task,42,{offset:0,limit:12,split:'test'})
    fireEvent.click(choose)
    fireEvent.click(demo.getByRole('button',{name:'Prédire l’exemple'}))
    await demo.findByText('Vêtement reconnu: Bottine')
    expect(demo.getByText('Voir les activations de cette image')).toBeTruthy()
    expect(demo.queryByText('Dessiner et demander une réponse')).toBeNull()
    expect(demo.getByText('Choisir une image et demander une réponse')).toBeTruthy()
    expect(api.predictEducationRun).toHaveBeenLastCalledWith(run.id,[inputs])
    fireEvent.change(screen.getByLabelText('Jeu de données'),{target:{value:'mnist'}})
    expect(demo.queryByText('Vêtement reconnu: Bottine')).toBeNull()
    expect(JSON.parse(localStorage.getItem('llmlab-education-draft:01')!).graph).toEqual(project.graph)
  })
})
