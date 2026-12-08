import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { resetCurriculumTestStore } from '../../test-curriculum-store'
import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { EducationProject, EducationRun } from '../../services/education'
import { RECOMMENDED_IMAGE_AUGMENTATION } from '../../utils/image-augmentation'
let CurriculumLab: typeof import('../CurriculumLab')['default']

vi.mock('../../services/education', () => ({
  listEducationProjects: vi.fn(), saveEducationProject: vi.fn(), listEducationRuns: vi.fn(), getEducationRun: vi.fn(), startEducationRun: vi.fn(),
  stopEducationRun: vi.fn(), predictEducationRun: vi.fn(), inspectEducationNeuron: vi.fn(), getEducationArtifact: vi.fn(),
  educationExportUrl: (id:string) => `/api/education/runs/${id}/export`, compareEducationRuns: vi.fn(), getEducationProject: vi.fn(), verifyEducationResume: vi.fn(),
  educationLogUrl: (id:string) => `/api/education/runs/${id}/log`, previewEducationDataset: vi.fn(), educationDatasetExamples: vi.fn(),
  educationError: (error:any) => error?.response?.data?.detail?.message || error.message,
}))
vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))
vi.mock('../FlowControls', () => ({ default: () => null }))
vi.mock('reactflow', () => ({
  default: () => null, Handle: () => null, Background: () => null, Controls: () => null, Position: { Left:'left',Right:'right' },
  applyNodeChanges: (_:any,nodes:any) => nodes, applyEdgeChanges: (_:any,edges:any) => edges,
}))

const draft = (chapter='01') => JSON.parse(localStorage.getItem(`llmlab-education-draft:${chapter}`)!) as EducationProject
const savedProjects = new Map<string,EducationProject>()
const store = (project:EducationProject) => {
  localStorage.setItem(`llmlab-education-draft:${project.chapter_id}`,JSON.stringify(project))
  if(project.id)savedProjects.set(project.id,structuredClone(project))
}
const drawing = (pixel:number) => Array.from({length:784},(_,i)=>i===pixel-1?255:0)
const configuredProject = (chapter='01'):EducationProject => ({
  id:'configured-project', revision:3, chapter_id:chapter, name:'MNIST recognizer',
  graph:{nodes:[{id:'pixels',kind:'input',params:{features:784}},
    {id:'hidden',kind:'linear',params:{in_features:784,out_features:16}},
    {id:'relu',kind:'activation',params:{name:'relu'}},
    {id:'scores',kind:'linear',params:{in_features:16,out_features:10}}],
    edges:[{source:'pixels',target:'hidden'},{source:'hidden',target:'relu'},{source:'relu',target:'scores'}]},
  task:{dataset:'mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1,augmentation:{...RECOMMENDED_IMAGE_AUGMENTATION}},
  training:{seed:42,epochs:3,batch_size:64,learning_rate:.001,weight_decay:0,optimizer:'adam',device:'cpu'},
})
const checkpointRun = (project:EducationProject,status='completed'):EducationRun => ({
  id:`model-${status}`,status,chapter_id:project.chapter_id,project_id:project.id,
  request:{graph:structuredClone(project.graph),task:structuredClone(project.task),training:structuredClone(project.training)},
  events:[{type:'checkpoint',artifact:'checkpoint.pt'}],
})
const predicted = (inputs:number[],label:number) => ({phase:'evaluation',normalization:'unit',predictions:[{inputs:[...inputs],label,probabilities:Array.from({length:10},(_,i)=>i===label ? .91 : .01)}]})
const neuronResult = (options:any) => ({
  node_id:options.node_id,kind:'linear',neuron_index:options.neuron_index,total_neurons:16,total_inputs:784,input_start:0,input_count:16,
  inputs:Array(16).fill(.25),weights:Array(16).fill(.1),products:Array(16).fill(.025),bias:.1,weighted_sum:.4,preactivation:.5,output:.5,
  normalization:'unit',connection_view:{image:{width:28,height:28},inputs:options.inputs.map((value:number)=>value/255),weights:Array(784).fill(.1),products:options.inputs.map((value:number)=>value/255*.1)},
})

beforeEach(async () => {
  localStorage.clear()
  savedProjects.clear()
  window.history.replaceState(null,'','/')
  vi.clearAllMocks()
  await resetCurriculumTestStore()
  CurriculumLab=(await import('../CurriculumLab')).default
  vi.spyOn(HTMLCanvasElement.prototype,'getContext').mockReturnValue(null)
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({catalog_version:'1',achievements:[],totals:{unlocked:0,total:0,secret:0}})
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockReset().mockImplementation(async()=>structuredClone([...savedProjects.values()]))
  vi.mocked(api.getEducationProject).mockReset().mockImplementation(async id=>structuredClone(savedProjects.get(id)!))
  vi.mocked(api.listEducationRuns).mockResolvedValue([])
  vi.mocked(api.saveEducationProject).mockReset().mockImplementation(async project=>{
    const saved={...structuredClone(project),id:project.id||'project-1',revision:(project.revision||0)+1}
    savedProjects.set(saved.id,saved)
    return structuredClone(saved)
  })
  vi.mocked(api.startEducationRun).mockReset().mockImplementation(async project=>({...checkpointRun(project),id:'new-training'}))
  vi.mocked(api.inspectEducationNeuron).mockReset().mockImplementation(async (_id,options)=>neuronResult(options))
  vi.mocked(api.predictEducationRun).mockReset().mockImplementation(async (_id,inputs)=>predicted(inputs[0],7))
  vi.mocked(api.previewEducationDataset).mockReset().mockResolvedValue({dataset:'mnist',image:{width:28,height:28,pixel_max:255},splits:{train:54000,validation:6000,test:10000},examples:[]})
})

async function openWorkshop(chapterId='01',onChapter?: (id:string)=>void) {
  const view=render(<CurriculumLab chapterId={chapterId} onChapter={onChapter}/>)
  await waitFor(()=>expect(screen.queryByText('Chargement de l’expérience sauvegardée…')).toBeNull())
  await waitFor(()=>expect(screen.queryByText('Loading the saved experiment…')).toBeNull())
  return view
}

async function openCheckpointStudy(project=configuredProject(),record=checkpointRun(project)) {
  store(project)
  vi.mocked(api.listEducationRuns).mockResolvedValue([record])
  vi.mocked(api.getEducationRun).mockResolvedValue(record)
  await openWorkshop(project.chapter_id)
  await waitFor(()=>expect(api.getEducationRun).toHaveBeenCalledWith(record.id))
  await waitFor(()=>expect(screen.getByRole('status',{name:'État de l’entraînement'})).toBeTruthy())
  return {project,record}
}
const testArea = () => within(document.getElementById('numeric-try')!)
const rawDrawing = () => Array.from(testArea().getByRole('group',{name:'Chiffre à reconnaître'}).querySelectorAll('[data-pixel]')).map(element=>Number(element.getAttribute('title')?.split(': ')[1]))
async function predictDrawing(pixel=400) {
  const area=testArea()
  fireEvent.click(area.getByLabelText(`Chiffre à reconnaître ${pixel}`))
  const inputs=rawDrawing()
  fireEvent.click(area.getByRole('button',{name:'Prédire'}))
  await area.findByText(/Réponse du modèle/)
  return inputs
}

// Keep these integration checks on the visible chapter journey; drawing, graph
// mathematics and standalone comparison tools have their own component tests.
describe('MNIST learning journey',{timeout:10_000},()=>{
  it.each(['fr','en'] as const)('shows an introduction, four ordered steps, conclusion and optional exploration in %s',async locale=>{
    localStorage.setItem('llmlab-education-locale',locale)
    const onChapter=vi.fn()
    await openWorkshop("01",onChapter)
    const labels=locale==='fr'?[
      'Introduction','Étape 1 — Préparation du modèle','Étape 2 — Préparation des données d’entraînement','Étape 3 — Entraînement','Étape 4 — Tests','Conclusion',
    ]:[
      'Introduction','Step 1 — Model preparation','Step 2 — Training data preparation','Step 3 — Training','Step 4 — Tests','Conclusion',
    ]
    expect(['chapter-introduction',...Array.from({length:4},(_,i)=>`chapter-step-${i+1}`),'chapter-conclusion'].map(id=>document.getElementById(id)!.querySelector('h2')!.textContent)).toEqual(labels)
    const stage=(number:number)=>within(document.getElementById(`chapter-step-${number}`)!)
    expect(stage(1).getByRole('toolbar',{name:locale==='fr'?'Ajouter une brique':'Add a brick'})).toBeTruthy()
    expect(stage(2).getByRole('heading',{name:locale==='fr'?'MNIST · chiffres manuscrits':'MNIST · handwritten digits'})).toBeTruthy()
    expect(stage(3).getByRole('button',{name:locale==='fr'?'Entraîner':'Train'})).toBeTruthy()
    expect(stage(4).getByRole('group',{name:locale==='fr'?'Chiffre à reconnaître':'Digit to recognize'})).toBeTruthy()
    const nav=screen.getByRole('navigation',{name:locale==='fr'?'Parcours du chapitre':'Chapter journey'})
    expect(nav.querySelectorAll('a')).toHaveLength(8)
    expect(document.getElementById('chapter-exploration')).toBeTruthy()
    const conclusion=document.getElementById('chapter-conclusion')!
    fireEvent.click(within(conclusion).getByRole('button',{name:/^(Chapitre|Chapter) 2 —/}))
    expect(onChapter).toHaveBeenLastCalledWith('02')
    expect(screen.getByRole('heading',{name:locale==='fr'?'Étape 4 — Analyser les mises à jour':'Step 4 — Inspect weight updates'})).toBeTruthy()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('starts with only MNIST selected, an empty graph and no hidden execution or data download',async()=>{
    await openWorkshop()
    await waitFor(()=>expect(api.listEducationProjects).toHaveBeenCalled())
    expect(screen.getByText('Ajouter une entrée, puis les couches du réseau.')).toBeTruthy()
    expect(screen.queryAllByLabelText(/^Sélectionner la couche /)).toHaveLength(0)
    for(const name of ['Époques','Taille de batch','Taux d’apprentissage'])expect((screen.getByLabelText(name) as HTMLInputElement).value).toBe('')
    expect(testArea().getByRole('group',{name:'Chiffre à reconnaître'}).querySelectorAll('[data-pixel]')).toHaveLength(784)
    expect(screen.queryByLabelText('Jeu de données')).toBeNull()
    expect(screen.queryByText(/Fashion/)).toBeNull()
    expect(screen.queryByText('Connecter les briques')).toBeNull()
    expect(screen.queryByLabelText('Valeurs affichées dans le réseau')).toBeNull()
    expect(api.previewEducationDataset).not.toHaveBeenCalled()
    expect(api.educationDatasetExamples).not.toHaveBeenCalled()
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('connects and disconnects through graph ports without changing dimensions or training',async()=>{
    const project=configuredProject();project.graph.edges=[];store(project)
    await openWorkshop()
    fireEvent.click(screen.getByLabelText('Choisir la sortie de 1. Entrée'))
    fireEvent.click(screen.getByLabelText('Relier à l’entrée de 2. Couche linéaire'))
    expect(draft().graph.edges).toEqual([{source:'pixels',target:'hidden'}])
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.click(screen.getByLabelText('Déconnecter 1. Entrée → 2. Couche linéaire'))
    expect(draft().graph.edges).toEqual([])
    expect(draft().graph.nodes).toEqual(project.graph.nodes)
    expect(draft().task).toEqual(project.task)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('edits a selected layer and removes its connections with the layer',async()=>{
    const project=configuredProject();store(project)
    await openWorkshop()
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'32'}})
    expect(draft().graph.nodes[1].params.out_features).toBe(32)
    expect(draft().graph.nodes[3].params.in_features).toBe(16)
    fireEvent.click(screen.getByRole('button',{name:'Supprimer cette brique'}))
    expect(draft().graph.nodes.map(node=>node.id)).toEqual(['pixels','relu','scores'])
    expect(draft().graph.edges).toEqual([{source:'relu',target:'scores'}])
  })

  it('preserves four explicit 1024-neuron layers with no connections when saving before a requested training run',async()=>{
    const project=configuredProject();project.graph={nodes:[],edges:[]};store(project)
    const view=await openWorkshop()
    const construction=within(document.getElementById('numeric-network')!)
    const editor=within(document.getElementById('numeric-editor')!)
    const addLinear=construction.getByRole('button',{name:'+ Linéaire'})
    for(let i=0;i<4;i++){
      fireEvent.click(addLinear)
      fireEvent.change(editor.getByLabelText('Dimension d’entrée'),{target:{value:'1024'}})
      fireEvent.change(editor.getByLabelText('Nombre de neurones'),{target:{value:'1024'}})
    }
    fireEvent.click(within(document.getElementById('chapter-step-3')!).getByRole('button',{name:'Entraîner'}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    expect(api.saveEducationProject).toHaveBeenCalledTimes(1)
    const saved=vi.mocked(api.saveEducationProject).mock.calls[0][0]
    expect(saved.graph.nodes).toHaveLength(4)
    expect(saved.graph.edges).toEqual([])
    expect(saved.graph.nodes.every(node=>node.params.in_features===1024&&node.params.out_features===1024)).toBe(true)
    expect(vi.mocked(api.startEducationRun).mock.calls[0][0].graph).toEqual(saved.graph)
    view.unmount();await openWorkshop()
    expect(draft().graph).toEqual(saved.graph)
    expect(within(document.getElementById('numeric-network')!).getAllByLabelText(/^Sélectionner la couche \d+\. Couche linéaire$/)).toHaveLength(4)
    expect((within(document.getElementById('chapter-step-3')!).getByLabelText('Époques') as HTMLInputElement).value).toBe('3')
  })

  it('changes the full workshop language without altering the configured model',async()=>{
    store(configuredProject());await openWorkshop()
    fireEvent.change(screen.getByLabelText('Language / Langue'),{target:{value:'en'}})
    expect(screen.getByRole('heading',{name:'Network'})).toBeTruthy()
    expect(screen.getByRole('button',{name:'Train'})).toBeTruthy()
    expect(screen.getByLabelText('Digit to recognize 784')).toBeTruthy()
    expect(localStorage.getItem('llmlab-education-locale')).toBe('en')
    expect(draft().graph).toEqual(configuredProject().graph)
  })

  it('reports the first missing training value beside the controls without saving or starting',async()=>{
    await openWorkshop()
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    const alert=await screen.findByRole('alert')
    expect(document.getElementById('chapter-step-3')!.contains(alert)).toBe(true)
    await waitFor(()=>expect(document.activeElement).toBe(screen.getByLabelText('Époques')))
    expect((screen.getByLabelText('Époques') as HTMLInputElement).value).toBe('')
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('keeps essential MNIST normalization and image variations active on each new training run',async()=>{
    const project=configuredProject();project.training={...project.training,seed:123,epochs:7,batch_size:32,learning_rate:.002,device:'cuda'};store(project)
    await openWorkshop()
    expect(screen.getByText('Variations d’images activées')).toBeTruthy()
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    const submitted=vi.mocked(api.startEducationRun).mock.calls[0][0]
    expect(submitted.task).toEqual({dataset:'mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1,augmentation:{...RECOMMENDED_IMAGE_AUGMENTATION}})
    expect(submitted.graph).toEqual(project.graph)
    expect(submitted.training).toEqual(project.training)
    expect(api.previewEducationDataset).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    await screen.findByText('Modèle prêt !')
  })

  it('defaults the random seed and introductory Adam settings while preserving explicit training values',async()=>{
    const project=configuredProject();project.training={epochs:4,batch_size:16,learning_rate:.003,device:'cpu'};store(project)
    await openWorkshop()
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.startEducationRun).mock.calls[0][0].training).toEqual({...project.training,seed:42,optimizer:'adam',weight_decay:0})
  })

  it('restores a completed saved model automatically and displays its measured test accuracy',async()=>{
    const project=configuredProject(),record=checkpointRun(project)
    record.result={evaluation:{test:{accuracy:.967}}}
    await openCheckpointStudy(project,record)
    expect(await screen.findByText(/Images correctement classées sur le test.*96,7/)).toBeTruthy()
    expect(screen.getByText('Modèle prêt !')).toBeTruthy()
    expect((testArea().getByRole('button',{name:'Prédire'}) as HTMLButtonElement).disabled).toBe(false)
    expect(screen.queryByLabelText('Tentative')).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('opens a saved achievement model from its link without starting training, prediction or neuron computation',async()=>{
    const project={...configuredProject(),id:'proof-project',name:'Saved proof'}
    const record={...checkpointRun(project),id:'proof-run'}
    vi.mocked(api.getEducationRun).mockResolvedValue(record)
    vi.mocked(api.getEducationProject).mockResolvedValue(project)
    window.history.replaceState(null,'','/#view=curriculum&chapter=01&attempt=proof-run')
    await openWorkshop()
    await screen.findByText('Modèle prêt !')
    expect(api.getEducationRun).toHaveBeenCalledWith('proof-run')
    expect(api.getEducationProject).toHaveBeenCalledWith('proof-project')
    expect(draft().id).toBe('proof-project')
    expect(draft().graph).toEqual(project.graph)
    expect((testArea().getByRole('button',{name:'Prédire'}) as HTMLButtonElement).disabled).toBe(false)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
  })

  it.each(['queued','starting','running','stopping','failed','error','stopped','interrupted','completed'])('does not present a %s run without a completed usable model as ready',async status=>{
    const project=configuredProject(),record=checkpointRun(project,status)
    if(status==='completed')record.events=[]
    await openCheckpointStudy(project,record)
    expect((testArea().getByRole('button',{name:'Prédire'}) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.queryByText('Modèle prêt !')).toBeNull()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('invalidates saved-model readiness when the configured graph changes',async()=>{
    await openCheckpointStudy()
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'32'}})
    expect((testArea().getByRole('button',{name:'Prédire'}) as HTMLButtonElement).disabled).toBe(true)
    expect(testArea().getByText('Les réglages ont changé. Entraîner le modèle pour essayer cette version.')).toBeTruthy()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('sends two raw 784-pixel drawings independently, clearing the first result and pixels',async()=>{
    const {record}=await openCheckpointStudy()
    const first=await predictDrawing(400)
    expect(first).toHaveLength(784);expect(first.some(value=>value>0)).toBe(true)
    expect(api.predictEducationRun).toHaveBeenNthCalledWith(1,record.id,[first])
    expect(testArea().getByText('91.0%')).toBeTruthy()
    fireEvent.click(testArea().getByLabelText('Effacer le dessin · Chiffre à reconnaître'))
    expect(rawDrawing()).toEqual(Array(784).fill(0))
    expect(testArea().queryByText(/Réponse du modèle/)).toBeNull()
    expect(testArea().queryByText('91.0%')).toBeNull()
    expect(screen.queryByRole('region',{name:'Calcul du MLP'})).toBeNull()
    const second=await predictDrawing(100)
    expect(second).not.toEqual(first)
    expect(api.predictEducationRun).toHaveBeenNthCalledWith(2,record.id,[second])
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['success','error'] as const)('ignores a late prediction %s after clearing and redrawing the same pixels',async outcome=>{
    let finish!:(value:Record<string,any>)=>void,fail!:(error:Error)=>void
    vi.mocked(api.predictEducationRun).mockImplementation(()=>new Promise((resolve,reject)=>{finish=resolve;fail=reject}))
    await openCheckpointStudy()
    fireEvent.click(testArea().getByLabelText('Chiffre à reconnaître 400'))
    const inputs=rawDrawing()
    fireEvent.click(testArea().getByRole('button',{name:'Prédire'}))
    await waitFor(()=>expect(api.predictEducationRun).toHaveBeenCalledTimes(1))
    expect((testArea().getByRole('button',{name:'Prédiction…'}) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(testArea().getByLabelText('Effacer le dessin · Chiffre à reconnaître'))
    fireEvent.click(testArea().getByLabelText('Chiffre à reconnaître 400'))
    expect(rawDrawing()).toEqual(inputs)
    await act(async()=>{if(outcome==='success')finish(predicted(inputs,7));else fail(new Error('Obsolete prediction error'))})
    expect(testArea().queryByText(/Réponse du modèle/)).toBeNull()
    expect(screen.queryByText('Obsolete prediction error')).toBeNull()
    expect(api.inspectEducationNeuron).not.toHaveBeenCalled()
  })

  it('automatically inspects the saved MLP on the exact predicted drawing and updates the selected neuron',async()=>{
    const {record}=await openCheckpointStudy()
    const inputs=await predictDrawing()
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledWith(record.id,{inputs,node_id:'hidden',neuron_index:0,input_start:0,input_count:16}))
    const calculation=within(screen.getByRole('region',{name:'Calcul du MLP'}))
    expect(await calculation.findByRole('img',{name:/Pixels normalisés · x/})).toBeTruthy()
    expect(calculation.getByRole('img',{name:/Poids du neurone · w/})).toBeTruthy()
    expect(calculation.getByRole('img',{name:/Contributions · x × w/})).toBeTruthy()
    fireEvent.change(calculation.getByLabelText('Indice du neurone'),{target:{value:'3'}})
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenLastCalledWith(record.id,{inputs,node_id:'hidden',neuron_index:3,input_start:0,input_count:16}))
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('does not attach a late neuron calculation to a new drawing prediction',async()=>{
    let finish!:(value:Record<string,any>)=>void
    vi.mocked(api.inspectEducationNeuron).mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve})).mockImplementation(async (_id,options)=>({...neuronResult(options),weights:[9]}))
    await openCheckpointStudy()
    const oldInputs=await predictDrawing(400)
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledTimes(1))
    fireEvent.click(testArea().getByLabelText('Effacer le dessin · Chiffre à reconnaître'))
    await predictDrawing(100)
    await waitFor(()=>expect(api.inspectEducationNeuron).toHaveBeenCalledTimes(2))
    await act(async()=>finish({...neuronResult({inputs:oldInputs,node_id:'hidden',neuron_index:0}),weighted_sum:9876}))
    expect(screen.queryByText(/9[ ,]876/)).toBeNull()
    expect(vi.mocked(api.inspectEducationNeuron).mock.calls[1][1].inputs).toEqual(rawDrawing())
  })

  it('shows a neuron inspection failure next to the calculation and retries without training',async()=>{
    vi.mocked(api.inspectEducationNeuron).mockRejectedValueOnce(new Error('Inspection unavailable')).mockImplementation(async (_id,options)=>neuronResult(options))
    await openCheckpointStudy();await predictDrawing()
    const calculation=within(screen.getByRole('region',{name:'Calcul du MLP'}))
    const alert=await calculation.findByRole('alert')
    expect(within(alert).getByText('Inspection unavailable')).toBeTruthy()
    fireEvent.click(within(alert).getByRole('button',{name:'Réessayer'}))
    await calculation.findByRole('img',{name:/Poids du neurone · w/})
    expect(api.inspectEducationNeuron).toHaveBeenCalledTimes(2)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('reports a prediction failure locally and allows another prediction',async()=>{
    vi.mocked(api.predictEducationRun).mockRejectedValueOnce(new Error('Prediction unavailable')).mockImplementation(async (_id,inputs)=>predicted(inputs[0],7))
    await openCheckpointStudy()
    fireEvent.click(testArea().getByRole('button',{name:'Prédire'}))
    expect((await testArea().findByRole('alert')).textContent).toContain('Prediction unavailable')
    fireEvent.click(testArea().getByRole('button',{name:'Prédire'}))
    await testArea().findByText(/Réponse du modèle/)
    expect(testArea().queryByRole('alert')).toBeNull()
  })

  it('keeps graph edits made while training saves an earlier configuration and adopts the saved identity',async()=>{
    let finish!:(project:EducationProject)=>void
    vi.mocked(api.saveEducationProject).mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve}))
    const project=configuredProject();delete project.id;delete project.revision;store(project)
    await openWorkshop()
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'32'}})
    await act(async()=>finish({...vi.mocked(api.saveEducationProject).mock.calls[0][0],id:'project-1',revision:4}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    expect(draft().graph.nodes[1].params.out_features).toBe(32)
    expect(draft().id).toBe('project-1');expect(draft().revision).toBeGreaterThanOrEqual(4)
    expect(vi.mocked(api.startEducationRun).mock.calls[0][0].graph.nodes[1].params.out_features).toBe(16)
    expect((testArea().getByRole('button',{name:'Prédire'}) as HTMLButtonElement).disabled).toBe(true)
  })

  it('does not train changed settings when an older autosave succeeds but saving the requested configuration fails',async()=>{
    let finishOlder!:(project:EducationProject)=>void,failRequested!:(error:Error)=>void
    vi.mocked(api.saveEducationProject)
      .mockImplementationOnce(()=>new Promise(resolve=>{finishOlder=resolve}))
      .mockImplementationOnce(()=>new Promise((_resolve,reject)=>{failRequested=reject}))
    const project=configuredProject();delete project.id;delete project.revision;store(project)
    await openWorkshop()
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'32'}})
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 4. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Dimension d’entrée'),{target:{value:'32'}})
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    await act(async()=>finishOlder({...vi.mocked(api.saveEducationProject).mock.calls[0][0],id:'project-1',revision:1}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(2))
    expect(vi.mocked(api.saveEducationProject).mock.calls[1][0].graph.nodes[1].params.out_features).toBe(32)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    await act(async()=>failRequested(new Error('Requested configuration could not be saved')))
    expect(await screen.findByText(/Requested configuration could not be saved/)).toBeTruthy()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(draft().graph.nodes[1].params.out_features).toBe(32)
    expect(draft().graph.nodes[3].params.in_features).toBe(32)
  })

  it('trains the explicitly requested settings after an older autosave while retaining subsequent edits',async()=>{
    let finishOlder!:(project:EducationProject)=>void,finishRequested!:(project:EducationProject)=>void
    vi.mocked(api.saveEducationProject)
      .mockImplementationOnce(()=>new Promise(resolve=>{finishOlder=resolve}))
      .mockImplementationOnce(()=>new Promise(resolve=>{finishRequested=resolve}))
    const project=configuredProject();delete project.id;delete project.revision;store(project)
    await openWorkshop()
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'24'}})
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 4. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Dimension d’entrée'),{target:{value:'24'}})
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    await act(async()=>finishOlder({...vi.mocked(api.saveEducationProject).mock.calls[0][0],id:'project-1',revision:1}))
    await waitFor(()=>expect(api.saveEducationProject).toHaveBeenCalledTimes(2))
    const requested=vi.mocked(api.saveEducationProject).mock.calls[1][0]
    expect(requested.graph.nodes[1].params.out_features).toBe(24)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    fireEvent.click(screen.getByLabelText('Sélectionner la couche 2. Couche linéaire'))
    fireEvent.change(screen.getByLabelText('Nombre de neurones'),{target:{value:'32'}})
    await act(async()=>finishRequested({...requested,id:'project-1',revision:2}))
    await waitFor(()=>expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.startEducationRun).mock.calls[0][0].graph).toEqual(requested.graph)
    expect(draft().graph.nodes[1].params.out_features).toBe(32)
    expect(draft().id).toBe('project-1')
  })

  it('shows a revision conflict and replaces the local draft only when saved settings are reloaded',async()=>{
    const current={...configuredProject(),revision:4,name:'Saved elsewhere',graph:{nodes:[],edges:[]}}
    vi.mocked(api.saveEducationProject).mockRejectedValue({response:{status:409,data:{detail:{message:'A newer saved version exists',current}}}})
    store(configuredProject());await openWorkshop()
    fireEvent.change(screen.getByLabelText('Époques'),{target:{value:'4'}})
    fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    expect(await screen.findByText(/A newer saved version exists/)).toBeTruthy()
    expect(draft().graph.nodes).toHaveLength(4)
    expect(api.startEducationRun).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Recharger les réglages enregistrés'}))
    expect(draft().graph.nodes).toEqual([])
    expect(draft().name).toBe('Saved elsewhere')
  })

  it('shows a polled dimension failure beside launch controls while retaining measured loss curves',async()=>{
    const project=configuredProject(),active=checkpointRun(project,'running');store(project)
    vi.mocked(api.startEducationRun).mockResolvedValue(active)
    vi.mocked(api.getEducationRun).mockResolvedValue({...active,status:'error',error:{code:'dimension_mismatch',message:'EducationError: Layer expects 512 inputs; its predecessor outputs 784.',node_id:'hidden'},events:[...active.events,{type:'metric',step:3000,epoch:1,train_loss:.13,validation_loss:.179}]})
    await openWorkshop();fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    const alert=await screen.findByRole('alert')
    expect(document.getElementById('chapter-step-3')!.contains(alert)).toBe(true)
    expect(within(alert).getByText('Cette couche attend 512 valeurs, mais la précédente en produit 784.')).toBeTruthy()
    expect(within(alert).getByRole('link',{name:'Détails de l’erreur'}).getAttribute('href')).toBe(`/api/education/runs/${active.id}/log`)
    fireEvent.click(within(alert).getByRole('button',{name:'Corriger la couche'}))
    expect((screen.getByLabelText('Dimension d’entrée') as HTMLInputElement).value).toBe('784')
    expect(screen.getByRole('img',{name:'Courbes de perte'})).toBeTruthy()
    expect(screen.getByText('Échec de l’entraînement')).toBeTruthy()
  })

  it.each([
    [{code:'out_of_memory',message:'RuntimeError: CUDA out of memory. Tried to allocate 2 GiB.'},'RuntimeError: CUDA out of memory.'],
    [undefined,'Le processus de calcul s’est interrompu sans fournir de message. Consulter le journal.'],
  ] as const)('shows a terminal failure immediately without a detail disclosure',async(error,message)=>{
    store(configuredProject())
    vi.mocked(api.startEducationRun).mockResolvedValue({id:'failed-at-start',status:'error',events:[],error})
    await openWorkshop();fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    const alert=await screen.findByRole('alert')
    expect(alert.textContent).toContain(message)
    expect(within(alert).getByRole('link',{name:'Détails de l’erreur'})).toBeTruthy()
    expect(alert.closest('details')).toBeNull()
    expect(document.activeElement).toBe(alert)
  })

  it('reports a rejected launch beside the training controls',async()=>{
    store(configuredProject());vi.mocked(api.startEducationRun).mockRejectedValue(new Error('Training service unavailable'))
    await openWorkshop();fireEvent.click(screen.getByRole('button',{name:'Entraîner'}))
    const alert=await screen.findByRole('alert')
    expect(alert.textContent).toContain('Training service unavailable')
    expect(document.getElementById('chapter-step-3')!.contains(alert)).toBe(true)
    expect(document.activeElement).toBe(alert)
  })
})

describe('MNIST data and generalization chapters',{timeout:10_000},()=>{
  it('keeps an empty chapter-three workshop at 28 by 28 without choosing a model or training settings',async()=>{
    await openWorkshop("03")
    expect(screen.getByRole('group',{name:'Exemple à ajouter'}).querySelectorAll('[data-pixel]')).toHaveLength(784)
    expect(screen.getByRole('button',{name:'Construire le réseau au chapitre 1'})).toBeTruthy()
    expect(screen.getByText('Reprendre d’abord le réseau et les données de l’étape précédente.')).toBeTruthy()
    expect(screen.queryAllByLabelText(/^Sélectionner la couche /)).toHaveLength(0)
    expect((screen.getByLabelText('Époques') as HTMLInputElement).value).toBe('')
    expect((screen.getByRole('button',{name:'Ajouter l’exemple'}) as HTMLButtonElement).disabled).toBe(true)
    expect(api.previewEducationDataset).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('edits a personal drawing in place and preserves other drawings when one is removed',async()=>{
    const project=configuredProject('03')
    const first={inputs:drawing(5),label:2,split:'train' as const},second={inputs:drawing(9),label:8,split:'test' as const}
    project.task.personal_samples=[first,second];store(project)
    await openWorkshop("03")
    fireEvent.click(screen.getByRole('button',{name:'Modifier'}))
    expect((screen.getByLabelText('Étiquette attendue') as HTMLSelectElement).value).toBe('2')
    expect(screen.getByLabelText('Exemple à ajouter 5').getAttribute('title')).toBe('5: 255')
    fireEvent.change(screen.getByLabelText('Étiquette attendue'),{target:{value:'4'}})
    fireEvent.change(screen.getByLabelText('Groupe de l’exemple'),{target:{value:'validation'}})
    fireEvent.click(screen.getByRole('button',{name:'Enregistrer la correction'}))
    expect(draft('03').task.personal_samples).toEqual([{...first,label:4,split:'validation'},second])
    fireEvent.change(screen.getByLabelText('Exemple ajouté à examiner'),{target:{value:'1'}})
    fireEvent.click(screen.getByRole('button',{name:'Retirer'}))
    expect(draft('03').task.personal_samples).toEqual([{...first,label:4,split:'validation'}])
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('keeps a personal training drawing independent of prediction drawing and clearing',async()=>{
    const project=configuredProject('03');await openCheckpointStudy(project)
    fireEvent.click(screen.getByLabelText('Exemple à ajouter 100'))
    fireEvent.change(screen.getByLabelText('Étiquette attendue'),{target:{value:'4'}})
    const personalInputs=Array.from(screen.getByRole('group',{name:'Exemple à ajouter'}).querySelectorAll('[data-pixel]')).map(element=>Number(element.getAttribute('title')?.split(': ')[1]))
    await predictDrawing(400)
    fireEvent.click(testArea().getByLabelText('Effacer le dessin · Chiffre à reconnaître'))
    fireEvent.click(screen.getByRole('button',{name:'Ajouter l’exemple'}))
    expect(draft('03').task.personal_samples?.[0]).toMatchObject({inputs:personalInputs,label:4,split:'train'})
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['02','03','04'])('migrates a legacy chapter %s construction explicitly and keeps its old examples separately',async chapter=>{
    const project=configuredProject(chapter)
    const legacy={...project,chapter_id:chapter,task:{dataset:'fashion_mnist',normalization:'unit',personal_samples:[{inputs:drawing(10),label:3,split:'train' as const}]}}
    store(legacy);await openWorkshop(legacy.chapter_id)
    expect(draft(legacy.chapter_id).task.dataset).toBe('fashion_mnist')
    fireEvent.click(screen.getByRole('button',{name:'Reprendre ce réseau avec MNIST'}))
    expect(draft(legacy.chapter_id).task.dataset).toBe('mnist')
    expect(draft(legacy.chapter_id).task.personal_samples).toBeUndefined()
    expect(draft(legacy.chapter_id).graph).toEqual(project.graph)
    expect(JSON.parse(localStorage.getItem(`llmlab-education-previous-draft:${legacy.chapter_id}`)!)).toEqual(legacy)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })
})
