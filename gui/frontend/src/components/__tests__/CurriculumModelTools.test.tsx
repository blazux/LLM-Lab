import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import CurriculumModelTools from '../CurriculumModelTools'
import { LocaleProvider } from '../../context/LocaleContext'
import * as api from '../../services/education'

vi.mock('../../services/education', async original => ({
  ...await original<typeof api>(), listLanguageRuns: vi.fn(), getLanguageRun: vi.fn(), generateEducationLanguage: vi.fn(), inspectEducationLanguage: vi.fn(), getEducationArtifact: vi.fn(),
}))
const language = { id: 'language-run', chapter_id: '13', family: 'language', status: 'completed', events: [{ type: 'checkpoint', artifact: 'checkpoint.pt' }], result: { checkpoint: 'checkpoint.pt' } } as api.LanguageRun
const classification = { ...language, id: 'image-run', chapter_id: '01', family: 'classification' } as api.LanguageRun
const response = { continuation: 'abc', generated_ids: [4, 5, 6] }
beforeEach(() => {
  vi.clearAllMocks(); localStorage.clear()
  vi.mocked(api.listLanguageRuns).mockResolvedValue([language, classification])
  vi.mocked(api.getLanguageRun).mockImplementation(async id => id === classification.id ? classification : language)
  vi.mocked(api.generateEducationLanguage).mockResolvedValue(response)
  vi.mocked(api.inspectEducationLanguage).mockResolvedValue({ ...response, continuation: '', generated_ids: [] })
})
describe('Curriculum models in tools', () => {
  it('uses the native generation API and preserves chosen sampling options', async () => {
    render(<LocaleProvider><CurriculumModelTools tab="playground"/></LocaleProvider>)
    await screen.findByRole('option', { name: /Chapitre 13/ })
    fireEvent.change(screen.getByLabelText('Modèle du cursus'), { target: { value: language.id } })
    await screen.findByLabelText('Début du texte')
    fireEvent.change(screen.getByLabelText('Début du texte'), { target: { value: 'ab' } })
    for (const [label, value] of [['Nouveaux tokens', '8'], ['Température', '0.7'], ['Graine de génération', '42'], ['Top-p (facultatif)', '0.9']]) fireEvent.change(screen.getByLabelText(label), { target: { value } })
    fireEvent.change(screen.getByLabelText('Format du texte'), { target: { value: 'assistant' } })
    fireEvent.click(screen.getByText('Options d’exécution'))
    fireEvent.change(screen.getByLabelText('Cache K/V'), { target: { value: 'false' } })
    fireEvent.click(screen.getByRole('button', { name: 'Générer une continuation' }))
    await waitFor(() => expect(api.generateEducationLanguage).toHaveBeenCalledWith(language.id, { checkpoint: 'final', prompt: 'ab', prompt_mode: 'assistant', use_cache: false, max_new_tokens: 8, temperature: 0.7, seed: 42, top_p: 0.9 }))
    expect(await screen.findByText('Calcul terminé et enregistré.')).toBeTruthy()
    expect(screen.getByText('abc')).toBeTruthy()
  })
  it('inspects without a generation budget and replays saved artifacts without inference', async () => {
    const saved = { ...language, events: [...language.events, { type: 'inference', artifact: 'inferences/one.json', mode: 'inspect', prompt: 'ab' }] }
    vi.mocked(api.getLanguageRun).mockResolvedValue(saved)
    vi.mocked(api.getEducationArtifact).mockResolvedValue(response)
    render(<LocaleProvider><CurriculumModelTools tab="playground"/></LocaleProvider>)
    await screen.findByRole('option', { name: /Chapitre 13/ })
    fireEvent.change(screen.getByLabelText('Modèle du cursus'), { target: { value: language.id } })
    fireEvent.click(await screen.findByRole('button', { name: 'Inspecter ce contexte' }))
    await waitFor(() => expect(api.inspectEducationLanguage).toHaveBeenCalledWith(language.id, '', { checkpoint: 'final' }))
    await screen.findByText('Calcul terminé et enregistré.')
    fireEvent.change(screen.getByLabelText('Revoir un calcul enregistré'), { target: { value: 'inferences/one.json' } })
    expect(await screen.findByText('Calcul enregistré relu.')).toBeTruthy()
    expect(api.getEducationArtifact).toHaveBeenCalledWith(language.id, 'inferences/one.json')
    expect(api.inspectEducationLanguage).toHaveBeenCalledTimes(1)
    expect(api.generateEducationLanguage).not.toHaveBeenCalled()
  })
  it('exports the native classification archive and links image testing to its chapter', async () => {
    const { rerender } = render(<LocaleProvider><CurriculumModelTools tab="export"/></LocaleProvider>)
    await screen.findByRole('option', { name: /Chapitre 01/ })
    fireEvent.change(screen.getByLabelText('Modèle du cursus'), { target: { value: classification.id } })
    expect((await screen.findByRole('link', { name: 'Télécharger le modèle et son script' })).getAttribute('href')).toBe(api.educationExportUrl(classification.id))
    rerender(<LocaleProvider><CurriculumModelTools tab="playground"/></LocaleProvider>)
    expect((await screen.findByRole('link', { name: 'Ouvrir les prédictions' })).getAttribute('href')).toBe('#view=curriculum&chapter=01&attempt=image-run')
    expect(screen.queryByRole('button', { name: 'Générer une continuation' })).toBeNull()
  })
  it('clears a completed result when its prefix or runtime options change',async()=>{
    render(<LocaleProvider><CurriculumModelTools tab="playground"/></LocaleProvider>)
    await screen.findByRole('option',{name:/Chapitre 13/})
    fireEvent.change(screen.getByLabelText('Modèle du cursus'),{target:{value:language.id}})
    await screen.findByLabelText('Début du texte')
    for(const [label,value] of [['Nouveaux tokens','4'],['Température','0'],['Graine de génération','42']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.click(screen.getByRole('button',{name:'Générer une continuation'}))
    await screen.findByText('abc')
    fireEvent.change(screen.getByLabelText('Début du texte'),{target:{value:'new'}})
    expect(screen.queryByText('abc')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Générer une continuation'}))
    await screen.findByText('abc')
    fireEvent.click(screen.getByText('Options d’exécution'))
    fireEvent.change(screen.getByLabelText('Cache K/V'),{target:{value:'false'}})
    expect(screen.queryByText('abc')).toBeNull()
    expect(api.generateEducationLanguage).toHaveBeenCalledTimes(2)
  })
  it.each(['success','error'] as const)('ignores a late %s for an edited prefix and leaves the next calculation usable',async outcome=>{
    let finish:(value:Record<string,any>)=>void=()=>{},fail:(reason:Error)=>void=()=>{}
    vi.mocked(api.generateEducationLanguage).mockImplementationOnce(()=>new Promise((resolve,reject)=>{finish=resolve;fail=reject}))
    render(<LocaleProvider><CurriculumModelTools tab="playground"/></LocaleProvider>)
    await screen.findByRole('option',{name:/Chapitre 13/})
    fireEvent.change(screen.getByLabelText('Modèle du cursus'),{target:{value:language.id}})
    await screen.findByLabelText('Début du texte')
    for(const [label,value] of [['Nouveaux tokens','4'],['Température','0'],['Graine de génération','42']])fireEvent.change(screen.getByLabelText(label),{target:{value}})
    fireEvent.click(screen.getByRole('button',{name:'Générer une continuation'}))
    fireEvent.change(screen.getByLabelText('Début du texte'),{target:{value:'changed'}})
    await act(async()=>{if(outcome==='success')finish(response);else fail(new Error('Obsolete request'))})
    await waitFor(()=>expect((screen.getByRole('button',{name:'Générer une continuation'}) as HTMLButtonElement).disabled).toBe(false))
    expect(screen.queryByText('abc')).toBeNull()
    expect(screen.queryByText('Obsolete request')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Générer une continuation'}))
    await screen.findByText('abc')
    expect(api.generateEducationLanguage).toHaveBeenLastCalledWith(language.id,{checkpoint:'final',prompt:'changed',max_new_tokens:4,temperature:0,seed:42})
  })
})
