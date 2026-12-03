import { useState } from 'react'
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { CorpusControls, PretrainingControls } from '../PretrainingControls'

const t = (_fr:string,en:string) => en
const help = (element:HTMLElement) => document.getElementById(element.getAttribute('aria-describedby') || '')?.textContent || ''

describe('Explanations beside pretraining controls',()=>{
  it('keeps all optional values absent and explains the actual counted budget beside its field',()=>{
    const change=vi.fn()
    render(<PretrainingControls training={{}} onChange={change} t={t}/>)
    expect((screen.getByLabelText('Active token budget (optional)') as HTMLInputElement).value).toBe('')
    expect((screen.getByLabelText('Learning rate schedule') as HTMLSelectElement).value).toBe('')
    expect(help(screen.getByLabelText('Active token budget (optional)'))).toContain('PAD does not count')
    expect(help(screen.getByLabelText('Update budget (optional)'))).toContain('before a resume')
    expect(help(screen.getByLabelText('Training precision'))).toContain('without converting all states to 16 bits')
    expect(change).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Microbatches per update (optional)'),{target:{value:'2'}})
    expect(change).toHaveBeenLastCalledWith({accumulation_steps:2})
  })

  it('keeps document metadata blank and explains declared origin and language without inferring them',()=>{
    const change=vi.fn()
    render(<CorpusControls task={{}} onChange={change} t={t}/>)
    expect((screen.getByLabelText('Document source') as HTMLInputElement).value).toBe('')
    expect((screen.getByLabelText('Document language') as HTMLInputElement).value).toBe('')
    expect(help(screen.getByLabelText('Document language'))).toContain('not detected automatically')
    expect(help(screen.getByLabelText('Document license'))).toContain('does not verify usage rights')
    expect(change).not.toHaveBeenCalled()
  })

  it('lets a learner type multiple included languages character by character',()=>{
    function Example(){const[task,setTask]=useState<Record<string,any>>({corpus:{languages:['fr']}});return <><CorpusControls task={task} onChange={setTask} t={t}/><output aria-label="Saved languages">{JSON.stringify(task.corpus?.languages)}</output></>}
    render(<Example/>)
    const input=screen.getByLabelText('Included languages') as HTMLInputElement
    fireEvent.change(input,{target:{value:'fr,'}})
    expect(input.value).toBe('fr,')
    fireEvent.change(input,{target:{value:input.value+'e'}})
    fireEvent.change(input,{target:{value:input.value+'n'}})
    expect(screen.getByLabelText('Saved languages').textContent).toBe('["fr","en"]')
  })
})
