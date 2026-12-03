import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { LanguageComputation, LanguageDatasetInspector } from '../LanguageObservations'

const t = (_fr:string,en:string) => en
describe('Language observations', () => {
  it('selects actual heads rather than the batch axis of a four-dimensional attention capture', () => {
    render(<LanguageComputation t={t} onSelectNode={vi.fn()} observation={{phase:'training',sample:{input_ids:[2,4],input_tokens:['BOS','a']},layers:[
      {node_id:'attention',kind:'softmax',activation_shape:[1,2,2,2],activations:[[[[1,0],[.25,.75]],[[1,0],[.6,.4]]]]},
    ]}}/>)
    const heads=screen.getByRole('combobox',{name:'Attention head'}) as HTMLSelectElement
    expect(heads.options).toHaveLength(2)
    fireEvent.change(heads,{target:{value:'1'}})
    expect(screen.getByRole('button',{name:'Query 1, key 0: 0.6'})).toBeTruthy()
    expect(screen.getByRole('button',{name:'Query 1, key 1: 0.4'})).toBeTruthy()
  })

  it('retains a valid context selection after a shorter preparation and later expansion', () => {
    const examples=[{input_ids:[1],input_tokens:['first']},{input_ids:[2],input_tokens:['middle']},{input_ids:[3],input_tokens:['last']}]
    const {rerender}=render(<LanguageDatasetInspector t={t} data={{examples}}/>)
    fireEvent.change(screen.getByRole('combobox',{name:'Context example'}),{target:{value:'2'}})
    expect(screen.getByLabelText('Context given to the network').textContent).toContain('last')
    rerender(<LanguageDatasetInspector t={t} data={{examples:[{input_ids:[4],input_tokens:['new']} ]}}/>)
    expect((screen.getByRole('combobox',{name:'Context example'}) as HTMLSelectElement).value).toBe('0')
    expect(screen.getByLabelText('Context given to the network').textContent).toContain('new')
    rerender(<LanguageDatasetInspector t={t} data={{examples}}/>)
    expect(screen.getByLabelText('Context given to the network').textContent).toContain('first')
  })

  it('keeps corpus analysis optional before its chapter and visible when introduced', () => {
    const data={corpus_analysis:{document_count:3,characters:42,sources:{local:3},languages:{fr:3},licenses:{CC0:3}}}
    const {rerender}=render(<LanguageDatasetInspector t={t} chapterId="05" data={data}/>)
    const analysis=screen.getByText('Observed provenance and preparation')
    expect(analysis.closest('details')?.open).toBe(false)
    rerender(<LanguageDatasetInspector t={t} chapterId="12" data={data}/>)
    expect(screen.getByText('Observed provenance and preparation').closest('details')).toBeNull()
  })
})
