import { useState } from 'react'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import DigitDrawing from '../DigitDrawing'
import { NumericComponentGuide } from '../NumericLearningGuide'
import { DatasetInspector, type ExamplePage } from '../EducationObservations'
import NeuronNetwork from '../NeuronNetwork'
import type { EducationGraph } from '../../services/education'

const t=(_fr:string,en:string)=>en
const summary={dataset:'fashion_mnist',fingerprint:'fashion',image:{width:28,height:28,pixel_max:255},classes:10,total_examples:70000,examples:[],splits:{train:54000,validation:6000,test:10000}}
const examples=(offset:number,count:number)=>Array.from({length:count},(_,i)=>({index:offset+i,inputs:Array.from({length:784},(_,pixel)=>pixel===30?255:0),label:(offset+i)%10,split:'test'}))

describe('MNIST image workflows',()=>{
  it('shows numeric labels once and explains784inputs before dimensions are entered',()=>{
    const {unmount}=render(<DatasetInspector data={{dataset:'mnist',examples:[{inputs:Array(784).fill(0),label:5,split:'test'}]}} t={t} locale="en"/>)
    expect(screen.getByRole('option',{name:'1 · class 5 · test'})).toBeTruthy()
    expect(screen.getByText('Label (expected answer): 5 · test')).toBeTruthy()
    unmount()
    const {rerender}=render(<NumericComponentGuide node={{id:'input',kind:'input',params:{}}} dataset="mnist" locale="en"/>)
    expect(screen.getByText(/28 × 28.*784/)).toBeTruthy()
    rerender(<NumericComponentGuide node={{id:'input',kind:'input',params:{features:64}}} dataset="digits" locale="en"/>)
    expect(screen.getByText(/8 × 8.*64/)).toBeTruthy()
  })

  it('draws a grayscale28×28 stroke, clears it and accepts a second drawing',()=>{
    function Study(){const [pixels,setPixels]=useState(Array(784).fill(0));return <><DigitDrawing pixels={pixels} onChange={setPixels} label="MNIST drawing" locale="en" width={28} height={28} pixelMax={255}/><output aria-label="Pixels">{JSON.stringify(pixels)}</output></>}
    render(<Study/>);fireEvent.click(screen.getByLabelText('MNIST drawing 407'))
    const values=JSON.parse(screen.getByLabelText('Pixels').textContent!) as number[]
    expect(values).toHaveLength(784);expect(values[406]).toBe(255)
    expect(values.some(value=>value>0&&value<255)).toBe(true)
    fireEvent.click(screen.getByLabelText('Clear drawing · MNIST drawing'))
    expect(JSON.parse(screen.getByLabelText('Pixels').textContent!).every((value:number)=>value===0)).toBe(true)
    fireEvent.click(screen.getByLabelText('MNIST drawing 100'))
    expect(JSON.parse(screen.getByLabelText('Pixels').textContent!)[99]).toBe(255)
  })

  it('loads only the requested page and keeps clothing labels and prediction input together',async()=>{
    const load=vi.fn().mockImplementation(async(query)=>({examples:examples(query.offset,query.offset===0?12:2),offset:query.offset,limit:12,total:14,image:summary.image}))
    const choose=vi.fn()
    render(<DatasetInspector data={summary} t={t} locale="en" defaultSplit="test" loadExamples={load} onSelectExample={choose}/>)
    expect(load).not.toHaveBeenCalled();expect(screen.queryByRole('img')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await screen.findByText('Example 1 of 14')
    expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test'})
    expect(screen.getByRole('img',{name:'Real garment T-shirt / top'})).toBeTruthy()
    fireEvent.click(screen.getByRole('button',{name:'Load this example for prediction'}))
    expect(choose.mock.calls[0][0].inputs).toHaveLength(784)
    fireEvent.change(screen.getByLabelText('Example to inspect'),{target:{value:'11'}})
    fireEvent.click(screen.getByRole('button',{name:'Next example'}))
    await screen.findByText('Example 13 of 14')
    expect(load).toHaveBeenLastCalledWith({offset:12,limit:12,split:'test'})
    expect((screen.getByLabelText('Example to inspect') as HTMLSelectElement).options).toHaveLength(2)
    fireEvent.change(screen.getByLabelText('Class to inspect'),{target:{value:'7'}})
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await waitFor(()=>expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test',label:7}))
  })

  it('jumps to added images without retaining class or split filters and keeps the fixed test gallery separate',async()=>{
    const added=examples(70000,3).map((sample,index)=>({...sample,split:['train','validation','test'][index]}))
    const load=vi.fn().mockResolvedValue({examples:added,offset:70000,limit:12,total:70003,image:summary.image})
    const choose=vi.fn()
    const data={...summary,dataset:'mnist',total_examples:70003,official_splits:{train:60000,test:10000}}
    const {rerender}=render(<DatasetInspector data={data} t={t} locale="en" defaultSplit="train" loadExamples={load} onSelectExample={choose}/>)
    fireEvent.change(screen.getByLabelText('Class to inspect'),{target:{value:'7'}})
    fireEvent.click(screen.getByRole('button',{name:'View added examples'}))
    await screen.findByText('Example 70001 of 70003')
    expect(load).toHaveBeenLastCalledWith({offset:70000,limit:12})
    expect((screen.getByLabelText('Split to inspect') as HTMLSelectElement).value).toBe('')
    expect((screen.getByLabelText('Class to inspect') as HTMLSelectElement).value).toBe('')
    fireEvent.click(screen.getByRole('button',{name:'Next example'}))
    fireEvent.click(screen.getByRole('button',{name:'Load this example for prediction'}))
    expect(choose).toHaveBeenLastCalledWith(added[1])
    expect(choose.mock.calls[0][0].inputs).toHaveLength(784)
    rerender(<DatasetInspector data={data} t={t} locale="en" fixedSplit="test" loadExamples={load} onSelectExample={choose}/>)
    expect(screen.queryByRole('button',{name:'View added examples'})).toBeNull()
  })

  it('discards a late image page when filters change',async()=>{
    let first:(page:ExamplePage)=>void=()=>{}
    const load=vi.fn().mockImplementationOnce(()=>new Promise<ExamplePage>(resolve=>{first=resolve})).mockResolvedValue({examples:examples(9,1),offset:0,limit:12,total:1})
    render(<DatasetInspector data={summary} t={t} locale="en" loadExamples={load}/>)
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    fireEvent.change(screen.getByLabelText('Class to inspect'),{target:{value:'9'}})
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await screen.findByRole('img',{name:'Real garment Ankle boot'})
    await act(async()=>first({examples:examples(0,12),offset:0,limit:12,total:70000}))
    expect(screen.getByRole('img',{name:'Real garment Ankle boot'})).toBeTruthy()
    expect(screen.queryByRole('img',{name:'Real garment T-shirt / top'})).toBeNull()
  })

  it.each(['examples','samples'] as const)('keeps a fixed test gallery restricted to test %s and filters its initial labels',async source=>{
    const train={...examples(1,1)[0],split:'train'}
    const validation={...examples(3,1)[0],split:'validation'}
    const test=examples(2,1)[0],otherTest=examples(9,1)[0]
    const choose=vi.fn(),load=vi.fn().mockResolvedValue({examples:[train,otherTest],offset:0,limit:12,total:1})
    render(<DatasetInspector data={{...summary,examples:undefined,[source]:[train,test,validation,otherTest]}} t={t} locale="en" defaultSplit="train" fixedSplit="test" loadExamples={load} onSelectExample={choose}/>)
    const split=screen.getByLabelText('Split to inspect') as HTMLSelectElement
    expect(split.disabled).toBe(true)
    expect(split.value).toBe('test')
    expect(Array.from(split.options,option=>option.value)).toEqual(['test'])
    expect(Array.from((screen.getByLabelText('Example to inspect') as HTMLSelectElement).options,option=>option.textContent)).toEqual(['1 · class 2 · Pullover · test','2 · class 9 · Ankle boot · test'])
    fireEvent.click(screen.getByRole('button',{name:'Load this example for prediction'}))
    expect(choose).toHaveBeenLastCalledWith(test)
    fireEvent.change(screen.getByLabelText('Class to inspect'),{target:{value:'9'}})
    expect(screen.getByRole('img',{name:'Real garment Ankle boot'})).toBeTruthy()
    expect((screen.getByLabelText('Example to inspect') as HTMLSelectElement).options).toHaveLength(1)
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await waitFor(()=>expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test',label:9}))
    expect(screen.queryByRole('img',{name:'Real garment Trouser'})).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Load this example for prediction'}))
    expect(choose).toHaveBeenLastCalledWith(otherTest)
  })

  it('resets the fixed gallery and class filter when the dataset fingerprint changes and rejects the previous page',async()=>{
    let finish:(page:ExamplePage)=>void=()=>{}
    const load=vi.fn().mockImplementationOnce(()=>new Promise<ExamplePage>(resolve=>{finish=resolve})).mockResolvedValue({examples:examples(5,1),offset:0,limit:12,total:1})
    const {rerender}=render(<DatasetInspector data={summary} t={t} locale="en" fixedSplit="test" loadExamples={load}/>)
    fireEvent.change(screen.getByLabelText('Class to inspect'),{target:{value:'9'}})
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test',label:9})
    rerender(<DatasetInspector data={{...summary,fingerprint:'new-dataset',examples:examples(5,1)}} t={t} locale="en" fixedSplit="test" loadExamples={load}/>)
    expect((screen.getByLabelText('Class to inspect') as HTMLSelectElement).value).toBe('')
    expect((screen.getByLabelText('Split to inspect') as HTMLSelectElement).value).toBe('test')
    expect(screen.getByRole('img',{name:'Real garment Sandal'})).toBeTruthy()
    await act(async()=>finish({examples:examples(9,1),offset:0,limit:12,total:1}))
    expect(screen.queryByRole('img',{name:'Real garment Ankle boot'})).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await waitFor(()=>expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test'}))
  })

  it('keeps the split editable without fixedSplit and filters initial examples by the selected split',async()=>{
    const train={...examples(1,1)[0],split:'train'},test=examples(2,1)[0]
    const load=vi.fn().mockResolvedValue({examples:[test],offset:0,limit:12,total:1})
    render(<DatasetInspector data={{...summary,examples:[train,test]}} t={t} locale="en" defaultSplit="train" loadExamples={load}/>)
    const split=screen.getByLabelText('Split to inspect') as HTMLSelectElement
    expect(split.disabled).toBe(false)
    expect(screen.getByRole('img',{name:'Real garment Trouser'})).toBeTruthy()
    fireEvent.change(split,{target:{value:'test'}})
    expect(screen.queryByRole('img',{name:'Real garment Trouser'})).toBeNull()
    expect(screen.getByRole('img',{name:'Real garment Pullover'})).toBeTruthy()
    fireEvent.click(screen.getByRole('button',{name:'Load examples'}))
    await waitFor(()=>expect(load).toHaveBeenLastCalledWith({offset:0,limit:12,split:'test'}))
  })

  it('previews a784-pixel input without materializing784neuron elements',()=>{
    const graph:EducationGraph={nodes:[{id:'image',kind:'input',params:{features:784}},{id:'out',kind:'linear',params:{in_features:784,out_features:10}}],edges:[{source:'image',target:'out'}]}
    render(<NeuronNetwork graph={graph} locale="en" dataset="mnist" onSelectNode={()=>{}}/>)
    expect(screen.getByText('28 × 28 pixels → 784 values')).toBeTruthy()
    expect(document.querySelectorAll('[data-neuron-node="image"]')).toHaveLength(8)
    expect(screen.getByLabelText('Next neurons · 1. Input')).toBeTruthy()
  })
})
