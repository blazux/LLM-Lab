import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { ComparisonReport, CorpusReport, DenseLayerObservations, RuntimeControls, RuntimeSummary, TrainingProgress } from '../DenseObservations'
import type { LanguageGraph } from '../../services/education'

const t = (_fr:string,en:string) => en

describe('Measured dense observations', () => {
  it('explains inference choices beside empty controls without choosing a device or enabling cache', () => {
    const change=vi.fn()
    render(<RuntimeControls values={{}} onChange={change} t={t}/>)
    const device=screen.getByLabelText('Processor or graphics card') as HTMLSelectElement
    expect(device.value).toBe('')
    expect((screen.getByLabelText('K/V cache') as HTMLSelectElement).value).toBe('')
    expect(document.getElementById(device.getAttribute('aria-describedby')!)?.textContent).toContain('separate from the training device')
    const quantization=screen.getByLabelText('Quantization')
    expect(document.getElementById(quantization.getAttribute('aria-describedby')!)?.textContent).toContain('linear-weight precision on CPU')
    expect(change).not.toHaveBeenCalled()
  })

  it('keeps ineligible comparison deltas hidden and exposes unknown conditions before technical detail', () => {
    const report={metrics_comparable:false,checks:{dataset_fingerprint:{status:'different'},tokenizer_fingerprint:{status:'unknown'}},warnings:['raw internal metadata warning'],metrics:{validation:{comparable:false,values:{loss:{a:1,b:.8,delta:999}}}}}
    const {rerender}=render(<ComparisonReport report={report} t={t}/>)
    expect(screen.getByRole('status').textContent).toContain('differ or remain unknown')
    expect(screen.getByText('Fitted tokenizer').nextElementSibling?.textContent).toBe('Unknown')
    expect(screen.queryByRole('cell',{name:'999'})).toBeNull()
    expect(screen.queryByRole('listitem',{name:'raw internal metadata warning'})).toBeNull()
    rerender(<ComparisonReport report={{...report,metrics_comparable:true,checks:{dataset_fingerprint:{status:'equal'}},metrics:{validation:{comparable:true,values:{loss:{a:1,b:.8,delta:-.2}}}}}} t={t}/>)
    expect(screen.getByRole('status').textContent).toContain('allow metric comparison')
    expect(screen.getByRole('cell',{name:'-0.20000'})).toBeTruthy()
  })

  it('offers the current checkpoint once and only separately retained files for older steps', () => {
    const change=vi.fn()
    render(<TrainingProgress run={{id:'run',status:'completed',events:[
      ...[0,24,48,64].map(step=>({type:'checkpoint',step,artifact:'checkpoint.pt',tokens:step*8})),
      {type:'checkpoint',step:24,artifact:'checkpoints/step-24.pt',tokens:192},
      {type:'checkpoint',step:48,artifact:'checkpoints/step-48.pt',tokens:384},
      {type:'checkpoint',step:48,artifact:'checkpoints/step-48.pt',tokens:384},
      {type:'metric',step:64,tokens:512,source_counts:{short:3,long:2},source_target_counts:{short:12,long:36}},
    ]}} checkpoint="" onCheckpoint={change} t={t}/>)
    const selector=screen.getByLabelText('Saved training state to resume') as HTMLSelectElement
    expect(Array.from(selector.options).map(option=>option.value)).toEqual(['','checkpoints/step-24.pt','checkpoints/step-48.pt'])
    expect(selector.value).toBe('')
    fireEvent.change(selector,{target:{value:'checkpoints/step-24.pt'}})
    expect(change).toHaveBeenCalledWith('checkpoints/step-24.pt')
    expect(screen.getAllByText('Current file written')).toHaveLength(4)
    expect(screen.getByText('Sampled examples')).toBeTruthy()
    expect(screen.getByText('Consumed active targets')).toBeTruthy()
  })

  it('translates known measurement scopes in French while preserving technical identifiers', () => {
    render(<RuntimeSummary runtime={{device:'cpu',precision:'bfloat16',parameter_bytes_scope:'Logical parameter tensor storage, including int8 weights and float biases; excludes allocator and packed-kernel metadata.',preparation:{scope:'Actual checkpoint loading, CPU model construction, dtype/device conversion and quantization; excluded from generation timing. Device conversion combines casting and any transfer.'},memory:{peak_bytes:5000,scope:'Worker process lifetime peak RSS; includes model loading and all preceding scenarios'},timings:{timing_scope:'Inference loop including token sampling, result construction and optional capture; excludes loading and observation formatting.'}}} t={(fr)=>fr}/>)
    expect(screen.getByText('Périmètre de mesure mémoire').nextElementSibling?.textContent).toContain('Mémoire vive maximale utilisée par le processus')
    expect(screen.getByText(/Mémoire des valeurs des poids et des biais/)).toBeTruthy()
    expect(screen.getByText(/Chargement de la sauvegarde/)).toBeTruthy()
    expect(screen.getByText(/Production de la suite, avec choix des tokens/)).toBeTruthy()
    expect(screen.getByText('bfloat16')).toBeTruthy()
  })

  it('renders actual RoPE vector pairs and GQA bytes with graph-specific mask limits', () => {
    const graph:LanguageGraph={nodes:[
      {id:'rope-custom',kind:'rope',params:{rotary_dim:2,base:100}},
      {id:'qk-custom',kind:'attention_scores',params:{}},
      {id:'mask-local',kind:'causal_mask',params:{window_size:3}},
      {id:'mask-block',kind:'causal_mask',params:{block_size:5}},
    ],edges:[{source:'rope-custom',target:'qk-custom',targetHandle:'q'},{source:'qk-custom',target:'mask-local',targetHandle:'input'}]}
    render(<DenseLayerObservations graph={graph} layers={[
      {node_id:'rope-custom',kind:'rope',params:{rotary_dim:2},input_values:[[[1,0],[1,0]],[[0,2],[0,2]]],activations:[[[1,0],[0,1]],[[0,2],[-2,0]]],angles:[[0],[Math.PI/2]],frequencies:[1]},
      {node_id:'repeat-actual',kind:'repeat_kv',query_heads:6,kv_heads:2,repeats:3,kv_bytes:128,unreplicated_bytes:128,repeated_bytes:384},
    ]} t={t}/>)
    expect(screen.getByText('mask-local')).toBeTruthy()
    expect(screen.getByText('mask-block')).toBeTruthy()
    expect(screen.getByText('K/V heads').nextElementSibling?.textContent).toBe('2')
    expect(screen.getByText('Bytes after repetition').nextElementSibling?.textContent).toBe('384')
    fireEvent.change(screen.getByLabelText('RoPE position'),{target:{value:'1'}})
    expect(screen.getByText(/\[1, 0\] → \[0, 1\]/)).toBeTruthy()
    fireEvent.change(screen.getByLabelText('RoPE head'),{target:{value:'1'}})
    expect(screen.getByText(/\[0, 2\] → \[-2, 0\]/)).toBeTruthy()
    expect(screen.getByRole('img',{name:'Vectors before and after RoPE'})).toBeTruthy()
  })

  it('separates input duplicate findings from final cross-split contamination after preparation', () => {
    render(<CorpusReport data={
      {corpus_analysis:{document_count:4,exact_duplicates:[{document_ids:[1,2],cross_split:false}],normalized_duplicates:[],cross_split_duplicates:{exact:[],normalized:[]}},preparation_report:{input_count:4,retained_count:4,removed:[],after_preparation:{document_count:4,characters:30,sources:{local:4},cross_split_duplicates:{exact:[{document_ids:[1,2],splits:['train','test'],cross_split:true}],normalized:[]}}}}
    } t={t}/>)
    expect(screen.getByText('Exact duplicate groups across splits').nextElementSibling?.textContent).toBe('1')
    expect(screen.getByText('Normalized duplicate groups across splits').nextElementSibling?.textContent).toBe('0')
    expect(screen.getByText('Texts used after preparation and splitting')).toBeTruthy()
  })

  it('shows measured memory scopes and true operator/copy records without inventing absent timings', () => {
    render(<RuntimeSummary runtime={{device:'cpu',parameter_bytes:1200,quantized_weight_bytes:200,cache:{enabled:true,actual_bytes:96},timings:{prefill_seconds:.4},memory:{peak_bytes:5000,scope:'worker lifetime RSS'},operations:[{node_id:'q',kind:'linear',calls:2,seconds:.02,output_bytes:128}],operator_profiler:{activities:['CPU'],events:[{name:'aten::matmul',calls:4,cpu_total_microseconds:35}],copies_and_transfers:[{name:'aten::_to_copy',calls:2,category:'tensor_copy_or_cast'}]}}} t={t}/>)
    expect(screen.getByText('Memory measurement scope').nextElementSibling?.textContent).toBe('worker lifetime RSS')
    expect(screen.getByText('Quantized Linear weight bytes').nextElementSibling?.textContent).toBe('200')
    expect(screen.queryByText('Decode (s)')).toBeNull()
    expect(screen.getByText('aten::_to_copy')).toBeTruthy()
    expect(screen.getByText('aten::matmul')).toBeTruthy()
    expect(screen.getByText(/Output bytes are observed tensor sizes/)).toBeTruthy()
  })
})
