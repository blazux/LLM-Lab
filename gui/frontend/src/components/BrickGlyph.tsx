import type { BrickGlyph as Glyph } from '../content/workshop-bricks'
import type { AssemblyNode } from '../types'

/** Small mechanism silhouettes; these icons do not represent measured tensors. */
export default function BrickGlyph({ glyph, color = 'currentColor', className = '', node }: {
  glyph: Glyph; color?: string; className?: string; node?: AssemblyNode
}) {
  const heads = Math.max(1, Math.min(8, Math.floor(Number(node?.params?.heads ?? 4)) || 1))
  const mechanism = node?.params?.mechanism ?? 'gqa'
  const kv = mechanism === 'mha' ? heads : mechanism === 'mqa' ? 1
    : Math.max(1, Math.min(heads, Math.floor(Number(node?.params?.kv_heads ?? (node?.kind === 'modern_attention' ? 1 : 2))) || 1))
  return <svg viewBox="0 0 160 32" fill="none" aria-hidden="true" className={className}
    style={{ color }} stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    {glyph === 'embedding' && <>
      {[0, 1, 2].map(i => <g key={i}><rect x={7} y={3 + i * 10} width="24" height="7" rx="2" />
        <path d={`M35 ${6.5 + i * 10}h18`} />
        {[0, 1, 2, 3, 4, 5].map(j => <rect key={j} x={59 + j * 16} y={3 + i * 10} width="11" height="7" rx="1" fill="currentColor" opacity={0.15 + ((i + j) % 4) * .17} />)}</g>)}
    </>}
    {glyph === 'attention' && <>
      {Array.from({ length: heads }, (_, i) => {
        const x = 8 + (i + .5) * 144 / heads
        const target = mechanism === 'mla' ? 80 : 8 + (Math.floor(i * kv / heads) + .5) * 144 / kv
        return <g key={i}><path d={`M${x} 26L${target} 8`} opacity=".6" /><circle cx={x} cy="27" r="3" fill="currentColor" /></g>
      })}
      {mechanism === 'mla' ? <rect x="47" y="2" width="66" height="7" rx="3" /> : Array.from({ length: kv }, (_, i) => {
        const width = Math.min(25, 112 / kv)
        return <rect key={i} x={8 + (i + .5) * 144 / kv - width / 2} y="2" width={width} height="7" rx="3" />
      })}
    </>}
    {glyph === 'sparse' && <>
      {[0, 1, 2, 3, 4, 5].map(row => <g key={row}>{[0, 1, 2, 3, 4, 5].map(col => <rect key={col} x={8 + col * 7} y={1 + row * 5} width="5" height="3"
        fill="currentColor" stroke="none" opacity={col > row ? .08 : col === row || col === 0 || col === row - 2 ? .9 : .24} />)}</g>)}
      <path d="M58 16h24m-5-5 5 5-5 5" /><rect x="95" y="5" width="51" height="22" rx="5" />
      {[106, 120, 134].map(x => <circle key={x} cx={x} cy="16" r="2" fill="currentColor" />)}
    </>}
    {glyph === 'memory' && <>
      <path d="M5 16h28m-5-5 5 5-5 5M76 16h29m-5-5 5 5-5 5m31 0h19" />
      <rect x="34" y="6" width="42" height="20" rx="5" /><path d="M47 16h16m-8-5v10" />
      <path d="M49 5V2h47v27H57v-3" opacity=".7" /><path d="m53 29 4-3 4 3" />
      <circle cx="122" cy="16" r="11" /><path d="m116 16 4 4 8-8" />
    </>}
    {glyph === 'ple' && <>
      <rect x="4" y="8" width="38" height="16" rx="4" />
      <path d="M42 16h26V5h37m-37 11h37M68 16v11h37" />
      {[2, 13, 24].map(y => <g key={y}><rect x="107" y={y} width="45" height="6" rx="2" fill="currentColor" fillOpacity=".2" /><path d={`M123 ${y + 1}v4`} /></g>)}
    </>}
    {glyph === 'ffn' && <>
      {[6, 16, 26].map(y => <g key={y}>{[3, 9, 16, 23, 29].map(z => <path key={z} d={`M17 ${y}L72 ${z}m15 0L143 ${y}`} opacity=".2" />)}<circle cx="14" cy={y} r="2.5" /><circle cx="146" cy={y} r="2.5" /></g>)}
      {[3, 9, 16, 23, 29].map(y => <circle key={y} cx="79" cy={y} r="2.3" fill="currentColor" />)}
    </>}
    {glyph === 'norm' && <>
      {[5, 14, 26].map((y, i) => <path key={y} d={`M10 ${y}h${[26, 49, 15][i]}`} strokeWidth="3" />)}
      <path d="M69 16h21m-5-5 5 5-5 5" />
      {[5, 16, 27].map(y => <path key={y} d={`M106 ${y}h39`} strokeWidth="3" />)}
    </>}
    {glyph === 'residual' && <>
      <path d="M5 16h25m0 0V3h81v6M30 16h17m30 0h25m22 0h30" />
      <rect x="47" y="9" width="30" height="14" rx="3" /><circle cx="113" cy="16" r="10" />
      <path d="M108 16h10m-5-5v10" />
    </>}
    {glyph === 'repeat' && <>
      {[0, 1, 2, 3].map(i => <rect key={i} x={22 + i * 7} y={2 + i * 3} width="85" height="17" rx="3" fill="currentColor" fillOpacity=".08" />)}
      <path d="M9 16h11m109 0h22m-5-5 5 5-5 5" />
    </>}
    {glyph === 'position' && <>
      <path d="M7 23C22-10 32 42 47 10s25 32 40 0 25 32 40 0 18 6 26 3" />
      <path d="M7 16h145" opacity=".25" />
      {[13, 37, 61, 85, 109, 133].map(x => <circle key={x} cx={x} cy="28" r="1.5" fill="currentColor" />)}
    </>}
    {glyph === 'head' && <>
      <rect x="8" y="6" width="28" height="20" rx="3" /><path d="M41 16h21m-5-5 5 5-5 5" />
      {[11, 20, 8, 26, 15, 7, 18].map((h, i) => <rect key={i} x={76 + i * 10} y={30 - h} width="6" height={h} rx="1" fill="currentColor" fillOpacity={i === 3 ? .9 : .2} />)}
    </>}
    {glyph === 'io' && <>
      {[12, 49, 86].map(x => <g key={x}><rect x={x} y="7" width="25" height="18" rx="4" /><path d={`M${x + 8} 13h9m-9 6h6`} /></g>)}
      <path d="M119 16h31m-5-5 5 5-5 5" />
    </>}
    {glyph === 'moe' && <>
      <rect x="5" y="10" width="28" height="12" rx="3" />
      {[4, 16, 28].map((y, i) => <g key={y}><path d={`M33 16L77 ${y}m34 0 38 ${16 - y}`} opacity={i === 1 ? .25 : .8} /><rect x="78" y={y - 3} width="32" height="6" rx="2" fill="currentColor" fillOpacity={i === 1 ? .1 : .5} /></g>)}
    </>}
  </svg>
}
