import type { ReactNode } from 'react'
import type { Locale } from '../content/curriculum'
import { chapterActivity } from '../content/chapter-activities'

const ink = '#cbd5e1', muted = '#64748b', cyan = '#67e8f9'
function Label({ x, y, children, color = ink }: { x: number; y: number; children: string; color?: string }) {
  return <text x={x} y={y} textAnchor="middle" fill={color} fontSize="12">{children.split('\n').map((line, index) => <tspan key={index} x={x} dy={index ? 16 : 0}>{line}</tspan>)}</text>
}
function Box({ x, y, w = 110, h = 42, label, active = false }: { x: number; y: number; w?: number; h?: number; label: string; active?: boolean }) {
  return <g><rect x={x} y={y} width={w} height={h} rx={7} fill={active ? '#164e63' : '#0f172a'} stroke={active ? cyan : muted}/><Label x={x + w / 2} y={y + (label.includes('\n') ? h / 2 - 5 : h / 2 + 5)} color={active ? cyan : ink}>{label}</Label></g>
}
function Arrow({ x1, y1, x2, y2, color = muted }: { x1: number; y1: number; x2: number; y2: number; color?: string }) {
  const angle = Math.atan2(y2 - y1, x2 - x1), size = 5
  return <g stroke={color} fill="none"><line x1={x1} y1={y1} x2={x2} y2={y2}/><path d={`M${x2 - size * Math.cos(angle - .5)},${y2 - size * Math.sin(angle - .5)} L${x2},${y2} L${x2 - size * Math.cos(angle + .5)},${y2 - size * Math.sin(angle + .5)}`}/></g>
}

/** Small explanatory drawings. These are schematic examples, never measured model outputs. */
export default function ChapterConceptVisual({ chapterId, locale }: { chapterId: string; locale: Locale }) {
  const activity = chapterActivity(chapterId)
  if (!activity) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId)
  let drawing: ReactNode
  let caption = activity.visual.caption[locale]
  if (chapter === 4) {
    drawing = <div><div className="grid grid-cols-3 gap-3">{['none','dropout','augmentation'].map(kind=><div key={kind} className="rounded-lg border border-slate-800 p-2 text-center">
      <p className="text-xs text-cyan-100">{kind==='none'?t('Référence','Baseline'):kind==='dropout'?t('Dropout seul','Dropout only'):t('Variations d’images seules','Image variations only')}</p>
      <svg viewBox="0 0 180 92" role="img" aria-label={kind==='none'?t('Image d’origine et neurones actifs','Original image and active neurons'):kind==='dropout'?t('Même image, un neurone masqué','Same image, one masked neuron'):t('Chiffres déplacés, inclinés et redimensionnés','Shifted, tilted and resized digits')} className="mx-auto h-24 w-full">
        {(kind==='augmentation'?[{x:38,y:29,a:-12,s:.8},{x:90,y:25,a:0,s:1},{x:143,y:32,a:12,s:1.15}]:[{x:90,y:28,a:0,s:1}]).map((digit,index)=><g key={index} transform={`translate(${digit.x} ${digit.y}) rotate(${digit.a}) scale(${digit.s})`}><rect x={-20} y={-21} width={40} height={42} rx={3} fill="#0f172a" stroke={muted}/><path d="M-11 -13H12L-4 15" fill="none" stroke={ink} strokeWidth={4} strokeLinecap="round" strokeLinejoin="round"/></g>)}
        <Arrow x1={90} y1={51} x2={90} y2={63}/>
        {[0,1,2,3,4].map(index=><g key={index}><circle cx={42+index*24} cy={78} r={7} fill={kind==='dropout'&&index===2?'#0f172a':'#164e63'} stroke={kind==='dropout'&&index===2?muted:cyan} strokeDasharray={kind==='dropout'&&index===2?'2 2':undefined}/>{kind==='dropout'&&index===2&&<path d="M85 73l10 10m0-10l-10 10" stroke={muted}/>}</g>)}
      </svg>
    </div>)}</div><p className="mt-2 text-center text-xs text-slate-400">{t('À l’évaluation : mêmes images pour les trois modèles, sans masque ni variations.','At evaluation: the same images for all three models, with no masking or image variations.')}</p></div>
  } else if (chapter === 5) {
    caption = t('Exemple réduit : deux caractères et un vocabulaire de trois lettres. Chaque ligne one-hot active une seule case ; Aplatir juxtapose les deux lignes, sans changer leurs valeurs.', 'Reduced example: two characters and a three-letter vocabulary. Each one-hot row activates one cell; Flatten places both rows end to end without changing their values.')
    drawing = <svg viewBox="0 0 620 125" role="img" aria-label={caption} className="h-32 w-full">
      <Box x={8} y={42} w={80} label="a · b"/><Arrow x1={92} y1={63} x2={145} y2={63}/>
      <Label x={220} y={18}>One-hot</Label>{['a','b','c'].map((letter, column) => <Label key={letter} x={182 + column * 36} y={36}>{letter}</Label>)}
      {[0,1].map(row => [0,1,2].map(column => <g key={`${row}-${column}`}><rect x={166 + column * 36} y={44 + row * 32} width={30} height={26} rx={3} fill={row === column ? '#164e63' : '#0f172a'} stroke={row === column ? cyan : muted}/><Label x={181 + column * 36} y={62 + row * 32}>{row === column ? '1' : '0'}</Label></g>))}
      <Arrow x1={280} y1={65} x2={335} y2={65}/><Label x={455} y={28}>{t('Aplatir : un seul vecteur', 'Flatten: one vector')}</Label>
      {[1,0,0,0,1,0].map((value, index) => <g key={index}><rect x={346 + index * 39} y={49} width={33} height={30} rx={3} fill={value ? '#164e63' : '#0f172a'} stroke={value ? cyan : muted}/><Label x={362 + index * 39} y={69}>{String(value)}</Label></g>)}
    </svg>
  } else if (chapter === 6) {
    drawing = <svg viewBox="0 0 620 130" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full">
      <Box x={10} y={44} w={80} label="a"/><Arrow x1={95} y1={65} x2={174} y2={65}/><Label x={270} y={18}>{t('Table apprise', 'Learned table')}</Label>
      {['a','b','c'].map((letter, row) => <g key={letter}><Label x={174} y={44 + row * 30} color={row === 0 ? cyan : muted}>{letter}</Label>{[0,1,2,3].map(column => <rect key={column} x={194 + column * 38} y={26 + row * 30} width={32} height={24} rx={3} fill={(row + column) % 2 ? '#164e63' : '#713f12'} stroke={row === 0 ? cyan : muted}/>)}</g>)}
      <Arrow x1={350} y1={38} x2={408} y2={38}/><Box x={420} y={18} w={180} label={t('Vecteur du token a', 'Vector for token a')} active/>
    </svg>
  } else if ([8, 18, 30].includes(chapter)) {
    const masks = chapter === 8 ? ['causal'] : chapter === 18 ? ['causal', 'local'] : ['causal', 'selected']
    drawing = <div className="flex items-start justify-center gap-8 py-2">{masks.map(mask => <div key={mask} className="flex items-center gap-3"><p className="max-w-32 text-xs text-slate-400">{mask === 'causal' ? t('Position courante et passées', 'Current and past positions') : mask === 'local' ? t('Position courante et précédente', 'Current and previous positions') : t('Certains blocs passés', 'Selected past blocks')}</p><div><div className="grid grid-cols-4 gap-1" role="img" aria-label={t('Lignes : token qui lit. Colonnes : positions accessibles.', 'Rows: reading token. Columns: accessible positions.')}>
      {Array.from({ length: 16 }, (_, index) => {const row = Math.floor(index / 4), col = index % 4; const visible = col <= row && (mask === 'causal' || mask === 'local' && row - col < 2 || mask === 'selected' && (col < 2 || col === row)); return <span key={index} className={`flex h-6 w-6 items-center justify-center rounded text-[10px] ${visible ? 'bg-cyan-800 text-cyan-100' : 'bg-slate-900 text-slate-600'}`}>{visible ? '●' : '×'}</span>})}
    </div><p className="mt-1 text-[10px] text-slate-400">{t('● accessible · × masqué', '● accessible · × masked')}</p></div></div>)}</div>
    caption = `${activity.visual.caption[locale]} ${t('Chaque ligne représente une position qui lit ; chaque colonne, une position du contexte. Masques illustratifs sur quatre positions.', 'Each row is a reading position; each column is a context position. Illustrative masks over four positions.')}`
  } else if (chapter === 27) {
    drawing = <svg viewBox="0 0 620 150" role="img" aria-label={activity.visual.caption[locale]} className="h-36 w-full">
      <Box x={8} y={8} w={84} label="Tokens"/><Box x={8} y={78} w={84} label={t('Résidu','Residual')}/><Arrow x1={94} y1={29} x2={160} y2={29}/><Arrow x1={94} y1={99} x2={160} y2={99}/>
      <Box x={164} y={8} w={160} label={t('Identité du token','Token identity')}/><Box x={164} y={78} w={160} label={t('Porte · Sigmoid','Gate · Sigmoid')} active/>
      <Arrow x1={324} y1={29} x2={399} y2={63}/><Arrow x1={324} y1={99} x2={399} y2={67}/><circle cx={418} cy={65} r={18} fill="#164e63" stroke={cyan}/><Label x={418} y={70}>×</Label><Arrow x1={436} y1={65} x2={488} y2={65}/><Box x={492} y={44} label={t('Ajout au résidu','Add to residual')}/><path d="M50 120V140H547V100" stroke={muted} fill="none"/><Arrow x1={547} y1={100} x2={547} y2={88}/>
    </svg>
  } else if (chapter === 15) {
    drawing = <svg viewBox="0 0 620 130" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full">
      <Box x={8} y={44} w={80} label={t('Entrée', 'Input')}/><Arrow x1={88} y1={65} x2={160} y2={30}/><Arrow x1={88} y1={65} x2={160} y2={100}/>
      <Box x={164} y={8} w={160} label={t('Branche de valeurs', 'Value branch')}/><Box x={164} y={78} w={160} label={t('Porte · SiLU', 'Gate · SiLU')} active/>
      <Arrow x1={324} y1={29} x2={399} y2={63}/><Arrow x1={324} y1={99} x2={399} y2={67}/><circle cx={418} cy={65} r={18} fill="#164e63" stroke={cyan}/><Label x={418} y={70} color={cyan}>×</Label><Arrow x1={436} y1={65} x2={488} y2={65}/><Box x={492} y={44} label={t('Projection', 'Projection')}/>
    </svg>
  } else if (chapter === 16) {
    drawing = <svg viewBox="0 0 620 125" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full">
      {[0,1,2].map(position => {const center=110+position*200, angle=(position+1)*.45;return <g key={position}><line x1={center-42} y1={62} x2={center+42} y2={62} stroke={muted}/><line x1={center} y1={20} x2={center} y2={104} stroke={muted}/><circle cx={center} cy={62} r={33} fill="none" stroke="#334155"/><Arrow x1={center} y1={62} x2={center+35*Math.cos(angle)} y2={62-35*Math.sin(angle)} color={cyan}/><Label x={center} y={121}>{`${t('Position', 'Position')} ${position+1}`}</Label></g>})}
    </svg>
  } else if ([17, 26].includes(chapter)) {
    drawing = <svg viewBox="0 0 620 125" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full">
      {[0,1].map(index=><Box key={index} x={20} y={10+index*65} w={155} label={chapter === 17 ? `K/V ${index+1}` : t('K/V communs', 'Shared K/V')} active/>)}
      {[0,1,2,3].map(index=><g key={index}><Arrow x1={175} y1={31+Math.floor(index/2)*65} x2={405} y2={17+index*29}/><Box x={410} y={3+index*29} w={180} h={24} label={chapter === 17 ? `${t('Tête Q', 'Q head')} ${index+1}` : `${t('Couche', 'Layer')} ${index+1}`}/></g>)}
    </svg>
    if(chapter===26) drawing=<svg viewBox="0 0 620 125" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full"><Box x={20} y={44} w={180} label={t('Producteurs K/V', 'K/V producers')} active/>{[0,1].map(index=><g key={index}><Arrow x1={200} y1={65} x2={405} y2={31+index*65}/><Box x={410} y={10+index*65} w={180} label={`${t('Couche', 'Layer')} ${index+1}`}/></g>)}</svg>
  } else if ([21,22].includes(chapter)) {
    drawing = <svg viewBox="0 0 620 160" role="img" aria-label={activity.visual.caption[locale]} className="h-36 w-full">
      <Box x={4} y={56} w={88} label="Token"/><Arrow x1={94} y1={77} x2={128} y2={77}/><Box x={132} y={56} w={104} label={t('Routeur', 'Router')} active/>
      {[0,1,2,3].map(index=><g key={index}><Arrow x1={236} y1={77} x2={290} y2={20+index*37} color={index%2===0?cyan:'#334155'}/><rect x={294} y={4+index*37} width={125} height={32} rx={6} fill={index%2===0?'#164e63':'#0f172a'} stroke={index%2===0?cyan:'#334155'}/><Label x={356} y={25+index*37} color={index%2===0?cyan:muted}>{`${t('Expert', 'Expert')} ${index+1}`}</Label>{index%2===0&&<Arrow x1={420} y1={20+index*37} x2={478} y2={77} color={cyan}/>}</g>)}
      <Box x={482} y={56} w={132} label={t('Somme pondérée', 'Weighted sum')}/>
    </svg>
    caption = `${activity.visual.caption[locale]} ${t('Exemple de Top-k 2 : deux experts sélectionnés parmi quatre.', 'Top-k 2 example: two selected experts out of four.')}`
  } else if (chapter === 23) {
    caption = t('K, V et les portes modifient l’état mémoire. Q lit ensuite cet état pour produire la sortie du token. L’état est transmis au token suivant, puis remis à zéro au début du document suivant.', 'K, V and gates update the memory state. Q then reads this state to produce the token output. State passes to the next token and resets at the start of the next document.')
    drawing = <svg viewBox="0 0 620 130" role="img" aria-label={caption} className="h-32 w-full">
      <Box x={5} y={78} w={135} label={t('État précédent', 'Previous state')}/><Arrow x1={140} y1={99} x2={205} y2={99}/><Box x={210} y={78} w={170} label={t('État mis à jour', 'Updated state')} active/>
      <Box x={210} y={4} w={170} label={t('K, V et portes', 'K, V and gates')}/><Arrow x1={295} y1={46} x2={295} y2={74}/><Arrow x1={380} y1={99} x2={432} y2={99}/><Box x={437} y={78} w={175} label={t('Lecture → sortie', 'Read → output')}/><Label x={524} y={35}>Q</Label><Arrow x1={524} y1={43} x2={524} y2={74}/>
    </svg>
  } else if (chapter === 32) {
    drawing = <svg viewBox="0 0 620 135" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full"><Box x={10} y={46} w={180} label={t('Même contexte', 'Same context')}/>{[0,1,2].map(index=><g key={index}><Arrow x1={190} y1={67} x2={370} y2={23+index*45}/><rect x={375} y={6+index*45} width={220} height={34} rx={6} fill={index?'#164e63':'#0f172a'} stroke={index?cyan:muted}/><Label x={485} y={28+index*45}>{`${t('Cible', 'Target')} t+${index+1}${index?t(' · auxiliaire',' · auxiliary'):t(' · principale',' · main')}`}</Label></g>)}</svg>
  } else if (chapter === 39) {
    drawing = <svg viewBox="0 0 620 125" role="img" aria-label={activity.visual.caption[locale]} className="h-32 w-full"><Box x={8} y={44} w={70} label="x"/><Arrow x1={78} y1={65} x2={156} y2={30}/><Arrow x1={78} y1={65} x2={156} y2={100}/><Box x={160} y={8} w={200} label={t('W · poids gelés', 'W · frozen weights')}/><Box x={160} y={78} w={200} label={t('A puis B · poids appris', 'A then B · learned weights')} active/><Arrow x1={360} y1={30} x2={447} y2={65}/><Arrow x1={360} y1={100} x2={447} y2={65}/><circle cx={466} cy={65} r={18} fill="#164e63" stroke={cyan}/><Label x={466} y={70}>+</Label><Arrow x1={484} y1={65} x2={527} y2={65}/><Box x={532} y={44} w={80} label="y"/></svg>
  } else {
    drawing = <div className="flex items-center justify-center gap-2 py-3">{activity.visual.steps[locale].map((step,index)=><div key={index} className="contents">{index>0&&<span aria-hidden="true" className="text-slate-500">→</span>}<div className={`min-w-0 flex-1 whitespace-pre-line rounded-lg border px-3 py-3 text-center text-xs leading-relaxed ${index===1?'border-cyan-800 bg-cyan-950/30 text-cyan-100':'border-slate-700 bg-slate-950 text-slate-300'}`}>{step}</div></div>)}</div>
  }
  return <figure className="mt-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
    <p className="mb-1 text-[10px] font-medium uppercase tracking-wide text-slate-500">{t('Schéma de principe', 'Schematic illustration')}</p>
    {drawing}
    <figcaption className="mt-1 text-xs leading-relaxed text-slate-400">{caption}</figcaption>
  </figure>
}
