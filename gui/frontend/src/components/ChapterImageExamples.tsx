import type { Locale } from '../content/curriculum'

const digits = [2, 3, 7, 8]
const clothes: Array<{id:number;fr:string;en:string}> = [
  {id:0,fr:'T-shirt / haut',en:'T-shirt / top'},
  {id:1,fr:'Pantalon',en:'Trousers'},
  {id:7,fr:'Basket',en:'Sneaker'},
  {id:9,fr:'Bottine',en:'Ankle boot'},
]

/** Official test-set examples, labeled by the datasets. No model is run here. */
export default function ChapterImageExamples({locale,compact=false}:{locale:Locale;compact?:boolean}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  return <div className={compact?'mt-3 max-w-sm':'mt-5'} aria-label={t('Exemples des jeux de données du chapitre','Chapter dataset examples')}><div className={compact?'':'grid gap-4 lg:grid-cols-2'}>
    <figure className={compact?'rounded-lg border border-cyan-900 bg-slate-950/60 p-2':'rounded-xl border border-cyan-900 bg-slate-950/60 p-3'}>
      <figcaption className="text-sm font-semibold text-cyan-100">{t('MNIST · reconnaître des chiffres','MNIST · recognize digits')}</figcaption>
      <div className={`${compact?'mt-2':'mt-3'} grid grid-cols-4 gap-2`}>{digits.map(digit=><div key={digit} className="min-w-0 text-center">
        <img src={`/images/education/mnist-${digit}.png`} width={compact?48:84} height={compact?48:84} className={`mx-auto aspect-square w-full ${compact?'max-w-12':'max-w-24'} rounded-md bg-black`} style={{imageRendering:'pixelated'}} alt={t(`Exemple MNIST du chiffre ${digit}`,`MNIST example of digit ${digit}`)}/>
        <p className={`${compact?'mt-1':'mt-2'} text-sm text-slate-200`}>{digit}</p>
      </div>)}</div>
      <p className={`${compact?'mt-2':'mt-3'} text-xs leading-relaxed text-slate-400`}>{t('Chaque image contient 28 × 28 pixels. Le chiffre sous l’image est son étiquette : la réponse attendue.','Each image contains 28 × 28 pixels. The digit below it is its label: the expected answer.')}</p>
    </figure>
    {!compact&&<figure className="rounded-xl border border-amber-900 bg-slate-950/60 p-3">
      <figcaption className="text-sm font-semibold text-amber-100">{t('Fashion-MNIST · extension aux vêtements','Fashion-MNIST · clothing extension')}</figcaption>
      <div className="mt-3 grid grid-cols-4 gap-2">{clothes.map(item=><div key={item.id} className="min-w-0 text-center">
        <img src={`/images/education/fashion-mnist-${item.id}.png`} width="84" height="84" className="mx-auto aspect-square w-full max-w-24 rounded-md bg-black" style={{imageRendering:'pixelated'}} alt={t(`Exemple Fashion-MNIST : ${item.fr.toLowerCase()}`,`Fashion-MNIST example: ${item.en.toLowerCase()}`)}/>
        <p className="mt-2 text-xs text-slate-200">{item[locale]}</p>
      </div>)}</div>
      <p className="mt-3 text-xs leading-relaxed text-slate-400">{t('Le format reste le même. Les dix réponses possibles deviennent des catégories de vêtements ; un nouvel entraînement apprend leurs associations.','The format stays the same. The ten possible answers become clothing categories; a new training run learns their associations.')}</p>
    </figure>}
  </div><p className="mt-2 text-xs text-slate-500"><a href="/images/education/NOTICE.md" target="_blank" rel="noreferrer" className="underline underline-offset-2">{t('Sources et licences des images','Image sources and licenses')}</a></p></div>
}
