import type { Locale } from '../content/curriculum'
import { isMnistDataset } from '../utils/image-datasets'
import type { EducationNode } from '../services/education'

export function NumericComponentGuide({node,locale,dataset}:{node:EducationNode;locale:Locale;dataset?:string}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const descriptions={
    input:isMnistDataset(dataset)||node.params.features===784?t('« Nombre d’entrées » indique combien de valeurs décrivent un exemple. Une image MNIST ou Fashion-MNIST de 28 × 28 pixels contient 784 valeurs : une valeur par pixel.','“Input features” is the number of values describing one example. A 28 × 28 MNIST or Fashion-MNIST image contains 784 values: one value per pixel.'):t('« Nombre d’entrées » indique combien de valeurs décrivent un exemple. Pour un chiffre 8 × 8, ce nombre est 64 : une valeur par pixel.','“Input features” is the number of values describing one example. For an 8 × 8 digit, this number is 64: one value per pixel.'),
    linear:t('« Dimension d’entrée » doit correspondre au nombre de valeurs produites par la brique précédente. « Nombre de neurones » fixe le nombre de valeurs produites par cette couche. Chaque neurone multiplie ses entrées par ses poids et additionne les produits. Si « Biais » est coché, il ajoute une valeur apprise à cette somme.','“Input dimension” must match the number of values produced by the preceding brick. “Number of neurons” sets the number of values this layer produces. Each neuron multiplies its inputs by its weights and adds the products. With “Bias” checked, it adds a learned value to this sum.'),
    activation:t('Choisir une fonction dans « Fonction d’activation ». Elle transforme chaque valeur séparément. Par exemple, relu garde les valeurs positives et remplace les valeurs négatives par zéro.','Choose a function in “Activation function”. It transforms each value separately. For example, relu keeps positive values and replaces negative values with zero.'),
    dropout:t('« Probabilité de dropout » indique la part des valeurs mises au hasard à zéro pendant l’entraînement : 0,2 signifie environ 20 %. Les valeurs conservées sont divisées par 1 − cette probabilité. Lors d’une prédiction, aucune valeur n’est masquée.','“Dropout probability” is the share of values randomly set to zero during training: 0.2 means about 20%. Retained values are divided by 1 minus this probability. During prediction, no values are masked.'),
  }
  return <p className="mb-3 rounded-lg bg-slate-950 p-3 text-xs leading-relaxed text-slate-300">{descriptions[node.kind]}</p>
}

export function NumericTutorialSteps({section,locale,compact=false}:{compact?:boolean;section?:import('../content/numeric-tutorial').NumericTutorialSection;locale:Locale}) {
  if(!section)return null
  return <ol aria-label={section.title[locale]} className={`mb-3 list-none pl-0 text-sm text-slate-300 ${compact&&section.steps.length>1?'grid gap-3 lg:grid-cols-2':'space-y-2'}`}>{section.steps.map(step=><li key={step.id} className="border-l-2 border-cyan-800 pl-3"><h3 className="font-medium text-cyan-100">{step.title[locale]}</h3><p className="mt-1 leading-relaxed text-slate-400">{step.body[locale]}</p></li>)}</ol>
}
