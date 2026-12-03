import { useLocale } from '../context/LocaleContext'

export default function CurriculumContinuation() {
  const { t } = useLocale('fr')
  return <section className="my-5 grid gap-3 sm:grid-cols-2" aria-label={t('Projets et utilisation des modèles', 'Projects and model use')}>
    <a href="#view=projects" className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 hover:border-cyan-400"><h2 className="font-semibold text-cyan-200">{t('Projets LLM', 'Projects')}</h2><p className="mt-2 text-sm text-slate-400">{t('Retrouver les projets des chapitres ou préparer un projet libre : modèle, données, tokenizer, entraînement et évaluation.', 'Reopen chapter projects or prepare an independent project: model, data, tokenizer, training and evaluation.')}</p></a>
    <a href="#view=tools" className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 hover:border-cyan-400"><h2 className="font-semibold text-cyan-200">{t('Outils LLM', 'Model Tools')}</h2><p className="mt-2 text-sm text-slate-400">{t('Sélectionner un modèle entraîné pour générer du texte, inspecter ses calculs et exporter ses fichiers.', 'Select a trained model to generate text, inspect its computations and export its files.')}</p></a>
  </section>
}
