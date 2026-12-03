import { useState } from 'react'
import type { Locale } from '../content/curriculum'
import { educationError, verifyEducationResume, type EducationRun, type LanguageRun } from '../services/education'

export default function ResumeVerification({run,comparison,locale,onVerified}: {run:EducationRun|LanguageRun;comparison?:EducationRun|LanguageRun;locale:Locale;onVerified?:()=>void}) {
  const t = (fr:string,en:string) => locale === 'fr' ? fr : en
  const [busy,setBusy] = useState(false), [error,setError] = useState('')
  const [result,setResult] = useState<Record<string,any>>()
  const baseline = run.request?.resume_run_id ? comparison : run
  const resumed = run.request?.resume_run_id ? run : comparison
  const ready = baseline?.status === 'completed' && resumed?.status === 'completed' && !baseline.request?.resume_run_id && !!resumed.request?.resume_run_id
  const verify = async () => {
    if (!ready || !baseline || !resumed) return
    setBusy(true);setError('');setResult(undefined)
    try {setResult(await verifyEducationResume(baseline.id,resumed.id));onVerified?.()}
    catch(error) {setError(educationError(error))}
    finally {setBusy(false)}
  }
  return <div className="mt-3 rounded-xl border border-slate-800 p-3">
    <p className="mb-2 text-xs text-slate-400">{t('Pour vérifier une reprise, comparer une exécution continue terminée et une tentative reprise terminée du même projet. Le contrôle charge les checkpoints dans un processus séparé et compare leurs états finaux sans entraîner le modèle.', 'To verify a resume, compare a completed continuous run with a completed resumed attempt from the same project. This check loads checkpoints in a separate process and compares their final states without training the model.')}</p>
    <button className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs disabled:opacity-40" disabled={busy||!ready} onClick={()=>void verify()}>{busy?t('Vérification des checkpoints…','Checking checkpoints…'):t('Vérifier la reprise à l’identique','Verify exact resume')}</button>
    {error&&<p role="alert" className="mt-2 text-xs text-rose-300">{error}</p>}
    {result&&<div className="mt-3 text-xs"><p role="status" className={result.passed?'text-emerald-300':'text-amber-300'}>{result.passed?t('États finaux identiques : paramètres, optimiseur, progression et générateurs aléatoires vérifiés.','Identical final states: parameters, optimizer, progress and random generators verified.'):t('L’identité des états finaux n’est pas établie. Consulter les différences et les preuves manquantes.','Final state identity has not been established. Inspect differences and missing evidence.')}</p><p className="mt-2 text-slate-400">{t('Cette vérification concerne ces deux checkpoints et leurs conditions enregistrées.','This check covers these two checkpoints and their recorded conditions.')}</p><details className="mt-2"><summary className="cursor-pointer text-cyan-200">{t('Détails de la vérification enregistrée','Saved verification details')}</summary><pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap text-slate-400">{JSON.stringify(result,null,2)}</pre></details></div>}
  </div>
}
