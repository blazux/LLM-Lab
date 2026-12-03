import { useProjectLocale } from '../content/project-copy'
import { useProjects } from '../context/ProjectContext'
import { AlertTriangle, Loader2 } from 'lucide-react'

export default function ProjectPersistenceNotice() {
  const { tr } = useProjectLocale()
  const { saving, error, canRetry, hasUnsavedChanges, retrySaving, discardAndReload } = useProjects()
  if (!saving && !error) return null
  return <div className="pointer-events-none fixed bottom-4 right-4 z-50 max-w-[calc(100vw-2rem)] text-xs">
    {error ? <div role="alert" className="pointer-events-auto w-[min(30rem,calc(100vw-2rem))] rounded-xl border border-amber-500/30 bg-slate-900/95 p-4 text-amber-200 shadow-xl backdrop-blur-sm">
      <div className="flex items-start gap-2.5"><AlertTriangle size={16} aria-hidden="true" className="mt-1 shrink-0" /><p className="min-w-0 break-words leading-6">{tr(error)}{hasUnsavedChanges && tr(' Unsaved changes remain in this tab until they are saved.')}</p></div>
      {(canRetry || hasUnsavedChanges) && <div className="mt-3 flex flex-wrap gap-2">
        {canRetry && <button disabled={saving} onClick={retrySaving} className="rounded-lg border border-amber-500/40 px-3 py-1.5 hover:bg-amber-500/10 disabled:opacity-40">{hasUnsavedChanges ? tr('Retry save') : tr('Retry loading')}</button>}
        {hasUnsavedChanges && <button disabled={saving} onClick={discardAndReload} className="rounded-lg border border-slate-600 px-3 py-1.5 text-slate-300 hover:bg-slate-800 disabled:opacity-40">{tr("Discard unsaved changes and reload")}</button>}
      </div>}
    </div> : <p role="status" aria-atomic="true" className="flex items-center gap-2 rounded-full border border-slate-700 bg-slate-900/95 px-3.5 py-2.5 text-slate-300 shadow-lg backdrop-blur-sm"><Loader2 size={14} aria-hidden="true" className="shrink-0 text-sky-300 motion-safe:animate-spin" />{tr("Saving project changes…")}</p>}
  </div>
}
