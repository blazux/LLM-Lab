import { useEffect, useRef, useState } from 'react'
import { useLocale } from '../context/LocaleContext'
import * as profile from '../services/profile'
import { listLanguageRuns } from '../services/education'
import { CHAPTERS } from '../content/curriculum'
import EducationAchievements from './EducationAchievements'
import { openEducationEvidence } from './educationEvidence'
import { getCurriculumState, peekCurriculumState, subscribeCurriculumState } from '../services/curriculumProgress'

const panel = 'rounded-2xl border border-slate-800 bg-slate-900/50 p-5'
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
type Action = 'connect' | 'check' | 'disconnect' | 'load'

export default function ProfileView() {
  const { locale, t } = useLocale()
  const [connection, setConnection] = useState<profile.HuggingFaceConnection>()
  const [loading, setLoading] = useState(true), [working, setWorking] = useState(false)
  const [error, setError] = useState(''), [notice, setNotice] = useState(''), [token, setToken] = useState('')
  const [attemptedChapters, setAttemptedChapters] = useState<number>(), [runCount, setRunCount] = useState<number>()
  const [progressError, setProgressError] = useState(false),[stateError,setStateError]=useState(false)
  const alive = useRef(true)
  const [visited,setVisited]=useState<number>()
  useEffect(() => {
    alive.current = true
    let active = true
    const sync=()=>{
      const state=peekCurriculumState();if(!active||!state)return
      setVisited(CHAPTERS.filter(chapter=>(state.data[`chapter:${chapter.id}`] as {visited?:boolean}|undefined)?.visited).length);setStateError(false)
    }
    const unsubscribe=subscribeCurriculumState(sync)
    void getCurriculumState().then(sync).catch(()=>{if(active)setStateError(true)})
    profile.getHuggingFaceConnection().then(value => { if (active) setConnection(value) }).catch(() => { if (active) setError('load') }).finally(() => { if (active) setLoading(false) })
    listLanguageRuns().then(runs => { if (active) { const finished = runs.filter(run => run.status === 'completed'); setRunCount(finished.length); setAttemptedChapters(new Set(finished.map(run => run.chapter_id).filter(id => CHAPTERS.some(chapter => chapter.id === id))).size) } }).catch(() => { if (active) setProgressError(true) })
    return () => { active = false; alive.current = false; unsubscribe() }
  }, [])
  async function act(action: Action) {
    if (loading || working) return
    setWorking(true); setError(''); setNotice('')
    try {
      const value = action === 'connect' ? await profile.connectHuggingFace(token.trim()) : action === 'check' ? await profile.checkHuggingFaceConnection() : action === 'disconnect' ? await profile.disconnectHuggingFace() : await profile.getHuggingFaceConnection()
      if (alive.current) { setConnection(value); setToken(''); setNotice(action) }
    } catch { if (alive.current) { setError(action); if (action === 'connect') setToken(''); if (action === 'check') setConnection(previous => previous ? {...previous, verified:false, username:undefined, display_name:undefined} : previous) } }
    finally { if (alive.current) setWorking(false) }
  }
  const failure = error === 'connect' ? t('Connexion refusée. Vérifier la validité du jeton et l’accès à Hugging Face, puis réessayer.', 'Connection refused. Check the token and access to Hugging Face, then retry.') : error === 'check' ? t('La connexion n’a pas pu être vérifiée. Vérifier le jeton et l’accès réseau.', 'The connection could not be verified. Check the token and network access.') : error === 'disconnect' ? t('La connexion du profil n’a pas pu être retirée. Réessayer.', 'The profile connection could not be removed. Retry.') : t('L’état de la connexion est indisponible.', 'Connection status is unavailable.')
  return <main className="min-h-screen bg-slate-950 px-4 py-8 text-slate-100 sm:px-6"><div className="mx-auto max-w-5xl space-y-6">
    <header><h1 className="text-3xl font-semibold">{t('Profil local', 'Local profile')}</h1><p className="mt-3 text-sm text-slate-400">{t('La progression et les expériences sont enregistrées automatiquement dans cette installation. La connexion Hugging Face est facultative.', 'Progress and experiments are saved automatically in this installation. Connecting Hugging Face is optional.')}</p></header>
    <section className={panel} aria-label={t('Progression du cursus', 'Curriculum progress')}><h2 className="font-semibold">{t('Progression du cursus', 'Curriculum progress')}</h2><dl className="mt-4 grid gap-4 sm:grid-cols-3"><div><dt className="text-xs text-slate-400">{t('Ateliers consultés', 'Workshops opened')}</dt><dd className="mt-1 text-2xl text-cyan-200">{visited??'—'} / {CHAPTERS.length}</dd></div><div><dt className="text-xs text-slate-400">{t('Chapitres avec une tentative terminée', 'Chapters with a completed attempt')}</dt><dd className="mt-1 text-2xl text-cyan-200">{attemptedChapters ?? '—'}</dd></div><div><dt className="text-xs text-slate-400">{t('Tentatives terminées dans cette installation', 'Completed attempts in this installation')}</dt><dd className="mt-1 text-2xl text-cyan-200">{runCount ?? '—'}</dd></div></dl>{(progressError||stateError) && <p role="status" className="mt-3 text-xs text-amber-200">{t('La progression n’a pas pu être chargée entièrement.', 'Progress could not be loaded completely.')}</p>}<a className="mt-4 inline-block text-sm text-cyan-300 hover:underline" href="#view=curriculum">{t('Ouvrir le cursus →', 'Open the curriculum →')}</a></section>
    <section className={panel} aria-label="Hugging Face"><h2 className="font-semibold">Hugging Face</h2><p className="mt-2 text-sm text-slate-400">{t('Connecter un compte pour publier les modèles compatibles depuis Outils LLM. Cette connexion est partagée par les personnes ayant accès à cette installation ; les succès restent locaux.', 'Connect an account to publish compatible models from Model Tools. This connection is shared by people with access to this installation; achievements remain local.')}</p>
      {loading ? <p role="status" className="mt-4 text-sm text-slate-400">{t('Chargement de la connexion…', 'Loading connection…')}</p> : connection && <div className="mt-4 rounded-lg bg-slate-950 p-3 text-sm"><p>{connection.connected ? connection.verified ? t('Connexion vérifiée', 'Verified connection') : t('Identifiants disponibles · vérification nécessaire', 'Credentials available · verification required') : t('Aucune connexion', 'No connection')}{connection.username && <> · <span className="font-mono">{connection.username}</span></>}</p>{connection.source && <p className="mt-1 text-xs text-slate-400">{connection.source === 'profile' ? t('Jeton enregistré dans le profil de cette installation.', 'Token saved in this installation’s profile.') : connection.source === 'environment' ? t('Identifiants fournis par la configuration du serveur.', 'Credentials supplied by the server configuration.') : t('Identifiants fournis par le cache Hugging Face du serveur.', 'Credentials supplied by the server’s Hugging Face cache.')}</p>}</div>}
      <form className="mt-4 space-y-3" onSubmit={event => { event.preventDefault(); void act('connect') }}><label className="block text-sm text-slate-300">{t('Jeton d’accès Hugging Face', 'Hugging Face access token')}<input type="password" autoComplete="off" value={token} onChange={event => setToken(event.target.value)} className="mt-2 block w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono" placeholder="hf_…" disabled={working || loading}/></label><p className="text-xs text-slate-400">{t('Le jeton est vérifié puis conservé sur le serveur. Autoriser l’écriture sur le dépôt cible pour publier un modèle.', 'The token is verified then saved on the server. Grant write access to the target repository to publish a model.')} <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer" className="text-cyan-300 hover:underline">{t('Gérer les jetons', 'Manage tokens')} ↗</a></p><div className="flex flex-wrap gap-2"><button className={button} disabled={working || loading || !token.trim()}>{working ? t('Traitement…', 'Working…') : connection?.source === 'profile' ? t('Remplacer la connexion', 'Replace connection') : t('Connecter le compte', 'Connect account')}</button>{connection?.connected && <button type="button" className={button} disabled={working} onClick={() => void act('check')}>{t('Vérifier la connexion', 'Verify connection')}</button>}{connection?.source === 'profile' && <button type="button" className={button} disabled={working} onClick={() => void act('disconnect')}>{t('Retirer la connexion du profil', 'Remove profile connection')}</button>}{error === 'load' && <button type="button" className={button} disabled={working} onClick={() => void act('load')}>{t('Réessayer', 'Retry')}</button>}</div></form>
      {error && error !== 'evidence' && <p role="alert" className="mt-3 text-sm text-rose-200">{failure}</p>}{notice && notice !== 'load' && <p role="status" className="mt-3 text-sm text-cyan-200">{notice === 'disconnect' ? t('Connexion du profil retirée. Les éventuels identifiants du serveur restent gérés dans sa configuration.', 'Profile connection removed. Any server credentials remain managed in its configuration.') : t('Connexion Hugging Face vérifiée.', 'Hugging Face connection verified.')}</p>}
    </section>
    <EducationAchievements locale={locale} initiallyOpen onOpenEvidence={id => { void openEducationEvidence(id).catch(() => setError('evidence')) }}/>
    {error === 'evidence' && <p role="alert" className="text-sm text-rose-200">{t('La tentative associée au succès ne peut pas être ouverte.', 'The attempt associated with this achievement could not be opened.')}</p>}
  </div></main>
}
