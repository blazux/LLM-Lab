import type { Locale } from '../content/curriculum'
import type { EducationGraph, EducationRun } from '../services/education'

type Props = { a: EducationRun; b: EducationRun; report?: Record<string, any>; locale: Locale }
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const record = (value: unknown): Record<string, any> => value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, any> : {}

/** Graph identities exclude canvas placement and arbitrary node IDs. */
function construction(graph: EducationGraph | undefined) {
  if (!graph || !Array.isArray(graph.nodes) || !graph.nodes.length || !Array.isArray(graph.edges)) return undefined
  const nodes = graph.nodes
  const byId = new Map(nodes.map(node => [node.id, node]))
  const incoming = new Map(nodes.map(node => [node.id, 0]))
  const outgoing = new Map(nodes.map(node => [node.id, [] as string[]]))
  for (const edge of graph.edges) {
    if (!byId.has(edge.source) || !byId.has(edge.target)) return undefined
    incoming.set(edge.target, incoming.get(edge.target)! + 1)
    outgoing.get(edge.source)!.push(edge.target)
  }
  const ready = nodes.filter(node => incoming.get(node.id) === 0).map(node => node.id)
  const ordered = [] as typeof nodes
  while (ready.length) {
    const node = byId.get(ready.shift()!)!
    ordered.push(node)
    for (const target of outgoing.get(node.id)!) {
      incoming.set(target, incoming.get(target)! - 1)
      if (incoming.get(target) === 0) ready.push(target)
    }
  }
  if (ordered.length !== nodes.length) return undefined
  const indices = new Map(ordered.map((node, index) => [node.id, index]))
  return { nodes: ordered, identity: JSON.stringify({
    nodes: ordered.map(node => ({ kind: node.kind, params: Object.fromEntries(Object.entries(node.params).sort(([aa], [bb]) => aa.localeCompare(bb))) })),
    edges: graph.edges.map(edge => [indices.get(edge.source), indices.get(edge.target)]).sort((aa, bb) => aa[0]! - bb[0]! || aa[1]! - bb[1]!),
  }) }
}

export default function NumericRunComparison({ a, b, report, locale }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const number = (value: unknown) => finite(value) ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 6 }).format(value) : '—'
  const percentage = (value: unknown) => finite(value) ? new Intl.NumberFormat(locale, { style: 'percent', maximumFractionDigits: 2 }).format(value) : '—'
  const value = (item: unknown) => finite(item) ? number(item) : typeof item === 'string' && item !== '' ? item : '—'
  const signed = (item: number) => `${item > 0 ? '+' : ''}${number(item)}`
  const ta = record(a.request?.training), tb = record(b.request?.training)
  const ra = record(a.result), rb = record(b.result)
  const reportMatches = !!report && (report.run_a === undefined || report.run_a === a.id) && (report.run_b === undefined || report.run_b === b.id)
  const evaluationStatus = reportMatches ? report?.checks?.evaluation_fingerprint?.status : undefined
  const dataStatus = evaluationStatus === 'equal' || evaluationStatus === 'different' ? evaluationStatus : reportMatches ? report?.checks?.dataset_fingerprint?.status : undefined
  const comparable = reportMatches && report?.metrics_comparable === true && dataStatus === 'equal'
  const labels: Record<string, string> = {
    optimizer: t('Optimiseur', 'Optimizer'), learning_rate: t('Taux d’apprentissage', 'Learning rate'),
    weight_decay: t('Pénalité des poids', 'Weight decay'), seed: t('Graine aléatoire', 'Random seed'),
    batch_size: t('Taille de batch', 'Batch size'), epochs: t('Époques demandées', 'Requested epochs'),
    device: t('Périphérique', 'Device'), initialization: t('Initialisation', 'Initialization'),
  }
  const changedSettings = Object.keys({ ...ta, ...tb }).filter(key => JSON.stringify(ta[key]) !== JSON.stringify(tb[key]))
  const knownSettings = ['optimizer', 'learning_rate', 'weight_decay', 'seed', 'batch_size', 'epochs', 'device'].every(key =>
    key === 'optimizer' || key === 'device' ? typeof ta[key] === 'string' && !!ta[key] && typeof tb[key] === 'string' && !!tb[key] : finite(ta[key]) && finite(tb[key]))
  const graphA = construction(a.request?.graph), graphB = construction(b.request?.graph)
  const graphStatus = graphA === undefined || graphB === undefined ? 'unknown' : graphA.identity === graphB.identity ? 'equal' : 'different'
  const status = (item: string) => ({ completed: t('terminé', 'completed'), stopped: t('arrêté', 'stopped'),
    running: t('en cours', 'running'), starting: t('démarrage', 'starting'), error: t('erreur', 'error'), interrupted: t('interrompu', 'interrupted') } as Record<string, string>)[item] || item
  const architecture = (run: EducationRun) => {
    const graph = run.request?.graph
    if (!graph || !graph.nodes?.length) return '—'
    return (construction(graph)?.nodes || graph.nodes).map(node => node.kind === 'input' ? `${value(node.params.features)} ${t('entrées', 'inputs')}`
      : node.kind === 'linear' ? `${value(node.params.in_features)} → ${value(node.params.out_features)}`
      : node.kind === 'activation' ? typeof node.params.name === 'string' && node.params.name ? node.params.name.toUpperCase() : t('Activation non renseignée', 'Unspecified activation')
      : node.kind === 'dropout' ? `Dropout p=${value(node.params.p)}` : node.kind).join(' · ')
  }
  const metric = (result: Record<string, any>, split: string, name: string) => record(record(result.evaluation)[split])[name]
  const delta = (split: string, name: string) => {
    const row = reportMatches ? report?.metrics?.[split] : undefined
    const difference = row?.values?.[name]?.delta
    if (!comparable || row?.comparable !== true || !finite(difference) || !finite(metric(ra, split, name)) || !finite(metric(rb, split, name))) return '—'
    return name === 'accuracy' ? `${signed(difference * 100)} ${t('pts', 'pp')}` : signed(difference)
  }
  const settingRows = [
    ...['optimizer', 'learning_rate', 'weight_decay', 'seed', 'batch_size', 'epochs', 'device'].map(key => ({ key, label: labels[key], a: ta[key], b: tb[key] })),
    { key: 'finished_epochs', label: t('Époques terminées', 'Completed epochs'), a: ra.epoch, b: rb.epoch },
    { key: 'updates', label: t('Mises à jour effectuées', 'Applied updates'), a: ra.step, b: rb.step },
  ]
  return <section aria-label={t('Comparaison des entraînements numériques', 'Numeric training comparison')} className="mt-4 min-w-0 rounded-xl border border-slate-700 bg-slate-950/60 p-3">
    <h4 className="font-semibold text-cyan-100">{t('Lire les deux tentatives', 'Read both attempts')}</h4>
    <p role="status" className={`mt-2 text-sm ${comparable ? 'text-cyan-200' : 'text-amber-200'}`}>
      {dataStatus === 'different' ? t('Les données ou leur découpage diffèrent. Les écarts de métriques ne sont pas affichés.', 'Data or their split differ. Metric differences are not displayed.')
        : comparable ? t('Les données et les conditions d’évaluation enregistrées sont compatibles.', 'Recorded data and evaluation conditions are compatible.')
        : dataStatus === 'equal' ? t('Les données enregistrées sont identiques, mais les autres conditions d’évaluation diffèrent ou restent inconnues. Les écarts de métriques ne sont pas affichés.', 'Recorded data match, but other evaluation conditions differ or remain unknown. Metric differences are not displayed.')
        : t('Compatibilité des données inconnue. Les informations enregistrées ne permettent pas de calculer les écarts de métriques.', 'Data compatibility is unknown. Recorded information does not establish metric differences.')}
    </p>
    <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs">
      <caption className="mb-2 text-left text-slate-400">{t('A : tentative sélectionnée · B : tentative comparée', 'A: selected attempt · B: compared attempt')}</caption>
      <thead><tr className="border-b border-slate-700 text-slate-300"><th scope="col" className="p-2">{t('Réglage ou mesure', 'Setting or measurement')}</th><th scope="col" className="p-2">A · <abbr title={a.id}>{a.id.slice(0, 8)}</abbr><span className="mt-1 block font-normal text-slate-400">{status(a.status)}</span></th><th scope="col" className="p-2">B · <abbr title={b.id}>{b.id.slice(0, 8)}</abbr><span className="mt-1 block font-normal text-slate-400">{status(b.status)}</span></th><th scope="col" className="p-2">{t('Écart B − A', 'Difference B − A')}</th></tr></thead>
      <tbody>{settingRows.map(row => <tr key={row.key} className="border-b border-slate-800"><th scope="row" className="p-2 font-normal text-slate-400">{row.label}</th><td className="p-2 font-mono text-slate-200">{value(row.a)}</td><td className="p-2 font-mono text-slate-200">{value(row.b)}</td><td className="p-2 text-slate-500">—</td></tr>)}
        <tr className="border-b border-slate-800"><th scope="row" className="p-2 font-normal text-slate-400">{t('Construction enregistrée', 'Recorded construction')}</th><td className="max-w-72 break-words p-2 text-slate-300">{architecture(a)}</td><td className="max-w-72 break-words p-2 text-slate-300">{architecture(b)}</td><td className="p-2 text-slate-500">—</td></tr>
        {(['train', 'validation'] as const).flatMap(split => ['loss', 'accuracy'].map(name => {
          const label = `${split === 'train' ? t('Entraînement', 'Training') : 'Validation'} · ${name === 'loss' ? t('perte', 'loss') : t('exactitude', 'accuracy')}`
          return <tr key={`${split}-${name}`} className="border-b border-slate-800"><th scope="row" className="p-2 font-normal text-slate-400">{label}</th><td className="p-2 font-mono text-slate-200">{name === 'accuracy' ? percentage(metric(ra, split, name)) : number(metric(ra, split, name))}</td><td className="p-2 font-mono text-slate-200">{name === 'accuracy' ? percentage(metric(rb, split, name)) : number(metric(rb, split, name))}</td><td className="p-2 font-mono text-cyan-200">{delta(split, name)}</td></tr>
        }))}
      </tbody>
    </table></div>
    <p className="mt-3 text-xs text-slate-400">{graphStatus === 'unknown' ? t('Construction : informations manquantes.', 'Construction: information is missing.') : graphStatus === 'equal' ? t('Construction enregistrée identique, hors placement des briques.', 'Recorded construction matches, excluding brick placement.') : t('Les constructions enregistrées diffèrent.', 'Recorded constructions differ.')}</p>
    <p className="mt-2 text-xs text-slate-400">{changedSettings.length ? `${t('Réglages enregistrés différents', 'Different recorded settings')} : ${changedSettings.map(key => labels[key] || key).join(', ')}.` : knownSettings ? t('Les réglages d’entraînement enregistrés sont identiques.', 'Recorded training settings match.') : t('Certains réglages ne sont pas renseignés ; leur égalité ne peut pas être établie.', 'Some settings are missing; their equality cannot be established.')}</p>
    <p className="mt-2 text-xs text-slate-500">{t('— indique une valeur absente, un écart non applicable ou des conditions non comparables. Les écarts d’exactitude sont en points de pourcentage. Si plusieurs réglages changent, l’écart observé ne peut pas être attribué à un seul réglage.', '— indicates a missing value, an inapplicable difference or incompatible conditions. Accuracy differences are in percentage points. When several settings change, an observed difference cannot be attributed to one setting alone.')}</p>
  </section>
}
