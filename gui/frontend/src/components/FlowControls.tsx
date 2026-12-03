import type { CSSProperties } from 'react'
import { ControlButton, Controls, useReactFlow, useStore, useStoreApi } from 'reactflow'
import { Lock, Maximize, Minus, Plus, Unlock } from 'lucide-react'
import { useLocale } from '../context/LocaleContext'

/** Same viewport controls, with labels following the application language. */
export default function FlowControls({ showInteractive = true, style }: { showInteractive?: boolean; style?: CSSProperties }) {
  const { t } = useLocale()
  const flow = useReactFlow()
  const store = useStoreApi()
  const interactive = useStore(state => state.nodesDraggable || state.nodesConnectable || state.elementsSelectable)
  const controls = [
    { title: t('Agrandir', 'zoom in'), icon: <Plus size={14}/>, action: () => { void flow.zoomIn() } },
    { title: t('Réduire', 'zoom out'), icon: <Minus size={14}/>, action: () => { void flow.zoomOut() } },
    { title: t('Cadrer le graphe', 'fit view'), icon: <Maximize size={14}/>, action: () => { void flow.fitView() } },
  ]
  return <Controls showZoom={false} showFitView={false} showInteractive={false} style={style}>{controls.map(control => <ControlButton key={control.title} title={control.title} aria-label={control.title} onClick={control.action}>{control.icon}</ControlButton>)}{showInteractive && <ControlButton title={t('Activer ou verrouiller la modification', 'toggle interactivity')} aria-label={t('Activer ou verrouiller la modification', 'toggle interactivity')} onClick={() => store.setState({ nodesDraggable: !interactive, nodesConnectable: !interactive, elementsSelectable: !interactive })}>{interactive ? <Unlock size={14}/> : <Lock size={14}/>}</ControlButton>}</Controls>
}
