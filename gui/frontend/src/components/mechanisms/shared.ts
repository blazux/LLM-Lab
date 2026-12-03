import type { AssemblyNode } from '../../types'
import catalog from '../../content/modern-bricks.json'

/** Read the same defaults as the brick settings, without changing graph data. */
export function numberParam(node: AssemblyNode, key: string, fallback: number): number {
  const value = node.params?.[key]
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}
export function modernDefault(kind: string, key: string, fallback = 0): number {
  const entry = (catalog as Record<string, { params: Record<string, { default: unknown }> }>)[kind]?.params[key]?.default
  return typeof entry === 'number' ? entry : fallback
}
export function nodeLabel(node: AssemblyNode): string {
  return node.label?.trim() || node.id
}
export const control = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200'
export const smallButton = 'rounded-lg border border-slate-700 px-2 py-1.5 text-xs text-slate-300 hover:border-sky-400 disabled:cursor-not-allowed disabled:opacity-40'
