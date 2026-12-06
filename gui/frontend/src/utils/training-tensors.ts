export type TensorCell = number | null | undefined
export type TensorMatrix = TensorCell[][]
const LIMIT = 64

/** Preserve missing and nonfinite values instead of projecting them to zero. */
export function capturedTensor(value: unknown): TensorMatrix | undefined {
  if (!Array.isArray(value) || !value.length) return undefined
  const rows = Array.isArray(value[0]) ? value.slice(0, LIMIT) : [value]
  return rows.map(row => Array.isArray(row) ? row.slice(0, LIMIT).map(cell =>
    typeof cell === 'number' ? Number.isFinite(cell) ? cell : null : cell === null ? null : undefined) : [])
}

export function sameTensorShape(a?: TensorMatrix, b?: TensorMatrix): boolean {
  return !!a && !!b && a.length === b.length && a.every((row, i) => row.length === b[i].length)
}

export function tensorDifference(current?: TensorMatrix, previous?: TensorMatrix): TensorMatrix | undefined {
  if (!sameTensorShape(current, previous)) return undefined
  return current!.map((row, r) => row.map((value, c) => {
    const before = previous![r][c]
    if (value === undefined || before === undefined) return undefined
    if (value === null || before === null) return null
    const difference = value - before
    return Number.isFinite(difference) ? difference : null
  }))
}

export function tensorPeak(matrix?: TensorMatrix): number | undefined {
  const finite = matrix?.flat().filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
  return finite?.length ? finite.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0) : undefined
}

/** Signed logarithmic contrast, using an explicit fixed reference amplitude. */
export function tensorColor(value: TensorCell, scale: number | undefined): string {
  if (value === undefined || scale === undefined) return '#475569'
  if (value === null || !Number.isFinite(value)) return '#f59e0b'
  const intensity = scale > 0 ? Math.log1p(99 * Math.min(1, Math.abs(value) / scale)) / Math.log(100) : value === 0 ? 0 : 1
  const base = [20, 29, 45]
  const color = value < 0 ? [251, 146, 60] : [34, 211, 238]
  return `rgb(${base.map((component, index) => Math.round(component + (color[index] - component) * intensity)).join(', ')})`
}

export function tensorStats(matrix?: TensorMatrix, scale?: number) {
  let finite = 0, missing = 0, nonfinite = 0, clipped = 0
  for (const row of matrix || []) for (const value of row) {
    if (value === undefined) missing++
    else if (value === null || !Number.isFinite(value)) nonfinite++
    else { finite++; if (scale !== undefined && Math.abs(value) > scale) clipped++ }
  }
  return { finite, missing, nonfinite, clipped }
}
