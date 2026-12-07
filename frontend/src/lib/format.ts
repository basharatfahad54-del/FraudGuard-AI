import type { PredictionResponse, TransactionFeatures } from '../types/api'

export const FEATURE_ORDER: string[] = [
  'Time',
  ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`),
  'Amount',
]

export const V_FEATURES = FEATURE_ORDER.filter((f) => f.startsWith('V'))

export function emptyTransaction(): TransactionFeatures {
  return Object.fromEntries(FEATURE_ORDER.map((f) => [f, 0])) as TransactionFeatures
}

export function toFeatureRecord(values: Record<string, string | number>): TransactionFeatures {
  const out: TransactionFeatures = {}
  for (const key of FEATURE_ORDER) {
    const raw = values[key]
    const num = typeof raw === 'number' ? raw : Number(raw)
    out[key] = Number.isFinite(num) ? num : 0
  }
  return out
}

export function formatPct(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return value.toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: digits })
}

export function formatMoney(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return value.toLocaleString(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 2 })
}

export function clamp(n: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, n))
}

export function riskTier(probability: number | null | undefined, threshold = 0.5): 'Low' | 'Medium' | 'High' {
  if (probability == null || !Number.isFinite(probability)) return 'Low'
  if (probability >= Math.max(threshold, 0.75) || probability >= 0.8) return 'High'
  if (probability >= Math.min(threshold, 0.35) || probability >= 0.35) return 'Medium'
  return 'Low'
}

export function riskTone(tier: 'Low' | 'Medium' | 'High'): {
  text: string
  bg: string
  border: string
  bar: string
  glow: string
} {
  switch (tier) {
    case 'High':
      return { text: 'text-[#FF2E63]', bg: 'bg-[#FF2E63]/10', border: 'border-[#FF2E63]/30', bar: 'bg-[#FF2E63]', glow: 'shadow-[0_0_24px_rgba(255,46,99,0.28)]' }
    case 'Medium':
      return { text: 'text-[#FFB800]', bg: 'bg-[#FFB800]/10', border: 'border-[#FFB800]/30', bar: 'bg-[#FFB800]', glow: 'shadow-[0_0_24px_rgba(255,184,0,0.20)]' }
    default:
      return { text: 'text-[#10B981]', bg: 'bg-[#10B981]/10', border: 'border-[#10B981]/30', bar: 'bg-[#10B981]', glow: 'shadow-[0_0_24px_rgba(16,185,129,0.20)]' }
  }
}

export function predictionToHistory(
  result: PredictionResponse,
  tx: TransactionFeatures,
  source: 'single' | 'batch',
  scenario?: string,
) {
  const probability = typeof result.probability === 'number' ? result.probability : null
  return {
    id: `${result.request_id}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    timestamp: new Date().toISOString(),
    source,
    scenario,
    amount: Number(tx.Amount ?? 0),
    time: Number(tx.Time ?? 0),
    predicted_class: result.predicted_class,
    label: result.label,
    probability,
    threshold: result.threshold,
    riskTier: riskTier(probability, result.threshold),
    model_name: result.model_name,
    model_version: result.model_version,
  }
}

export function downloadCsv(filename: string, rows: Record<string, unknown>[]) {
  if (rows.length === 0) return
  const headers = Object.keys(rows[0])
  const escape = (value: unknown) => {
    const s = value == null ? '' : String(value)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const csv = [headers.join(','), ...rows.map((r) => headers.map((h) => escape(r[h])).join(','))].join('\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
