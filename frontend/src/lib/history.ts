import type { PredictionHistoryItem } from '../types/api'

const KEY = 'fraudguard_prediction_history_v1'
const MAX_ITEMS = 200

export function loadHistory(): PredictionHistoryItem[] {
  if (typeof window === 'undefined') return []
  try {
    const raw = window.localStorage.getItem(KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    return parsed.filter(isHistoryItem).slice(0, MAX_ITEMS)
  } catch {
    return []
  }
}

export function saveHistory(items: PredictionHistoryItem[]) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(KEY, JSON.stringify(items.slice(0, MAX_ITEMS)))
}

export function addHistoryItems(newItems: PredictionHistoryItem[]): PredictionHistoryItem[] {
  const current = loadHistory()
  const next = [...newItems, ...current].slice(0, MAX_ITEMS)
  saveHistory(next)
  return next
}

export function clearHistory() {
  if (typeof window === 'undefined') return
  window.localStorage.removeItem(KEY)
}

function isHistoryItem(value: unknown): value is PredictionHistoryItem {
  if (!value || typeof value !== 'object') return false
  const v = value as Record<string, unknown>
  return typeof v.id === 'string' && typeof v.timestamp === 'string' && (v.predicted_class === 0 || v.predicted_class === 1)
}
