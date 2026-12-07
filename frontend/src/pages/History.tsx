import { useMemo, useState } from 'react'
import { Trash2 } from 'lucide-react'
import { Card, EmptyState, InlineNotice, PageIntro, SectionLabel } from '../components/ui'
import { clearHistory, loadHistory } from '../lib/history'
import { formatMoney, formatPct, riskTone } from '../lib/format'
import type { PredictionHistoryItem } from '../types/api'

type Filter = 'all' | 'legit' | 'fraud'

export default function HistoryPage() {
  const [items, setItems] = useState<PredictionHistoryItem[]>(() => loadHistory())
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')

  const filtered = useMemo(() => {
    return items.filter((item) => {
      if (filter === 'legit' && item.predicted_class !== 0) return false
      if (filter === 'fraud' && item.predicted_class !== 1) return false
      if (query.trim()) {
        const q = query.toLowerCase()
        const hay = `${item.label} ${item.scenario ?? ''} ${item.source} ${item.riskTier} ${item.amount}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [items, filter, query])

  const onClear = () => {
    clearHistory()
    setItems([])
  }

  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Session audit log"
        title="Prediction History"
        description="Every single and batch prediction scored in this browser is saved locally for quick review."
        actions={
          <button
            onClick={onClear}
            className="inline-flex items-center gap-2 rounded-xl border border-[#FF2E63]/25 bg-[#FF2E63]/[0.08] px-4 py-2.5 text-sm font-semibold text-[#FF8AA3] hover:bg-[#FF2E63]/[0.14]"
          >
            <Trash2 className="h-4 w-4" />
            Clear History
          </button>
        }
      />

      <InlineNotice tone="info" title="Local-only history">
        History is stored in <code>localStorage</code> on this device. It is not sent to the backend.
      </InlineNotice>

      <Card className="p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <SectionLabel>Filters</SectionLabel>
            <h2 className="mt-2 text-lg font-semibold text-white">Review scored transactions</h2>
          </div>
          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search scenario, amount, risk..."
              className="input-dark sm:w-72"
              aria-label="Search history"
            />
            <select
              value={filter}
              onChange={(e) => setFilter(e.target.value as Filter)}
              className="input-dark sm:w-44"
              aria-label="Filter verdict"
            >
              <option value="all">All verdicts</option>
              <option value="legit">Legitimate</option>
              <option value="fraud">Fraudulent</option>
            </select>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto">
          {filtered.length === 0 ? (
            <EmptyState
              title="No history found"
              description={items.length === 0 ? 'Run a prediction from Fraud Prediction or Batch Scanner to create history.' : 'No entries match the current filters.'}
            />
          ) : (
            <table className="min-w-full text-left text-sm">
              <thead>
                <tr className="border-b border-white/[0.07] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
                  <th className="px-3 py-3 font-semibold">Timestamp</th>
                  <th className="px-3 py-3 font-semibold">Source</th>
                  <th className="px-3 py-3 font-semibold">Scenario</th>
                  <th className="px-3 py-3 font-semibold">Amount</th>
                  <th className="px-3 py-3 font-semibold">Fraud Prob.</th>
                  <th className="px-3 py-3 font-semibold">Risk tier</th>
                  <th className="px-3 py-3 font-semibold">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => {
                  const tone = riskTone(item.riskTier)
                  return (
                    <tr key={item.id} className="border-b border-white/[0.05] text-[#D7E2EE]">
                      <td className="px-3 py-3 text-[#9AA8B8]">{new Date(item.timestamp).toLocaleString()}</td>
                      <td className="px-3 py-3 capitalize">{item.source}</td>
                      <td className="px-3 py-3 text-[#AEBBCC]">{item.scenario ?? '—'}</td>
                      <td className="px-3 py-3 metric-value-tabular">{formatMoney(item.amount)}</td>
                      <td className="px-3 py-3 metric-value-tabular">{formatPct(item.probability, 2)}</td>
                      <td className="px-3 py-3">
                        <span className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-semibold ${tone.text} ${tone.bg} ${tone.border}`}>{item.riskTier}</span>
                      </td>
                      <td className={`px-3 py-3 font-medium ${item.predicted_class === 1 ? 'text-[#FF7A9A]' : 'text-[#7EE7B8]'}`}>
                        {item.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      </Card>
    </div>
  )
}
