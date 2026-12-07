import { useMemo, useState } from 'react'
import { Download, FileUp, Filter, Loader2, X } from 'lucide-react'
import { api, ApiError } from '../services/api'
import type { PredictionResponse, TransactionFeatures } from '../types/api'
import { Card, EmptyState, InlineNotice, MetricCard, PageIntro, SectionLabel } from '../components/ui'
import { DEMO_BATCH } from '../lib/presets'
import { addHistoryItems } from '../lib/history'
import { FEATURE_ORDER, downloadCsv, formatMoney, formatPct, predictionToHistory, riskTier, riskTone } from '../lib/format'

interface BatchRow {
  index: number
  input: TransactionFeatures
  result: PredictionResponse
}

function parseCsv(text: string): TransactionFeatures[] {
  const lines = text
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((l) => l.trim().length > 0)
  if (lines.length < 2) throw new Error('CSV must include a header row and at least one data row.')

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''))
  const missing = FEATURE_ORDER.filter((f) => !headers.includes(f))
  if (missing.length > 0) {
    throw new Error(`Missing required columns: ${missing.slice(0, 6).join(', ')}${missing.length > 6 ? '...' : ''}`)
  }

  const rows: TransactionFeatures[] = []
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map((c) => c.trim().replace(/^"|"$/g, ''))
    if (cols.every((c) => c === '')) continue
    const record: Record<string, number> = {}
    for (const feature of FEATURE_ORDER) {
      const idx = headers.indexOf(feature)
      const raw = cols[idx] ?? ''
      const num = Number(raw)
      if (!Number.isFinite(num)) {
        throw new Error(`Invalid numeric value for ${feature} on row ${i + 1}.`)
      }
      if ((feature === 'Time' || feature === 'Amount') && num < 0) {
        throw new Error(`${feature} must be >= 0 on row ${i + 1}.`)
      }
      record[feature] = num
    }
    rows.push(record as TransactionFeatures)
  }
  if (rows.length === 0) throw new Error('No valid data rows found in CSV.')
  if (rows.length > 100) throw new Error('Batch limit is 100 transactions per request.')
  return rows
}

export default function BatchScanner() {
  const [rows, setRows] = useState<BatchRow[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fileName, setFileName] = useState<string | null>(null)
  const [showFraudOnly, setShowFraudOnly] = useState(false)
  const [selected, setSelected] = useState<BatchRow | null>(null)

  const runBatch = async (transactions: TransactionFeatures[], label: string) => {
    setLoading(true)
    setError(null)
    setSelected(null)
    try {
      const res = await api.predictBatch(transactions)
      const next: BatchRow[] = res.predictions.map((result, index) => ({
        index: index + 1,
        input: transactions[index],
        result,
      }))
      setRows(next)
      setFileName(label)
      addHistoryItems(next.map((r) => predictionToHistory(r.result, r.input, 'batch', label)))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Batch scoring failed.')
      setRows([])
    } finally {
      setLoading(false)
    }
  }

  const onUpload = async (file: File | null) => {
    if (!file) return
    try {
      const text = await file.text()
      const transactions = parseCsv(text)
      await runBatch(transactions, file.name)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not parse CSV file.')
      setRows([])
    }
  }

  const filtered = useMemo(() => (showFraudOnly ? rows.filter((r) => r.result.predicted_class === 1) : rows), [rows, showFraudOnly])
  const total = rows.length
  const fraudCount = rows.filter((r) => r.result.predicted_class === 1).length
  const legitCount = total - fraudCount
  const highestRisk = rows.reduce<number>((max, r) => Math.max(max, r.result.probability ?? 0), 0)

  const exportResults = () => {
    downloadCsv(
      'fraudguard-batch-results.csv',
      rows.map((r) => ({
        row: r.index,
        Time: r.input.Time,
        Amount: r.input.Amount,
        predicted_class: r.result.predicted_class,
        label: r.result.label,
        fraud_probability: r.result.probability ?? '',
        risk_tier: riskTier(r.result.probability, r.result.threshold),
        threshold: r.result.threshold,
        model_name: r.result.model_name,
        model_version: r.result.model_version,
      })),
    )
  }

  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Multi-transaction scoring"
        title="Batch Scanner"
        description="Upload a CSV of transactions (same schema as the API) or run the built-in demo batch for instant validation."
      />

      <Card className="p-6">
        <div className="flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
          <div className="flex-1">
            <SectionLabel>CSV upload</SectionLabel>
            <h2 className="mt-2 text-lg font-semibold text-white">Score a transaction file</h2>
            <p className="mt-1 text-sm text-[#8B98A8]">Required columns: <span className="text-[#D7E2EE]">Time, V1–V28, Amount</span>. Max 100 rows per request.</p>
            <label className="mt-4 flex cursor-pointer items-center gap-4 rounded-2xl border border-dashed border-white/12 bg-white/[0.02] px-5 py-5 transition-all duration-300 hover:border-[#00F5D4]/25 hover:bg-[#00F5D4]/[0.03]">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#00F5D4]/10 text-[#00F5D4]">
                <FileUp className="h-5 w-5" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="text-sm font-medium text-white">Drag and drop a CSV here, or click to browse</div>
                <div className="mt-1 text-xs text-[#7F8C9D]">{fileName ? `Last run: ${fileName}` : 'No file selected yet.'}</div>
              </div>
              <input
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => void onUpload(e.target.files?.[0] ?? null)}
              />
            </label>
          </div>

          <div className="flex flex-col gap-3 xl:w-[320px]">
            <button
              onClick={() => void runBatch(DEMO_BATCH, '1-Click Demo Batch (12 Transactions)')}
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#00F5D4] px-5 py-3.5 text-sm font-semibold text-[#081018] shadow-[0_0_24px_rgba(0,245,212,0.22)] transition-all duration-300 hover:bg-[#2CFFE3] disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ZapIcon />}
              Run 1-Click Demo Batch (12 Transactions)
            </button>
            <p className="text-xs leading-5 text-[#7F8C9D]">The demo batch uses anonymized/synthetic vectors only. No real cardholder data.</p>
          </div>
        </div>

        {error && <div className="mt-4"><InlineNotice tone="danger" title="Batch error">{error}</InlineNotice></div>}
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Total Transactions" value={total} sub={fileName ?? 'No batch scored yet'} />
        <MetricCard label="Legitimate" value={legitCount} sub="Predicted class 0" tone="emerald" />
        <MetricCard label="Flagged Fraud" value={fraudCount} sub="Predicted class 1" tone="crimson" />
        <MetricCard label="Highest Risk Score" value={formatPct(highestRisk, 2)} sub="Maximum fraud probability" tone="amber" />
      </div>

      <Card className="p-6">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <SectionLabel>Results</SectionLabel>
            <h2 className="mt-2 text-lg font-semibold text-white">Scored transactions</h2>
            <p className="mt-1 text-sm text-[#8B98A8]">Click a row to inspect the full feature vector.</p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-sm text-[#D7E2EE]">
              <Filter className="h-4 w-4 text-[#8B98A8]" />
              <input type="checkbox" checked={showFraudOnly} onChange={(e) => setShowFraudOnly(e.target.checked)} className="accent-[#00F5D4]" />
              Show Flagged Fraud Only
            </label>
            <button
              onClick={exportResults}
              disabled={rows.length === 0}
              className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-4 py-2.5 text-sm font-semibold text-white hover:bg-white/[0.07] disabled:opacity-50"
            >
              <Download className="h-4 w-4" />
              Download Results CSV
            </button>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto">
          {rows.length === 0 ? (
            <EmptyState
              title="No batch results yet"
              description="Run the 1-click demo batch or upload a CSV with the model's required features."
            />
          ) : (
            <table className="min-w-full text-left text-sm">
              <thead>
                <tr className="border-b border-white/[0.07] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
                  <th className="px-3 py-3 font-semibold">#</th>
                  <th className="px-3 py-3 font-semibold">Amount</th>
                  <th className="px-3 py-3 font-semibold">Time</th>
                  <th className="px-3 py-3 font-semibold">Fraud probability</th>
                  <th className="px-3 py-3 font-semibold">Risk</th>
                  <th className="px-3 py-3 font-semibold">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((row) => {
                  const probability = row.result.probability ?? 0
                  const tier = riskTier(row.result.probability, row.result.threshold)
                  const tone = riskTone(tier)
                  return (
                    <tr
                      key={row.index}
                      className="cursor-pointer border-b border-white/[0.05] text-[#D7E2EE] hover:bg-white/[0.02]"
                      onClick={() => setSelected(row)}
                    >
                      <td className="px-3 py-3 text-[#8B98A8]">{row.index}</td>
                      <td className="px-3 py-3 metric-value-tabular">{formatMoney(row.input.Amount)}</td>
                      <td className="px-3 py-3 metric-value-tabular">{row.input.Time}</td>
                      <td className="px-3 py-3">
                        <div className="min-w-[180px]">
                          <div className="mb-1 flex items-center justify-between text-xs">
                            <span className="metric-value-tabular">{formatPct(row.result.probability, 2)}</span>
                          </div>
                          <div className="h-2 rounded-full bg-white/[0.06]">
                            <div className={`h-2 rounded-full ${tone.bar}`} style={{ width: `${Math.min(100, probability * 100)}%` }} />
                          </div>
                        </div>
                      </td>
                      <td className="px-3 py-3">
                        <span className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-semibold ${tone.text} ${tone.bg} ${tone.border}`}>{tier}</span>
                      </td>
                      <td className={`px-3 py-3 font-medium ${row.result.predicted_class === 1 ? 'text-[#FF7A9A]' : 'text-[#7EE7B8]'}`}>
                        {row.result.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      </Card>

      {/* Details drawer/modal */}
      {selected && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/45 backdrop-blur-[2px]" role="dialog" aria-modal="true">
          <div className="h-full w-full max-w-2xl overflow-y-auto border-l border-white/[0.08] bg-[#0E1420] p-6 shadow-2xl">
            <div className="flex items-start justify-between gap-4">
              <div>
                <SectionLabel>Transaction details</SectionLabel>
                <h3 className="mt-2 text-xl font-semibold text-white">Batch row #{selected.index}</h3>
                <p className="mt-1 text-sm text-[#8B98A8]">Full anonymized feature vector and prediction output.</p>
              </div>
              <button onClick={() => setSelected(null)} className="rounded-lg border border-white/10 p-2 text-[#9AA8B8] hover:text-white" aria-label="Close details">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-6 grid gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
                <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Verdict</div>
                <div className={`mt-2 text-base font-semibold ${selected.result.predicted_class === 1 ? 'text-[#FF7A9A]' : 'text-[#7EE7B8]'}`}>{selected.result.label}</div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
                <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Probability</div>
                <div className="mt-2 text-base font-semibold text-white metric-value-tabular">{formatPct(selected.result.probability, 2)}</div>
              </div>
              <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
                <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Amount</div>
                <div className="mt-2 text-base font-semibold text-white metric-value-tabular">{formatMoney(selected.input.Amount)}</div>
              </div>
            </div>

            <div className="mt-6 rounded-2xl border border-white/[0.07] bg-[#0A101A] p-4">
              <div className="mb-3 text-sm font-semibold text-white">Feature vector (V1–V28 + Time/Amount)</div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {FEATURE_ORDER.map((key) => (
                  <div key={key} className="flex items-center justify-between rounded-lg border border-white/[0.05] bg-white/[0.02] px-3 py-2 text-xs">
                    <span className="text-[#8B98A8]">{key}</span>
                    <span className="metric-value-tabular text-[#E7EEF6]">{Number(selected.input[key]).toLocaleString(undefined, { maximumFractionDigits: 6 })}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function ZapIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z" />
    </svg>
  )
}
