import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, BarChart3, ShieldCheck, Siren } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import type { EvaluationMetrics, FeatureImportanceResponse, ModelInfo } from '../types/api'
import { Card, InlineNotice, MetricCard, PageIntro, Spinner } from '../components/ui'
import { loadHistory } from '../lib/history'
import { formatNumber, formatPct, riskTone } from '../lib/format'

type MetricRow = { model?: string; [k: string]: unknown }

function pickModelMetric(metrics: EvaluationMetrics | null, modelName: string | null | undefined): MetricRow | null {
  const candidates = (metrics?.validation ?? metrics?.test ?? []) as MetricRow[]
  if (!Array.isArray(candidates) || candidates.length === 0) return null
  const wanted = (modelName ?? metrics?.best_model ?? '').toLowerCase()
  return candidates.find((m) => String(m.model ?? '').toLowerCase() === wanted) ?? candidates[0] ?? null
}

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export default function Dashboard() {
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null)
  const [importance, setImportance] = useState<FeatureImportanceResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let mounted = true
    Promise.allSettled([api.metrics(), api.modelInfo(), api.featureImportance()]).then(([m, mi, fi]) => {
      if (!mounted) return
      if (m.status === 'fulfilled') setMetrics(m.value)
      else setError('Could not load saved metrics from the backend. Showing available local session data.')
      if (mi.status === 'fulfilled') setModelInfo(mi.value)
      if (fi.status === 'fulfilled') setImportance(fi.value)
      setLoading(false)
    })
    return () => {
      mounted = false
    }
  }, [])

  const history = useMemo(() => loadHistory(), [])
  const modelMetric = pickModelMetric(metrics, modelInfo?.model_name)
  const rocAuc = num(modelMetric?.roc_auc)
  const prAuc = num(modelMetric?.pr_auc)
  const threshold = modelInfo?.threshold ?? 0.5
  const sessionsScans = history.length

  const riskDist = useMemo(() => {
    const counts = { Low: 0, Medium: 0, High: 0 }
    for (const item of history) counts[item.riskTier]++
    return [
      { name: 'Low', value: counts.Low, color: '#10B981' },
      { name: 'Medium', value: counts.Medium, color: '#FFB800' },
      { name: 'High', value: counts.High, color: '#FF2E63' },
    ]
  }, [history])
  const hasRiskData = riskDist.some((d) => d.value > 0)

  const featureData = (importance?.features ?? [])
    .slice(0, 8)
    .map((f) => ({ name: f.feature, importance: Number(f.importance) }))
    .reverse()

  const recent = history.slice(0, 5)

  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Executive command center"
        title="Dashboard"
        description="Live model status, saved evaluation evidence, and recent scoring activity in one workspace."
        actions={
          <Link
            to="/predict"
            className="inline-flex items-center gap-2 rounded-xl border border-[#00F5D4]/25 bg-[#00F5D4]/[0.06] px-4 py-2.5 text-sm font-semibold text-[#00F5D4] hover:bg-[#00F5D4]/[0.12]"
          >
            Run prediction <ArrowRight className="h-4 w-4" />
          </Link>
        }
      />

      {error && <InlineNotice tone="warn" title="Metrics fallback">{error}</InlineNotice>}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Model ROC-AUC"
          value={rocAuc != null ? rocAuc.toFixed(4) : <span className="text-[#7F8C9D]">Not available</span>}
          sub={modelMetric?.model ? `Saved validation metric · ${String(modelMetric.model)}` : 'From /api/metrics'}
          tone="cyan"
        />
        <MetricCard
          label="PR-AUC Score"
          value={prAuc != null ? prAuc.toFixed(4) : <span className="text-[#7F8C9D]">Not available</span>}
          sub="Precision-recall area under curve"
          tone="emerald"
        />
        <MetricCard
          label="Active Decision Threshold"
          value={threshold.toFixed(2)}
          sub={modelInfo?.model_version ? `Model v${modelInfo.model_version}` : 'Configured model threshold'}
          tone="amber"
        />
        <MetricCard
          label="Session Scans Run"
          value={sessionsScans}
          sub="Stored locally in this browser"
          tone="default"
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card className="p-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#7F8C9D]">Risk distribution & calibration</div>
              <h2 className="mt-2 text-lg font-semibold text-white">Session risk mix</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">Based on predictions made in this browser session history.</p>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-2 text-[#00F5D4]">
              <ShieldCheck className="h-5 w-5" />
            </div>
          </div>

          <div className="mt-6 grid gap-6 lg:grid-cols-[220px_1fr] lg:items-center">
            <div className="h-[220px]">
              {hasRiskData ? (
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={riskDist} dataKey="value" nameKey="name" innerRadius={58} outerRadius={88} paddingAngle={3} stroke="none">
                      {riskDist.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{ background: '#0E1420', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, color: '#F3F7FB' }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <div className="flex h-full items-center justify-center rounded-2xl border border-dashed border-white/10 bg-white/[0.02] text-sm text-[#7F8C9D]">
                  No scans yet
                </div>
              )}
            </div>
            <div className="space-y-4">
              {riskDist.map((item) => {
                const total = riskDist.reduce((s, d) => s + d.value, 0) || 1
                const pct = (item.value / total) * 100
                return (
                  <div key={item.name}>
                    <div className="mb-2 flex items-center justify-between text-sm">
                      <div className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.color }} />
                        <span className="text-[#D7E2EE]">{item.name} risk</span>
                      </div>
                      <span className="metric-value-tabular text-[#8B98A8]">{item.value} ({pct.toFixed(0)}%)</span>
                    </div>
                    <div className="h-2 rounded-full bg-white/[0.05]">
                      <div className="h-2 rounded-full transition-all duration-500" style={{ width: `${pct}%`, backgroundColor: item.color }} />
                    </div>
                  </div>
                )
              })}
              <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] px-4 py-3 text-xs leading-5 text-[#8B98A8]">
                Threshold marker: <span className="font-semibold text-[#00F5D4]">{threshold.toFixed(2)}</span>. Scores at or above threshold are classified as potentially fraudulent by the saved model.
              </div>
            </div>
          </div>
        </Card>

        <Card className="p-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#7F8C9D]">Top influential PCA features</div>
              <h2 className="mt-2 text-lg font-semibold text-white">Model risk drivers</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">Global importance from the saved Random Forest pipeline.</p>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] p-2 text-[#FFB800]">
              <BarChart3 className="h-5 w-5" />
            </div>
          </div>

          <div className="mt-6 h-[300px]">
            {loading ? (
              <div className="flex h-full items-center justify-center"><Spinner label="Loading feature importance..." /></div>
            ) : featureData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={featureData} layout="vertical" margin={{ left: 8, right: 16, top: 0, bottom: 0 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.05)" horizontal={false} />
                  <XAxis type="number" tick={{ fill: '#7F8C9D', fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="name" tick={{ fill: '#D7E2EE', fontSize: 12 }} axisLine={false} tickLine={false} width={42} />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    contentStyle={{ background: '#0E1420', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, color: '#F3F7FB' }}
                    formatter={(value) => [Number(value ?? 0).toFixed(5), 'Importance']}
                  />
                  <Bar dataKey="importance" radius={[0, 8, 8, 0]} fill="#00F5D4">
                    {featureData.map((_, index) => (
                      <Cell key={index} fill={index >= featureData.length - 2 ? '#00F5D4' : '#1FD7BE'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center rounded-2xl border border-dashed border-white/10 bg-white/[0.02] px-6 text-center text-sm text-[#7F8C9D]">
                Feature importance is unavailable from the backend. Start the API to load model artifact details.
              </div>
            )}
          </div>
        </Card>
      </div>

      <Card className="p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#7F8C9D]">Recent activity</div>
            <h2 className="mt-2 text-lg font-semibold text-white">Latest scored transactions</h2>
            <p className="mt-1 text-sm text-[#8B98A8]">Most recent local predictions from single or batch scoring.</p>
          </div>
          <Link to="/history" className="inline-flex items-center gap-2 text-sm font-medium text-[#00F5D4] hover:underline">
            View all history <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead>
              <tr className="border-b border-white/[0.07] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
                <th className="px-3 py-3 font-semibold">Time</th>
                <th className="px-3 py-3 font-semibold">Source</th>
                <th className="px-3 py-3 font-semibold">Amount</th>
                <th className="px-3 py-3 font-semibold">Fraud Prob.</th>
                <th className="px-3 py-3 font-semibold">Risk</th>
                <th className="px-3 py-3 font-semibold">Verdict</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-3 py-10 text-center text-sm text-[#7F8C9D]">
                    No predictions yet. Run a <Link to="/predict" className="text-[#00F5D4] hover:underline">1-click prediction</Link> to populate activity.
                  </td>
                </tr>
              ) : (
                recent.map((item) => {
                  const tone = riskTone(item.riskTier)
                  return (
                    <tr key={item.id} className="border-b border-white/[0.05] text-[#D7E2EE]">
                      <td className="px-3 py-3 text-[#9AA8B8]">{new Date(item.timestamp).toLocaleString()}</td>
                      <td className="px-3 py-3 capitalize">{item.source}{item.scenario ? ` · ${item.scenario}` : ''}</td>
                      <td className="px-3 py-3 metric-value-tabular">{formatNumber(item.amount, 2)}</td>
                      <td className="px-3 py-3 metric-value-tabular">{formatPct(item.probability)}</td>
                      <td className="px-3 py-3">
                        <span className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-semibold ${tone.text} ${tone.bg} ${tone.border}`}>
                          {item.riskTier}
                        </span>
                      </td>
                      <td className="px-3 py-3">
                        <span className={item.predicted_class === 1 ? 'text-[#FF7A9A]' : 'text-[#7EE7B8]'}>
                          {item.predicted_class === 1 ? 'Fraudulent' : 'Legitimate'}
                        </span>
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-3">
        <Card className="p-5">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-[#10B981]/10 p-2 text-[#10B981]"><ShieldCheck className="h-5 w-5" /></div>
            <div>
              <div className="text-sm font-semibold text-white">Saved pipeline</div>
              <div className="text-xs text-[#8B98A8]">Uses the project's trained artifact via FastAPI.</div>
            </div>
          </div>
        </Card>
        <Card className="p-5">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-[#FFB800]/10 p-2 text-[#FFB800]"><BarChart3 className="h-5 w-5" /></div>
            <div>
              <div className="text-sm font-semibold text-white">Evidence-based</div>
              <div className="text-xs text-[#8B98A8]">Metrics and charts come from saved evaluation outputs.</div>
            </div>
          </div>
        </Card>
        <Card className="p-5">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-[#FF2E63]/10 p-2 text-[#FF2E63]"><Siren className="h-5 w-5" /></div>
            <div>
              <div className="text-sm font-semibold text-white">Risk-first UI</div>
              <div className="text-xs text-[#8B98A8]">Designed for clear fraud/legitimate decision support.</div>
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}
