import { useEffect, useMemo, useState } from 'react'
import { BarChart3, Image as ImageIcon, Table2 } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import type { EvaluationMetrics, FeatureImportanceResponse, ModelMetrics } from '../types/api'
import { Card, EmptyState, InlineNotice, PageIntro, SectionLabel, Spinner } from '../components/ui'
import { formatNumber } from '../lib/format'

type TabKey = 'metrics' | 'figures' | 'features'

const TABS: { key: TabKey; label: string; icon: typeof Table2 }[] = [
  { key: 'metrics', label: 'Validation & Test Metrics', icon: Table2 },
  { key: 'figures', label: 'Saved Evaluation Figures', icon: ImageIcon },
  { key: 'features', label: 'Feature Selection', icon: BarChart3 },
]

const FIGURES = [
  { src: '/reports/figures/08_model_test_comparison.png', title: 'Model Test Comparison', caption: 'Precision/recall/F1 comparison on the untouched test split.' },
  { src: '/reports/figures/09_baseline_vs_tuned.png', title: 'Baseline vs Tuned', caption: 'Effect of tuning against baseline cross-validation.' },
  { src: '/reports/figures/01_class_counts.png', title: 'Class Counts', caption: 'Severe class imbalance in the source dataset.' },
  { src: '/reports/figures/02_class_percentage.png', title: 'Class Percentage', caption: 'Fraud vs legitimate percentage distribution.' },
  { src: '/reports/figures/03_amount_distribution.png', title: 'Amount Distribution', caption: 'Transaction amount distribution by class.' },
  { src: '/reports/figures/06_correlation_heatmap.png', title: 'Correlation Heatmap', caption: 'Feature correlation structure (anonymized PCA components).' },
  { src: '/reports/figures/cm_random_forest.png', title: 'Confusion Matrix — Random Forest', caption: 'Saved Random Forest confusion matrix artifact.' },
  { src: '/reports/figures/cm_xgboost.png', title: 'Confusion Matrix — XGBoost', caption: 'Saved XGBoost confusion matrix artifact.' },
  { src: '/reports/figures/cm_logistic_regression.png', title: 'Confusion Matrix — Logistic Regression', caption: 'Saved Logistic Regression confusion matrix artifact.' },
]

function n(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}
function fmt(v: unknown, digits = 4): string {
  const num = n(v)
  return num == null ? '—' : num.toFixed(digits)
}

function MetricTable({ title, rows }: { title: string; rows: ModelMetrics[] }) {
  return (
    <div>
      <div className="mb-3 flex items-center justify-between gap-3">
        <h3 className="text-base font-semibold text-white">{title}</h3>
        <span className="text-xs text-[#7F8C9D]">{rows.length} model(s)</span>
      </div>
      <div className="overflow-x-auto rounded-xl border border-white/[0.07]">
        <table className="min-w-full text-left text-sm">
          <thead className="bg-white/[0.03] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
            <tr>
              {['Model', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC', 'Accuracy'].map((h) => (
                <th key={h} className="px-3 py-3 font-semibold">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr><td className="px-3 py-8 text-center text-[#7F8C9D]" colSpan={7}>No rows available.</td></tr>
            ) : rows.map((row) => (
              <tr key={String(row.model)} className="border-t border-white/[0.05] text-[#D7E2EE]">
                <td className="px-3 py-3 font-medium text-white">{String(row.model)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.precision)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.recall)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.f1)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.roc_auc)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.pr_auc)}</td>
                <td className="px-3 py-3 metric-value-tabular">{fmt(row.accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function Analytics() {
  const [tab, setTab] = useState<TabKey>('metrics')
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null)
  const [importance, setImportance] = useState<FeatureImportanceResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [zoom, setZoom] = useState<{ src: string; title: string } | null>(null)

  useEffect(() => {
    let mounted = true
    Promise.allSettled([api.metrics(), api.featureImportance()]).then(([m, fi]) => {
      if (!mounted) return
      if (m.status === 'fulfilled') setMetrics(m.value)
      else setError('Could not load saved metrics from /api/metrics. Start the backend API to view live analytics.')
      if (fi.status === 'fulfilled') setImportance(fi.value)
      setLoading(false)
    })
    return () => { mounted = false }
  }, [])

  const validation = (metrics?.validation ?? []) as ModelMetrics[]
  const test = (metrics?.test ?? []) as ModelMetrics[]
  const chartData = (test.length > 0 ? test : validation).map((row) => ({
    model: String(row.model ?? 'Model').replace(' (LinearSVC)', ''),
    precision: n(row.precision) ?? 0,
    recall: n(row.recall) ?? 0,
    f1: n(row.f1) ?? 0,
    roc_auc: n(row.roc_auc) ?? 0,
    pr_auc: n(row.pr_auc) ?? 0,
  }))

  const thresholdRows = useMemo(() => {
    const raw = (metrics?.threshold_analysis_validation_only ?? []) as Array<Record<string, unknown>>
    return Array.isArray(raw) ? raw : []
  }, [metrics])

  const featureRows = (importance?.features ?? []).slice(0, 20)

  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Model evidence"
        title="Analytics"
        description="Validation/test metrics, threshold sensitivity, and saved evaluation artifacts from the FraudGuard project."
      />

      {error && <InlineNotice tone="warn" title="Analytics data unavailable">{error}</InlineNotice>}

      <Card className="p-2">
        <div className="flex flex-wrap gap-2">
          {TABS.map((t) => {
            const Icon = t.icon
            const active = tab === t.key
            return (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition-all duration-300 ${
                  active ? 'bg-[#00F5D4]/[0.1] text-[#00F5D4] border border-[#00F5D4]/20' : 'text-[#9AA8B8] hover:bg-white/[0.04] hover:text-white border border-transparent'
                }`}
              >
                <Icon className="h-4 w-4" />
                {t.label}
              </button>
            )
          })}
        </div>
      </Card>

      {loading ? (
        <Card className="p-8"><Spinner label="Loading analytics..." /></Card>
      ) : (
        <>
          {tab === 'metrics' && (
            <div className="space-y-6">
              <Card className="p-6">
                <SectionLabel>Model performance</SectionLabel>
                <h2 className="mt-2 text-lg font-semibold text-white">Score comparison</h2>
                <p className="mt-1 text-sm text-[#8B98A8]">Comparing saved model metrics across precision, recall, F1, ROC-AUC, and PR-AUC.</p>
                <div className="mt-6 h-[340px]">
                  {chartData.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData} margin={{ top: 5, right: 10, left: 0, bottom: 20 }}>
                        <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                        <XAxis dataKey="model" tick={{ fill: '#9AA8B8', fontSize: 11 }} axisLine={false} tickLine={false} interval={0} angle={-12} textAnchor="end" height={55} />
                        <YAxis tick={{ fill: '#7F8C9D', fontSize: 12 }} axisLine={false} tickLine={false} domain={[0, 1]} />
                        <Tooltip contentStyle={{ background: '#0E1420', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, color: '#F3F7FB' }} />
                        <Legend wrapperStyle={{ color: '#C8D3DE' }} />
                        <Bar dataKey="precision" fill="#00F5D4" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="recall" fill="#10B981" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="f1" fill="#FFB800" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="pr_auc" fill="#FF2E63" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <EmptyState title="No metrics chart data" description="Saved validation/test metrics were not available from the backend." />
                  )}
                </div>
              </Card>

              <Card className="p-6 space-y-8">
                <MetricTable title="Validation metrics" rows={validation} />
                <MetricTable title="Test metrics" rows={test} />
              </Card>

              <Card className="p-6">
                <SectionLabel>Threshold sensitivity</SectionLabel>
                <h2 className="mt-2 text-lg font-semibold text-white">Validation threshold analysis</h2>
                <p className="mt-1 text-sm text-[#8B98A8]">How precision/recall trade off across decision thresholds (validation only).</p>
                <div className="mt-5 overflow-x-auto rounded-xl border border-white/[0.07]">
                  <table className="min-w-full text-left text-sm">
                    <thead className="bg-white/[0.03] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
                      <tr>
                        {['Threshold', 'Precision', 'Recall', 'F1', 'Flagged', 'TP', 'FP', 'FN'].map((h) => (
                          <th key={h} className="px-3 py-3 font-semibold">{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {thresholdRows.length === 0 ? (
                        <tr><td className="px-3 py-8 text-center text-[#7F8C9D]" colSpan={8}>No threshold analysis rows available.</td></tr>
                      ) : thresholdRows.map((row, i) => (
                        <tr key={i} className="border-t border-white/[0.05] text-[#D7E2EE]">
                          <td className="px-3 py-3 metric-value-tabular text-[#00F5D4]">{fmt(row.threshold, 2)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{fmt(row.precision)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{fmt(row.recall)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{fmt(row.f1)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{formatNumber(n(row.flagged_count), 0)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{formatNumber(n(row.tp), 0)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{formatNumber(n(row.fp), 0)}</td>
                          <td className="px-3 py-3 metric-value-tabular">{formatNumber(n(row.fn), 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </div>
          )}

          {tab === 'figures' && (
            <Card className="p-6">
              <SectionLabel>Saved evaluation figures</SectionLabel>
              <h2 className="mt-2 text-lg font-semibold text-white">Project evidence gallery</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">Saved charts from <code className="text-[#D7E2EE]">reports/figures/</code>. Click any figure to zoom.</p>
              <div className="mt-6 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {FIGURES.map((fig) => (
                  <button
                    key={fig.src}
                    onClick={() => setZoom({ src: fig.src, title: fig.title })}
                    className="group overflow-hidden rounded-2xl border border-white/[0.07] bg-[#0A101A] text-left transition-all duration-300 hover:border-[#00F5D4]/20"
                  >
                    <div className="aspect-[4/3] overflow-hidden bg-[#060A11] p-3">
                      <img src={fig.src} alt={fig.title} className="h-full w-full rounded-lg object-contain transition-transform duration-300 group-hover:scale-[1.02]" loading="lazy" />
                    </div>
                    <div className="p-4">
                      <div className="text-sm font-semibold text-white">{fig.title}</div>
                      <div className="mt-1 text-xs leading-5 text-[#8B98A8]">{fig.caption}</div>
                    </div>
                  </button>
                ))}
              </div>
            </Card>
          )}

          {tab === 'features' && (
            <Card className="p-6">
              <SectionLabel>Feature selection / importance</SectionLabel>
              <h2 className="mt-2 text-lg font-semibold text-white">Top predictive signals</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">Global feature importance from the saved model pipeline (Random Forest).</p>
              {featureRows.length === 0 ? (
                <div className="mt-6"><EmptyState title="Feature importance unavailable" description="The backend did not return feature importance. Ensure the model is loaded." /></div>
              ) : (
                <div className="mt-6 overflow-x-auto rounded-xl border border-white/[0.07]">
                  <table className="min-w-full text-left text-sm">
                    <thead className="bg-white/[0.03] text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">
                      <tr>
                        <th className="px-3 py-3 font-semibold">Rank</th>
                        <th className="px-3 py-3 font-semibold">Feature</th>
                        <th className="px-3 py-3 font-semibold">Importance</th>
                        <th className="px-3 py-3 font-semibold">Relative signal</th>
                      </tr>
                    </thead>
                    <tbody>
                      {featureRows.map((row, idx) => {
                        const max = featureRows[0]?.importance || 1
                        const pct = (row.importance / max) * 100
                        return (
                          <tr key={row.feature} className="border-t border-white/[0.05] text-[#D7E2EE]">
                            <td className="px-3 py-3 text-[#8B98A8]">{idx + 1}</td>
                            <td className="px-3 py-3 font-semibold text-white">{row.feature}</td>
                            <td className="px-3 py-3 metric-value-tabular">{row.importance.toFixed(6)}</td>
                            <td className="px-3 py-3">
                              <div className="flex min-w-[180px] items-center gap-3">
                                <div className="h-2 flex-1 rounded-full bg-white/[0.06]">
                                  <div className="h-2 rounded-full bg-[#00F5D4]" style={{ width: `${pct}%` }} />
                                </div>
                                <span className="w-10 text-right text-xs text-[#8B98A8]">{pct.toFixed(0)}%</span>
                              </div>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
              {importance?.note && <p className="mt-4 text-xs text-[#7F8C9D]">{importance.note}</p>}
            </Card>
          )}
        </>
      )}

      {zoom && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm" onClick={() => setZoom(null)} role="dialog" aria-modal="true">
          <div className="max-h-full w-full max-w-6xl overflow-auto rounded-2xl border border-white/[0.08] bg-[#0E1420] p-4" onClick={(e) => e.stopPropagation()}>
            <div className="mb-3 flex items-center justify-between gap-4">
              <h3 className="text-base font-semibold text-white">{zoom.title}</h3>
              <button onClick={() => setZoom(null)} className="rounded-lg border border-white/10 px-3 py-1.5 text-sm text-[#D7E2EE] hover:bg-white/[0.04]">Close</button>
            </div>
            <img src={zoom.src} alt={zoom.title} className="w-full rounded-xl bg-[#060A11] object-contain" />
          </div>
        </div>
      )}
    </div>
  )
}
