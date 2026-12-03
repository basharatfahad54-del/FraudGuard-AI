import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import type { EvaluationMetrics, ModelMetrics } from '../types/api'
import { Card, NotAvailable, PageHeader, Spinner } from '../components/ui'

const REQUIRED_MODELS = [
  'Logistic Regression',
  'Decision Tree',
  'Random Forest',
  'SVM (LinearSVC)',
  'XGBoost',
]

const CV_METRICS = ['cv_precision_mean', 'cv_recall_mean', 'cv_f1_mean', 'cv_roc_auc_mean', 'cv_pr_auc_mean'] as const

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}
function fmt(v: number | null): string { return v == null ? 'Not available' : v.toFixed(4) }

export default function ModelComparison() {
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let mounted = true
    api.metrics()
      .then((m) => { if (mounted) setMetrics(m) })
      .catch((e) => { if (mounted) setError(e instanceof Error ? e.message : 'Failed to load metrics') })
      .finally(() => { if (mounted) setLoading(false) })
    return () => { mounted = false }
  }, [])

  const baseline: ModelMetrics[] = (metrics?.baseline_cv as ModelMetrics[]) ?? []
  const test: ModelMetrics[] = (metrics?.test as ModelMetrics[]) ?? []

  const baselineMap = new Map(baseline.map((b) => [b.model, b]))
  const testMap = new Map(test.map((t) => [t.model, t]))

  const chartData = REQUIRED_MODELS.map((model) => {
    const t = testMap.get(model)
    return { model, precision: num(t?.precision) ?? 0, recall: num(t?.recall) ?? 0, f1: num(t?.f1) ?? 0, roc_auc: num(t?.roc_auc) ?? 0, pr_auc: num(t?.pr_auc) ?? 0 }
  })

  return (
    <div>
      <PageHeader title="Model Comparison" subtitle="Five required algorithms â€” actual baseline and tuned evaluation metrics" />
      {loading && <Spinner />}
      {error && <p className="alert alert-danger">{error}</p>}
      {!loading && !error && (
        <>
          <Card title="Test Performance (Untouched Test Set)">
            {test.length === 0 ? <NotAvailable>No test metrics generated</NotAvailable> : (
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="model" tick={{ fontSize: 11 }} interval={0} angle={-15} textAnchor="end" height={70} />
                  <YAxis domain={[0, 1]} />
                  <Tooltip /><Legend />
                  <Bar dataKey="precision" name="precision" fill="#2E86AB" />
                  <Bar dataKey="recall" name="recall" fill="#C73E1D" />
                  <Bar dataKey="f1" name="F1" fill="#27AE60" />
                  <Bar dataKey="roc_auc" name="ROC-AUC" fill="#8E44AD" />
                  <Bar dataKey="pr_auc" name="PR-AUC" fill="#F39C12" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </Card>

          <Card title="Baseline CV vs Tuned CV vs Test (actual values)">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr><th>Model</th><th>Baseline PR-AUC (CV)</th><th>Tuned PR-AUC (CV)</th><th>Test PR-AUC</th><th>Test F1</th><th>Test Recall</th><th>Test Precision</th></tr>
                </thead>
                <tbody>
                  {REQUIRED_MODELS.map((model) => {
                    const b = baselineMap.get(model)
                    const t = testMap.get(model)
                    return (
                      <tr key={model}>
                        <td>{model}</td>
                        <td>{fmt(num(b?.cv_pr_auc_mean))}</td>
                        <td>{t ? fmt(num((metrics?.tuning as Record<string, { best_cv_pr_auc?: number }>)?.[model]?.best_cv_pr_auc)) : 'Not available'}</td>
                        <td>{fmt(num(t?.pr_auc))}</td>
                        <td>{fmt(num(t?.f1))}</td>
                        <td>{fmt(num(t?.recall))}</td>
                        <td>{fmt(num(t?.precision))}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <p className="muted small">Missing values are shown as â€œNot availableâ€; no metrics are fabricated.</p>
          </Card>

          <Card title="Baseline vs Tuned (Cross-Validation PR-AUC)">
            <div className="table-wrap">
              <table className="data-table">
                <thead><tr><th>Model</th>{CV_METRICS.map((m) => <th key={m}>{m}</th>)}</tr></thead>
                <tbody>
                  {REQUIRED_MODELS.map((model) => (
                    <tr key={model}>
                      <td>{model}</td>
                      {CV_METRICS.map((m) => <td key={m}>{fmt(num(baselineMap.get(model)?.[m]))}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title="Interpretation">
            <ul>
              <li>This dataset is highly imbalanced (~0.173% fraud); <strong>accuracy can be misleading</strong>. We emphasize precision, recall, F1, ROC-AUC, PR-AUC and confusion matrices.</li>
              <li>SVM is implemented as <strong>LinearSVC</strong> for computational feasibility on 284k rows; score-based ranking metrics are used.</li>
              <li>Model selection used <strong>validation PR-AUC</strong>; the test set remained untouched. Where tuned CV differs from baseline, both are shown honestly.</li>
            </ul>
          </Card>
        </>
      )}
    </div>
  )
}

