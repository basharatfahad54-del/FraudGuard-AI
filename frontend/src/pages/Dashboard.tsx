import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../services/api'
import type { EvaluationMetrics, HealthResponse, ModelInfo } from '../types/api'
import { Card, NotAvailable, PageHeader, Spinner, StatCard } from '../components/ui'

const COLORS = ['#2E86AB', '#C73E1D']

export default function Dashboard() {
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let mounted = true
    Promise.allSettled([api.metrics(), api.modelInfo(), api.health()]).then(([m, mi, h]) => {
      if (!mounted) return
      if (m.status === 'fulfilled') setMetrics(m.value)
      if (mi.status === 'fulfilled') setModelInfo(mi.value)
      if (h.status === 'fulfilled') setHealth(h.value)
      if (m.status === 'rejected' && mi.status === 'rejected' && h.status === 'rejected') {
        setError('Cannot reach backend. Start the FastAPI server.')
      }
      setLoading(false)
    })
    return () => { mounted = false }
  }, [])

  const dataset = (metrics?.dataset ?? {}) as { rows?: number; cols?: number; [k: string]: unknown }
  const legit = Number(dataset['0'] ?? NaN)
  const fraud = Number(dataset['1'] ?? NaN)
  const rows = dataset.rows ?? (Number.isFinite(legit + fraud) ? legit + fraud : undefined)
  const fraudPct = Number.isFinite(legit + fraud) && legit + fraud > 0 ? (fraud / (legit + fraud)) * 100 : NaN

  const classData = Number.isFinite(legit + fraud)
    ? [
        { name: 'Legitimate', value: legit },
        { name: 'Fraudulent', value: fraud },
      ]
    : []

  const testData = (metrics?.test ?? []).map((t) => ({
    model: t.model,
    precision: t.precision ?? 0,
    recall: t.recall ?? 0,
    f1: t.f1 ?? 0,
    roc_auc: t.roc_auc ?? 0,
    pr_auc: t.pr_auc ?? 0,
  }))

  return (
    <div>
      <PageHeader title="Dashboard" subtitle="Dataset summary, model status, and actual evaluation results" />
      {error && <p className="alert alert-danger">{error}</p>}
      {loading ? <Spinner /> : (
        <>
          <div className="grid-stats">
            <StatCard label="Dataset size" value={rows != null ? rows.toLocaleString() : <NotAvailable />} sub="transactions" />
            <StatCard label="Legitimate" value={Number.isFinite(legit) ? legit.toLocaleString() : <NotAvailable />} sub="Class 0" />
            <StatCard label="Fraud" value={Number.isFinite(fraud) ? fraud.toLocaleString() : <NotAvailable />} sub="Class 1" />
            <StatCard label="Fraud %" value={Number.isFinite(fraudPct) ? `${fraudPct.toFixed(3)}%` : <NotAvailable />} sub="class imbalance" />
            <StatCard label="Model" value={modelInfo?.model_name ?? health?.model_name ?? <NotAvailable />} sub={modelInfo?.model_version ? `v${modelInfo.model_version}` : undefined} />
            <StatCard label="API status" value={health?.model_loaded ? 'Online' : health?.status ? 'Online · model' : 'Offline'} sub={health?.model_error ?? undefined} />
          </div>

          <div className="grid-2">
            <Card title="Class Distribution">
              {classData.length === 0 ? <NotAvailable>No class distribution metadata</NotAvailable> : (
                <ResponsiveContainer width="100%" height={240}>
                  <PieChart>
                    <Pie data={classData} dataKey="value" nameKey="name" innerRadius={50} outerRadius={90} label>
                      {classData.map((_, i) => <Cell key={i} fill={COLORS[i]} />)}
                    </Pie>
                    <Tooltip /><Legend />
                  </PieChart>
                </ResponsiveContainer>
              )}
            </Card>

            <Card title="Untouched Test Performance">
              {testData.length === 0 ? <NotAvailable>No test metrics generated</NotAvailable> : (
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={testData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="model" tick={{ fontSize: 11 }} interval={0} angle={-15} textAnchor="end" height={60} />
                    <YAxis domain={[0, 1]} />
                    <Tooltip /><Legend />
                    <Bar dataKey="precision" fill="#2E86AB" /><Bar dataKey="recall" fill="#C73E1D" />
                    <Bar dataKey="f1" fill="#27AE60" /><Bar dataKey="roc_auc" fill="#8E44AD" /><Bar dataKey="pr_auc" fill="#F39C12" />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </Card>
          </div>

          <Card title="Next">
            <p className="muted">
              Go to <Link to="/detect">Fraud Detection</Link> to submit a transaction, or <Link to="/compare">Model Comparison</Link> for
              full baseline vs tuned results. Accuracy alone is not adequate for imbalanced fraud data.
            </p>
          </Card>
        </>
      )}
    </div>
  )
}
