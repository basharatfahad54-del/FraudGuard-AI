import { useEffect, useMemo, useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { AlertTriangle, ChevronDown, Loader2, ShieldCheck, Sparkles, Zap } from 'lucide-react'
import { api, ApiError } from '../services/api'
import type { PredictionResponse, TransactionFeatures } from '../types/api'
import { Card, InlineNotice, PageIntro, SectionLabel } from '../components/ui'
import { addHistoryItems } from '../lib/history'
import { FEATURE_ORDER, V_FEATURES, clamp, formatMoney, formatPct, predictionToHistory, riskTier, riskTone, toFeatureRecord } from '../lib/format'
import { LEGIT_SAMPLE, getScenarioPresets, makeRandomSample, type ScenarioPreset } from '../lib/presets'

type LocationState = { runQuickTest?: boolean; nonce?: number } | null

function toInputValues(tx: TransactionFeatures): Record<string, string> {
  return Object.fromEntries(FEATURE_ORDER.map((k) => [k, String(tx[k] ?? 0)]))
}

function parseValues(values: Record<string, string>): { payload: TransactionFeatures | null; errors: Record<string, string> } {
  const errors: Record<string, string> = {}
  const payload: Record<string, number> = {}
  for (const key of FEATURE_ORDER) {
    const raw = (values[key] ?? '').trim()
    if (raw === '') {
      errors[key] = 'Required'
      continue
    }
    const num = Number(raw)
    if (!Number.isFinite(num)) {
      errors[key] = 'Must be a finite number'
      continue
    }
    if ((key === 'Time' || key === 'Amount') && num < 0) {
      errors[key] = 'Must be >= 0'
      continue
    }
    payload[key] = num
  }
  return { payload: Object.keys(errors).length === 0 ? toFeatureRecord(payload) : null, errors }
}

function topSignals(values: TransactionFeatures, count = 4) {
  return V_FEATURES
    .map((name) => ({ name, value: Number(values[name] ?? 0), abs: Math.abs(Number(values[name] ?? 0)) }))
    .sort((a, b) => b.abs - a.abs)
    .slice(0, count)
}

export default function FraudPrediction() {
  const location = useLocation()
  const [values, setValues] = useState<Record<string, string>>(() => toInputValues(LEGIT_SAMPLE))
  const [activeScenario, setActiveScenario] = useState<string>('Everyday Retail Purchase')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [resultTx, setResultTx] = useState<TransactionFeatures | null>(null)
  const [loading, setLoading] = useState(false)
  const [apiError, setApiError] = useState<string | null>(null)
  const [scanPulse, setScanPulse] = useState(false)
  const lastNonceRef = useRef<number | null>(null)

  const presets = useMemo(() => getScenarioPresets(makeRandomSample()), [])
  const currentTx = useMemo(() => toFeatureRecord(Object.fromEntries(FEATURE_ORDER.map((k) => [k, Number(values[k])]))), [values])
  const activeSignals = useMemo(() => topSignals(resultTx ?? currentTx, 4), [resultTx, currentTx])

  const runPrediction = async (tx: TransactionFeatures, scenarioLabel: string) => {
    setLoading(true)
    setApiError(null)
    setScanPulse(true)
    setErrors({})
    try {
      const res = await api.predict(tx)
      setResult(res)
      setResultTx(tx)
      addHistoryItems([predictionToHistory(res, tx, 'single', scenarioLabel)])
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Prediction failed.'
      setApiError(msg)
      setResult(null)
      setResultTx(tx)
    } finally {
      setLoading(false)
      window.setTimeout(() => setScanPulse(false), 900)
    }
  }

  const applyScenario = async (preset: ScenarioPreset) => {
    const tx = preset.key === 'random' ? makeRandomSample() : preset.values
    setActiveScenario(preset.title)
    setValues(toInputValues(tx))
    setShowAdvanced(false)
    await runPrediction(tx, preset.title)
  }

  const submitManual = async (e: React.FormEvent) => {
    e.preventDefault()
    const parsed = parseValues(values)
    setErrors(parsed.errors)
    if (!parsed.payload) {
      setApiError('Please fix the highlighted fields before scoring.')
      return
    }
    setActiveScenario('Manual transaction')
    await runPrediction(parsed.payload, 'Manual transaction')
  }

  // Topbar "1-click test" support.
  useEffect(() => {
    const state = (location.state as LocationState) ?? null
    if (!state?.runQuickTest) return
    if (state.nonce && lastNonceRef.current === state.nonce) return
    lastNonceRef.current = state.nonce ?? Date.now()
    void applyScenario({
      key: 'random',
      title: '1-Click Quick Test',
      shortTitle: 'Quick Test',
      description: 'Randomized synthetic test.',
      expected: 'Medium Risk',
      icon: 'dice',
      values: makeRandomSample(),
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.state])

  const probability = result?.probability ?? null
  const threshold = result?.threshold ?? 0.5
  const pct = probability == null ? 0 : clamp(probability * 100, 0, 100)
  const tier = result ? riskTier(probability, threshold) : 'Low'
  const tone = riskTone(tier)
  const isFraud = result?.predicted_class === 1

  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Real-time inference"
        title="Fraud Prediction"
        description="Run a 1-click scenario or inspect the full anonymized feature vector. Predictions use the saved backend model pipeline."
      />

      <InlineNotice tone="info" title="Academic prototype">
        Predictions are for educational demonstration only. Do not use this output as the sole basis for real banking, payment, or fraud decisions.
      </InlineNotice>

      {/* Scenario cards */}
      <section>
        <div className="mb-4 flex items-end justify-between gap-4">
          <div>
            <SectionLabel>1-click instant scenarios</SectionLabel>
            <p className="mt-2 text-sm text-[#8B98A8]">Click a scenario to load its vector and score it immediately.</p>
          </div>
          {loading && (
            <div className="flex items-center gap-2 text-sm text-[#00F5D4]">
              <Loader2 className="h-4 w-4 animate-spin" />
              Scoring transaction...
            </div>
          )}
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {presets.map((preset) => {
            const active = activeScenario === preset.title
            return (
              <button
                key={preset.key}
                onClick={() => void applyScenario(preset)}
                className={`group rounded-2xl border p-5 text-left transition-all duration-300 hover:-translate-y-0.5 ${
                  active
                    ? 'border-[#00F5D4]/28 bg-[#00F5D4]/[0.07] shadow-[0_0_24px_rgba(0,245,212,0.10)]'
                    : 'border-white/[0.07] bg-[#0E1420] hover:border-[#00F5D4]/18 hover:bg-[#141C2B]'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className={`flex h-11 w-11 items-center justify-center rounded-xl border ${
                    preset.key === 'high_risk'
                      ? 'border-[#FF2E63]/25 bg-[#FF2E63]/10 text-[#FF2E63]'
                      : preset.key === 'micro'
                        ? 'border-[#FFB800]/25 bg-[#FFB800]/10 text-[#FFB800]'
                        : preset.key === 'random'
                          ? 'border-[#00F5D4]/25 bg-[#00F5D4]/10 text-[#00F5D4]'
                          : 'border-[#10B981]/25 bg-[#10B981]/10 text-[#10B981]'
                  }`}>
                    {preset.key === 'high_risk' ? <AlertTriangle className="h-5 w-5" /> : preset.key === 'random' ? <Sparkles className="h-5 w-5" /> : preset.key === 'micro' ? <Zap className="h-5 w-5" /> : <ShieldCheck className="h-5 w-5" />}
                  </div>
                  <span className={`rounded-full px-2.5 py-1 text-[10px] font-semibold tracking-wide ${
                    preset.expected === 'Fraudulent'
                      ? 'bg-[#FF2E63]/10 text-[#FF7A9A]'
                      : preset.expected === 'Medium Risk'
                        ? 'bg-[#FFB800]/10 text-[#FFCC57]'
                        : 'bg-[#10B981]/10 text-[#7EE7B8]'
                  }`}>
                    {preset.expected}
                  </span>
                </div>
                <h3 className="mt-4 text-base font-semibold text-white">{preset.title}</h3>
                <p className="mt-2 text-sm leading-6 text-[#8B98A8]">{preset.description}</p>
                <div className="mt-4 text-xs font-medium text-[#00F5D4] opacity-80 group-hover:opacity-100">
                  {preset.key === 'random' ? 'Generate + score now →' : 'Load + score now →'}
                </div>
              </button>
            )
          })}
        </div>
      </section>

      {/* Workbench */}
      <div className="grid gap-6 xl:grid-cols-[1.1fr_1fr]">
        <Card className={`p-6 ${scanPulse ? 'scan-sweep' : ''}`}>
          <div className="flex items-start justify-between gap-4">
            <div>
              <SectionLabel>Transaction parameters</SectionLabel>
              <h2 className="mt-2 text-xl font-semibold text-white">Inspect or edit the feature vector</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">
                V1–V28 are anonymized PCA components. No real card numbers or identities are used.
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] px-3 py-2 text-xs text-[#8B98A8]">
              Active: <span className="text-white">{activeScenario}</span>
            </div>
          </div>

          <form className="mt-6 space-y-5" onSubmit={submitManual}>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="amount-input" className="mb-2 block text-sm font-medium text-[#D7E2EE]">Amount ($)</label>
                <input
                  id="amount-input"
                  name="Amount"
                  type="number"
                  step="any"
                  min="0"
                  value={values.Amount ?? '0'}
                  onChange={(e) => setValues((v) => ({ ...v, Amount: e.target.value }))}
                  className="input-dark"
                  aria-invalid={!!errors.Amount}
                />
                {errors.Amount && <p className="mt-2 text-xs text-[#FF8AA3]">{errors.Amount}</p>}
              </div>
              <div>
                <label htmlFor="time-input" className="mb-2 block text-sm font-medium text-[#D7E2EE]">Time (seconds)</label>
                <input
                  id="time-input"
                  name="Time"
                  type="number"
                  step="any"
                  min="0"
                  value={values.Time ?? '0'}
                  onChange={(e) => setValues((v) => ({ ...v, Time: e.target.value }))}
                  className="input-dark"
                  aria-invalid={!!errors.Time}
                />
                {errors.Time && <p className="mt-2 text-xs text-[#FF8AA3]">{errors.Time}</p>}
              </div>
            </div>

            <div className="rounded-2xl border border-white/[0.07] bg-[#0A101A]">
              <button
                type="button"
                onClick={() => setShowAdvanced((s) => !s)}
                className="flex w-full items-center justify-between gap-4 px-4 py-4 text-left"
                aria-expanded={showAdvanced}
              >
                <div>
                  <div className="text-sm font-medium text-white">Advanced: Inspect / Edit 28 Anonymized PCA Features (V1–V28)</div>
                  <div className="mt-1 text-xs text-[#7F8C9D]">Collapsed by default to keep scoring simple.</div>
                </div>
                <ChevronDown className={`h-4 w-4 text-[#8B98A8] transition-transform duration-300 ${showAdvanced ? 'rotate-180' : ''}`} />
              </button>
              {showAdvanced && (
                <div className="border-t border-white/[0.07] px-4 py-4">
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {V_FEATURES.map((name) => (
                      <div key={name}>
                        <label htmlFor={`field-${name}`} className="mb-1.5 block text-xs font-medium text-[#AEBBCC]">{name}</label>
                        <input
                          id={`field-${name}`}
                          name={name}
                          type="number"
                          step="any"
                          value={values[name] ?? '0'}
                          onChange={(e) => setValues((v) => ({ ...v, [name]: e.target.value }))}
                          className="input-dark px-3 py-2 text-sm"
                          aria-invalid={!!errors[name]}
                        />
                        {errors[name] && <p className="mt-1 text-[11px] text-[#FF8AA3]">{errors[name]}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {apiError && <InlineNotice tone="danger" title="Scoring issue">{apiError}</InlineNotice>}

            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#00F5D4] px-5 py-3.5 text-sm font-semibold text-[#081018] shadow-[0_0_24px_rgba(0,245,212,0.22)] transition-all duration-300 hover:bg-[#2CFFE3] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Zap className="h-4 w-4" />}
              {loading ? 'Analyzing Transaction...' : 'Analyze Transaction'}
            </button>
          </form>
        </Card>

        <Card className={`p-6 ${scanPulse ? 'scan-sweep' : ''}`}>
          <div className="flex items-start justify-between gap-4">
            <div>
              <SectionLabel>Live risk verdict</SectionLabel>
              <h2 className="mt-2 text-xl font-semibold text-white">Decision output</h2>
              <p className="mt-1 text-sm text-[#8B98A8]">Probability, threshold decision, and key transaction signals.</p>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-white/[0.03] px-3 py-2 text-xs text-[#8B98A8]">
              Threshold <span className="font-semibold text-[#00F5D4]">{(threshold * 100).toFixed(1)}%</span>
            </div>
          </div>

          <div className={`mt-6 rounded-2xl border px-5 py-5 ${isFraud ? 'border-[#FF2E63]/30 bg-[#FF2E63]/[0.07] verdict-pulse-danger' : 'border-[#10B981]/25 bg-[#10B981]/[0.06]'}`}>
            <div className="flex items-center gap-3">
              {isFraud ? <AlertTriangle className="h-6 w-6 text-[#FF2E63]" /> : <ShieldCheck className="h-6 w-6 text-[#10B981]" />}
              <div>
                <div className={`text-lg font-semibold tracking-tight ${isFraud ? 'text-[#FF7A9A]' : 'text-[#7EE7B8]'}`}>
                  {result ? (isFraud ? '🚨 FRAUD DETECTED' : '✅ LEGITIMATE TRANSACTION') : 'Awaiting analysis'}
                </div>
                <div className="mt-1 text-sm text-[#C9D5E2]">
                  {result ? result.label : 'Run a scenario or click Analyze Transaction to score this vector.'}
                </div>
              </div>
            </div>
          </div>

          <div className="mt-6">
            <div className="mb-2 flex items-center justify-between text-sm">
              <span className="text-[#A8B6C7]">Fraud probability</span>
              <span className={`metric-value-tabular font-semibold ${result ? tone.text : 'text-white'}`}>
                {probability == null ? '—' : formatPct(probability, 2)}
              </span>
            </div>
            <div className="relative h-4 overflow-hidden rounded-full bg-white/[0.06]">
              <div
                className={`h-full rounded-full transition-all duration-700 ${isFraud ? 'bg-[#FF2E63]' : 'bg-[#10B981]'}`}
                style={{ width: `${pct}%` }}
              />
              <div
                className="absolute top-0 h-full w-[2px] bg-[#00F5D4] shadow-[0_0_10px_rgba(0,245,212,0.9)]"
                style={{ left: `${clamp(threshold * 100, 0, 100)}%` }}
                title={`Threshold ${(threshold * 100).toFixed(1)}%`}
              />
            </div>
            <div className="mt-2 flex items-center justify-between text-[11px] text-[#7F8C9D]">
              <span>0.00%</span>
              <span className="text-[#00F5D4]">Threshold {(threshold * 100).toFixed(1)}%</span>
              <span>100.00%</span>
            </div>
          </div>

          <div className="mt-6 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
              <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Risk tier</div>
              <div className={`mt-2 text-lg font-semibold ${result ? tone.text : 'text-white'}`}>{result ? tier : '—'}</div>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
              <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Amount</div>
              <div className="mt-2 text-lg font-semibold text-white metric-value-tabular">{formatMoney(Number((resultTx ?? currentTx).Amount ?? 0))}</div>
            </div>
            <div className="rounded-xl border border-white/[0.07] bg-[#0A101A] p-4">
              <div className="text-[11px] uppercase tracking-[0.16em] text-[#7F8C9D]">Model</div>
              <div className="mt-2 text-lg font-semibold text-white">{result?.model_name ?? 'Random Forest'}</div>
            </div>
          </div>

          <div className="mt-6">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-sm font-semibold text-white">Key transaction signals</div>
                <div className="mt-1 text-xs text-[#7F8C9D]">Top active anonymized PCA components by magnitude.</div>
              </div>
              <div className="text-xs text-[#7F8C9D]">V14/V17/V12 often high-signal</div>
            </div>
            <div className="mt-4 space-y-3">
              {activeSignals.map((signal) => {
                const width = clamp((signal.abs / 8) * 100, 4, 100)
                const negative = signal.value < 0
                return (
                  <div key={signal.name} className="grid grid-cols-[52px_1fr_86px] items-center gap-3">
                    <span className="rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-center text-xs font-semibold text-[#D7E2EE]">
                      {signal.name}
                    </span>
                    <div className="h-2 rounded-full bg-white/[0.05]">
                      <div
                        className={`h-2 rounded-full transition-all duration-500 ${negative ? 'bg-[#FFB800]' : 'bg-[#00F5D4]'}`}
                        style={{ width: `${width}%` }}
                      />
                    </div>
                    <span className="metric-value-tabular text-right text-xs text-[#A8B6C7]">{signal.value.toFixed(4)}</span>
                  </div>
                )
              })}
            </div>
          </div>

          {result && (
            <div className="mt-6 rounded-xl border border-white/[0.07] bg-[#0A101A] px-4 py-3 text-xs leading-5 text-[#8B98A8]">
              <span className="font-medium text-[#D7E2EE]">Model response:</span> {result.model_name} v{result.model_version} · request {result.request_id}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
