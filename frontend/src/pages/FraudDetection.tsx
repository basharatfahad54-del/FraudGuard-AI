import { useState } from 'react'
import { api, ApiError } from '../services/api'
import type { PredictionResponse } from '../types/api'
import { Alert, Badge, Card, PageHeader, Spinner } from '../components/ui'

const V_FEATURES = Array.from({ length: 28 }, (_, i) => `V${i + 1}`)
const ALL_FEATURES = ['Time', ...V_FEATURES, 'Amount']

type RawValues = Record<string, string>

const emptyValues = (): RawValues => Object.fromEntries(ALL_FEATURES.map((f) => [f, '']))

export default function FraudDetection() {
  const [values, setValues] = useState<RawValues>(emptyValues)
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)
  const [sampleNote, setSampleNote] = useState<string | null>(null)

  const setField = (name: string, value: string) => {
    setValues((prev) => ({ ...prev, [name]: value }))
    setErrors((prev) => { const next = { ...prev }; delete next[name]; return next })
  }

  const validate = (): { ok: boolean; payload: Record<string, number> } => {
    const payload: Record<string, number> = {}
    const errs: Record<string, string> = {}
    for (const f of ALL_FEATURES) {
      const raw = (values[f] ?? '').trim()
      if (raw === '') { errs[f] = 'Required'; continue }
      const num = Number(raw)
      if (!Number.isFinite(num)) { errs[f] = 'Must be a finite number'; continue }
      if ((f === 'Time' || f === 'Amount') && num < 0) { errs[f] = 'Must be ≥ 0'; continue }
      payload[f] = num
    }
    setErrors(errs)
    return { ok: Object.keys(errs).length === 0, payload }
  }

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setApiError(null); setResult(null); setSampleNote(null)
    const { ok, payload } = validate()
    if (!ok) return
    setSubmitting(true)
    try {
      const res = await api.predict(payload)
      setResult(res)
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Prediction failed'
      setApiError(msg)
    } finally {
      setSubmitting(false)
    }
  }

  const loadSample = async (kind: 'legit' | 'fraud') => {
    setApiError(null); setResult(null)
    try {
      const res = await fetch('/samples/sample_transactions.json')
      const data = await res.json()
      const sample = data[kind] as Record<string, number>
      const next: RawValues = emptyValues()
      for (const f of ALL_FEATURES) next[f] = String(sample[f] ?? '')
      setValues(next)
      setSampleNote(
        kind === 'legit'
          ? 'Loaded a clearly labeled non-sensitive example from a real dataset row (Class 0 in source). Features are anonymized; no real cardholder data.'
          : 'Loaded a clearly labeled non-sensitive example from a real dataset row (Class 1 in source). Features are anonymized; no real cardholder data.'
      )
    } catch {
      setApiError('Could not load sample transaction.')
    }
  }

  const clear = () => { setValues(emptyValues()); setErrors({}); setResult(null); setApiError(null); setSampleNote(null) }

  return (
    <div>
      <PageHeader title="Fraud Detection" subtitle="Submit a transaction and get a legitimate/fraudulent prediction" />

      <Alert tone="info" title="Prediction disclaimer">
        Predictions can be wrong. This is an academic prototype and must not be used as the sole basis for real financial decisions.
      </Alert>

      <Card title="Transaction Input">
        <p className="muted small">
          Features are numeric. <strong>V1–V28 are anonymized PCA components</strong> (no real cardholder identity/name/number).
          No real card numbers or sensitive cardholder details are accepted or stored.
        </p>
        <div className="sample-row">
          <button type="button" className="btn btn-secondary" onClick={() => loadSample('legit')}>Load sample (legitimate)</button>
          <button type="button" className="btn btn-secondary" onClick={() => loadSample('fraud')}>Load sample (fraudulent)</button>
          <button type="button" className="btn btn-ghost" onClick={clear}>Clear</button>
        </div>
        {sampleNote && <Alert tone="ok">{sampleNote}</Alert>}

        <form onSubmit={onSubmit} noValidate aria-label="Transaction prediction form">
          <fieldset>
            <legend>Transaction details</legend>
            <div className="form-grid">
              <Field name="Time" label="Time" value={values.Time} error={errors.Time} onChange={setField} hint="Seconds since first transaction" />
              <Field name="Amount" label="Amount" value={values.Amount} error={errors.Amount} onChange={setField} hint="Transaction amount" />
            </div>
          </fieldset>

          <fieldset>
            <legend>Anonymized PCA features V1–V28</legend>
            <p className="muted small">V1–V28 are anonymized numeric components from PCA in the dataset; exact meanings are not disclosed.</p>
            <div className="form-grid">
              {V_FEATURES.map((f) => (
                <Field key={f} name={f} label={f} value={values[f]} error={errors[f]} onChange={setField} />
              ))}
            </div>
          </fieldset>

          {apiError && <Alert tone="danger" title="API error">{apiError}</Alert>}
          {Object.keys(errors).length > 0 && <Alert tone="warn" title="Please fix validation errors">Check the fields highlighted below.</Alert>}

          <div className="sample-row">
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? 'Predicting…' : 'Predict'}
            </button>
          </div>
        </form>
      </Card>

      {submitting && <Spinner label="Calling backend…" />}

      {result && (
        <Card title="Prediction Result" className={result.predicted_class === 1 ? 'result-fraud' : 'result-legit'}>
          <div className="result-head">
            <Badge tone={result.predicted_class === 1 ? 'danger' : 'ok'}>
              {result.predicted_class === 1 ? 'Potentially fraudulent' : 'Legitimate'}
            </Badge>
            <span className="muted small">Class {result.predicted_class}</span>
          </div>
          <h2 className={result.predicted_class === 1 ? 'result-title danger' : 'result-title ok'}>
            {result.label}
          </h2>
          {result.probability != null && (
            <p><strong>Fraud probability:</strong> {(result.probability * 100).toFixed(2)}% <span className="muted">(threshold {result.threshold})</span></p>
          )}
          <p className="muted small">Model {result.model_name} · v{result.model_version} · request {result.request_id}</p>
          <Alert tone="warn">{result.disclaimer}</Alert>
        </Card>
      )}
    </div>
  )
}

function Field(props: {
  name: string; label: string; value: string; error?: string; hint?: string
  onChange: (name: string, value: string) => void
}) {
  const id = `field-${props.name}`
  return (
    <div className={`field ${props.error ? 'has-error' : ''}`}>
      <label htmlFor={id}>{props.label}</label>
      <input
        id={id}
        name={props.name}
        type="number"
        inputMode="decimal"
        step="any"
        value={props.value}
        onChange={(e) => props.onChange(props.name, e.target.value)}
        aria-invalid={!!props.error}
        aria-describedby={props.error ? `${id}-error` : props.hint ? `${id}-hint` : undefined}
      />
      {props.hint && <span className="field-hint" id={`${id}-hint`}>{props.hint}</span>}
      {props.error && <span className="field-error" id={`${id}-error`}>{props.error}</span>}
    </div>
  )
}
