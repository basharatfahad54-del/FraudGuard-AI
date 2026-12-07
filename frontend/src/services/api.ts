import type {
  BatchPredictionResponse,
  EvaluationMetrics,
  FeatureImportanceResponse,
  HealthResponse,
  ModelInfo,
  PredictionResponse,
  TransactionFeatures,
} from '../types/api'

// Same-origin by default (Vercel: frontend + /api on one domain).
// For local split-dev, set VITE_API_BASE_URL=http://localhost:8000 or use the Vite /api proxy.
const envBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim()
export const API_BASE_URL = envBase.replace(/\/$/, '')

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(message: string, status: number, detail?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
      ...init,
    })
  } catch (err) {
    const target = API_BASE_URL || 'the same origin'
    throw new ApiError(`Cannot reach API at ${target}. Is the backend running?`, 0, err)
  }
  let body: unknown = null
  const text = await response.text()
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = text
  }
  if (!response.ok) {
    const detail = (body as { detail?: unknown })?.detail ?? body
    const message =
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail.map((d) => {
              const item = d as { loc?: unknown[]; msg?: string }
              const loc = Array.isArray(item.loc) ? item.loc.join('.') : ''
              return loc ? `${loc}: ${item.msg ?? 'invalid'}` : (item.msg ?? 'invalid')
            }).join('; ')
          : `API error ${response.status}`
    throw new ApiError(message, response.status, detail)
  }
  return body as T
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  modelInfo: () => request<ModelInfo>('/api/model-info'),
  metrics: () => request<EvaluationMetrics>('/api/metrics'),
  featureImportance: () => request<FeatureImportanceResponse>('/api/feature-importance'),
  predict: (features: TransactionFeatures) =>
    request<PredictionResponse>('/api/predict', { method: 'POST', body: JSON.stringify(features) }),
  predictBatch: (transactions: TransactionFeatures[]) =>
    request<BatchPredictionResponse>('/api/predict/batch', {
      method: 'POST',
      body: JSON.stringify({ transactions }),
    }),
}

export async function checkApiStatus(): Promise<HealthResponse | null> {
  try {
    return await api.health()
  } catch {
    return null
  }
}
