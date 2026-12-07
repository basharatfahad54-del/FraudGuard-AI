export type ClassLabel = 'Legitimate' | 'Potentially fraudulent'

export interface PredictionResponse {
  request_id: string
  model_name: string
  model_version: string
  predicted_class: 0 | 1
  label: ClassLabel
  probability?: number | null
  threshold: number
  disclaimer: string
}

export interface BatchPredictionResponse {
  request_id: string
  count: number
  predictions: PredictionResponse[]
}

export interface HealthResponse {
  status: string
  app: string
  version: string
  model_loaded: boolean
  model_name: string | null
  model_version: string | null
  model_error: string | null
}

export interface FeatureSchema {
  order: string[]
  count: number
  types: Record<string, string>
  aliases: Record<string, string>
}

export interface ModelInfo {
  model_name: string
  model_version: string
  target_mapping: Record<string, string>
  threshold: number
  trained_at: string | null
  feature_schema: FeatureSchema
  notes: string[]
}

export type ConfusionMatrix = number[][]

export interface ModelMetrics {
  model: string
  precision?: number
  recall?: number
  f1?: number
  roc_auc?: number
  pr_auc?: number
  accuracy?: number
  confusion_matrix?: ConfusionMatrix
  [key: string]: unknown
}

export interface EvaluationMetrics {
  generated_at?: string
  best_model?: string
  dataset?: { rows?: number; cols?: number; [k: string]: unknown }
  split?: unknown
  feature_selection?: unknown
  baseline_cv?: ModelMetrics[]
  tuning?: Record<string, unknown>
  validation?: ModelMetrics[]
  test?: ModelMetrics[]
  threshold_analysis_validation_only?: unknown
  [key: string]: unknown
}

export interface FeatureImportanceItem {
  feature: string
  importance: number
}

export interface FeatureImportanceResponse {
  available: boolean
  method: string
  features: FeatureImportanceItem[]
  note?: string | null
}

export type TransactionFeatures = Record<string, number>

export interface PredictionHistoryItem {
  id: string
  timestamp: string
  source: 'single' | 'batch'
  scenario?: string
  amount: number
  time: number
  predicted_class: 0 | 1
  label: ClassLabel
  probability: number | null
  threshold: number
  riskTier: 'Low' | 'Medium' | 'High'
  model_name: string
  model_version: string
}
