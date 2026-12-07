import { FEATURE_ORDER, toFeatureRecord } from './format'
import type { TransactionFeatures } from '../types/api'

// Real anonymized sample rows from the project's bundled sample_transactions.json (no cardholder data).
export const LEGIT_SAMPLE: TransactionFeatures = {
  Time: 0.0, V1: -1.3598071337, V2: -0.0727811733, V3: 2.536346738, V4: 1.3781552243,
  V5: -0.3383207699, V6: 0.4623877778, V7: 0.2395985541, V8: 0.0986979013, V9: 0.3637869696,
  V10: 0.090794172, V11: -0.5515995333, V12: -0.6178008558, V13: -0.9913898472, V14: -0.3111693537,
  V15: 1.4681769721, V16: -0.4704005253, V17: 0.2079712419, V18: 0.0257905802, V19: 0.4039929603,
  V20: 0.2514120982, V21: -0.0183067779, V22: 0.2778375756, V23: -0.1104739102, V24: 0.0669280749,
  V25: 0.1285393583, V26: -0.1891148439, V27: 0.1335583767, V28: -0.0210530535, Amount: 149.62,
}

export const FRAUD_SAMPLE: TransactionFeatures = {
  Time: 406.0, V1: -2.3122265423, V2: 1.9519920106, V3: -1.6098507323, V4: 3.9979055875,
  V5: -0.5221878647, V6: -1.4265453192, V7: -2.5373873062, V8: 1.3916572483, V9: -2.7700892772,
  V10: -2.7722721447, V11: 3.2020332071, V12: -2.8999073885, V13: -0.5952218813, V14: -4.2892537824,
  V15: 0.3897241203, V16: -1.1407471798, V17: -2.8300556745, V18: -0.0168224682, V19: 0.416955705,
  V20: 0.1269105591, V21: 0.5172323709, V22: -0.0350493686, V23: -0.4652110762, V24: 0.3201981985,
  V25: 0.0445191675, V26: 0.1778397983, V27: 0.2611450026, V28: -0.1432758747, Amount: 0.0,
}

// Borderline/micro-authorization style synthetic sample (small amount, mixed PCA drift).
export const BORDERLINE_SAMPLE: TransactionFeatures = {
  Time: 54200, V1: -0.45, V2: 0.92, V3: -0.88, V4: 1.35, V5: 0.22, V6: -0.31, V7: 0.48,
  V8: -0.12, V9: -0.44, V10: -0.95, V11: 1.10, V12: -1.25, V13: 0.15, V14: -1.85, V15: 0.06,
  V16: -0.72, V17: -1.02, V18: 0.21, V19: 0.33, V20: -0.08, V21: 0.12, V22: 0.18, V23: -0.05,
  V24: 0.04, V25: -0.02, V26: 0.09, V27: 0.11, V28: 0.03, Amount: 2.49,
}

export type ScenarioKey = 'retail' | 'high_risk' | 'micro' | 'random'

export interface ScenarioPreset {
  key: ScenarioKey
  title: string
  shortTitle: string
  description: string
  expected: 'Legitimate' | 'Fraudulent' | 'Medium Risk'
  icon: string
  values: TransactionFeatures
}

function randomBetween(min: number, max: number) {
  return Math.random() * (max - min) + min
}

export function makeRandomSample(): TransactionFeatures {
  // Synthetic randomized transaction: realistic ranges around anonymized PCA components.
  // This does not use or expose real cardholder data.
  const base = Math.random() > 0.5 ? LEGIT_SAMPLE : BORDERLINE_SAMPLE
  const tx: Record<string, number> = {}
  for (const key of FEATURE_ORDER) {
    if (key === 'Time') {
      tx[key] = Math.round(randomBetween(0, 172000))
    } else if (key === 'Amount') {
      tx[key] = Number(randomBetween(0.5, Math.random() > 0.85 ? 1800 : 260).toFixed(2))
    } else {
      const anchor = Number(base[key] ?? 0)
      tx[key] = Number((anchor + randomBetween(-1.8, 1.8)).toFixed(6))
    }
  }
  // Occasionally inject stronger anomaly signals.
  if (Math.random() > 0.65) {
    tx.V14 = Number(randomBetween(-7, -2.5).toFixed(6))
    tx.V17 = Number(randomBetween(-6, -1.5).toFixed(6))
    tx.V12 = Number(randomBetween(-5, -1.2).toFixed(6))
    tx.Amount = Number(randomBetween(400, 2500).toFixed(2))
  }
  return toFeatureRecord(tx)
}

export function getScenarioPresets(randomTx?: TransactionFeatures): ScenarioPreset[] {
  return [
    {
      key: 'retail',
      title: 'Everyday Retail Purchase',
      shortTitle: 'Retail Purchase',
      description: 'Low dollar amount, balanced PCA profile. Representative legitimate pattern.',
      expected: 'Legitimate',
      icon: 'shield',
      values: LEGIT_SAMPLE,
    },
    {
      key: 'high_risk',
      title: 'High-Risk Anomalous Transfer',
      shortTitle: 'Anomalous Transfer',
      description: 'Elevated anomaly signals across V14/V17/V12 with suspicious profile.',
      expected: 'Fraudulent',
      icon: 'alert',
      values: FRAUD_SAMPLE,
    },
    {
      key: 'micro',
      title: 'Micro-Authorization Probe',
      shortTitle: 'Micro-Auth Probe',
      description: 'Small card-testing charge with borderline PCA drift and mixed signals.',
      expected: 'Medium Risk',
      icon: 'zap',
      values: BORDERLINE_SAMPLE,
    },
    {
      key: 'random',
      title: 'Random Synthetic Sample',
      shortTitle: 'Random Synthetic',
      description: 'Generates a realistic randomized feature vector and scores immediately.',
      expected: 'Medium Risk',
      icon: 'dice',
      values: randomTx ?? makeRandomSample(),
    },
  ]
}

export const DEMO_BATCH: TransactionFeatures[] = [
  { ...LEGIT_SAMPLE, Time: 120, Amount: 24.99 },
  { ...LEGIT_SAMPLE, Time: 3400, Amount: 89.5, V4: 1.1, V14: -0.8 },
  { ...BORDERLINE_SAMPLE, Time: 9000, Amount: 1.99 },
  { ...FRAUD_SAMPLE, Time: 15400, Amount: 0.0 },
  { ...LEGIT_SAMPLE, Time: 22000, Amount: 42.1, V2: -0.4, V11: -0.2 },
  { ...BORDERLINE_SAMPLE, Time: 30120, Amount: 12.49, V10: -1.2, V12: -1.8, V14: -2.2 },
  { ...FRAUD_SAMPLE, Time: 45200, Amount: 350.0, V14: -6.1, V17: -4.2, V12: -3.9 },
  { ...LEGIT_SAMPLE, Time: 50800, Amount: 15.0, V1: -0.8, V3: 1.4 },
  { ...BORDERLINE_SAMPLE, Time: 77400, Amount: 4.99, V4: 1.9, V14: -1.3 },
  { ...FRAUD_SAMPLE, Time: 88800, Amount: 999.99, V10: -4.1, V12: -5.8, V14: -7.2, V17: -5.5 },
  { ...LEGIT_SAMPLE, Time: 100200, Amount: 63.75, V7: 0.1, V9: 0.4 },
  { ...BORDERLINE_SAMPLE, Time: 140000, Amount: 19.95, V11: 1.4, V16: -1.1, V17: -1.4 },
]
