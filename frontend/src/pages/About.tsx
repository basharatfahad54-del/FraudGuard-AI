import { Card, PageHeader } from '../components/ui'

export default function About() {
  return (
    <div>
      <PageHeader title="About FraudGuard AI" subtitle="Intelligent Credit Card Fraud Detection System — academic prototype" />
      <Card title="Problem">
        <p>
          Credit card fraud causes financial loss for cardholders and institutions. FraudGuard AI trains supervised ML classifiers to
          identify transactions that are likely legitimate or potentially fraudulent. It is an academic prototype, not a production
          banking or payment authorization system.
        </p>
      </Card>

      <Card title="Dataset">
        <p>
          Credit Card Fraud Detection dataset (commonly distributed via Kaggle: mlg-ulb/creditcardfraud). Verified schema:
          284,807 rows × 31 columns; `Time`, `V1`–`V28`, `Amount`, `Class`; no missing values; 1,081 duplicate rows (removed before
          splitting); Class 0 = legitimate, Class 1 = fraudulent (~0.173% fraud). `V1`–`V28` are anonymized PCA components; `Time` is
          seconds since first transaction; `Amount` is transaction amount. No real cardholder data.
        </p>
        <p className="muted small">Confirm dataset license/usage terms and instructor approval before submission.</p>
      </Card>

      <Card title="Target labels">
        <ul><li><strong>0 / Legitimate</strong></li><li><strong>1 / Potentially fraudulent</strong></li></ul>
      </Card>

      <Card title="Algorithms">
        <ul>
          <li>Logistic Regression</li><li>Decision Tree Classifier</li><li>Random Forest Classifier</li>
          <li>Support Vector Machine (implemented as LinearSVC for scale)</li><li>XGBoost Classifier</li>
        </ul>
      </Card>

      <Card title="Technology stack">
        <ul>
          <li>ML: Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, Joblib</li>
          <li>Backend: FastAPI, Pydantic, Uvicorn</li>
          <li>Frontend: React, Vite, TypeScript, React Router, Recharts</li>
        </ul>
      </Card>

      <Card title="Limitations">
        <ul>
          <li>Predictions can be wrong; do not use as the sole basis for financial decisions.</li>
          <li>Severe class imbalance; accuracy can be misleading. Use recall/precision/F1/ROC-AUC/PR-AUC.</li>
          <li>Single split/seed; temporal drift not evaluated. Stratified random split used.</li>
          <li>No real card numbers or cardholder data processed. No live payment integration. No regulatory compliance claimed.</li>
          <li>Project authorship/academic details omitted unless supplied.</li>
        </ul>
      </Card>
    </div>
  )
}
