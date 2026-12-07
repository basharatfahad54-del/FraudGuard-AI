import { Database, Lock, Server, ShieldAlert } from 'lucide-react'
import { Card, InlineNotice, PageIntro, SectionLabel } from '../components/ui'

export default function About() {
  return (
    <div className="space-y-6">
      <PageIntro
        eyebrow="Project context"
        title="About the Project"
        description="FraudGuard AI is an academic credit-card fraud detection prototype that combines a saved machine-learning pipeline with a real-time analyst workspace."
      />

      <InlineNotice tone="warn" title="Academic prototype disclaimer">
        FraudGuard AI is for educational and research demonstration only. It must not be used for real banking, payment authorization,
        account blocking, or production fraud decisions. Predictions can be wrong.
      </InlineNotice>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="relative overflow-hidden p-6">
          <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">01</div>
          <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#00F5D4]/20 bg-[#00F5D4]/[0.08] text-[#00F5D4]">
            <Server className="h-5 w-5" />
          </div>
          <SectionLabel>System architecture</SectionLabel>
          <h2 className="mt-3 text-xl font-semibold text-white">End-to-end scoring flow</h2>
          <ul className="mt-4 space-y-3 text-sm leading-6 text-[#A8B6C7]">
            <li><span className="text-white">Frontend:</span> React + Vite + TypeScript workspace for scenario scoring, batch scans, analytics, and history.</li>
            <li><span className="text-white">Backend:</span> FastAPI serves <code className="text-[#D7E2EE]">/api/health</code>, <code className="text-[#D7E2EE]">/api/model-info</code>, <code className="text-[#D7E2EE]">/api/predict</code>, <code className="text-[#D7E2EE]">/api/predict/batch</code>, <code className="text-[#D7E2EE]">/api/metrics</code>.</li>
            <li><span className="text-white">Model service:</span> loads the saved <code className="text-[#D7E2EE]">model_pipeline.joblib</code> and returns calibrated fraud probability + class.</li>
          </ul>
        </Card>

        <Card className="relative overflow-hidden p-6">
          <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">02</div>
          <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#10B981]/20 bg-[#10B981]/[0.08] text-[#10B981]">
            <Lock className="h-5 w-5" />
          </div>
          <SectionLabel>PCA privacy & dataset</SectionLabel>
          <h2 className="mt-3 text-xl font-semibold text-white">Anonymized transaction signals</h2>
          <ul className="mt-4 space-y-3 text-sm leading-6 text-[#A8B6C7]">
            <li><span className="text-white">Dataset:</span> ULB/Kaggle credit card fraud dataset structure (anonymized features).</li>
            <li><span className="text-white">Features:</span> <code className="text-[#D7E2EE]">Time</code>, <code className="text-[#D7E2EE]">V1–V28</code> PCA components, and <code className="text-[#D7E2EE]">Amount</code>.</li>
            <li><span className="text-white">Privacy:</span> PCA components protect original cardholder identity attributes; no raw card numbers are collected by this app.</li>
          </ul>
        </Card>

        <Card className="relative overflow-hidden p-6">
          <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">03</div>
          <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#FFB800]/20 bg-[#FFB800]/[0.08] text-[#FFB800]">
            <Database className="h-5 w-5" />
          </div>
          <SectionLabel>Technology stack</SectionLabel>
          <h2 className="mt-3 text-xl font-semibold text-white">Built for clarity</h2>
          <ul className="mt-4 space-y-3 text-sm leading-6 text-[#A8B6C7]">
            <li><span className="text-white">Machine learning:</span> scikit-learn Random Forest pipeline, saved evaluation artifacts.</li>
            <li><span className="text-white">API:</span> FastAPI + Pydantic schemas.</li>
            <li><span className="text-white">UI:</span> React, TypeScript, Vite, Tailwind CSS, Lucide icons, Recharts.</li>
          </ul>
        </Card>
      </div>

      <Card className="p-6">
        <div className="flex items-start gap-4">
          <div className="mt-0.5 rounded-xl border border-[#FF2E63]/20 bg-[#FF2E63]/[0.08] p-3 text-[#FF7A9A]">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white">Responsible use</h2>
            <p className="mt-2 max-w-4xl text-sm leading-7 text-[#A8B6C7]">
              This interface is designed to explain model behavior and support academic evaluation. Real fraud systems require
              regulated data handling, monitoring, human review, fairness testing, adversarial robustness, and production controls.
              The FraudGuard AI workspace intentionally avoids collecting sensitive personal/cardholder information.
            </p>
          </div>
        </div>
      </Card>
    </div>
  )
}
