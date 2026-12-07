import { Link, useOutletContext } from 'react-router-dom'
import { ArrowRight, BarChart3, CheckCircle2, Shield, Sparkles, Zap } from 'lucide-react'
import type { ShellContext } from '../components/Layout'

function RadarVisual() {
  return (
    <div className="relative mx-auto flex aspect-square w-full max-w-[420px] items-center justify-center">
      <div className="absolute inset-[8%] radar-ring" />
      <div className="absolute inset-[18%] radar-ring radar-ring-delay-1" />
      <div className="absolute inset-[30%] radar-ring radar-ring-delay-2" />
      <div className="absolute inset-[42%] radar-ring radar-ring-delay-3" />
      <div className="absolute inset-[20%] rounded-full border border-[#00F5D4]/10 bg-[radial-gradient(circle_at_center,rgba(0,245,212,0.12),rgba(14,20,32,0.0)_62%)]" />
      <div className="absolute inset-[40%] rounded-full border border-[#00F5D4]/20 bg-[#08131A] shadow-[0_0_50px_rgba(0,245,212,0.18)]" />
      <div className="relative z-10 flex h-28 w-28 items-center justify-center rounded-full border border-[#00F5D4]/30 bg-[#0A1820] shadow-[0_0_40px_rgba(0,245,212,0.20)] sm:h-32 sm:w-32">
        <div className="absolute inset-2 rounded-full border border-[#00F5D4]/10" />
        <Shield className="h-12 w-12 text-[#00F5D4] sm:h-14 sm:w-14" />
      </div>
      <div className="absolute right-[8%] top-[14%] z-10 rounded-full border border-[#00F5D4]/20 bg-[#0C1720]/95 px-3 py-1.5 text-[11px] font-semibold tracking-[0.12em] text-[#BFEFE7] shadow-[0_0_20px_rgba(0,245,212,0.10)]">
        MODEL v1.0.0 · RF
      </div>
      <div className="absolute bottom-[10%] left-[6%] z-10 rounded-xl border border-white/[0.08] bg-[#0B131D]/95 px-3 py-2 text-xs text-[#9AA8B8]">
        <div className="text-[10px] uppercase tracking-[0.16em] text-[#6F7E91]">Inference</div>
        <div className="mt-1 font-semibold text-white">Sub-second scoring</div>
      </div>
    </div>
  )
}

export default function Overview() {
  const { health, modelInfo } = useOutletContext<ShellContext>()
  const apiOnline = !!health?.status
  const modelLoaded = !!health?.model_loaded
  const modelName = modelInfo?.model_name ?? health?.model_name ?? 'Random Forest'
  const threshold = modelInfo?.threshold ?? 0.5

  return (
    <div className="space-y-6">
      {/* Hero */}
      <section className="glass-card relative overflow-hidden rounded-2xl border border-white/[0.07] bg-[#0E1420] p-8 lg:p-10">
        <div className="pointer-events-none absolute inset-0 surface-grid opacity-40" />
        <div className="pointer-events-none absolute -right-16 -top-16 h-72 w-72 rounded-full bg-[#00F5D4]/[0.06] blur-3xl" />
        <div className="relative grid items-center gap-10 lg:grid-cols-[1.1fr_0.9fr]">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-[#00F5D4]/20 bg-[#00F5D4]/[0.06] px-3 py-1.5 text-[11px] font-semibold tracking-[0.2em] text-[#9FF7E9]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#00F5D4] shadow-[0_0_10px_rgba(0,245,212,0.9)]" />
              REAL-TIME FRAUD INTELLIGENCE
            </div>

            <h1 className="mt-6 max-w-3xl text-4xl font-semibold tracking-tight text-white lg:text-5xl lg:leading-[1.08]">
              Turn transaction signals into{' '}
              <span className="text-[#00F5D4] drop-shadow-[0_0_18px_rgba(0,245,212,0.35)]">instant decisions.</span>
            </h1>

            <p className="mt-5 max-w-2xl text-base leading-7 text-[#9AA8B8]">
              Inspect anonymized transaction telemetry and score fraud risk in milliseconds using the project's saved
              Random Forest machine-learning pipeline.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-xl bg-[#00F5D4] px-5 py-3 text-sm font-semibold text-[#080C14] shadow-[0_0_24px_rgba(0,245,212,0.22)] transition-all duration-300 hover:bg-[#2CFFE3] hover:shadow-[0_0_30px_rgba(0,245,212,0.30)]"
              >
                Explore dashboard
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/predict"
                className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-5 py-3 text-sm font-semibold text-white transition-all duration-300 hover:border-[#00F5D4]/25 hover:bg-white/[0.07]"
              >
                <Sparkles className="h-4 w-4 text-[#00F5D4]" />
                Run a prediction
              </Link>
            </div>

            <div className="mt-8 flex flex-wrap gap-x-6 gap-y-3 text-sm text-[#A8B6C7]">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[#10B981]" />
                <span>Saved ML pipeline</span>
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[#10B981]" />
                <span>30 PCA &amp; amount features</span>
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[#10B981]" />
                <span>Sub-second inference</span>
              </div>
            </div>
          </div>

          <div className="lg:pl-4">
            <RadarVisual />
          </div>
        </div>
      </section>

      {/* Live system status strip */}
      <section className="glass-card flex flex-wrap items-center gap-x-5 gap-y-3 rounded-2xl border border-white/[0.07] px-5 py-4">
        <div className="flex items-center gap-2 text-sm">
          <span className={`h-2 w-2 rounded-full ${apiOnline ? 'bg-[#10B981] shadow-[0_0_10px_rgba(16,185,129,0.8)]' : 'bg-[#FFB800] shadow-[0_0_10px_rgba(255,184,0,0.7)]'}`} />
          <span className={apiOnline ? 'text-[#D7F6EA]' : 'text-[#F6E7BF]'}>
            {apiOnline ? 'API connected' : 'API offline / fallback mode'}
          </span>
        </div>
        <span className="hidden h-4 w-px bg-white/10 sm:block" />
        <div className="flex items-center gap-2 text-sm text-[#A8B6C7]">
          <span className={`h-2 w-2 rounded-full ${modelLoaded ? 'bg-[#10B981]' : 'bg-[#7F8C9D]'}`} />
          <span>
            Model {modelLoaded ? 'available' : 'status unknown'} ({modelName})
          </span>
        </div>
        <span className="hidden h-4 w-px bg-white/10 sm:block" />
        <div className="flex items-center gap-2 text-sm text-[#A8B6C7]">
          <span className="h-2 w-2 rounded-full bg-[#00F5D4]" />
          <span>Threshold {threshold.toFixed(2)}</span>
        </div>
        <div className="ml-auto text-xs text-[#6F7E91]">
          {health?.model_error ? `Backend note: ${health.model_error}` : 'Live status from /health and /model-info'}
        </div>
      </section>

      {/* Bento */}
      <section>
        <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="text-[11px] font-semibold tracking-[0.22em] text-[#7F8C9D] uppercase">A practical workspace</div>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-white">Built around the evidence</h2>
          </div>
          <p className="max-w-xl text-sm text-[#8B98A8]">
            From instant scoring to model evidence, every surface is designed for fast, defensible decisions.
          </p>
        </div>

        <div className="grid gap-4 lg:grid-cols-3">
          <article className="glass-card group relative overflow-hidden rounded-2xl border border-white/[0.07] p-6 transition-all duration-300 hover:-translate-y-0.5 hover:border-[#00F5D4]/20 hover:bg-[#141C2B]">
            <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">01</div>
            <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#00F5D4]/20 bg-[#00F5D4]/[0.08] text-[#00F5D4]">
              <Zap className="h-5 w-5" />
            </div>
            <h3 className="text-lg font-semibold text-white">1-Click Scenario Engine</h3>
            <p className="mt-3 text-sm leading-6 text-[#8B98A8]">
              Run instant fraud checks on realistic retail, high-value, and anomalous patterns with zero manual data entry.
            </p>
            <div className="mt-5 text-xs font-medium tracking-wide text-[#00F5D4]">Instant load + score</div>
          </article>

          <article className="glass-card group relative overflow-hidden rounded-2xl border border-white/[0.07] p-6 transition-all duration-300 hover:-translate-y-0.5 hover:border-[#10B981]/20 hover:bg-[#141C2B]">
            <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">02</div>
            <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#10B981]/20 bg-[#10B981]/[0.08] text-[#10B981]">
              <Shield className="h-5 w-5" />
            </div>
            <h3 className="text-lg font-semibold text-white">Saved ML Pipeline</h3>
            <p className="mt-3 text-sm leading-6 text-[#8B98A8]">
              Score transactions directly through the trained <span className="text-[#D7E2EE]">model_pipeline.joblib</span> artifact with calibrated probabilities.
            </p>
            <div className="mt-5 text-xs font-medium tracking-wide text-[#10B981]">Real backend inference</div>
          </article>

          <article className="glass-card group relative overflow-hidden rounded-2xl border border-white/[0.07] p-6 transition-all duration-300 hover:-translate-y-0.5 hover:border-[#FFB800]/20 hover:bg-[#141C2B]">
            <div className="absolute right-5 top-4 text-5xl font-semibold tracking-tight text-white/[0.05]">03</div>
            <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#FFB800]/20 bg-[#FFB800]/[0.08] text-[#FFB800]">
              <BarChart3 className="h-5 w-5" />
            </div>
            <h3 className="text-lg font-semibold text-white">Evidence-Led Analytics</h3>
            <p className="mt-3 text-sm leading-6 text-[#8B98A8]">
              Audit precision-recall curves, confusion matrices, and top PCA risk drivers (<span className="text-[#D7E2EE]">V14, V17, V12</span>).
            </p>
            <div className="mt-5 text-xs font-medium tracking-wide text-[#FFB800]">Metrics from saved artifacts</div>
          </article>
        </div>
      </section>

      {/* Guidance callout */}
      <div className="flex items-center gap-3 rounded-xl border border-[#00F5D4]/12 bg-[#00F5D4]/[0.04] px-4 py-3 text-sm text-[#CFEDEA]">
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#00F5D4]/10 text-[#00F5D4]">🧭</span>
        <p>
          <span className="font-semibold text-white">Start with Fraud Prediction</span> to test real-time 1-click scoring.
        </p>
        <Link to="/predict" className="ml-auto hidden text-sm font-medium text-[#00F5D4] hover:underline sm:inline">
          Open Fraud Prediction →
        </Link>
      </div>
    </div>
  )
}
