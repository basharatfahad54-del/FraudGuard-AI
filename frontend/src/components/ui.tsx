import type { ReactNode } from 'react'
import { AlertTriangle, CheckCircle2, Info, Loader2 } from 'lucide-react'

export function Card({
  children,
  className = '',
}: {
  children: ReactNode
  className?: string
}) {
  return <div className={`glass-card rounded-2xl ${className}`}>{children}</div>
}

export function SectionLabel({ children, className = '' }: { children: ReactNode; className?: string }) {
  return (
    <div className={`text-[11px] font-semibold tracking-[0.22em] text-[#8B98A8] uppercase ${className}`}>
      {children}
    </div>
  )
}

export function Badge({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: ReactNode
  tone?: 'ok' | 'warn' | 'danger' | 'neutral' | 'info'
  className?: string
}) {
  const styles = {
    ok: 'text-[#10B981] bg-[#10B981]/10 border-[#10B981]/25',
    warn: 'text-[#FFB800] bg-[#FFB800]/10 border-[#FFB800]/25',
    danger: 'text-[#FF2E63] bg-[#FF2E63]/10 border-[#FF2E63]/25',
    neutral: 'text-[#C8D3DE] bg-white/[0.04] border-white/10',
    info: 'text-[#00F5D4] bg-[#00F5D4]/10 border-[#00F5D4]/25',
  } as const
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${styles[tone]} ${className}`}>
      {children}
    </span>
  )
}

export function Button({
  children,
  onClick,
  type = 'button',
  variant = 'primary',
  className = '',
  disabled = false,
}: {
  children: ReactNode
  onClick?: () => void
  type?: 'button' | 'submit'
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger'
  className?: string
  disabled?: boolean
}) {
  const styles = {
    primary:
      'bg-[#00F5D4] text-[#071018] hover:bg-[#2CFFE3] shadow-[0_0_24px_rgba(0,245,212,0.22)] border-transparent',
    secondary:
      'bg-white/[0.04] text-white border-white/10 hover:bg-white/[0.08] hover:border-[#00F5D4]/25',
    ghost: 'bg-transparent text-[#9AA8B8] border-transparent hover:text-white hover:bg-white/[0.04]',
    danger:
      'bg-[#FF2E63]/12 text-[#FF7A9A] border-[#FF2E63]/30 hover:bg-[#FF2E63]/18',
  } as const
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 rounded-xl border px-4 py-2.5 text-sm font-semibold transition-all duration-300 disabled:cursor-not-allowed disabled:opacity-55 ${styles[variant]} ${className}`}
    >
      {children}
    </button>
  )
}

export function Spinner({ label = 'Loading...' }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-sm text-[#9AA8B8]" role="status" aria-live="polite">
      <Loader2 className="h-4 w-4 animate-spin text-[#00F5D4]" />
      <span>{label}</span>
    </div>
  )
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <div className="rounded-2xl border border-dashed border-white/10 bg-white/[0.02] px-6 py-10 text-center">
      <div className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-white/[0.04] text-[#8B98A8]">
        <Info className="h-5 w-5" />
      </div>
      <h3 className="text-base font-semibold text-white">{title}</h3>
      {description && <p className="mx-auto mt-2 max-w-xl text-sm text-[#8B98A8]">{description}</p>}
      {action && <div className="mt-5 flex justify-center">{action}</div>}
    </div>
  )
}

export function InlineNotice({
  tone = 'info',
  title,
  children,
}: {
  tone?: 'info' | 'warn' | 'danger' | 'ok'
  title?: string
  children: ReactNode
}) {
  const styles = {
    info: 'border-[#00F5D4]/20 bg-[#00F5D4]/[0.05] text-[#CFEDEA]',
    warn: 'border-[#FFB800]/25 bg-[#FFB800]/[0.06] text-[#F6E7BF]',
    danger: 'border-[#FF2E63]/25 bg-[#FF2E63]/[0.06] text-[#FFD7E1]',
    ok: 'border-[#10B981]/25 bg-[#10B981]/[0.06] text-[#D4F5E8]',
  } as const
  const Icon = tone === 'danger' ? AlertTriangle : tone === 'ok' ? CheckCircle2 : Info
  const iconColor = tone === 'danger' ? 'text-[#FF2E63]' : tone === 'ok' ? 'text-[#10B981]' : tone === 'warn' ? 'text-[#FFB800]' : 'text-[#00F5D4]'
  return (
    <div className={`flex gap-3 rounded-xl border px-4 py-3 text-sm ${styles[tone]}`}>
      <Icon className={`mt-0.5 h-4 w-4 flex-none ${iconColor}`} />
      <div>
        {title && <div className="mb-0.5 font-semibold text-white">{title}</div>}
        <div className="text-sm leading-6">{children}</div>
      </div>
    </div>
  )
}

export function MetricCard({
  label,
  value,
  sub,
  tone = 'default',
}: {
  label: string
  value: ReactNode
  sub?: ReactNode
  tone?: 'default' | 'cyan' | 'emerald' | 'crimson' | 'amber'
}) {
  const toneClass = {
    default: 'text-white',
    cyan: 'text-[#00F5D4]',
    emerald: 'text-[#10B981]',
    crimson: 'text-[#FF2E63]',
    amber: 'text-[#FFB800]',
  }[tone]
  return (
    <Card className="p-5">
      <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#8B98A8]">{label}</div>
      <div className={`mt-3 text-2xl font-semibold tracking-tight metric-value-tabular ${toneClass}`}>{value}</div>
      {sub && <div className="mt-2 text-xs leading-5 text-[#8B98A8]">{sub}</div>}
    </Card>
  )
}

export function PageIntro({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string
  title: string
  description?: string
  actions?: ReactNode
}) {
  return (
    <div className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
      <div>
        {eyebrow && <SectionLabel className="mb-3">{eyebrow}</SectionLabel>}
        <h1 className="text-3xl font-semibold tracking-tight text-white">{title}</h1>
        {description && <p className="mt-2 max-w-3xl text-sm leading-6 text-[#8B98A8]">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
    </div>
  )
}
