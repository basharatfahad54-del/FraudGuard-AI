import { useEffect, useMemo, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  BookOpen,
  CircleDot,
  History,
  LayoutDashboard,
  Menu,
  Radar,
  ScanSearch,
  Shield,
  X,
  Zap,
} from 'lucide-react'
import { api } from '../services/api'
import type { HealthResponse, ModelInfo } from '../types/api'

export interface ShellContext {
  health: HealthResponse | null
  modelInfo: ModelInfo | null
  loadingShell: boolean
  refreshShell: () => Promise<void>
}

const navItems = [
  { to: '/', label: 'Overview', icon: Radar, end: true, section: 'WORKSPACE' },
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard, section: 'WORKSPACE' },
  { to: '/predict', label: 'Fraud Prediction', icon: ScanSearch, section: 'WORKSPACE' },
  { to: '/batch', label: 'Batch Scanner', icon: CircleDot, section: 'WORKSPACE' },
  { to: '/analytics', label: 'Analytics', icon: BarChart3, section: 'WORKSPACE' },
  { to: '/history', label: 'Prediction History', icon: History, section: 'WORKSPACE' },
  { to: '/about', label: 'About the Project', icon: BookOpen, section: 'WORKSPACE' },
]

function pageName(pathname: string): string {
  const found = navItems.find((item) => (item.end ? pathname === item.to : pathname.startsWith(item.to)))
  return found?.label ?? 'Workspace'
}

export default function Layout() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null)
  const [loadingShell, setLoadingShell] = useState(true)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()
  const navigate = useNavigate()

  const refreshShell = async () => {
    const [healthRes, modelRes] = await Promise.allSettled([api.health(), api.modelInfo()])
    setHealth(healthRes.status === 'fulfilled' ? healthRes.value : null)
    setModelInfo(modelRes.status === 'fulfilled' ? modelRes.value : null)
    setLoadingShell(false)
  }

  useEffect(() => {
    void refreshShell()
    const id = window.setInterval(() => {
      void refreshShell()
    }, 30000)
    return () => window.clearInterval(id)
  }, [])

  useEffect(() => {
    setMobileOpen(false)
  }, [location.pathname, location.search])

  const shellContext = useMemo<ShellContext>(
    () => ({ health, modelInfo, loadingShell, refreshShell }),
    [health, modelInfo, loadingShell],
  )

  const apiOnline = !!health?.status
  const modelLoaded = !!health?.model_loaded
  const activeName = pageName(location.pathname)

  const runQuickTest = () => {
    navigate('/predict', { state: { runQuickTest: true, nonce: Date.now() } })
  }

  return (
    <div className="min-h-screen bg-[#080C14] text-[#F3F7FB]">
      <div className="flex min-h-screen">
        {/* Mobile overlay */}
        {mobileOpen && (
          <button
            aria-label="Close navigation"
            className="fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] lg:hidden"
            onClick={() => setMobileOpen(false)}
          />
        )}

        {/* Sidebar */}
        <aside
          className={`fixed inset-y-0 left-0 z-50 flex w-[280px] flex-col border-r border-white/[0.07] bg-[#0E1420] px-4 py-5 transition-transform duration-300 lg:static lg:w-[260px] lg:translate-x-0 ${
            mobileOpen ? 'translate-x-0' : '-translate-x-full'
          }`}
          aria-label="Sidebar navigation"
        >
          <div className="flex items-start justify-between gap-3 px-2">
            <div className="flex items-center gap-3">
              <div className="relative flex h-11 w-11 items-center justify-center rounded-xl border border-[#00F5D4]/25 bg-[#00F5D4]/[0.08] shadow-[0_0_24px_rgba(0,245,212,0.18)]">
                <Shield className="h-5 w-5 text-[#00F5D4]" />
                <span className="absolute -right-1 -top-1 h-2.5 w-2.5 rounded-full bg-[#10B981] shadow-[0_0_10px_rgba(16,185,129,0.9)]" />
              </div>
              <div>
                <div className="flex items-baseline gap-1.5">
                  <span className="text-[15px] font-bold tracking-[0.14em] text-white">FRAUDGUARD</span>
                  <span className="text-[15px] font-bold tracking-[0.14em] text-[#00F5D4]">AI</span>
                </div>
                <div className="mt-1 text-[10px] font-medium tracking-[0.18em] text-[#7F8C9D]">CREDIT RISK INTELLIGENCE</div>
              </div>
            </div>
            <button
              className="rounded-lg border border-white/10 p-2 text-[#9AA8B8] hover:text-white lg:hidden"
              onClick={() => setMobileOpen(false)}
              aria-label="Close menu"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-8 px-2 text-[11px] font-semibold tracking-[0.22em] text-[#6F7E91]">WORKSPACE</div>
          <nav className="mt-3 flex flex-1 flex-col gap-1.5" aria-label="Primary">
            {navItems.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `group flex items-center gap-3 rounded-xl border px-3 py-2.5 text-sm font-medium transition-all duration-300 ${
                      isActive
                        ? 'border-[#00F5D4]/18 bg-[#00F5D4]/[0.08] text-white shadow-[0_0_0_1px_rgba(0,245,212,0.04)]'
                        : 'border-transparent text-[#9AA8B8] hover:border-white/[0.06] hover:bg-white/[0.03] hover:text-white'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      <span className={`flex h-8 w-8 items-center justify-center rounded-lg ${isActive ? 'bg-[#00F5D4]/10 text-[#00F5D4]' : 'bg-white/[0.03] text-[#7F8C9D] group-hover:text-[#CFEDEA]'}`}>
                        <Icon className="h-4 w-4" />
                      </span>
                      <span className="flex-1">{item.label}</span>
                      <span className={`h-1.5 w-1.5 rounded-full transition-all duration-300 ${isActive ? 'bg-[#00F5D4] shadow-[0_0_10px_rgba(0,245,212,0.9)]' : 'bg-transparent'}`} />
                    </>
                  )}
                </NavLink>
              )
            })}
          </nav>

          <div className="mt-6 rounded-2xl border border-white/[0.07] bg-[#0A101A] p-4">
            <div className="flex items-center gap-2">
              <span className={`relative flex h-2.5 w-2.5 rounded-full ${modelLoaded ? 'bg-[#10B981]' : apiOnline ? 'bg-[#FFB800]' : 'bg-[#FF2E63]'}`}>
                <span className={`absolute inline-flex h-full w-full animate-ping rounded-full ${modelLoaded ? 'bg-[#10B981]' : apiOnline ? 'bg-[#FFB800]' : 'bg-[#FF2E63]'} opacity-40`} />
              </span>
              <span className={`text-sm font-medium ${modelLoaded ? 'text-[#10B981]' : apiOnline ? 'text-[#FFB800]' : 'text-[#FF8AA3]'}`}>
                {modelLoaded ? 'Model workspace' : apiOnline ? 'API connected' : 'Workspace offline'}
              </span>
            </div>
            <div className="mt-2 text-xs leading-5 text-[#7F8C9D]">
              {modelLoaded
                ? `${health?.model_name ?? 'Model'} loaded and ready for inference.`
                : apiOnline
                  ? 'Backend reachable, but model is not reported as loaded.'
                  : 'Start the FastAPI backend to enable live scoring.'}
            </div>
            <div className="mt-3 flex items-center gap-2 text-[11px] text-[#6F7E91]">
              <Activity className="h-3.5 w-3.5" />
              <span>{loadingShell ? 'Checking status...' : apiOnline ? 'Health endpoint monitored' : 'Offline fallback mode'}</span>
            </div>
          </div>
        </aside>

        {/* Main */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-30 flex items-center justify-between gap-4 border-b border-white/[0.07] bg-[#080C14]/88 px-4 py-3 backdrop-blur-xl sm:px-6 lg:px-8">
            <div className="flex items-center gap-3">
              <button
                className="rounded-lg border border-white/10 p-2 text-[#9AA8B8] hover:text-white lg:hidden"
                onClick={() => setMobileOpen(true)}
                aria-label="Open menu"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex items-center gap-2 text-sm">
                <span className="text-[#7F8C9D]">Workspace</span>
                <span className="text-[#46566C]">/</span>
                <span className="font-medium text-white">{activeName}</span>
              </div>
            </div>

            <div className="flex items-center gap-3">
              <div className="hidden items-center gap-2 rounded-full border border-white/[0.07] bg-white/[0.02] px-3 py-1.5 text-xs text-[#8B98A8] md:flex">
                <span className={`h-1.5 w-1.5 rounded-full ${modelLoaded ? 'bg-[#10B981]' : apiOnline ? 'bg-[#FFB800]' : 'bg-[#FF2E63]'}`} />
                {modelLoaded ? 'API + model ready' : apiOnline ? 'API online' : 'API offline'}
              </div>
              <button
                onClick={runQuickTest}
                className="inline-flex items-center gap-2 rounded-xl border border-[#00F5D4]/30 bg-[#00F5D4]/[0.06] px-3.5 py-2 text-sm font-semibold text-[#00F5D4] transition-all duration-300 hover:bg-[#00F5D4]/[0.12] hover:shadow-[0_0_24px_rgba(0,245,212,0.16)]"
              >
                <Zap className="h-4 w-4" />
                <span>1-Click Test</span>
              </button>
            </div>
          </header>

          <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <div className="mx-auto w-full max-w-[1520px] page-enter" key={location.pathname}>
              <Outlet context={shellContext} />
            </div>
          </main>
        </div>
      </div>
    </div>
  )
}
