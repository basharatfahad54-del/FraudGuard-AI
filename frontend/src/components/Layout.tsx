import { NavLink, Outlet, Link } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { checkApiStatus } from '../services/api'
import type { HealthResponse } from '../types/api'

const navItems = [
  { to: '/', label: 'Dashboard', end: true },
  { to: '/detect', label: 'Fraud Detection' },
  { to: '/compare', label: 'Model Comparison' },
  { to: '/about', label: 'About' },
]

export default function Layout() {
  const [status, setStatus] = useState<HealthResponse | null>(null)
  const [checking, setChecking] = useState(true)

  useEffect(() => {
    let mounted = true
    checkApiStatus().then((s) => {
      if (mounted) {
        setStatus(s)
        setChecking(false)
      }
    })
    return () => { mounted = false }
  }, [])

  const apiOnline = !!status?.status
  const modelLoaded = !!status?.model_loaded

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Sidebar navigation">
        <div className="brand">
          <Link to="/" className="brand-link">FraudGuard&nbsp;AI</Link>
          <span className="brand-sub">Academic prototype</span>
        </div>
        <nav className="nav">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className={`dot ${modelLoaded ? 'on' : 'off'}`} aria-hidden="true" />
          Model {modelLoaded ? 'loaded' : 'not loaded'}
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="topbar-left">
            <strong>FraudGuard AI</strong>
            <span className="muted">Credit Card Fraud Detection</span>
          </div>
          <div className="topbar-right" role="status" aria-live="polite">
            {checking ? (
              <span className="badge badge-neutral">Checking API…</span>
            ) : apiOnline ? (
              <span className={`badge ${modelLoaded ? 'badge-ok' : 'badge-warn'}`}>
                API online{status?.model_name ? ` · ${status.model_name}` : ''}
              </span>
            ) : (
              <span className="badge badge-danger">API offline</span>
            )}
          </div>
        </header>
        <main className="content" id="main-content">
          <div className="prototype-banner" role="note">
            Academic prototype — not for real banking or payment decisions.
          </div>
          <Outlet />
        </main>
      </div>
    </div>
  )
}
