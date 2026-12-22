import React, { useState } from 'react'
import { Menu, Sun, Moon, PlugZap, HelpCircle, X, KeyRound, CheckCircle2, AlertCircle } from 'lucide-react'
import { callBackend } from '../lib/api'

export function TopBar({ title, theme, onToggleTheme, onOpenMobile, onOpenSettings, onOpenGuide, apiConnected }) {
  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-3 border-b border-slate-200 dark:border-slate-800/80 bg-white/80 dark:bg-[#090e1a]/80 px-4 sm:px-6 backdrop-blur-md">
      <div className="flex items-center gap-3 min-w-0">
        <button
          onClick={onOpenMobile}
          className="rounded-lg p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 lg:hidden"
          aria-label="Open menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="min-w-0">
          <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-900 dark:text-white truncate">{title}</h1>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <button
          onClick={onOpenGuide}
          className="hidden sm:inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
        >
          <HelpCircle className="h-3.5 w-3.5 text-blue-500" />
          Role Guide
        </button>
        <button
          onClick={onOpenSettings}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
          title="Connect live FastAPI backend"
        >
          <span className={`h-2 w-2 rounded-full ${apiConnected ? 'bg-emerald-500' : 'bg-amber-400'}`} />
          <PlugZap className="h-3.5 w-3.5" />
          <span className="hidden md:inline">{apiConnected ? 'API Connected' : 'Snapshot Mode'}</span>
        </button>
        <button
          onClick={onToggleTheme}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
          aria-label="Toggle theme"
          title="Toggle Dark / Light mode"
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  )
}

export function ApiSettingsModal({ open, onClose, apiConfig, onSave }) {
  const [baseUrl, setBaseUrl] = useState(apiConfig.baseUrl || '')
  const [apiKey, setApiKey] = useState(apiConfig.apiKey || '')
  const [status, setStatus] = useState(null)
  const [testing, setTesting] = useState(false)

  if (!open) return null

  const testConnection = async () => {
    setTesting(true)
    setStatus(null)
    try {
      const cfg = { baseUrl: baseUrl.trim(), apiKey: apiKey.trim() }
      await callBackend('/forecast?limit=1', { config: cfg })
      setStatus({ ok: true, msg: 'Connected! Protected API routes verified.' })
      onSave(cfg)
    } catch (e) {
      setStatus({ ok: false, msg: e.message || 'Connection failed' })
    } finally {
      setTesting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-xs">
      <div className="w-full max-w-md rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-teal-500" />
              FastAPI Backend Connection
            </h3>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Leave blank to browse the exported model snapshot. Keys stay only in your browser session (never committed).
            </p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-3">
          <div>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">Backend Base URL</label>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="http://127.0.0.1:8000 or /api"
              className="mt-1 w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
            />
          </div>
          <div>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">Officer X-API-Key</label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="LOSSRADAR_API_KEY value"
              className="mt-1 w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
            />
          </div>
          {status && (
            <div className={`flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium ${status.ok ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-300' : 'bg-rose-500/15 text-rose-600 dark:text-rose-300'}`}>
              {status.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
              <span>{status.msg}</span>
            </div>
          )}
        </div>

        <div className="mt-5 flex items-center justify-end gap-2">
          <button
            onClick={() => {
              onSave({ baseUrl: '', apiKey: '' })
              setBaseUrl('')
              setApiKey('')
              setStatus(null)
            }}
            className="rounded-lg px-3 py-2 text-xs font-semibold text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            Reset to Snapshot
          </button>
          <button
            onClick={testConnection}
            disabled={testing}
            className="rounded-lg bg-gradient-to-r from-blue-600 to-teal-500 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:opacity-95 disabled:opacity-60"
          >
            {testing ? 'Testing...' : 'Test & Save'}
          </button>
        </div>
      </div>
    </div>
  )
}

export function RoleGuideModal({ open, onClose, onNavigate }) {
  if (!open) return null
  const roles = [
    {
      role: 'Inspection Squad',
      color: 'from-blue-600 to-cyan-500',
      steps: 'Open Visit List, click Top 10 Urgent (fresh meters only), download the printable Field Dispatch Sheet, inspect the feeder, and log actual findings in Squad Logger.',
      cta: 'Go to Visit List',
      target: 'visit-list',
    },
    {
      role: 'Section / Circle Officer (SDO)',
      color: 'from-teal-500 to-emerald-500',
      steps: 'Inspect any feeder drawer and click Approve for Visit (generates a copy-ready WhatsApp brief), or filter Section Risk by your Circle to plan enforcement teams.',
      cta: 'Go to Section Risk',
      target: 'section-risk',
    },
    {
      role: 'Circle Manager',
      color: 'from-amber-500 to-orange-500',
      steps: 'Review chronic loss zones on Area Risk Map, score custom meter readings in Live Predictor, and monitor recovered ₹ and honest accuracy metrics.',
      cta: 'Go to Area Risk Map',
      target: 'area-map',
    },
  ]
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-xs">
      <div className="w-full max-w-3xl rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h3 className="text-lg font-bold text-slate-900 dark:text-white">How TPCODL Teams Use LossRadar</h3>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Built for utility engineers, SDOs, and field inspection squads — not household consumers.
            </p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800">
            <X className="h-5 w-5" />
          </button>
        </div>
        <div className="mt-5 grid gap-4 md:grid-cols-3">
          {roles.map((r) => (
            <div key={r.role} className="flex flex-col rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/40 p-4">
              <span className={`inline-block w-fit rounded-full bg-gradient-to-r ${r.color} px-2.5 py-0.5 text-[11px] font-bold text-white`}>
                {r.role}
              </span>
              <p className="mt-3 flex-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{r.steps}</p>
              <button
                onClick={() => {
                  onNavigate(r.target)
                  onClose()
                }}
                className="mt-4 w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:border-teal-500"
              >
                {r.cta}
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
