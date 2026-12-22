import React from 'react'
import { AlertTriangle, CheckCircle2, Clock, TrendingDown, TrendingUp, Info } from 'lucide-react'

export function KpiCard({ label, value, sub, icon: Icon, accent = 'blue', trend = null }) {
  const accents = {
    blue: 'border-t-blue-500 text-blue-600 dark:text-blue-400',
    teal: 'border-t-teal-500 text-teal-600 dark:text-teal-400',
    amber: 'border-t-amber-500 text-amber-600 dark:text-amber-400',
    rose: 'border-t-rose-500 text-rose-600 dark:text-rose-400',
  }
  const iconBg = {
    blue: 'bg-blue-500/10 text-blue-600 dark:text-blue-400',
    teal: 'bg-teal-500/10 text-teal-600 dark:text-teal-400',
    amber: 'bg-amber-500/10 text-amber-600 dark:text-amber-400',
    rose: 'bg-rose-500/10 text-rose-600 dark:text-rose-400',
  }
  return (
    <div
      className={`rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 border-t-2 ${accents[accent] || accents.blue} p-4 shadow-sm transition-colors`}
    >
      <div className="flex items-start justify-between gap-2">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">{label}</p>
        {Icon && (
          <span className={`inline-flex h-7 w-7 items-center justify-center rounded-lg ${iconBg[accent] || iconBg.blue}`}>
            <Icon className="h-4 w-4" />
          </span>
        )}
      </div>
      <div className="mt-2 text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white tabular-nums">{value}</div>
      {(sub || trend) && (
        <div className="mt-1.5 flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400">
          {trend && (
            <span
              className={`inline-flex items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[11px] font-semibold ${
                trend.tone === 'good'
                  ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                  : trend.tone === 'bad'
                    ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400'
                    : 'bg-slate-500/15 text-slate-600 dark:text-slate-300'
              }`}
            >
              {trend.dir === 'down' ? <TrendingDown className="h-3 w-3" /> : trend.dir === 'up' ? <TrendingUp className="h-3 w-3" /> : null}
              {trend.label}
            </span>
          )}
          {sub && <span className="truncate">{sub}</span>}
        </div>
      )}
    </div>
  )
}

export function Badge({ children, tone = 'neutral', className = '' }) {
  const styles = {
    neutral: 'bg-slate-100 text-slate-700 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
    ok: 'bg-emerald-500/15 text-emerald-700 border-emerald-500/30 dark:text-emerald-300',
    warn: 'bg-amber-500/15 text-amber-700 border-amber-500/30 dark:text-amber-300',
    bad: 'bg-rose-500/15 text-rose-700 border-rose-500/30 dark:text-rose-300',
    info: 'bg-blue-500/15 text-blue-700 border-blue-500/30 dark:text-blue-300',
    teal: 'bg-teal-500/15 text-teal-700 border-teal-500/30 dark:text-teal-300',
  }
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold whitespace-nowrap ${styles[tone] || styles.neutral} ${className}`}>
      {children}
    </span>
  )
}

export function SectionHeader({ title, subtitle, action }) {
  return (
    <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <h2 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">{title}</h2>
        {subtitle && <p className="mt-0.5 text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>}
      </div>
      {action && <div className="flex flex-wrap items-center gap-2">{action}</div>}
    </div>
  )
}

export function RiskGauge({ value }) {
  const clamped = Math.max(0, Math.min(100, Number(value) || 0))
  const band = clamped >= 50 ? { label: 'HIGH RISK', tone: 'bad' } : clamped >= 25 ? { label: 'MODERATE', tone: 'warn' } : { label: 'LOW RISK', tone: 'ok' }
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white tabular-nums">{clamped.toFixed(1)}%</span>
        <Badge tone={band.tone}>{band.label}</Badge>
      </div>
      <div className="relative mt-3 h-3 w-full rounded-full bg-gradient-to-r from-emerald-500 via-amber-400 to-rose-500">
        <span
          className="absolute -top-1 h-5 w-1.5 -translate-x-1/2 rounded-sm bg-white shadow-[0_0_0_2px_rgba(15,23,42,0.75)]"
          style={{ left: `${clamped}%` }}
        />
      </div>
      <div className="mt-1.5 flex justify-between text-[11px] font-medium text-slate-400">
        <span>0% Low</span>
        <span>50%</span>
        <span>100% Severe</span>
      </div>
    </div>
  )
}

export function MetricBar({ label, value, max = 100, color = 'bg-teal-500', displayValue }) {
  const clamped = Math.max(0, Math.min(max, Number(value) || 0))
  const pct = (clamped / max) * 100
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-600 dark:text-slate-300">{label}</span>
        <span className="font-bold text-slate-900 dark:text-white tabular-nums">{displayValue ?? `${clamped.toFixed(1)}%`}</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
        <div className={`h-full rounded-full ${color} transition-all duration-300`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}

export function DriverList({ reasons }) {
  const items = Array.isArray(reasons)
    ? reasons.filter(Boolean)
    : String(reasons || '')
        .split(';')
        .map((s) => s.trim())
        .filter(Boolean)
  if (!items.length) {
    return <p className="text-xs text-slate-500 dark:text-slate-400">Historical feeder profile (baseline estimate)</p>
  }
  return (
    <ul className="space-y-2">
      {items.map((r, i) => {
        const low = r.toLowerCase()
        let Icon = Info
        let color = 'text-blue-500'
        if (low.includes('reduces loss')) {
          Icon = CheckCircle2
          color = 'text-emerald-500'
        } else if (low.includes('increases loss') || low.includes('anomaly')) {
          Icon = AlertTriangle
          color = 'text-rose-500'
        } else if (low.includes('stale') || low.includes('months old')) {
          Icon = Clock
          color = 'text-amber-500'
        }
        return (
          <li
            key={i}
            className="flex items-start gap-2 rounded-lg border border-slate-200/80 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50 px-2.5 py-2 text-xs leading-relaxed text-slate-700 dark:text-slate-200"
          >
            <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${color}`} />
            <span>{r}</span>
          </li>
        )
      })}
    </ul>
  )
}
