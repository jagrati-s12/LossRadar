import React, { useState } from 'react'
import { X, Copy, Check, CheckCircle2, AlertTriangle, TrendingUp } from 'lucide-react'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  Line,
  ComposedChart,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'
import { Badge, RiskGauge, MetricBar, DriverList } from './ui'
import { formatINR, formatKwh, formatPct, shortAgeLabel } from '../lib/format'

export function FeederDrawer({ row, history, onClose, approvals, onApprove }) {
  const [officer, setOfficer] = useState('')
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const [justApproved, setJustApproved] = useState(null)

  if (!row) return null

  const fid = String(row.feeder_mask_id)
  const month = String(row.month || row.forecast_month || '')
  const isAnom = Number(row.anomaly_flag) === 1
  const isStale = Boolean(row.is_stale)
  const existing = approvals.find((a) => a.feeder_mask_id === fid && a.target_month === month)
  const activeApproval = existing || justApproved

  const chartData = (history || []).map((h) => ({
    month: h.m.slice(2, 7),
    fullMonth: h.m,
    input: h.in,
    billed: h.bl,
    pred: h.p,
    actual: h.a,
  }))

  const beVal = Number(row.pred_billing_efficiency_pct ?? Math.max(0, 100 - Number(row.pred_atc_loss_pct || 0)))
  const ceVal = Number(row.pred_collection_efficiency_pct ?? 94)

  const handleApprove = (e) => {
    e.preventDefault()
    if (!officer.trim()) {
      setError('Enter the approving officer name first.')
      return
    }
    setError('')
    const rec = onApprove({
      feeder_mask_id: fid,
      feeder_name: String(row.feeder_name),
      target_month: month,
      officer_name: officer.trim(),
      pred_atc_loss_pct: Number(row.pred_atc_loss_pct),
      revenue_at_risk_inr: Number(row.revenue_at_risk_inr),
      reasons: String(row.top_shap_reasons || ''),
    })
    setJustApproved(rec)
    setOfficer('')
  }

  const brief = activeApproval
    ? `LossRadar Field Brief [${activeApproval.approval_id}]\nFeeder: ${fid} — ${row.feeder_name} (${month})\nPredicted Loss: ${formatPct(row.pred_atc_loss_pct)} | Risk: ${formatINR(row.revenue_at_risk_inr)}\nWhy Visit: ${row.top_shap_reasons || 'Flagged by model'}\nApproved By: ${activeApproval.officer_name}`
    : ''

  const copyBrief = () => {
    navigator.clipboard?.writeText(brief)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs" onClick={onClose} />
      <div className="relative z-10 flex h-full w-full max-w-2xl flex-col bg-white dark:bg-[#0c1222] border-l border-slate-200 dark:border-slate-800 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-slate-200 dark:border-slate-800 px-5 py-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs font-bold text-slate-500 dark:text-slate-400">#{row.visit_rank} · {fid}</span>
              <Badge tone={isAnom ? 'bad' : 'ok'}>
                {isAnom ? <><AlertTriangle className="h-3 w-3" /> Anomaly</> : <><CheckCircle2 className="h-3 w-3" /> Normal</>}
              </Badge>
              {row.reading_status && (
                <Badge tone={isStale ? 'warn' : 'info'}>{shortAgeLabel(row.reading_status)}</Badge>
              )}
            </div>
            <h3 className="mt-1 text-lg font-bold text-slate-900 dark:text-white truncate">{row.feeder_name}</h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {row.prediction_source === 'next_month_forecast' ? 'Past-loss forecast' : row.prediction_source === 'unseen_feeder_estimate' ? 'Unseen feeder estimate' : 'Historical estimate'} · {month} · {chartData.length} mo history
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
            aria-label="Close feeder drawer"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
          {/* Top 2-card summary */}
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/70 p-4">
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">AT&amp;C Risk Index</div>
              <RiskGauge value={row.pred_atc_loss_pct} />
              <div className="mt-3 space-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-2.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500 dark:text-slate-400">Prior Actual Loss</span>
                  <span className="font-semibold text-slate-900 dark:text-white tabular-nums">
                    {row.last_actual_loss_pct != null ? formatPct(row.last_actual_loss_pct) : 'N/A (unseen)'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500 dark:text-slate-400">Input Energy</span>
                  <span className="font-semibold text-slate-900 dark:text-white tabular-nums">{formatKwh(row.input_energy_kwh)}</span>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/70 p-4 flex flex-col justify-between">
              <div>
                <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Efficiency &amp; Impact</div>
                <div className="space-y-3">
                  <MetricBar label="Billing Efficiency" value={beVal} color="bg-teal-500" />
                  <MetricBar label="Collection Efficiency" value={ceVal} color="bg-blue-500" />
                </div>
              </div>
              <div className="mt-3 space-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-2.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500 dark:text-slate-400">Money at Risk</span>
                  <span className="font-bold text-slate-900 dark:text-white tabular-nums">{formatINR(row.revenue_at_risk_inr)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500 dark:text-slate-400">Est. 0.2% Recovery</span>
                  <span className="font-bold text-teal-600 dark:text-teal-400 tabular-nums">{formatINR(row.estimated_pilot_recovery_inr)}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Reasons */}
          <div>
            <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Why Flagged (Plain English)</div>
            <DriverList reasons={row.top_shap_reasons} />
          </div>

          {/* Charts */}
          {chartData.length > 0 && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4">
                <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
                  <TrendingUp className="h-3.5 w-3.5 text-blue-500" />
                  Input vs. Billed Energy (kWh)
                </div>
                <div className="h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" />
                      <XAxis dataKey="month" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                      <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} tickFormatter={(v) => `${(v / 1e6).toFixed(1)}M`} width={42} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }}
                        formatter={(v, name) => [`${Math.round(v).toLocaleString('en-IN')} kWh`, name]}
                      />
                      <Area type="monotone" dataKey="input" name="Input" stroke="#3b82f6" fill="rgba(59,130,246,0.15)" strokeWidth={2} />
                      <Area type="monotone" dataKey="billed" name="Billed" stroke="#14b8a6" fill="rgba(20,184,166,0.15)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4">
                <div className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-200">Monthly AT&amp;C Loss (%)</div>
                <div className="h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" />
                      <XAxis dataKey="month" tick={{ fontSize: 10, fill: '#94a3b8' }} />
                      <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} tickFormatter={(v) => `${v}%`} width={36} domain={[0, 100]} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }}
                        formatter={(v, name) => [`${Number(v).toFixed(1)}%`, name]}
                      />
                      <Bar dataKey="pred" name="Predicted" fill="#ef4444" radius={[4, 4, 0, 0]} fillOpacity={0.8} />
                      <Line type="monotone" dataKey="actual" name="Actual" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Quick-Approve + Copy Brief */}
          <div className="rounded-xl border border-blue-500/25 bg-blue-500/5 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-blue-600 dark:text-blue-400">Quick-Approve for Field Dispatch</div>
            {!activeApproval ? (
              <form onSubmit={handleApprove} className="mt-2.5 flex flex-col gap-2 sm:flex-row">
                <input
                  type="text"
                  value={officer}
                  onChange={(e) => setOfficer(e.target.value)}
                  placeholder="Approving Officer Name (e.g. S. Mohanty, SDO)"
                  className="flex-1 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
                />
                <button
                  type="submit"
                  className="rounded-lg bg-gradient-to-r from-blue-600 to-teal-500 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:opacity-95 whitespace-nowrap"
                >
                  Approve Visit
                </button>
              </form>
            ) : (
              <div className="mt-2.5 space-y-2.5">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                    ✓ Approved ({activeApproval.approval_id}) by {activeApproval.officer_name}
                  </span>
                  <button
                    onClick={copyBrief}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-slate-700 dark:text-slate-200 hover:border-teal-500"
                  >
                    {copied ? <><Check className="h-3 w-3 text-emerald-500" /> Copied</> : <><Copy className="h-3 w-3" /> Copy WhatsApp Brief</>}
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-lg bg-slate-900 p-3 text-[11px] leading-relaxed text-slate-200 font-mono whitespace-pre-wrap">{brief}</pre>
              </div>
            )}
            {error && <p className="mt-2 text-xs font-medium text-rose-500">{error}</p>}
          </div>
        </div>
      </div>
    </div>
  )
}
