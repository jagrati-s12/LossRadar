import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Search,
  Download,
  FileSpreadsheet,
  Printer,
  Flame,
  AlertTriangle,
  Sparkles,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
  IndianRupee,
  Activity,
  Gauge,
  Zap,
} from 'lucide-react'
import { KpiCard, Badge, SectionHeader } from '../components/ui'
import { formatINR, formatPct, shortAgeLabel, downloadCsv } from '../lib/format'

export function VisitListView({ datasets, meta, onSelectFeeder }) {
  const [source, setSource] = useState('forecast')
  const [histMonth, setHistMonth] = useState('All')
  const [search, setSearch] = useState('')
  const [minAtc, setMinAtc] = useState(0)
  const [hideStale, setHideStale] = useState(false)
  const [preset, setPreset] = useState('all')
  const [page, setPage] = useState(1)
  const pageSize = 25
  const searchRef = useRef(null)

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === '/' && document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'TEXTAREA') {
        e.preventDefault()
        searchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const rawRows = useMemo(() => {
    if (source === 'forecast') return datasets.forecast || []
    if (source === 'val') return datasets.val_board || []
    return datasets.test_board || []
  }, [datasets, source])

  const months = useMemo(() => {
    if (source === 'forecast') return []
    const set = new Set(rawRows.map((r) => String(r.month)))
    return ['All', ...Array.from(set).sort().reverse()]
  }, [rawRows, source])

  const filtered = useMemo(() => {
    const q = search.trim().toUpperCase()
    let rows = rawRows.filter((r) => {
      if (source !== 'forecast' && !q && histMonth !== 'All' && String(r.month) !== histMonth) return false
      if (q) {
        const hitId = String(r.feeder_mask_id || '').toUpperCase().includes(q)
        const hitName = String(r.feeder_name || '').toUpperCase().includes(q)
        if (!hitId && !hitName) return false
      }
      if (minAtc > 0 && Number(r.pred_atc_loss_pct) < minAtc) return false
      if ((hideStale || preset === 'urgent10') && r.is_stale) return false
      if (preset === 'anom' && Number(r.anomaly_flag) !== 1) return false
      if (preset === 'unseen' && r.prediction_source !== 'unseen_feeder_estimate') return false
      return true
    })
    rows = [...rows].sort((a, b) => Number(b.revenue_at_risk_inr || 0) - Number(a.revenue_at_risk_inr || 0))
    if (preset === 'urgent10') rows = rows.slice(0, 10)
    return rows.map((r, i) => ({ ...r, visit_rank: i + 1 }))
  }, [rawRows, source, histMonth, search, minAtc, hideStale, preset])

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize))
  const safePage = Math.min(page, totalPages)
  const visible = filtered.slice((safePage - 1) * pageSize, safePage * pageSize)

  const stats = useMemo(() => {
    if (!filtered.length) return { count: 0, medianAtc: null, risk: 0, rec: 0, anom: 0, stale: 0 }
    const losses = filtered.map((r) => Number(r.pred_atc_loss_pct || 0)).sort((a, b) => a - b)
    const mid = Math.floor(losses.length / 2)
    const medianAtc = losses.length % 2 ? losses[mid] : (losses[mid - 1] + losses[mid]) / 2
    return {
      count: filtered.length,
      medianAtc,
      risk: filtered.reduce((s, r) => s + Number(r.revenue_at_risk_inr || 0), 0),
      rec: filtered.reduce((s, r) => s + Number(r.estimated_pilot_recovery_inr || 0), 0),
      anom: filtered.filter((r) => Number(r.anomaly_flag) === 1).length,
      stale: filtered.filter((r) => Boolean(r.is_stale)).length,
    }
  }, [filtered])

  const exportDispatchSheet = () => {
    const out = filtered.slice(0, 50).map((r) => ({
      'Visit Order': r.visit_rank,
      'Feeder ID': r.feeder_mask_id,
      'Feeder Name': r.feeder_name,
      'Reading Freshness': r.reading_status || r.month,
      'Predicted Loss %': r.pred_atc_loss_pct,
      'Money at Risk (INR)': r.revenue_at_risk_inr,
      'Why Visit (Plain English)': r.top_shap_reasons,
      'Officer Approval (Name/Date)': '',
      'Field Finding (DT/DAE/UUE/FSMTR/NOIRR)': '',
      'Assessed Amount (INR)': '',
      'Amount Recovered (INR)': '',
      'Squad Notes': '',
    }))
    downloadCsv(out, `lossradar_dispatch_sheet_${source}_${meta.feeder_forecast_month}.csv`)
  }

  return (
    <div className="space-y-5">
      {/* KPI strip */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard label="Feeders in View" value={stats.count.toLocaleString('en-IN')} sub={`${stats.anom} anomalies · ${stats.stale} stale`} icon={Zap} accent="blue" />
        <KpiCard label="Median AT&C Loss" value={stats.medianAtc != null ? formatPct(stats.medianAtc) : '—'} sub="Across visible rows" icon={Gauge} accent="amber" />
        <KpiCard label="Money at Risk" value={formatINR(stats.risk, true)} sub="Unbilled + uncollected est." icon={IndianRupee} accent="rose" />
        <KpiCard label="Est. Recovery (0.2%)" value={formatINR(stats.rec, true)} sub="Conservative pilot benchmark" icon={Activity} accent="teal" />
      </div>

      {/* Controls & Presets */}
      <div className="no-print rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-3 shadow-sm">
        {/* Preset Pills */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {[
              { id: 'urgent10', label: 'Top 10 Urgent (Fresh)', icon: Flame, tone: 'bg-rose-500 text-white border-rose-500' },
              { id: 'anom', label: 'Anomalies Only', icon: AlertTriangle, tone: 'bg-amber-500 text-white border-amber-500' },
              { id: 'unseen', label: 'Unseen Feeders', icon: Sparkles, tone: 'bg-blue-600 text-white border-blue-600' },
              { id: 'all', label: 'Show All', icon: RotateCcw, tone: 'bg-slate-800 dark:bg-slate-200 text-white dark:text-slate-900 border-transparent' },
            ].map((p) => {
              const Icon = p.icon
              const active = preset === p.id
              return (
                <button
                  key={p.id}
                  onClick={() => {
                    setPreset(p.id)
                    setPage(1)
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-all ${
                    active
                      ? p.tone
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 text-slate-700 dark:text-slate-200 hover:border-teal-500'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {p.label}
                </button>
              )
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={exportDispatchSheet}
              disabled={!filtered.length}
              className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-blue-600 to-teal-500 px-3 py-1.5 text-xs font-semibold text-white shadow-sm hover:opacity-95 disabled:opacity-50"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              Field Dispatch Sheet
            </button>
            <button
              onClick={() => downloadCsv(filtered, `lossradar_${source}_${meta.feeder_forecast_month}.csv`)}
              disabled={!filtered.length}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              Raw CSV
            </button>
            <button
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800"
              title="Print active dispatch table"
            >
              <Printer className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Filter Row */}
        <div className="grid gap-3 md:grid-cols-12">
          <div className="relative md:col-span-4">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              ref={searchRef}
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value)
                setPage(1)
              }}
              placeholder="Search feeder ID or name... (press /)"
              className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
            />
          </div>
          <select
            value={source}
            onChange={(e) => {
              setSource(e.target.value)
              setHistMonth('All')
              setPreset('all')
              setPage(1)
            }}
            className="md:col-span-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
          >
            <option value="forecast">Forecast: {meta.feeder_forecast_month} (All 1,300)</option>
            <option value="val">Historical Validation (val)</option>
            <option value="test">Historical Test (test)</option>
          </select>
          {source !== 'forecast' ? (
            <select
              value={histMonth}
              onChange={(e) => {
                setHistMonth(e.target.value)
                setPage(1)
              }}
              className="md:col-span-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
            >
              {months.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          ) : (
            <label className="md:col-span-2 flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={hideStale}
                onChange={(e) => {
                  setHideStale(e.target.checked)
                  setPage(1)
                }}
                className="accent-teal-500"
              />
              Hide stale (3+ mo)
            </label>
          )}
          <div className="md:col-span-3 flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400 whitespace-nowrap">Min Loss: {minAtc}%</span>
            <input
              type="range"
              min="0"
              max="80"
              step="5"
              value={minAtc}
              onChange={(e) => {
                setMinAtc(Number(e.target.value))
                setPage(1)
              }}
              className="w-full accent-teal-500"
            />
          </div>
        </div>
      </div>

      {/* Data Table */}
      <SectionHeader
        title={source === 'forecast' ? `Priority Visit List (${meta.feeder_forecast_month})` : `Historical Board (${source})`}
        subtitle="Click any feeder row to inspect its full monthly charts, efficiency breakdown, and approve a field visit."
      />
      <div className="overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 shadow-sm">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                <th className="px-4 py-3 w-14">Rank</th>
                <th className="px-3 py-3 w-24">Feeder</th>
                <th className="px-3 py-3">Name</th>
                <th className="px-3 py-3 w-24">{source === 'forecast' ? 'Age' : 'Month'}</th>
                <th className="px-3 py-3 w-24">Type</th>
                <th className="px-3 py-3 w-40">Pred. Loss %</th>
                <th className="px-3 py-3 w-28 text-right">Risk (₹)</th>
                <th className="px-3 py-3 w-28">Status</th>
                <th className="px-4 py-3 max-w-xs">Why Flagged</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {visible.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-12 text-center text-sm text-slate-500 dark:text-slate-400">
                    No feeders match your active preset, search, or filters. Click <b>Show All</b> or clear search.
                  </td>
                </tr>
              ) : (
                visible.map((r) => {
                  const pct = Math.max(0, Math.min(100, Number(r.pred_atc_loss_pct || 0)))
                  const barColor = pct >= 50 ? 'bg-rose-500' : pct >= 25 ? 'bg-amber-400' : 'bg-emerald-500'
                  return (
                    <tr
                      key={`${r.feeder_mask_id}-${r.month || r.forecast_month}`}
                      onClick={() => onSelectFeeder(r)}
                      className="cursor-pointer transition-colors hover:bg-blue-50/60 dark:hover:bg-slate-800/60"
                    >
                      <td className="px-4 py-3 font-mono text-xs font-bold text-slate-500 dark:text-slate-400">#{r.visit_rank}</td>
                      <td className="px-3 py-3 font-mono text-xs font-semibold text-slate-900 dark:text-white">{r.feeder_mask_id}</td>
                      <td className="px-3 py-3 font-medium text-slate-800 dark:text-slate-100">{r.feeder_name}</td>
                      <td className="px-3 py-3">
                        {source === 'forecast' ? (
                          <Badge tone={r.is_stale ? 'warn' : 'neutral'}>{shortAgeLabel(r.reading_status)}</Badge>
                        ) : (
                          <span className="font-mono text-xs text-slate-500 dark:text-slate-400">{String(r.month).slice(0, 7)}</span>
                        )}
                      </td>
                      <td className="px-3 py-3 text-xs text-slate-500 dark:text-slate-400">
                        {r.prediction_source === 'next_month_forecast' ? 'Forecast' : r.prediction_source === 'unseen_feeder_estimate' ? 'Unseen' : source}
                      </td>
                      <td className="px-3 py-3">
                        <div className="flex items-center gap-2">
                          <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                            <div className={`h-full rounded-full ${barColor}`} style={{ width: `${pct}%` }} />
                          </div>
                          <span className="w-11 text-right text-xs font-bold tabular-nums text-slate-900 dark:text-white">{pct.toFixed(1)}%</span>
                        </div>
                      </td>
                      <td className="px-3 py-3 text-right font-semibold tabular-nums text-slate-900 dark:text-white">{formatINR(r.revenue_at_risk_inr)}</td>
                      <td className="px-3 py-3">
                        <Badge tone={Number(r.anomaly_flag) === 1 ? 'bad' : 'ok'}>
                          {Number(r.anomaly_flag) === 1 ? 'Flagged' : 'Normal'}
                        </Badge>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-500 dark:text-slate-400 max-w-xs truncate" title={r.top_shap_reasons}>
                        {r.top_shap_reasons}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="no-print flex items-center justify-between border-t border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-4 py-3 text-xs text-slate-500 dark:text-slate-400">
          <span>
            Showing <b>{filtered.length ? (safePage - 1) * pageSize + 1 : 0}–{Math.min(safePage * pageSize, filtered.length)}</b> of <b>{filtered.length.toLocaleString('en-IN')}</b> rows
          </span>
          <div className="flex items-center gap-1.5">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={safePage <= 1}
              className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-1.5 disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="px-2 font-semibold text-slate-700 dark:text-slate-200">
              {safePage} / {totalPages}
            </span>
            <button
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={safePage >= totalPages}
              className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-1.5 disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
