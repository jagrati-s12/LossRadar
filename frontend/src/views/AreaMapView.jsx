import React, { useMemo, useState } from 'react'
import { MapPin, Flame, TrendingUp } from 'lucide-react'
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell, CartesianGrid } from 'recharts'
import { KpiCard, SectionHeader } from '../components/ui'
import { formatPct } from '../lib/format'

function heatColor(val) {
  if (val == null || Number.isNaN(val)) return 'rgba(148,163,184,0.12)'
  const t = Math.max(0, Math.min(1, (val - 15) / 50))
  if (t < 0.35) return `rgba(250, 204, 21, ${0.25 + t * 1.4})`
  if (t < 0.7) return `rgba(249, 115, 22, ${0.45 + (t - 0.35) * 1.3})`
  return `rgba(220, 38, 38, ${0.65 + (t - 0.7) * 1.1})`
}

export function AreaMapView({ datasets, meta }) {
  const [hoverCell, setHoverCell] = useState(null)
  const area = datasets.area_month || []
  const fcMonth = meta.feeder_forecast_month

  const { groups, months, matrix, peak, meanFc, totalGroups } = useMemo(() => {
    const fcRows = area.filter((r) => r.month === fcMonth)
    const sortedFc = [...fcRows].sort((a, b) => Number(b.atc_pct) - Number(a.atc_pct))
    const gMap = {}
    const mSet = new Set()
    area.forEach((r) => {
      mSet.add(r.month)
      gMap[r.area_group] = gMap[r.area_group] || { sum: 0, count: 0, vals: {} }
      gMap[r.area_group].sum += Number(r.atc_pct)
      gMap[r.area_group].count += 1
      gMap[r.area_group].vals[r.month] = Number(r.atc_pct)
    })
    const topGroups = Object.entries(gMap)
      .sort((a, b) => b[1].sum / b[1].count - a[1].sum / a[1].count)
      .slice(0, 20)
      .map(([name]) => name)
    const ms = Array.from(mSet).sort()
    return {
      groups: topGroups,
      months: ms,
      matrix: gMap,
      peak: sortedFc[0] || null,
      meanFc: fcRows.length ? fcRows.reduce((s, r) => s + Number(r.atc_pct), 0) / fcRows.length : 0,
      totalGroups: Object.keys(gMap).length,
    }
  }, [area, fcMonth])

  const top20 = useMemo(
    () =>
      (datasets.forecast || []).slice(0, 20).map((r) => ({
        label: `${r.feeder_mask_id} · ${String(r.feeder_name).replace(/^11 KV 11kV /i, '11 kV ').slice(0, 26)}`,
        loss: Number(r.pred_atc_loss_pct),
        stale: Boolean(r.is_stale),
      })),
    [datasets.forecast],
  )

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-3">
        <KpiCard label="Masked Area Groups" value={totalGroups} sub="By masked ID prefix" icon={MapPin} accent="blue" />
        <KpiCard label="Highest-Loss Zone" value={peak ? peak.area_group : '—'} sub={peak ? `${formatPct(peak.atc_pct)} forecast mean` : ''} icon={Flame} accent="rose" />
        <KpiCard label="Mean Zone Forecast" value={formatPct(meanFc)} sub={`Target month ${fcMonth}`} icon={TrendingUp} accent="amber" />
      </div>

      {/* Heatmap Card */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
        <SectionHeader
          title={`Top-20 High-Loss Area Groups × Month (${fcMonth.slice(0, 7)}* = Forecast)`}
          subtitle="Groups use masked feeder prefixes because Statement 3 has no feeder-to-section master table (needed from DISCOM for real place names)."
          action={
            hoverCell ? (
              <span className="rounded-lg bg-slate-900 px-2.5 py-1 text-xs font-semibold text-white">
                {hoverCell.g} · {hoverCell.m}: {hoverCell.v != null ? `${hoverCell.v.toFixed(1)}%` : 'No data'}
              </span>
            ) : null
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-separate border-spacing-1 text-[11px]">
            <thead>
              <tr>
                <th className="w-36 text-left font-semibold text-slate-500 dark:text-slate-400">Area Group</th>
                {months.map((m) => (
                  <th
                    key={m}
                    className={`px-1 py-1 text-center font-mono font-semibold ${
                      m === fcMonth
                        ? 'text-teal-600 dark:text-teal-300 border-l-2 border-dashed border-sky-400'
                        : 'text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    {m === fcMonth ? `${m.slice(2, 7)}*` : m.slice(2, 7)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => (
                <tr key={g}>
                  <td className="pr-2 font-medium text-slate-700 dark:text-slate-300 whitespace-nowrap">{g}</td>
                  {months.map((m) => {
                    const v = matrix[g]?.vals?.[m]
                    return (
                      <td
                        key={m}
                        onMouseEnter={() => setHoverCell({ g, m, v })}
                        onMouseLeave={() => setHoverCell(null)}
                        className={`rounded-md py-1.5 text-center font-semibold tabular-nums transition-transform hover:scale-105 ${
                          m === fcMonth ? 'border-l-2 border-dashed border-sky-400' : ''
                        }`}
                        style={{
                          backgroundColor: heatColor(v),
                          color: v != null && v >= 42 ? '#ffffff' : 'inherit',
                        }}
                      >
                        {v != null ? v.toFixed(0) : '—'}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
          <span>Lower (~15%)</span>
          <div className="h-2.5 w-36 rounded-full bg-gradient-to-r from-yellow-300/60 via-orange-500 to-red-600" />
          <span>Severe (65%+)</span>
          <span className="ml-auto font-mono text-sky-500">┆ Dashed line = forecast column</span>
        </div>
      </div>

      {/* Top 20 Bar Chart */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
        <SectionHeader
          title={`Top-20 Revenue-at-Risk Feeders (${fcMonth})`}
          subtitle="Colored red for recent readings (1–2 mo) and amber for stale readings (3+ mo old)."
        />
        <div className="h-[520px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={top20} layout="vertical" margin={{ top: 4, right: 32, left: 10, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" horizontal={false} />
              <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11, fill: '#94a3b8' }} tickFormatter={(v) => `${v}%`} />
              <YAxis type="category" dataKey="label" width={230} tick={{ fontSize: 11, fill: '#94a3b8' }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }}
                formatter={(v, _, p) => [`${Number(v).toFixed(1)}% (${p.payload.stale ? 'Stale 3+ mo' : 'Recent'})`, 'Predicted Loss']}
              />
              <Bar dataKey="loss" radius={[0, 6, 6, 0]}>
                {top20.map((entry, idx) => (
                  <Cell key={idx} fill={entry.stale ? '#f59e0b' : '#ef4444'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
