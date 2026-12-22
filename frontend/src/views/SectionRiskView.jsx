import React, { useMemo, useState } from 'react'
import { Target, IndianRupee, Layers, Download, ChevronDown, Info } from 'lucide-react'
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from 'recharts'
import { KpiCard, Badge, SectionHeader } from '../components/ui'
import { formatINR, shortCircleName, downloadCsv, IRREG_GLOSSARY } from '../lib/format'

const TYPE_TONE = { DT: 'info', DAE: 'warn', UUE: 'teal', FSMTR: 'neutral', NOIRR: 'ok' }

export function SectionRiskView({ datasets, meta }) {
  const [circle, setCircle] = useState('All')
  const [irreg, setIrreg] = useState('All')
  const [search, setSearch] = useState('')
  const [showGlossary, setShowGlossary] = useState(false)

  const sections = datasets.sections || []
  const circles = useMemo(() => ['All', ...Array.from(new Set(sections.map((s) => s.circle_name))).sort()], [sections])
  const types = useMemo(() => ['All', ...Array.from(new Set(sections.map((s) => s.likely_irregularity))).sort()], [sections])

  const filtered = useMemo(() => {
    const q = search.trim().toUpperCase()
    return sections.filter((s) => {
      if (circle !== 'All' && s.circle_name !== circle) return false
      if (irreg !== 'All' && s.likely_irregularity !== irreg) return false
      if (q && !String(s.section).toUpperCase().includes(q) && !String(s.division).toUpperCase().includes(q)) return false
      return true
    })
  }, [sections, circle, irreg, search])

  const mixData = useMemo(() => {
    const map = {}
    filtered.forEach((s) => {
      const k = shortCircleName(s.circle_name)
      map[k] = map[k] || { circle: k, DT: 0, DAE: 0, UUE: 0, FSMTR: 0 }
      map[k][s.likely_irregularity] = (map[k][s.likely_irregularity] || 0) + 1
    })
    return Object.values(map)
  }, [filtered])

  const totalBill = filtered.reduce((sum, s) => sum + Number(s.expected_assessment_inr || 0), 0)
  const topType = useMemo(() => {
    if (!filtered.length) return '—'
    const c = {}
    filtered.forEach((s) => {
      c[s.likely_irregularity] = (c[s.likely_irregularity] || 0) + 1
    })
    return Object.entries(c).sort((a, b) => b[1] - a[1])[0][0]
  }, [filtered])

  return (
    <div className="space-y-5">
      {/* Honesty notice + dynamic month note */}
      <div className="rounded-xl border border-blue-500/25 bg-blue-500/8 px-4 py-3 text-xs leading-relaxed text-slate-700 dark:text-slate-200 flex items-start gap-2.5">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-500" />
        <div>
          <b>Why dates differ:</b> Feeder data ends <code>{meta.feeder_metrics.data_max_month}</code> (forecast <code>{meta.feeder_forecast_month}</code>); inspection data ends <code>{meta.enforcement_metrics.data_max_month}</code> (forecast <code>{meta.section_forecast_month}</code>).{' '}
          <b>Honesty note:</b> Only 3 of 10,309 validation inspections found no irregularity (<code>NOIRR</code>), so this model ranks <b>likely irregularity type and expected bill by section</b> — clean non-theft records from organisers are needed to distinguish theft from clean connections.
        </div>
      </div>

      {/* Collapsible Glossary */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70">
        <button
          onClick={() => setShowGlossary((v) => !v)}
          className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-semibold text-slate-700 dark:text-slate-200"
        >
          <span>What do DT, DAE, UUE, FSMTR &amp; NOIRR mean? (Plain-English Cheat Sheet)</span>
          <ChevronDown className={`h-4 w-4 transition-transform ${showGlossary ? 'rotate-180' : ''}`} />
        </button>
        {showGlossary && (
          <div className="grid gap-2.5 border-t border-slate-200 dark:border-slate-800 p-4 sm:grid-cols-2 lg:grid-cols-5">
            {IRREG_GLOSSARY.map((g) => (
              <div key={g.code} className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3">
                <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-bold ${g.color}`}>{g.code}</span>
                <div className="mt-1.5 text-xs font-bold text-slate-900 dark:text-white">{g.title}</div>
                <p className="mt-1 text-[11px] leading-snug text-slate-500 dark:text-slate-400">{g.desc}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* KPIs */}
      <div className="grid gap-4 sm:grid-cols-3">
        <KpiCard label="Sections Shown" value={filtered.length.toLocaleString('en-IN')} sub={`Target ${meta.section_forecast_month}`} icon={Target} accent="blue" />
        <KpiCard label="Expected Bill (Sum)" value={formatINR(totalBill, true)} sub="30/70 median+mean model" icon={IndianRupee} accent="teal" />
        <KpiCard label="Most Common Type" value={topType} sub="0 UNKNOWN entries" icon={Layers} accent="amber" />
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-3">
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search section or division..."
          className="min-w-[200px] flex-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
        />
        <select
          value={circle}
          onChange={(e) => setCircle(e.target.value)}
          className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
        >
          {circles.map((c) => <option key={c} value={c}>{c === 'All' ? 'All Circles' : shortCircleName(c)}</option>)}
        </select>
        <select
          value={irreg}
          onChange={(e) => setIrreg(e.target.value)}
          className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
        >
          {types.map((t) => <option key={t} value={t}>{t === 'All' ? 'All Types' : t}</option>)}
        </select>
        <button
          onClick={() => downloadCsv(filtered, `lossradar_sections_${meta.section_forecast_month}.csv`)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800"
        >
          <Download className="h-3.5 w-3.5" />
          Export CSV
        </button>
      </div>

      {/* Full-width table */}
      <div className="overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 shadow-sm">
        <div className="overflow-x-auto max-h-[460px] overflow-y-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-sm">
            <thead className="sticky top-0 z-10 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <tr>
                <th className="px-4 py-3 w-14">Rank</th>
                <th className="px-3 py-3">Section</th>
                <th className="px-3 py-3 w-28">Likely Type</th>
                <th className="px-3 py-3 w-32 text-right">Expected Bill</th>
                <th className="px-3 py-3 w-36">Confidence</th>
                <th className="px-3 py-3">Division</th>
                <th className="px-3 py-3">Circle</th>
                <th className="px-4 py-3 w-28">Month</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {filtered.slice(0, 120).map((s) => (
                <tr key={`${s.circle_name}-${s.division}-${s.section}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                  <td className="px-4 py-2.5 font-mono text-xs font-bold text-slate-500 dark:text-slate-400">#{s.section_rank}</td>
                  <td className="px-3 py-2.5 font-semibold text-slate-900 dark:text-white">{s.section}</td>
                  <td className="px-3 py-2.5"><Badge tone={TYPE_TONE[s.likely_irregularity] || 'neutral'}>{s.likely_irregularity}</Badge></td>
                  <td className="px-3 py-2.5 text-right font-semibold tabular-nums text-slate-900 dark:text-white">{formatINR(s.expected_assessment_inr)}</td>
                  <td className="px-3 py-2.5">
                    <div className="flex items-center gap-2">
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                        <div className="h-full rounded-full bg-blue-500" style={{ width: `${Number(s.confidence) * 100}%` }} />
                      </div>
                      <span className="w-9 text-right text-xs font-semibold tabular-nums text-slate-600 dark:text-slate-300">{(Number(s.confidence) * 100).toFixed(0)}%</span>
                    </div>
                  </td>
                  <td className="px-3 py-2.5 text-xs text-slate-600 dark:text-slate-300">{s.division}</td>
                  <td className="px-3 py-2.5 text-xs text-slate-500 dark:text-slate-400">{shortCircleName(s.circle_name)}</td>
                  <td className="px-4 py-2.5 font-mono text-xs text-slate-500 dark:text-slate-400">{s.forecast_month}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Stacked mix chart */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
        <SectionHeader title="Forecasted Irregularity Mix by Circle" subtitle="Count of TPCODL sections grouped by most likely irregularity class." />
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={mixData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
              <XAxis dataKey="circle" tick={{ fontSize: 12, fill: '#94a3b8' }} />
              <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} width={36} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="DT" stackId="a" fill="#2563eb" />
              <Bar dataKey="DAE" stackId="a" fill="#f59e0b" />
              <Bar dataKey="UUE" stackId="a" fill="#14b8a6" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
