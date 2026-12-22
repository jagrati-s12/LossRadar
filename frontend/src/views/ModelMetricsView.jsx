import React, { useState } from 'react'
import { ShieldCheck, AlertTriangle, CheckCircle2, Gauge, ChevronDown } from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ReferenceLine,
  Cell,
} from 'recharts'
import { KpiCard, SectionHeader } from '../components/ui'
import { formatINR } from '../lib/format'

export function ModelMetricsView({ meta }) {
  const [showJson, setShowJson] = useState(false)
  const fm = meta.feeder_metrics
  const em = meta.enforcement_metrics

  const p10Lr = fm.forecast_precision_at_10pct * 100
  const p10Avg = fm.forecast_baseline_own_avg_p10 * 100
  const p10Gain = ((p10Lr / p10Avg) - 1) * 100
  const hiLr = Math.abs(fm.forecast_high_loss_bias_pp)
  const hiAvg = Math.abs(fm.forecast_baseline_own_avg_high_loss_bias_pp)
  const totErr = Math.abs(em.val_completed_total_pred_inr / em.val_completed_total_actual_inr - 1) * 100
  const fwdDiff = em.forward_jun_aug_mae_inr - em.forward_jun_aug_baseline_median_mae_inr

  const compData = [
    { metric: 'Unseen MAE (%)', LossRadar: Number(fm.atc_loss_pct_mae.toFixed(1)), Baseline: Number(fm.baseline_atc_pct_mae.toFixed(1)) },
    { metric: 'Forecast MAE (%)', LossRadar: Number(fm.forecast_mae_pct.toFixed(1)), 'Lag-1': Number(fm.forecast_baseline_lag1_mae_pct.toFixed(1)), 'Own-Avg': Number(fm.forecast_baseline_own_avg_mae_pct.toFixed(1)) },
    { metric: 'Forecast P@10 (%)', LossRadar: Number(p10Lr.toFixed(1)), 'Lag-1': Number((fm.forecast_baseline_lag1_p10 * 100).toFixed(1)), 'Own-Avg': Number(p10Avg.toFixed(1)) },
  ]

  const r2Data = [
    { target: 'Billed Energy', r2: Number(fm.billed_energy_kwh_r2.toFixed(3)), color: '#0d9488' },
    { target: 'Amount Billed', r2: Number(fm.amount_billed_inr_r2.toFixed(3)), color: '#14b8a6' },
    { target: 'Amt Collected', r2: Number(fm.amount_collected_inr_r2.toFixed(3)), color: '#2dd4bf' },
    { target: 'AT&C Loss %', r2: Number(fm.atc_loss_pct_r2.toFixed(3)), color: '#2563eb' },
  ]

  const scNorm = (meta.val_scatter || []).filter((d) => Number(d.anomaly_flag) !== 1).map((d) => ({ x: d.actual_atc_loss_pct, y: d.pred_atc_loss_pct, id: d.feeder_mask_id, name: d.feeder_name }))
  const scAnom = (meta.val_scatter || []).filter((d) => Number(d.anomaly_flag) === 1).map((d) => ({ x: d.actual_atc_loss_pct, y: d.pred_atc_loss_pct, id: d.feeder_mask_id, name: d.feeder_name }))

  return (
    <div className="space-y-5">
      {/* Manager plain-English takeaway */}
      <div className="rounded-xl border border-teal-500/30 bg-teal-500/8 p-4 text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-200 flex items-start gap-3">
        <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-teal-500" />
        <div>
          <b>Plain-English takeaway for TPCODL managers:</b> When choosing the <b>Top-10% feeders to visit next month</b>, LossRadar catches <b>{p10Lr.toFixed(1)}%</b> of the actual worst feeders (vs. <b>{p10Avg.toFixed(1)}%</b> using past averages — <b>~{p10Gain.toFixed(0)}% better targeting</b>), and keeps error on severe <b>&gt;60% loss feeders at {hiLr.toFixed(1)} pts</b> (vs. <b>{hiAvg.toFixed(1)} pts</b> for past average). Total forecasted section bills land within <b>{totErr.toFixed(1)}%</b> of finished-month totals.
        </div>
      </div>

      {/* KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard label="Flagged Mean AT&C" value={`${fm.anomaly_flagged_mean_atc_pct.toFixed(1)}%`} sub="Next-month actual loss" icon={AlertTriangle} accent="rose" />
        <KpiCard label="Unflagged Mean AT&C" value={`${fm.anomaly_unflagged_mean_atc_pct.toFixed(1)}%`} sub="+17.5 pp separation" icon={CheckCircle2} accent="teal" />
        <KpiCard
          label="Fwd Jun–Aug Bill MAE"
          value={formatINR(em.forward_jun_aug_mae_inr)}
          trend={{
            dir: fwdDiff < 0 ? 'down' : 'up',
            tone: fwdDiff < 0 ? 'good' : 'bad',
            label: `${fwdDiff < 0 ? '' : '+'}${Math.round(fwdDiff)} ₹`,
          }}
          sub="vs baseline median"
          icon={Gauge}
          accent="blue"
        />
        <KpiCard label="Forecast >60% Bias" value={`${fm.forecast_high_loss_bias_pp.toFixed(1)} pp`} sub={`Own-avg: ${fm.forecast_baseline_own_avg_high_loss_bias_pp.toFixed(1)} pp`} icon={ShieldCheck} accent="amber" />
      </div>

      {/* Side-by-side charts */}
      <div className="grid gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
          <SectionHeader title="LossRadar vs. Baselines" subtitle="Includes own-average MAE honestly — LossRadar leads sharply on Top-10% ranking & severe bias." />
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={compData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis dataKey="metric" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} width={34} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="LossRadar" fill="#14b8a6" radius={[5, 5, 0, 0]} />
                <Bar dataKey="Baseline" fill="#64748b" radius={[5, 5, 0, 0]} />
                <Bar dataKey="Lag-1" fill="#94a3b8" radius={[5, 5, 0, 0]} />
                <Bar dataKey="Own-Avg" fill="#f59e0b" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
          <SectionHeader title="Unseen Feeder R² (185 Holdout)" subtitle="Zero future leakage (MOD-07 = 0.0)." />
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={r2Data} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" horizontal={false} />
                <XAxis type="number" domain={[0, 1.05]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <YAxis type="category" dataKey="target" width={100} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }} />
                <Bar dataKey="r2" radius={[0, 6, 6, 0]}>
                  {r2Data.map((d, i) => <Cell key={i} fill={d.color} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Scatter plot */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
        <SectionHeader title="Unseen Feeder Validation (val): Actual vs. Predicted AT&C Loss (%)" subtitle="800-row sample from the 185 causal holdout feeders. Closer to the dashed diagonal = more accurate." />
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
              <XAxis type="number" dataKey="x" name="Actual" unit="%" domain={[0, 85]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
              <YAxis type="number" dataKey="y" name="Predicted" unit="%" domain={[0, 85]} tick={{ fontSize: 11, fill: '#94a3b8' }} width={40} />
              <Tooltip
                cursor={{ strokeDasharray: '3 3' }}
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '10px', fontSize: '12px', color: '#f8fafc' }}
                formatter={(v) => `${Number(v).toFixed(1)}%`}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 85, y: 85 }]} stroke="#94a3b8" strokeDasharray="4 4" />
              <Scatter name="Normal" data={scNorm} fill="#3b82f6" fillOpacity={0.65} />
              <Scatter name="Peer-Drop Anomaly" data={scAnom} fill="#ef4444" fillOpacity={0.78} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Collapsible raw JSON */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70">
        <button
          onClick={() => setShowJson((v) => !v)}
          className="flex w-full items-center justify-between px-4 py-3 text-xs font-semibold text-slate-700 dark:text-slate-200"
        >
          <span>Inspect Raw Metrics JSON (feeder_metrics.json &amp; enforcement_metrics.json)</span>
          <ChevronDown className={`h-4 w-4 transition-transform ${showJson ? 'rotate-180' : ''}`} />
        </button>
        {showJson && (
          <div className="grid gap-4 border-t border-slate-200 dark:border-slate-800 p-4 lg:grid-cols-2">
            <pre className="max-h-80 overflow-auto rounded-lg bg-slate-950 p-3 text-[11px] text-slate-200">{JSON.stringify(fm, null, 2)}</pre>
            <pre className="max-h-80 overflow-auto rounded-lg bg-slate-950 p-3 text-[11px] text-slate-200">{JSON.stringify(em, null, 2)}</pre>
          </div>
        )}
      </div>
    </div>
  )
}
