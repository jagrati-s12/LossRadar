import React, { useMemo, useState } from 'react'
import { Zap, Target, PlugZap, AlertCircle } from 'lucide-react'
import { Badge, RiskGauge, MetricBar, DriverList, SectionHeader } from '../components/ui'
import { callBackend } from '../lib/api'
import { formatINR, formatKwh, shortCircleName } from '../lib/format'

export function LivePredictorView({ datasets, meta, apiConfig, onOpenSettings }) {
  const [mode, setMode] = useState('feeder')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Feeder form
  const topFeeders = useMemo(() => (datasets.forecast || []).slice(0, 100), [datasets.forecast])
  const [pickFid, setPickFid] = useState(topFeeders[2]?.feeder_mask_id || topFeeders[0]?.feeder_mask_id || '**133201')
  const [fid, setFid] = useState(pickFid)
  const [fname, setFname] = useState(topFeeders[2]?.feeder_name || '11 KV INDUSTRIAL FEEDER')
  const [month, setMonth] = useState(meta.feeder_forecast_month)
  const [kwh, setKwh] = useState(String(topFeeders[2]?.input_energy_kwh || 2550560))
  const [billedKwh, setBilledKwh] = useState('')
  const [lastLoss, setLastLoss] = useState('')
  const [modelMode, setModelMode] = useState('auto')
  const [feederRes, setFeederRes] = useState(null)

  // Section form (cascading tree)
  const tree = meta.hierarchy_tree || {}
  const circles = Object.keys(tree).sort()
  const [selCircle, setSelCircle] = useState(circles[0] || '')
  const divs = Object.keys(tree[selCircle] || {}).sort()
  const [selDiv, setSelDiv] = useState(divs[0] || '')
  const sdivs = Object.keys(tree[selCircle]?.[selDiv] || {}).sort()
  const [selSdiv, setSelSdiv] = useState(sdivs[0] || '')
  const secs = (tree[selCircle]?.[selDiv]?.[selSdiv] || [])
  const [selSec, setSelSec] = useState(secs[0] || '')
  const [cid, setCid] = useState('CONS_DEMO_001')
  const [idate, setIdate] = useState(meta.section_forecast_month)
  const [secRes, setSecRes] = useState(null)

  const liveEnabled = Boolean(apiConfig?.baseUrl)

  const handleQuickPick = (val) => {
    setPickFid(val)
    const found = (datasets.forecast || []).find((f) => f.feeder_mask_id === val)
    if (found) {
      setFid(String(found.feeder_mask_id))
      setFname(String(found.feeder_name))
      setKwh(String(found.input_energy_kwh))
    }
  }

  const handleCircleChange = (c) => {
    setSelCircle(c)
    const d0 = Object.keys(tree[c] || {}).sort()[0] || ''
    setSelDiv(d0)
    const sd0 = Object.keys(tree[c]?.[d0] || {}).sort()[0] || ''
    setSelSdiv(sd0)
    setSelSec((tree[c]?.[d0]?.[sd0] || [])[0] || '')
  }
  const handleDivChange = (d) => {
    setSelDiv(d)
    const sd0 = Object.keys(tree[selCircle]?.[d] || {}).sort()[0] || ''
    setSelSdiv(sd0)
    setSelSec((tree[selCircle]?.[d]?.[sd0] || [])[0] || '')
  }
  const handleSdivChange = (sd) => {
    setSelSdiv(sd)
    setSelSec((tree[selCircle]?.[selDiv]?.[sd] || [])[0] || '')
  }

  const runFeeder = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      if (liveEnabled) {
        const res = await callBackend('/predict/feeder', {
          method: 'POST',
          config: apiConfig,
          body: {
            month,
            feeder_mask_id: fid.trim(),
            feeder_name: fname.trim(),
            input_energy_kwh: Number(kwh),
            billed_energy_kwh: billedKwh.trim() === '' ? null : Number(billedKwh),
            last_month_loss_pct: lastLoss.trim() === '' ? null : Number(lastLoss),
            model_mode: modelMode,
          },
        })
        setFeederRes({ ...res, _fromSnapshot: false })
      } else {
        const found = (datasets.forecast || []).find((f) => String(f.feeder_mask_id) === fid.trim())
        if (!found) {
          throw new Error('Feeder not found in static snapshot. Connect the FastAPI backend in API Settings to score brand-new custom feeders.')
        }
        setFeederRes({
          month: found.forecast_month,
          feeder_mask_id: found.feeder_mask_id,
          feeder_name: found.feeder_name,
          is_known_feeder: true,
          prediction_source: found.prediction_source,
          input_energy_kwh: found.input_energy_kwh,
          pred_billed_energy_kwh: found.pred_billed_energy_kwh,
          pred_unbilled_kwh: found.pred_unbilled_kwh,
          pred_billing_efficiency_pct: found.pred_billing_efficiency_pct,
          pred_collection_efficiency_pct: found.pred_collection_efficiency_pct,
          pred_atc_loss_pct: found.pred_atc_loss_pct,
          pred_avg_tariff_inr: found.pred_avg_tariff_inr,
          revenue_at_risk_inr: found.revenue_at_risk_inr,
          estimated_pilot_recovery_inr: found.estimated_pilot_recovery_inr,
          anomaly_flag: Number(found.anomaly_flag) === 1,
          anomaly_score: found.anomaly_score,
          top_shap_reasons: String(found.top_shap_reasons || '').split(';').map((s) => s.trim()).filter(Boolean),
          _fromSnapshot: true,
        })
      }
    } catch (err) {
      setError(err.message || 'Prediction failed.')
    } finally {
      setLoading(false)
    }
  }

  const runSection = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      if (liveEnabled) {
        const res = await callBackend('/predict/enforcement', {
          method: 'POST',
          config: apiConfig,
          body: {
            consumer_id: cid.trim(),
            inspection_date: idate,
            circle_name: selCircle,
            division: selDiv,
            sub_division: selSdiv,
            section: selSec,
          },
        })
        setSecRes({ ...res, _fromSnapshot: false })
      } else {
        const found = (datasets.sections || []).find(
          (s) => s.circle_name === selCircle && s.division === selDiv && s.sub_division === selSdiv && s.section === selSec,
        )
        if (!found) {
          throw new Error('Section not found in snapshot. Connect FastAPI backend for live inference.')
        }
        setSecRes({
          circle_name: found.circle_name,
          division: found.division,
          sub_division: found.sub_division,
          section: found.section,
          inspection_date: found.forecast_month,
          expected_assessment_inr: found.expected_assessment_inr,
          irregularity_predictions: [{ label: found.likely_irregularity, confidence: Number(found.confidence) }],
          _fromSnapshot: true,
        })
      }
    } catch (err) {
      setError(err.message || 'Prediction failed.')
    } finally {
      setLoading(false)
    }
  }

  const fm = meta.feeder_metrics
  const em = meta.enforcement_metrics

  return (
    <div className="space-y-5">
      {/* Mode banner */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 px-4 py-3">
        <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
          <span className={`h-2.5 w-2.5 rounded-full ${liveEnabled ? 'bg-emerald-500' : 'bg-amber-400'}`} />
          {liveEnabled ? (
            <span><b>Live API Mode:</b> Scoring directly against <code>{apiConfig.baseUrl}</code> with your session API key.</span>
          ) : (
            <span><b>Snapshot Lookup Mode:</b> Using exact exported model outputs for all 1,300 feeders &amp; 246 sections. Connect FastAPI to score custom meter inputs.</span>
          )}
        </div>
        <button
          onClick={onOpenSettings}
          className="inline-flex w-fit items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:border-teal-500"
        >
          <PlugZap className="h-3.5 w-3.5" />
          {liveEnabled ? 'API Settings' : 'Connect Live API'}
        </button>
      </div>

      {/* Mode Switch */}
      <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-1">
        <button
          onClick={() => { setMode('feeder'); setError('') }}
          className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold transition-colors ${mode === 'feeder' ? 'bg-gradient-to-r from-blue-600 to-teal-500 text-white shadow-sm' : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'}`}
        >
          <Zap className="h-3.5 w-3.5" /> Feeder AT&amp;C Loss
        </button>
        <button
          onClick={() => { setMode('section'); setError('') }}
          className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold transition-colors ${mode === 'section' ? 'bg-gradient-to-r from-blue-600 to-teal-500 text-white shadow-sm' : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'}`}
        >
          <Target className="h-3.5 w-3.5" /> Section Enforcement Risk
        </button>
      </div>

      {mode === 'feeder' ? (
        <>
          <form onSubmit={runFeeder} className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 space-y-4 shadow-sm">
            <div className="text-[11px] font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">Feeder Intake Parameters</div>
            <div>
              <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Quick-pick from Top-100 Forecast Feeders</label>
              <select
                value={pickFid}
                onChange={(e) => handleQuickPick(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
              >
                {topFeeders.map((f) => (
                  <option key={f.feeder_mask_id} value={f.feeder_mask_id}>
                    #{f.priority_rank} · {f.feeder_mask_id} · {f.feeder_name}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Feeder Mask ID</label>
                <input value={fid} onChange={(e) => setFid(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm font-mono text-slate-900 dark:text-white outline-none focus:border-teal-500" required />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Feeder Name</label>
                <input value={fname} onChange={(e) => setFname(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" required />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Target Month</label>
                <input type="date" value={month} onChange={(e) => setMonth(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" required />
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-4">
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Input Energy (kWh)</label>
                <input type="number" min="1" step="any" value={kwh} onChange={(e) => setKwh(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" required />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Billed kWh (optional, API)</label>
                <input type="number" min="0" step="any" value={billedKwh} onChange={(e) => setBilledKwh(e.target.value)} placeholder="Omit for auto" disabled={!liveEnabled} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500 disabled:opacity-50" />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Last Loss % (optional, API)</label>
                <input type="number" min="0" max="100" step="any" value={lastLoss} onChange={(e) => setLastLoss(e.target.value)} placeholder="Auto" disabled={!liveEnabled} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500 disabled:opacity-50" />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Model Mode</label>
                <select value={modelMode} onChange={(e) => setModelMode(e.target.value)} disabled={!liveEnabled} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500 disabled:opacity-50">
                  <option value="auto">auto</option>
                  <option value="forecast">forecast</option>
                  <option value="unseen_estimator">unseen_estimator</option>
                </select>
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-gradient-to-r from-blue-600 to-teal-500 py-2.5 text-sm font-semibold text-white shadow-md shadow-blue-600/20 hover:opacity-95 disabled:opacity-60 transition-all"
            >
              {loading ? 'Scoring...' : liveEnabled ? 'Run Live Feeder Prediction' : 'Load Snapshot Prediction'}
            </button>
          </form>

          {error && (
            <div className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs font-medium text-rose-600 dark:text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {feederRes && (
            <div className="space-y-4">
              <SectionHeader title="Feeder Prediction & Risk Analysis" subtitle={feederRes._fromSnapshot ? 'Loaded from exact exported model snapshot.' : 'Computed live by FastAPI v2.1 backend.'} />
              <div className="grid gap-4 md:grid-cols-3">
                <div className={`rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 ${feederRes.anomaly_flag ? 'border-t-rose-500' : 'border-t-teal-500'} bg-white dark:bg-slate-900/70 p-5 flex flex-col justify-between`}>
                  <div>
                    <div className="mb-3 flex items-center justify-between">
                      <span className="text-sm font-bold text-slate-900 dark:text-white">AT&amp;C Risk Index</span>
                      <Badge tone={feederRes.anomaly_flag ? 'bad' : 'ok'}>{feederRes.anomaly_flag ? 'Anomaly' : 'Normal'}</Badge>
                    </div>
                    <RiskGauge value={feederRes.pred_atc_loss_pct} />
                  </div>
                  <div className="mt-4 space-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-3 text-xs">
                    <div className="flex justify-between"><span className="text-slate-500">Source</span><b className="text-slate-900 dark:text-white">{feederRes.prediction_source === 'next_month_forecast' ? 'Forecast' : 'Unseen Est.'}</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Anomaly Score</span><b className="text-slate-900 dark:text-white tabular-nums">{Number(feederRes.anomaly_score || 0).toFixed(1)}</b></div>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 border-t-teal-500 bg-white dark:bg-slate-900/70 p-5 flex flex-col justify-between">
                  <div>
                    <div className="mb-3 text-sm font-bold text-slate-900 dark:text-white">Efficiency Breakdown</div>
                    <div className="space-y-3">
                      <MetricBar label="Billing Efficiency" value={feederRes.pred_billing_efficiency_pct} color="bg-teal-500" />
                      <MetricBar label="Collection Efficiency" value={feederRes.pred_collection_efficiency_pct} color="bg-blue-500" />
                    </div>
                  </div>
                  <div className="mt-4 space-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-3 text-xs">
                    <div className="flex justify-between"><span className="text-slate-500">Billed Energy</span><b className="text-slate-900 dark:text-white tabular-nums">{formatKwh(feederRes.pred_billed_energy_kwh)}</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Unbilled Energy</span><b className="text-slate-900 dark:text-white tabular-nums">{formatKwh(feederRes.pred_unbilled_kwh)}</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Avg. Tariff</span><b className="text-slate-900 dark:text-white tabular-nums">₹{Number(feederRes.pred_avg_tariff_inr).toFixed(2)}/kWh</b></div>
                  </div>
                </div>

                <div className={`rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 ${feederRes.anomaly_flag ? 'border-t-rose-500' : 'border-t-blue-500'} bg-white dark:bg-slate-900/70 p-5`}>
                  <div className="mb-3 text-sm font-bold text-slate-900 dark:text-white">Impact &amp; Drivers</div>
                  <div className="mb-3 space-y-1 text-xs">
                    <div className="flex justify-between"><span className="text-slate-500">Money at Risk</span><b className="text-slate-900 dark:text-white tabular-nums">{formatINR(feederRes.revenue_at_risk_inr)}</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Est. 0.2% Recovery</span><b className="text-teal-600 dark:text-teal-400 tabular-nums">{formatINR(feederRes.estimated_pilot_recovery_inr)}</b></div>
                  </div>
                  <DriverList reasons={feederRes.top_shap_reasons} />
                </div>
              </div>

              <div className="flex flex-wrap gap-x-6 gap-y-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 px-4 py-3 text-xs text-slate-600 dark:text-slate-300">
                <span><b>Feeder:</b> {feederRes.feeder_mask_id} · {feederRes.feeder_name}</span>
                <span><b>Month:</b> {feederRes.month}</span>
                <span><b>Input:</b> {formatKwh(feederRes.input_energy_kwh)}</span>
                <span><b>Forecast P@10:</b> {(fm.forecast_precision_at_10pct * 100).toFixed(1)}%</span>
              </div>
            </div>
          )}
        </>
      ) : (
        <>
          <form onSubmit={runSection} className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 space-y-4 shadow-sm">
            <div className="text-[11px] font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">Cascading TPCODL Location Hierarchy</div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Circle</label>
                <select value={selCircle} onChange={(e) => handleCircleChange(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  {circles.map((c) => <option key={c} value={c}>{shortCircleName(c)}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Division</label>
                <select value={selDiv} onChange={(e) => handleDivChange(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  {divs.map((d) => <option key={d} value={d}>{d}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Sub-Division</label>
                <select value={selSdiv} onChange={(e) => handleSdivChange(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  {sdivs.map((sd) => <option key={sd} value={sd}>{sd}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Section</label>
                <select value={selSec} onChange={(e) => setSelSec(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  {secs.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
              </div>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Consumer ID (Masked / Demo)</label>
                <input value={cid} onChange={(e) => setCid(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm font-mono text-slate-900 dark:text-white outline-none focus:border-teal-500" />
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Inspection Date</label>
                <input type="date" value={idate} onChange={(e) => setIdate(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" />
              </div>
            </div>
            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-gradient-to-r from-blue-600 to-teal-500 py-2.5 text-sm font-semibold text-white shadow-md shadow-blue-600/20 hover:opacity-95 disabled:opacity-60 transition-all"
            >
              {loading ? 'Scoring...' : liveEnabled ? 'Run Live Section Prediction' : 'Load Snapshot Section Forecast'}
            </button>
          </form>

          {error && (
            <div className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs font-medium text-rose-600 dark:text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {secRes && (
            <div className="space-y-4">
              <SectionHeader title="Section Risk & Irregularity Analysis" subtitle={secRes._fromSnapshot ? 'Loaded from exact exported model snapshot (connect live API for top-3 breakdown).' : 'Computed live by FastAPI v2.1 backend.'} />
              <div className="grid gap-4 md:grid-cols-3">
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 border-t-blue-500 bg-white dark:bg-slate-900/70 p-5 flex flex-col justify-between">
                  <div>
                    <div className="mb-3 text-sm font-bold text-slate-900 dark:text-white">Irregularity Probabilities</div>
                    <div className="space-y-3">
                      {secRes.irregularity_predictions.map((p) => (
                        <MetricBar key={p.label} label={p.label} value={p.confidence * 100} color="bg-blue-500" />
                      ))}
                    </div>
                  </div>
                  <p className="mt-4 text-[11px] text-slate-500 dark:text-slate-400">Honesty note: predicts likely irregularity type, not theft vs. clean (only 3 NOIRR rows in val/).</p>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 border-t-teal-500 bg-white dark:bg-slate-900/70 p-5 flex flex-col justify-between">
                  <div>
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-sm font-bold text-slate-900 dark:text-white">Expected Assessment</span>
                      <Badge tone="info">{secRes.irregularity_predictions[0]?.label}</Badge>
                    </div>
                    <div className="text-3xl font-extrabold text-slate-900 dark:text-white tabular-nums">{formatINR(secRes.expected_assessment_inr)}</div>
                  </div>
                  <div className="mt-4 space-y-1.5 border-t border-slate-200 dark:border-slate-800 pt-3 text-xs">
                    <div className="flex justify-between"><span className="text-slate-500">Bill Model</span><b className="text-slate-900 dark:text-white">30/70 Median+Mean</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Fwd Bill MAE</span><b className="text-slate-900 dark:text-white tabular-nums">{formatINR(em.forward_jun_aug_mae_inr)}</b></div>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 border-t-2 border-t-amber-500 bg-white dark:bg-slate-900/70 p-5">
                  <div className="mb-3 text-sm font-bold text-slate-900 dark:text-white">Verified Model Context</div>
                  <div className="space-y-2 text-xs">
                    <div className="flex justify-between border-b border-dashed border-slate-200 dark:border-slate-800 pb-1.5"><span className="text-slate-500">Val Type Accuracy (bal.)</span><b className="text-slate-900 dark:text-white">{(em.classifier_accuracy * 100).toFixed(2)}%</b></div>
                    <div className="flex justify-between border-b border-dashed border-slate-200 dark:border-slate-800 pb-1.5"><span className="text-slate-500">Fwd Unweighted Acc.</span><b className="text-slate-900 dark:text-white">{(em.forward_jun_aug_cls_unweighted_accuracy * 100).toFixed(2)}%</b></div>
                    <div className="flex justify-between border-b border-dashed border-slate-200 dark:border-slate-800 pb-1.5"><span className="text-slate-500">DAE / UUE Recall</span><b className="text-slate-900 dark:text-white">{(em.per_class_recall.DAE * 100).toFixed(1)}% / {(em.per_class_recall.UUE * 100).toFixed(1)}%</b></div>
                    <div className="flex justify-between"><span className="text-slate-500">Data Cutoff</span><b className="font-mono text-slate-900 dark:text-white">{em.data_max_month}</b></div>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-x-6 gap-y-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 px-4 py-3 text-xs text-slate-600 dark:text-slate-300">
                <span><b>Circle:</b> {secRes.circle_name}</span>
                <span><b>Division:</b> {secRes.division}</span>
                <span><b>Sub-Div:</b> {secRes.sub_division}</span>
                <span><b>Section:</b> {secRes.section}</span>
                <span><b>Date:</b> {secRes.inspection_date}</span>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
