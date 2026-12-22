import React, { useMemo, useState } from 'react'
import { CheckCircle2, ClipboardCheck, Download, Copy, Check, AlertCircle, IndianRupee, ShieldAlert } from 'lucide-react'
import { KpiCard, Badge } from '../components/ui'
import { formatINR, downloadCsv, IRREG_GLOSSARY } from '../lib/format'

export function SquadLoggerView({ datasets, approvals, feedback, onApprove, onLogOutcome }) {
  const top100 = useMemo(() => (datasets.forecast || []).slice(0, 100), [datasets.forecast])
  const loggedIds = useMemo(() => new Set(feedback.map((f) => f.approval_id)), [feedback])
  const pending = useMemo(() => approvals.filter((a) => !loggedIds.has(a.approval_id)), [approvals, loggedIds])

  // Step 1
  const [targetFid, setTargetFid] = useState(top100[0]?.feeder_mask_id || '')
  const [officer, setOfficer] = useState('')
  const [step1Msg, setStep1Msg] = useState(null)
  const [lastBrief, setLastBrief] = useState('')
  const [copied, setCopied] = useState(false)

  // Step 2
  const [selAppId, setSelAppId] = useState('')
  const [irreg, setIrreg] = useState('DT')
  const [obsLoss, setObsLoss] = useState('')
  const [assessed, setAssessed] = useState('25000')
  const [recovered, setRecovered] = useState('15000')
  const [secChoice, setSecChoice] = useState('')
  const [notes, setNotes] = useState('')
  const [step2Msg, setStep2Msg] = useState(null)

  const submitStep1 = (e) => {
    e.preventDefault()
    if (!officer.trim()) {
      setStep1Msg({ ok: false, text: 'Approving Officer Name is required.' })
      return
    }
    const f = top100.find((r) => r.feeder_mask_id === targetFid)
    if (!f) return
    const dup = approvals.find((a) => a.feeder_mask_id === f.feeder_mask_id && a.target_month === f.forecast_month)
    if (dup) {
      setStep1Msg({ ok: false, text: `${f.feeder_mask_id} (${f.forecast_month}) is already approved (${dup.approval_id}).` })
      return
    }
    const rec = onApprove({
      feeder_mask_id: f.feeder_mask_id,
      feeder_name: f.feeder_name,
      target_month: f.forecast_month,
      officer_name: officer.trim(),
      pred_atc_loss_pct: Number(f.pred_atc_loss_pct),
      revenue_at_risk_inr: Number(f.revenue_at_risk_inr),
      reasons: String(f.top_shap_reasons || ''),
    })
    setStep1Msg({ ok: true, text: `Approved ${rec.approval_id} for ${rec.feeder_mask_id}.` })
    setLastBrief(
      `LossRadar Field Brief [${rec.approval_id}]\nFeeder: ${rec.feeder_mask_id} — ${rec.feeder_name} (${rec.target_month})\nApproved By: ${rec.officer_name}\nLog findings after visit in Squad Logger -> Step 2.`,
    )
    setOfficer('')
    setSelAppId(rec.approval_id)
  }

  const submitStep2 = (e) => {
    e.preventDefault()
    const appId = selAppId || pending[0]?.approval_id
    const app = pending.find((a) => a.approval_id === appId)
    if (!app) {
      setStep2Msg({ ok: false, text: 'Approve a visit in Step 1 first.' })
      return
    }
    const aNum = Number(assessed)
    const rNum = Number(recovered)
    if (irreg === 'NOIRR' && aNum > 0) {
      setStep2Msg({ ok: false, text: 'Assessment amount must be 0 when Irregularity Observed is NOIRR.' })
      return
    }
    if (rNum > aNum) {
      setStep2Msg({ ok: false, text: 'Recovered amount cannot exceed Assessed amount.' })
      return
    }
    const fMeta = (datasets.forecast || []).find((f) => f.feeder_mask_id === app.feeder_mask_id)
    const secParts = secChoice ? secChoice.split(' || ') : ['', '', '', '']
    onLogOutcome({
      approval_id: app.approval_id,
      approved_at: app.approved_at,
      logged_at: new Date().toISOString().slice(0, 19),
      split: fMeta?.split || 'field',
      feeder_mask_id: app.feeder_mask_id,
      month: app.target_month,
      officer_name: app.officer_name,
      officer_approved: true,
      irregularity_found: irreg,
      assessed_inr: aNum,
      recovered_inr: rNum,
      observed_atc_loss_pct: obsLoss.trim() === '' ? '' : Number(obsLoss),
      circle_name: secParts[0],
      division: secParts[1],
      sub_division: secParts[2],
      section: secParts[3],
      notes: notes.trim(),
    })
    setStep2Msg({ ok: true, text: `Logged outcome for ${app.approval_id} (${app.feeder_mask_id}).` })
    setNotes('')
    setObsLoss('')
    setSelAppId('')
  }

  const totalAssessed = feedback.reduce((s, r) => s + Number(r.assessed_inr || 0), 0)
  const totalRecovered = feedback.reduce((s, r) => s + Number(r.recovered_inr || 0), 0)

  return (
    <div className="space-y-5">
      {/* Status Banner */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Total Approved" value={approvals.length} sub="Step 1 signed off" icon={ShieldAlert} accent="blue" />
        <KpiCard label="Pending Field Visits" value={pending.length} sub="Awaiting squad outcome" icon={ClipboardCheck} accent="amber" />
        <KpiCard label="Outcomes Logged" value={feedback.length} sub="Saved in browser session" icon={CheckCircle2} accent="teal" />
        <KpiCard label="Recovered (₹)" value={formatINR(totalRecovered, true)} sub={`of ${formatINR(totalAssessed, true)} assessed`} icon={IndianRupee} accent="blue" />
      </div>

      {/* 2-Step Forms */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Step 1 */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-bold text-slate-900 dark:text-white">Step 1 · Pre-Visit Officer Approval</h3>
            <Badge tone="info">Required first</Badge>
          </div>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Officers approve a feeder before dispatch so AI never sends teams automatically.</p>

          <form onSubmit={submitStep1} className="mt-4 space-y-3">
            <div>
              <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Target Feeder</label>
              <select value={targetFid} onChange={(e) => setTargetFid(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                {top100.map((f) => (
                  <option key={f.feeder_mask_id} value={f.feeder_mask_id}>
                    #{f.priority_rank} | {f.feeder_mask_id} | {f.feeder_name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Approving Officer Name *</label>
              <input
                type="text"
                value={officer}
                onChange={(e) => setOfficer(e.target.value)}
                placeholder="e.g. S. Mohanty (SDO)"
                className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500"
              />
            </div>
            <button type="submit" className="w-full rounded-xl bg-gradient-to-r from-blue-600 to-teal-500 py-2.5 text-sm font-semibold text-white shadow-sm hover:opacity-95">
              Approve Visit for Dispatch
            </button>
          </form>

          {step1Msg && (
            <div className={`mt-3 flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium ${step1Msg.ok ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-300' : 'bg-rose-500/15 text-rose-600 dark:text-rose-300'}`}>
              {step1Msg.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
              {step1Msg.text}
            </div>
          )}

          {lastBrief && (
            <div className="mt-3 space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-500">
                <span>Copy-ready WhatsApp / SMS brief</span>
                <button
                  onClick={() => { navigator.clipboard?.writeText(lastBrief); setCopied(true); setTimeout(() => setCopied(false), 1800) }}
                  className="inline-flex items-center gap-1 rounded px-2 py-0.5 border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200"
                >
                  {copied ? <><Check className="h-3 w-3 text-emerald-500" /> Copied</> : <><Copy className="h-3 w-3" /> Copy</>}
                </button>
              </div>
              <pre className="rounded-lg bg-slate-950 p-3 text-[11px] font-mono text-slate-200 whitespace-pre-wrap">{lastBrief}</pre>
            </div>
          )}
        </div>

        {/* Step 2 */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-bold text-slate-900 dark:text-white">Step 2 · Post-Visit Squad Outcome</h3>
            <Badge tone="teal">Feeds retraining</Badge>
          </div>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Record real inspection results. Export CSV directly into monthly retraining (validation feeders excluded automatically by PIP-12).</p>

          {pending.length === 0 ? (
            <div className="mt-5 rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950/50 p-8 text-center text-xs text-slate-500 dark:text-slate-400">
              No pending approved visits yet. Complete <b>Step 1</b> (or use <b>Quick-Approve</b> in Visit List) first.
            </div>
          ) : (
            <form onSubmit={submitStep2} className="mt-4 space-y-3">
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Approved Visit</label>
                <select value={selAppId || pending[0]?.approval_id} onChange={(e) => setSelAppId(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  {pending.map((a) => (
                    <option key={a.approval_id} value={a.approval_id}>
                      {a.approval_id} | {a.feeder_mask_id} | {a.target_month}
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Irregularity Observed</label>
                  <select value={irreg} onChange={(e) => setIrreg(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                    {IRREG_GLOSSARY.map((g) => <option key={g.code} value={g.code}>{g.code} — {g.title}</option>)}
                  </select>
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Measured Loss % (optional)</label>
                  <input type="number" min="0" max="100" step="0.5" value={obsLoss} onChange={(e) => setObsLoss(e.target.value)} placeholder="Leave blank to skip" className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" />
                </div>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Assessed Amount (₹)</label>
                  <input type="number" min="0" step="500" value={assessed} onChange={(e) => setAssessed(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" />
                </div>
                <div>
                  <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Recovered Amount (₹)</label>
                  <input type="number" min="0" step="500" value={recovered} onChange={(e) => setRecovered(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" />
                </div>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Section Location (optional)</label>
                <select value={secChoice} onChange={(e) => setSecChoice(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500">
                  <option value="">(Skip section)</option>
                  {(datasets.sections || []).map((s) => {
                    const key = `${s.circle_name} || ${s.division} || ${s.sub_division} || ${s.section}`
                    return <option key={key} value={key}>{s.section} ({s.division})</option>
                  })}
                </select>
              </div>
              <div>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">Field Notes</label>
                <input type="text" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="e.g. Direct hooking removed, meter sealed" className="mt-1 w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white outline-none focus:border-teal-500" />
              </div>
              <button type="submit" className="w-full rounded-xl bg-gradient-to-r from-blue-600 to-teal-500 py-2.5 text-sm font-semibold text-white shadow-sm hover:opacity-95">
                Log Field Outcome
              </button>
            </form>
          )}

          {step2Msg && (
            <div className={`mt-3 flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium ${step2Msg.ok ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-300' : 'bg-rose-500/15 text-rose-600 dark:text-rose-300'}`}>
              {step2Msg.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
              {step2Msg.text}
            </div>
          )}
        </div>
      </div>

      {/* Logged table */}
      {feedback.length > 0 && (
        <div className="overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 px-5 py-3">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">Logged Field Outcomes ({feedback.length})</h4>
            <button
              onClick={() => downloadCsv(feedback, 'inspection_feedback_log.csv')}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              Export Retraining CSV
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[700px] border-collapse text-left text-xs">
              <thead className="bg-slate-50 dark:bg-slate-950/60 uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Approval</th>
                  <th className="px-3 py-2.5">Feeder</th>
                  <th className="px-3 py-2.5">Type</th>
                  <th className="px-3 py-2.5 text-right">Assessed</th>
                  <th className="px-3 py-2.5 text-right">Recovered</th>
                  <th className="px-4 py-2.5">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {feedback.slice().reverse().map((r) => (
                  <tr key={r.approval_id}>
                    <td className="px-4 py-2.5 font-mono">{r.approval_id}</td>
                    <td className="px-3 py-2.5 font-mono font-semibold text-slate-900 dark:text-white">{r.feeder_mask_id}</td>
                    <td className="px-3 py-2.5"><Badge tone="info">{r.irregularity_found}</Badge></td>
                    <td className="px-3 py-2.5 text-right tabular-nums">{formatINR(r.assessed_inr)}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-emerald-600 dark:text-emerald-400 font-semibold">{formatINR(r.recovered_inr)}</td>
                    <td className="px-4 py-2.5 text-slate-500">{r.notes || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
