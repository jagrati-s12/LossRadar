export function formatINR(value, compact = false) {
  const num = Number(value)
  if (!Number.isFinite(num)) return '—'
  if (compact) {
    if (Math.abs(num) >= 1e7) return `₹${(num / 1e7).toFixed(2)} Cr`
    if (Math.abs(num) >= 1e5) return `₹${(num / 1e5).toFixed(1)} L`
  }
  return `₹${Math.round(num).toLocaleString('en-IN')}`
}

export function formatKwh(value) {
  const num = Number(value)
  if (!Number.isFinite(num)) return '—'
  if (num >= 1e6) return `${(num / 1e6).toFixed(2)} MU`
  return `${Math.round(num).toLocaleString('en-IN')} kWh`
}

export function formatPct(value, digits = 1) {
  const num = Number(value)
  if (!Number.isFinite(num)) return '—'
  return `${num.toFixed(digits)}%`
}

export function shortCircleName(raw) {
  const s = String(raw || '').trim()
  const map = {
    'TPCODL-ELEC. CIRCLE I,BBSR': 'Circle I, BBSR',
    'TPCODL-ELEC. CIRCLE II, BBSR': 'Circle II, BBSR',
    'TPCODL-ELEC. CIRCLE, CUTTACK': 'Cuttack',
    'TPCODL-ELEC. CIRCLE, DHENKANAL': 'Dhenkanal',
    'TPCODL-ELEC. CIRCLE, PARADEEP': 'Paradeep',
  }
  return map[s] || s.replace(/^TPCODL-ELEC\.\s*/i, '')
}

export function shortAgeLabel(raw) {
  const s = String(raw || '')
  if (s.includes('Recent')) return '1 mo'
  const m = s.match(/Stale \((\d+) mo/)
  if (m) return `Stale ${m[1]}m`
  if (s.includes('2 mo')) return '2 mo'
  return s || '—'
}

export function downloadCsv(rows, filename) {
  if (!rows || !rows.length) return
  const headers = Object.keys(rows[0])
  const esc = (v) => {
    const s = v === null || v === undefined ? '' : String(v)
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const csv = [headers.join(','), ...rows.map((r) => headers.map((h) => esc(r[h])).join(','))].join('\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export const IRREG_GLOSSARY = [
  { code: 'DT', title: 'Direct Theft / Hooking', desc: 'Bypassing the meter or tapping overhead lines directly.', color: 'bg-blue-500/15 text-blue-600 dark:text-blue-400 border-blue-500/30' },
  { code: 'DAE', title: 'Dishonest Abstraction', desc: 'Meter tampering, broken seals, or shunt/magnet interference.', color: 'bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30' },
  { code: 'UUE', title: 'Unauthorized Use', desc: 'Using power outside sanctioned tariff or load (e.g., commercial on domestic).', color: 'bg-teal-500/15 text-teal-600 dark:text-teal-400 border-teal-500/30' },
  { code: 'FSMTR', title: 'Faulty / Stopped Meter', desc: 'Defective or burnt meter causing under-billing.', color: 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30' },
  { code: 'NOIRR', title: 'No Irregularity Found', desc: 'Clean check — connection and meter are working properly.', color: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30' },
]
