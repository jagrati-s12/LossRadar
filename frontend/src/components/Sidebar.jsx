import React from 'react'
import {
  ClipboardList,
  Map,
  Target,
  Zap,
  FileCheck2,
  BarChart3,
  X,
  ShieldCheck,
} from 'lucide-react'

const NAV_ITEMS = [
  { id: 'visit-list', label: 'Visit List', desc: 'Feeder priority queue', icon: ClipboardList },
  { id: 'area-map', label: 'Area Risk Map', desc: 'Zone × month heatmap', icon: Map },
  { id: 'section-risk', label: 'Section Risk', desc: 'Enforcement targets', icon: Target },
  { id: 'live-predictor', label: 'Live Predictor', desc: 'Score any feeder/section', icon: Zap },
  { id: 'squad-logger', label: 'Squad Logger', desc: 'Approvals & outcomes', icon: FileCheck2 },
  { id: 'model-metrics', label: 'Model Metrics', desc: 'Verified benchmarks', icon: BarChart3 },
]

export function Sidebar({ activePage, onSelect, meta, pendingCount, mobileOpen, onCloseMobile }) {
  const content = (
    <div className="flex h-full flex-col bg-white dark:bg-[#0c1222] border-r border-slate-200 dark:border-slate-800/80">
      {/* Brand */}
      <div className="flex items-center justify-between px-4 py-4 border-b border-slate-200 dark:border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-teal-500 text-white shadow-md shadow-blue-600/20">
            <Zap className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-extrabold tracking-tight text-slate-900 dark:text-white leading-none">LossRadar</div>
            <div className="mt-0.5 text-[11px] font-medium text-slate-500 dark:text-slate-400">TPCODL · Command Center</div>
          </div>
        </div>
        <button
          onClick={onCloseMobile}
          className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1" aria-label="Primary navigation">
        <div className="px-2 pb-1.5 text-[10px] font-bold uppercase tracking-widest text-slate-400">Workspace</div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const active = activePage === item.id
          return (
            <button
              key={item.id}
              onClick={() => {
                onSelect(item.id)
                onCloseMobile()
              }}
              className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-all ${
                active
                  ? 'bg-gradient-to-r from-blue-600/15 to-teal-500/10 text-blue-700 dark:text-teal-300 border border-blue-500/25 shadow-sm'
                  : 'text-slate-600 dark:text-slate-400 border border-transparent hover:bg-slate-100 dark:hover:bg-slate-800/70 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              <Icon className={`h-4.5 w-4.5 shrink-0 ${active ? 'text-blue-600 dark:text-teal-400' : 'text-slate-400 group-hover:text-slate-600 dark:group-hover:text-slate-200'}`} />
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold truncate">{item.label}</span>
                  {item.id === 'squad-logger' && pendingCount > 0 && (
                    <span className="rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-bold text-amber-600 dark:text-amber-300">
                      {pendingCount}
                    </span>
                  )}
                </div>
                <div className="text-[11px] opacity-75 truncate">{item.desc}</div>
              </div>
            </button>
          )
        })}
      </nav>

      {/* Data Cutoff Card */}
      <div className="p-3 border-t border-slate-200 dark:border-slate-800/80">
        <div className="rounded-xl bg-slate-50 dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 p-3 text-[11px] space-y-1.5">
          <div className="flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-500" />
            Human-in-the-Loop
          </div>
          {meta && (
            <>
              <div className="flex justify-between text-slate-500 dark:text-slate-400">
                <span>Feeders cutoff</span>
                <span className="font-mono font-medium text-slate-700 dark:text-slate-300">
                  {meta.feeder_metrics.data_max_month?.slice(0, 7)} → {meta.feeder_forecast_month?.slice(0, 7)}
                </span>
              </div>
              <div className="flex justify-between text-slate-500 dark:text-slate-400">
                <span>Sections cutoff</span>
                <span className="font-mono font-medium text-slate-700 dark:text-slate-300">
                  {meta.enforcement_metrics.data_max_month?.slice(0, 7)} → {meta.section_forecast_month?.slice(0, 7)}
                </span>
              </div>
            </>
          )}
          <div className="pt-1 text-[10px] text-slate-400">Masked IDs only · Team Powerranger · KIIT</div>
        </div>
      </div>
    </div>
  )

  return (
    <>
      {/* Desktop rail */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-64">{content}</aside>
      {/* Mobile slide-over */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs" onClick={onCloseMobile} />
          <div className="fixed inset-y-0 left-0 w-72 shadow-2xl">{content}</div>
        </div>
      )}
    </>
  )
}
