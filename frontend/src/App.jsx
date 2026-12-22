import React, { useEffect, useMemo, useState } from 'react'
import { Loader2, AlertCircle } from 'lucide-react'
import { Sidebar } from './components/Sidebar'
import { TopBar, ApiSettingsModal, RoleGuideModal } from './components/TopBar'
import { FeederDrawer } from './components/FeederDrawer'
import { VisitListView } from './views/VisitListView'
import { AreaMapView } from './views/AreaMapView'
import { SectionRiskView } from './views/SectionRiskView'
import { LivePredictorView } from './views/LivePredictorView'
import { SquadLoggerView } from './views/SquadLoggerView'
import { ModelMetricsView } from './views/ModelMetricsView'
import { loadApiConfig, saveApiConfig, loadApprovals, saveApprovals, loadFeedback, saveFeedback } from './lib/api'

const PAGE_TITLES = {
  'visit-list': 'Priority Visit List & Feeder Drilldown',
  'area-map': 'Area × Month Risk Map',
  'section-risk': 'Next-Month Section Risk',
  'live-predictor': 'Interactive Live Predictor',
  'squad-logger': 'Pre-Visit Approvals & Squad Logger',
  'model-metrics': 'Model Metrics & Honest Baselines',
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem('lossradar_theme') || 'dark')
  const [activePage, setActivePage] = useState('visit-list')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [guideOpen, setGuideOpen] = useState(false)
  const [apiConfig, setApiConfig] = useState(() => loadApiConfig())
  const [approvals, setApprovals] = useState(() => loadApprovals())
  const [feedback, setFeedback] = useState(() => loadFeedback())
  const [selectedFeeder, setSelectedFeeder] = useState(null)

  const [meta, setMeta] = useState(null)
  const [datasets, setDatasets] = useState(null)
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') root.classList.add('dark')
    else root.classList.remove('dark')
    localStorage.setItem('lossradar_theme', theme)
  }, [theme])

  useEffect(() => {
    let cancelled = false
    const loadAll = async () => {
      try {
        const files = ['meta', 'forecast', 'val_board', 'test_board', 'area_month', 'sections', 'history']
        const res = await Promise.all(
          files.map((f) =>
            fetch(`/data/${f}.json`).then((r) => {
              if (!r.ok) throw new Error(`Failed to load /data/${f}.json (${r.status})`)
              return r.json()
            }),
          ),
        )
        if (cancelled) return
        setMeta(res[0])
        setDatasets({
          forecast: res[1],
          val_board: res[2],
          test_board: res[3],
          area_month: res[4],
          sections: res[5],
          history: res[6],
        })
      } catch (err) {
        if (!cancelled) setLoadError(err.message || 'Unable to load snapshot data.')
      }
    }
    loadAll()
    return () => { cancelled = true }
  }, [])

  const pendingCount = useMemo(() => {
    const done = new Set(feedback.map((f) => f.approval_id))
    return approvals.filter((a) => !done.has(a.approval_id)).length
  }, [approvals, feedback])

  const handleSaveApi = (cfg) => {
    setApiConfig(cfg)
    saveApiConfig(cfg)
  }

  const handleApprove = (payload) => {
    const now = new Date()
    const id = `APP-${now.toISOString().replace(/\D/g, '').slice(0, 14)}`
    const rec = {
      approval_id: id,
      approved_at: now.toISOString().slice(0, 19),
      status: 'APPROVED',
      ...payload,
    }
    const next = [...approvals, rec]
    setApprovals(next)
    saveApprovals(next)
    return rec
  }

  const handleLogOutcome = (rec) => {
    const next = [...feedback, rec]
    setFeedback(next)
    saveFeedback(next)
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-[#090e1a] dark:text-slate-100">
      <Sidebar
        activePage={activePage}
        onSelect={setActivePage}
        meta={meta}
        pendingCount={pendingCount}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="lg:pl-64 flex min-h-screen flex-col">
        <TopBar
          title={PAGE_TITLES[activePage]}
          theme={theme}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          onOpenMobile={() => setMobileOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onOpenGuide={() => setGuideOpen(true)}
          apiConnected={Boolean(apiConfig?.baseUrl)}
        />

        <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6 sm:py-6">
          {loadError ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-rose-500/30 bg-rose-500/10 p-10 text-center">
              <AlertCircle className="h-8 w-8 text-rose-500" />
              <h2 className="mt-3 text-base font-bold text-slate-900 dark:text-white">Could not load LossRadar data</h2>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{loadError}</p>
            </div>
          ) : !meta || !datasets ? (
            <div className="flex flex-col items-center justify-center py-28 text-slate-500 dark:text-slate-400">
              <Loader2 className="h-8 w-8 animate-spin text-teal-500" />
              <p className="mt-3 text-sm font-medium">Loading LossRadar workspace...</p>
            </div>
          ) : (
            <>
              {activePage === 'visit-list' && (
                <VisitListView datasets={datasets} meta={meta} onSelectFeeder={setSelectedFeeder} />
              )}
              {activePage === 'area-map' && <AreaMapView datasets={datasets} meta={meta} />}
              {activePage === 'section-risk' && <SectionRiskView datasets={datasets} meta={meta} />}
              {activePage === 'live-predictor' && (
                <LivePredictorView
                  datasets={datasets}
                  meta={meta}
                  apiConfig={apiConfig}
                  onOpenSettings={() => setSettingsOpen(true)}
                />
              )}
              {activePage === 'squad-logger' && (
                <SquadLoggerView
                  datasets={datasets}
                  approvals={approvals}
                  feedback={feedback}
                  onApprove={handleApprove}
                  onLogOutcome={handleLogOutcome}
                />
              )}
              {activePage === 'model-metrics' && <ModelMetricsView meta={meta} />}
            </>
          )}
        </main>

        <footer className="no-print border-t border-slate-200 dark:border-slate-800/80 px-4 py-4 sm:px-6 text-[11px] text-slate-500 dark:text-slate-400 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <span>LossRadar · Odisha Energy Innovation Hackathon 2027 (Problem 03 · TPCODL) · Team Powerranger (KIIT)</span>
          <span>Masked identifiers only · Officer approval required before field dispatch · Do not expose restricted utility data publicly without approval.</span>
        </footer>
      </div>

      <FeederDrawer
        row={selectedFeeder}
        history={selectedFeeder ? datasets?.history?.[selectedFeeder.feeder_mask_id] : []}
        onClose={() => setSelectedFeeder(null)}
        approvals={approvals}
        onApprove={handleApprove}
      />

      <ApiSettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        apiConfig={apiConfig}
        onSave={handleSaveApi}
      />

      <RoleGuideModal
        open={guideOpen}
        onClose={() => setGuideOpen(false)}
        onNavigate={setActivePage}
      />
    </div>
  )
}
