const STORAGE_KEY = 'lossradar_api_cfg'
const APPROVALS_KEY = 'lossradar_approvals_v1'
const FEEDBACK_KEY = 'lossradar_feedback_v1'

export function loadApiConfig() {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (raw) return JSON.parse(raw)
  } catch {
    // ignore storage restrictions
  }
  return {
    baseUrl: import.meta.env.VITE_API_URL || '',
    apiKey: '',
  }
}

export function saveApiConfig(cfg) {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(cfg))
  } catch {
    // ignore
  }
}

export async function callBackend(path, { method = 'GET', body = null, config }) {
  const base = (config?.baseUrl || '').replace(/\/+$/, '')
  if (!base) throw new Error('Backend URL not configured. Open API Settings in the top bar.')
  const headers = { 'Content-Type': 'application/json' }
  if (config?.apiKey) headers['X-API-Key'] = config.apiKey
  const res = await fetch(`${base}${path}`, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const err = await res.json()
      msg = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail || err)
    } catch {
      // keep default
    }
    throw new Error(msg)
  }
  return res.json()
}

export function loadApprovals() {
  try {
    return JSON.parse(localStorage.getItem(APPROVALS_KEY) || '[]')
  } catch {
    return []
  }
}

export function saveApprovals(items) {
  localStorage.setItem(APPROVALS_KEY, JSON.stringify(items))
}

export function loadFeedback() {
  try {
    return JSON.parse(localStorage.getItem(FEEDBACK_KEY) || '[]')
  } catch {
    return []
  }
}

export function saveFeedback(items) {
  localStorage.setItem(FEEDBACK_KEY, JSON.stringify(items))
}
