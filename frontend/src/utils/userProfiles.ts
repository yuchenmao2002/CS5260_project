export interface UserPreferences {
  homeCity: string
  hotelStars: number | null
  hotelBudgetPerNight: number | null
  hotelBudgetCurrency: string
  directOnly: boolean
  interests: string
  pace: string
}

export interface UserProfile {
  id: string
  nickname: string
  preferences: UserPreferences
  createdAt: string
  updatedAt: string
}

const STORAGE_KEY = 'smartflight.userProfiles.v1'
const ACTIVE_KEY = 'smartflight.activeUserId.v1'
const CONVERSATION_KEY = 'smartflight.activeConversationId.v1'
const LOCAL_MIGRATED_KEY = 'smartflight.profilesMigrated.v1'

export const GUEST_ID = 'guest'

const API_BASE = import.meta.env.VITE_API_URL || ''

export function emptyPreferences(): UserPreferences {
  return {
    homeCity: '',
    hotelStars: null,
    hotelBudgetPerNight: null,
    hotelBudgetCurrency: 'CNY',
    directOnly: false,
    interests: '',
    pace: '',
  }
}

function toUiPreferences(raw: Record<string, unknown> | UserPreferences | null | undefined): UserPreferences {
  const base = emptyPreferences()
  if (!raw || typeof raw !== 'object') return base
  const r = raw as Record<string, unknown>
  return {
    homeCity: String(r.homeCity ?? r.home_city ?? '') || '',
    hotelStars:
      r.hotelStars != null
        ? Number(r.hotelStars)
        : r.hotel_min_stars != null
          ? Number(r.hotel_min_stars)
          : null,
    hotelBudgetPerNight:
      r.hotelBudgetPerNight != null
        ? Number(r.hotelBudgetPerNight)
        : r.hotel_budget_per_night != null
          ? Number(r.hotel_budget_per_night)
          : null,
    hotelBudgetCurrency: String(r.hotelBudgetCurrency ?? r.hotel_budget_currency ?? 'CNY') || 'CNY',
    directOnly: Boolean(r.directOnly ?? r.direct_only ?? false),
    interests: String(r.interests ?? '') || '',
    pace: String(r.pace ?? '') || '',
  }
}

function normalizeServerProfile(raw: any): UserProfile {
  return {
    id: String(raw.id),
    nickname: String(raw.nickname || ''),
    preferences: toUiPreferences(raw.preferences),
    createdAt: String(raw.createdAt || raw.created_at || ''),
    updatedAt: String(raw.updatedAt || raw.updated_at || ''),
  }
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      // ignore
    }
    throw new Error(detail)
  }
  return response.json() as Promise<T>
}

/** Local snapshots used only for one-time migration. */
export function loadLocalProfilesSnapshot(): UserProfile[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as UserProfile[]
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export function loadActiveUserId(): string {
  return localStorage.getItem(ACTIVE_KEY) || GUEST_ID
}

export function saveActiveUserId(userId: string) {
  localStorage.setItem(ACTIVE_KEY, userId)
}

export function loadActiveConversationId(): string | null {
  return localStorage.getItem(CONVERSATION_KEY)
}

export function saveActiveConversationId(conversationId: string | null) {
  if (!conversationId) {
    localStorage.removeItem(CONVERSATION_KEY)
    return
  }
  localStorage.setItem(CONVERSATION_KEY, conversationId)
}

export async function fetchProfiles(): Promise<UserProfile[]> {
  const data = await apiJson<{ profiles: any[] }>('/api/profiles')
  return (data.profiles || []).map(normalizeServerProfile)
}

export async function createProfile(
  nickname: string,
  preferences?: Partial<UserPreferences>,
): Promise<UserProfile | { error: string }> {
  const trimmed = nickname.trim()
  if (!trimmed) {
    return { error: '昵称不能为空' }
  }
  try {
    const data = await apiJson<{ profile: any }>('/api/profiles', {
      method: 'POST',
      body: JSON.stringify({
        nickname: trimmed,
        preferences: preferences ? { ...emptyPreferences(), ...preferences } : undefined,
      }),
    })
    return normalizeServerProfile(data.profile)
  } catch (err) {
    return { error: err instanceof Error ? err.message : '创建失败' }
  }
}

export async function updateProfile(
  userId: string,
  patch: Partial<UserPreferences>,
): Promise<UserProfile | { error: string }> {
  try {
    const data = await apiJson<{ profile: any }>(`/api/profiles/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ preferences: patch }),
    })
    return normalizeServerProfile(data.profile)
  } catch (err) {
    return { error: err instanceof Error ? err.message : '更新失败' }
  }
}

export async function deleteProfile(userId: string): Promise<{ ok: true } | { error: string }> {
  try {
    await apiJson(`/api/profiles/${encodeURIComponent(userId)}`, { method: 'DELETE' })
    if (loadActiveUserId() === userId) {
      saveActiveUserId(GUEST_ID)
    }
    return { ok: true }
  } catch (err) {
    return { error: err instanceof Error ? err.message : '删除失败' }
  }
}

export function getProfile(profiles: UserProfile[], userId: string): UserProfile | null {
  if (userId === GUEST_ID) return null
  return profiles.find((item) => item.id === userId) || null
}

export function validateBudgetInput(raw: string): { ok: true; value: number | null } | { ok: false; error: string } {
  const trimmed = raw.trim()
  if (!trimmed) {
    return { ok: true, value: null }
  }
  if (!/^\d+$/.test(trimmed)) {
    return { ok: false, error: '预算须为正整数元，或留空表示不限' }
  }
  const value = Number(trimmed)
  if (!Number.isInteger(value) || value <= 0) {
    return { ok: false, error: '预算须为正整数元，或留空表示不限' }
  }
  return { ok: true, value }
}

/** Prefixed natural-language hints so the backend brief inherits durable prefs. */
export function preferencePrefix(prefs: UserPreferences | null | undefined, enabled: boolean): string {
  if (!enabled || !prefs) return ''
  const bits: string[] = []
  if (prefs.homeCity.trim()) {
    bits.push(`常用出发地是${prefs.homeCity.trim()}`)
  }
  if (prefs.hotelStars) {
    bits.push(`只要${prefs.hotelStars}星酒店`)
  }
  if (prefs.hotelBudgetPerNight != null) {
    bits.push(`酒店每晚不超过${prefs.hotelBudgetPerNight}${prefs.hotelBudgetCurrency || 'CNY'}`)
  }
  if (prefs.directOnly) {
    bits.push('机票只要直飞')
  }
  if (prefs.interests.trim()) {
    bits.push(`旅行兴趣：${prefs.interests.trim()}`)
  }
  if (prefs.pace.trim()) {
    bits.push(`节奏：${prefs.pace.trim()}`)
  }
  if (!bits.length) return ''
  return `【个人偏好】${bits.join('；')}。`
}

/**
 * One-time localStorage → server migration.
 * Only marks complete after server confirms; never overwrites existing server rows.
 */
export async function migrateLocalProfilesOnce(): Promise<{
  migrated: boolean
  created: number
  skipped: number
}> {
  if (localStorage.getItem(LOCAL_MIGRATED_KEY) === '1') {
    return { migrated: true, created: 0, skipped: 0 }
  }
  try {
    const status = await apiJson<{ migrated: boolean }>('/api/profiles/migration-status')
    if (status.migrated) {
      localStorage.setItem(LOCAL_MIGRATED_KEY, '1')
      return { migrated: true, created: 0, skipped: 0 }
    }
  } catch {
    // Server unreachable: keep local data and retry later.
    return { migrated: false, created: 0, skipped: 0 }
  }

  const local = loadLocalProfilesSnapshot()
  if (!local.length) {
    try {
      await apiJson('/api/profiles/import', {
        method: 'POST',
        body: JSON.stringify({ profiles: [] }),
      })
      localStorage.setItem(LOCAL_MIGRATED_KEY, '1')
    } catch {
      return { migrated: false, created: 0, skipped: 0 }
    }
    return { migrated: true, created: 0, skipped: 0 }
  }

  try {
    const result = await apiJson<{ created: number; skipped: number }>('/api/profiles/import', {
      method: 'POST',
      body: JSON.stringify({
        profiles: local.map((item) => ({
          id: item.id,
          nickname: item.nickname,
          preferences: item.preferences,
        })),
      }),
    })
    localStorage.setItem(LOCAL_MIGRATED_KEY, '1')
    // Keep local snapshot as backup; server is authoritative for edits after this.
    return { migrated: true, created: result.created || 0, skipped: result.skipped || 0 }
  } catch {
    return { migrated: false, created: 0, skipped: 0 }
  }
}
