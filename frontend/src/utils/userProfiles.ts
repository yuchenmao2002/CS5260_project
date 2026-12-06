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

export const GUEST_ID = 'guest'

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

export function loadProfiles(): UserProfile[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as UserProfile[]
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export function saveProfiles(profiles: UserProfile[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles))
}

export function loadActiveUserId(): string {
  return localStorage.getItem(ACTIVE_KEY) || GUEST_ID
}

export function saveActiveUserId(userId: string) {
  localStorage.setItem(ACTIVE_KEY, userId)
}

export function createProfile(nickname: string, preferences?: Partial<UserPreferences>): UserProfile | { error: string } {
  const trimmed = nickname.trim()
  if (!trimmed) {
    return { error: '昵称不能为空' }
  }
  const profiles = loadProfiles()
  if (profiles.some((item) => item.nickname.trim().toLowerCase() === trimmed.toLowerCase())) {
    return { error: '昵称已存在' }
  }
  const now = new Date().toISOString()
  const profile: UserProfile = {
    id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    nickname: trimmed,
    preferences: { ...emptyPreferences(), ...preferences },
    createdAt: now,
    updatedAt: now,
  }
  profiles.push(profile)
  saveProfiles(profiles)
  return profile
}

export function updateProfile(userId: string, patch: Partial<UserPreferences>): UserProfile | null {
  const profiles = loadProfiles()
  const index = profiles.findIndex((item) => item.id === userId)
  if (index < 0) return null
  profiles[index] = {
    ...profiles[index],
    preferences: { ...profiles[index].preferences, ...patch },
    updatedAt: new Date().toISOString(),
  }
  saveProfiles(profiles)
  return profiles[index]
}

export function deleteProfile(userId: string): boolean {
  const profiles = loadProfiles().filter((item) => item.id !== userId)
  saveProfiles(profiles)
  if (loadActiveUserId() === userId) {
    saveActiveUserId(GUEST_ID)
  }
  return true
}

export function getProfile(userId: string): UserProfile | null {
  if (userId === GUEST_ID) return null
  return loadProfiles().find((item) => item.id === userId) || null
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
