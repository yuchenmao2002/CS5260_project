import { useMemo, useState } from 'react'
import {
  GUEST_ID,
  emptyPreferences,
  type UserPreferences,
  type UserProfile,
  validateBudgetInput,
} from '../utils/userProfiles'

interface UserPanelProps {
  profiles: UserProfile[]
  activeUserId: string
  attachPreferences: boolean
  onSelectUser: (userId: string) => void
  onCreateProfile: (nickname: string) => Promise<UserProfile | { error: string }>
  onUpdateProfile: (userId: string, prefs: UserPreferences) => Promise<UserProfile | { error: string }>
  onDeleteProfile: (userId: string) => Promise<{ ok: true } | { error: string }>
  onAttachPreferencesChange: (value: boolean) => void
  onNewChat: () => void
}

export function UserPanel({
  profiles,
  activeUserId,
  attachPreferences,
  onSelectUser,
  onCreateProfile,
  onUpdateProfile,
  onDeleteProfile,
  onAttachPreferencesChange,
  onNewChat,
}: UserPanelProps) {
  const [creating, setCreating] = useState(false)
  const [draftName, setDraftName] = useState('')
  const [createError, setCreateError] = useState<string | null>(null)
  const [editing, setEditing] = useState(false)
  const [editDraft, setEditDraft] = useState<UserPreferences>(emptyPreferences())
  const [editError, setEditError] = useState<string | null>(null)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [busy, setBusy] = useState(false)

  const activeProfile = useMemo(
    () => profiles.find((item) => item.id === activeUserId) || null,
    [profiles, activeUserId],
  )

  const openCreate = () => {
    setCreating(true)
    setDraftName('')
    setCreateError(null)
  }

  const cancelCreate = () => {
    setCreating(false)
    setDraftName('')
    setCreateError(null)
  }

  const submitCreate = async () => {
    setBusy(true)
    try {
      const result = await onCreateProfile(draftName)
      if ('error' in result) {
        setCreateError(result.error)
        return
      }
      onSelectUser(result.id)
      setCreating(false)
      setDraftName('')
      setCreateError(null)
    } finally {
      setBusy(false)
    }
  }

  const openEdit = () => {
    if (!activeProfile) return
    setEditDraft({ ...activeProfile.preferences })
    setEditError(null)
    setConfirmDelete(false)
    setEditing(true)
  }

  const cancelEdit = () => {
    setEditing(false)
    setEditError(null)
    setConfirmDelete(false)
  }

  const saveEdit = async () => {
    if (!activeProfile) return
    const budgetCheck = validateBudgetInput(
      editDraft.hotelBudgetPerNight == null ? '' : String(editDraft.hotelBudgetPerNight),
    )
    if (!budgetCheck.ok) {
      setEditError(budgetCheck.error)
      return
    }
    setBusy(true)
    try {
      const result = await onUpdateProfile(activeProfile.id, {
        ...editDraft,
        hotelBudgetPerNight: budgetCheck.value,
        homeCity: editDraft.homeCity.trim(),
        interests: editDraft.interests.trim(),
        pace: editDraft.pace.trim(),
      })
      if ('error' in result) {
        setEditError(result.error)
        return
      }
      setEditing(false)
    } finally {
      setBusy(false)
    }
  }

  const clearBudgetAndStars = () => {
    setEditDraft((prev) => ({ ...prev, hotelBudgetPerNight: null, hotelStars: null }))
  }

  const removeUser = async () => {
    if (!activeProfile) return
    if (!confirmDelete) {
      setConfirmDelete(true)
      return
    }
    setBusy(true)
    try {
      const result = await onDeleteProfile(activeProfile.id)
      if ('error' in result) {
        setEditError(result.error)
        return
      }
      onSelectUser(GUEST_ID)
      setEditing(false)
      setConfirmDelete(false)
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside className="user-panel" aria-label="Users">
      <div className="user-panel-header">
        <h2>用户</h2>
        <button type="button" className="user-link-btn" onClick={onNewChat} disabled={busy}>
          新对话
        </button>
      </div>

      <ul className="user-list">
        <li>
          <button
            type="button"
            className={activeUserId === GUEST_ID ? 'user-item active' : 'user-item'}
            onClick={() => onSelectUser(GUEST_ID)}
            disabled={busy}
          >
            访客
          </button>
        </li>
        {profiles.map((profile) => (
          <li key={profile.id}>
            <button
              type="button"
              className={activeUserId === profile.id ? 'user-item active' : 'user-item'}
              onClick={() => onSelectUser(profile.id)}
              disabled={busy}
            >
              {profile.nickname}
            </button>
          </li>
        ))}
      </ul>

      {!creating ? (
        <button type="button" className="user-secondary-btn" onClick={openCreate} disabled={busy}>
          新建用户
        </button>
      ) : (
        <div className="user-create-box">
          <input
            value={draftName}
            onChange={(event) => setDraftName(event.target.value)}
            placeholder="昵称"
            aria-label="新用户昵称"
            disabled={busy}
          />
          {createError ? <p className="user-error">{createError}</p> : null}
          <div className="user-edit-actions">
            <button type="button" onClick={() => void submitCreate()} disabled={busy}>
              保存
            </button>
            <button type="button" className="user-link-btn" onClick={cancelCreate} disabled={busy}>
              取消
            </button>
          </div>
        </div>
      )}

      {activeProfile ? (
        <div className="user-pref-summary">
          <p>
            <strong>{activeProfile.nickname}</strong>
          </p>
          <p className="trip-note">
            {[
              activeProfile.preferences.homeCity || null,
              activeProfile.preferences.hotelStars ? `${activeProfile.preferences.hotelStars}星` : null,
              activeProfile.preferences.hotelBudgetPerNight != null
                ? `每晚${activeProfile.preferences.hotelBudgetPerNight}`
                : null,
              activeProfile.preferences.directOnly ? '只直飞' : null,
            ]
              .filter(Boolean)
              .join(' · ') || '暂无偏好'}
          </p>
          <button type="button" className="user-secondary-btn" onClick={openEdit} disabled={busy}>
            个人偏好
          </button>
        </div>
      ) : (
        <p className="trip-note">访客没有保存的个人偏好。</p>
      )}

      <label className="user-attach">
        <input
          type="checkbox"
          checked={attachPreferences}
          onChange={(event) => onAttachPreferencesChange(event.target.checked)}
          disabled={activeUserId === GUEST_ID || busy}
        />
        首条消息附带个人偏好
      </label>

      {editing && activeProfile ? (
        <div className="user-modal" role="dialog" aria-label="编辑个人偏好">
          <div className="user-modal-card">
            <h3>{activeProfile.nickname} · 个人偏好</h3>
            <label>
              常用出发城市
              <input
                value={editDraft.homeCity}
                onChange={(event) => setEditDraft((prev) => ({ ...prev, homeCity: event.target.value }))}
              />
            </label>
            <label>
              酒店星级
              <select
                value={editDraft.hotelStars ?? ''}
                onChange={(event) =>
                  setEditDraft((prev) => ({
                    ...prev,
                    hotelStars: event.target.value ? Number(event.target.value) : null,
                  }))
                }
              >
                <option value="">不限</option>
                <option value="5">五星</option>
                <option value="4">四星</option>
                <option value="3">三星</option>
              </select>
            </label>
            <label>
              每晚预算（正整数元，可空）
              <input
                value={editDraft.hotelBudgetPerNight ?? ''}
                onChange={(event) => {
                  const raw = event.target.value
                  if (!raw.trim()) {
                    setEditDraft((prev) => ({ ...prev, hotelBudgetPerNight: null }))
                    return
                  }
                  if (!/^\d+$/.test(raw)) {
                    setEditError('预算须为正整数元，或留空表示不限')
                    return
                  }
                  setEditError(null)
                  setEditDraft((prev) => ({ ...prev, hotelBudgetPerNight: Number(raw) }))
                }}
              />
            </label>
            <label className="user-attach">
              <input
                type="checkbox"
                checked={editDraft.directOnly}
                onChange={(event) => setEditDraft((prev) => ({ ...prev, directOnly: event.target.checked }))}
              />
              机票只要直飞
            </label>
            <label>
              旅行兴趣
              <input
                value={editDraft.interests}
                onChange={(event) => setEditDraft((prev) => ({ ...prev, interests: event.target.value }))}
                placeholder="例如：历史文化"
              />
            </label>
            <label>
              节奏
              <input
                value={editDraft.pace}
                onChange={(event) => setEditDraft((prev) => ({ ...prev, pace: event.target.value }))}
                placeholder="例如：轻松"
              />
            </label>
            {editError ? <p className="user-error">{editError}</p> : null}
            <div className="user-edit-actions">
              <button type="button" onClick={() => void saveEdit()} disabled={busy}>
                保存
              </button>
              <button type="button" className="user-link-btn" onClick={clearBudgetAndStars} disabled={busy}>
                清空预算与星级
              </button>
              <button type="button" className="user-link-btn" onClick={cancelEdit} disabled={busy}>
                取消
              </button>
              <button type="button" className="user-danger-btn" onClick={() => void removeUser()} disabled={busy}>
                {confirmDelete ? '确认删除' : '删除用户'}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </aside>
  )
}
