import { useState } from 'react'
import type { ConversationSummary } from '../types'

interface ConversationListProps {
  conversations: ConversationSummary[]
  activeConversationId: string | null
  disabled?: boolean
  onSelect: (conversationId: string) => void
  onNew: () => void
  onRename: (conversationId: string, title: string) => Promise<void> | void
  onDelete: (conversationId: string) => Promise<void> | void
  onRefresh: () => void
}

export function ConversationList({
  conversations,
  activeConversationId,
  disabled,
  onSelect,
  onNew,
  onRename,
  onDelete,
  onRefresh,
}: ConversationListProps) {
  const [renamingId, setRenamingId] = useState<string | null>(null)
  const [draft, setDraft] = useState('')

  return (
    <div className="conversation-list" aria-label="Conversations">
      <div className="conversation-list-header">
        <h3>历史会话</h3>
        <div className="conversation-list-actions">
          <button type="button" className="user-link-btn" disabled={disabled} onClick={onNew}>
            新建
          </button>
          <button type="button" className="user-link-btn" disabled={disabled} onClick={onRefresh}>
            刷新
          </button>
        </div>
      </div>
      <ul className="conversation-items">
        {conversations.length === 0 ? (
          <li className="trip-note">暂无会话</li>
        ) : (
          conversations.map((item) => (
            <li key={item.id} className={item.id === activeConversationId ? 'active' : ''}>
              {renamingId === item.id ? (
                <form
                  className="conversation-rename"
                  onSubmit={(event) => {
                    event.preventDefault()
                    void onRename(item.id, draft.trim() || item.title || '未命名会话')
                    setRenamingId(null)
                  }}
                >
                  <input
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                    aria-label="会话标题"
                    autoFocus
                  />
                  <button type="submit">保存</button>
                  <button type="button" onClick={() => setRenamingId(null)}>
                    取消
                  </button>
                </form>
              ) : (
                <>
                  <button
                    type="button"
                    className="conversation-item-btn"
                    disabled={disabled}
                    onClick={() => onSelect(item.id)}
                    title={item.title || '未命名会话'}
                  >
                    <span className="conversation-title">{item.title || '未命名会话'}</span>
                    <span className="conversation-time">
                      {item.updatedAt ? new Date(item.updatedAt).toLocaleString() : ''}
                    </span>
                  </button>
                  <div className="conversation-item-actions">
                    <button
                      type="button"
                      className="user-link-btn"
                      disabled={disabled}
                      onClick={() => {
                        setRenamingId(item.id)
                        setDraft(item.title || '')
                      }}
                    >
                      重命名
                    </button>
                    <button
                      type="button"
                      className="user-danger-btn"
                      disabled={disabled}
                      onClick={() => {
                        if (window.confirm('删除该会话及其检查点？')) {
                          void onDelete(item.id)
                        }
                      }}
                    >
                      删除
                    </button>
                  </div>
                </>
              )}
            </li>
          ))
        )}
      </ul>
    </div>
  )
}
