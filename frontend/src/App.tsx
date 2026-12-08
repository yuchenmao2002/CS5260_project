import { useState, useRef, useEffect, useCallback } from 'react'
import { ChatMessage } from './components/ChatMessage'
import { ConversationList } from './components/ConversationList'
import { ExecutionPanel } from './components/ExecutionPanel'
import { UserPanel } from './components/UserPanel'
import './App.css'
import type {
  AttractionPlace,
  ChatProgressStage,
  ConversationSummary,
  ExecutionTrace,
  FilterTag,
  FlightOption,
  HotelStay,
  ItineraryPlan,
  TraceEvent,
} from './types'
import {
  createConversation,
  deleteConversation,
  getConversationDetail,
  listConversations,
  renameConversation,
  sendChatMessageStream,
} from './api'
import { getFlightRouteLabel, googleFlightsSearchUrl } from './utils/flightRoute'
import {
  GUEST_ID,
  createProfile,
  deleteProfile,
  fetchProfiles,
  getProfile,
  loadActiveConversationId,
  loadActiveUserId,
  migrateLocalProfilesOnce,
  saveActiveConversationId,
  saveActiveUserId,
  updateProfile,
  type UserPreferences,
  type UserProfile,
} from './utils/userProfiles'

function createSessionId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `chat-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function formatLoadingTitle(message: string | null) {
  const base = (message || 'Searching flights').trim()
  return base.replace(/(\.\.\.|…)+\s*$/, '')
}

const STAGE_SUBTEXT: Record<ChatProgressStage, string> = {
  starting_pipeline: 'Starting the request pipeline.',
  checking_intent: 'Checking whether this is a flight, itinerary, or hotel request.',
  extracting_query: 'Reading route, date, passenger, and destination details.',
  extracting_preferences: 'Reading airline, price, stop, and duration preferences.',
  searching_flights: 'Checking live route combinations and available options.',
  ranking_results: 'Ranking and filtering the available options.',
  discussing_trip: 'Asking about trip details that are still undecided.',
  searching_hotels: 'Searching live hotel prices and availability.',
  planning_itinerary: 'Searching live weather, opening hours, and events.',
  preparing_results: 'Preparing the results for display.',
  writing_recommendation: 'Writing a short recommendation based on what was found.',
}

interface MessageRecord {
  id: string
  role: 'user' | 'assistant'
  content: string
  flights?: FlightOption[]
  hotels?: HotelStay[]
  attractions?: AttractionPlace[]
  itinerary?: ItineraryPlan
  resultSetId?: string
  descriptionOfRecommendation?: string
  executionTrace?: ExecutionTrace | null
}

function createMessageId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `msg-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function getLoadingSubtext(stage: ChatProgressStage | null, elapsedSeconds: number) {
  if (elapsedSeconds >= 12) {
    return 'Still working. Live lookups can take a little longer.'
  }
  if (elapsedSeconds >= 6) {
    return 'Still working. The request is active and more updates should appear soon.'
  }
  if (stage && STAGE_SUBTEXT[stage]) {
    return STAGE_SUBTEXT[stage]
  }
  return 'Preparing your request...'
}

function conversationIdFromUrl(): string | null {
  try {
    const params = new URLSearchParams(window.location.search)
    return params.get('session')
  } catch {
    return null
  }
}

function writeConversationUrl(conversationId: string | null) {
  try {
    const url = new URL(window.location.href)
    if (conversationId) url.searchParams.set('session', conversationId)
    else url.searchParams.delete('session')
    window.history.replaceState({}, '', url.toString())
  } catch {
    // ignore
  }
}

export default function App() {
  const [messages, setMessages] = useState<MessageRecord[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [loadingMessage, setLoadingMessage] = useState<string | null>(null)
  const [loadingStage, setLoadingStage] = useState<ChatProgressStage | null>(null)
  const [loadingElapsedSeconds, setLoadingElapsedSeconds] = useState(0)
  const [activeTags, setActiveTags] = useState<FilterTag[]>([])
  const [userLocation, setUserLocation] = useState<string | undefined>(undefined)
  const [profiles, setProfiles] = useState<UserProfile[]>([])
  const [activeUserId, setActiveUserId] = useState<string>(() => loadActiveUserId())
  const [attachPreferences, setAttachPreferences] = useState(true)
  const [prefsUsedThisChat, setPrefsUsedThisChat] = useState(false)
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [activeConversationId, setActiveConversationId] = useState<string | null>(
    () => conversationIdFromUrl() || loadActiveConversationId(),
  )
  const [historicalTrace, setHistoricalTrace] = useState<TraceEvent[]>([])
  const [latestTrace, setLatestTrace] = useState<ExecutionTrace | null>(null)

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const sessionIdRef = useRef(createSessionId())
  const conversationIdRef = useRef<string | null>(activeConversationId)
  const chatsByUserRef = useRef<
    Record<
      string,
      {
        sessionId: string
        conversationId: string | null
        messages: MessageRecord[]
        prefsUsed: boolean
        historicalTrace: TraceEvent[]
        latestTrace: ExecutionTrace | null
      }
    >
  >({})

  const filtersRef = useRef<HTMLDivElement>(null)
  const scrollToBottom = () => messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  const scrollToFilters = () => filtersRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  const refreshConversations = useCallback(async (profileId: string) => {
    try {
      const items = await listConversations(profileId)
      setConversations(items)
    } catch {
      setConversations([])
    }
  }, [])

  const applyConversationSelection = (conversationId: string | null, threadId?: string) => {
    conversationIdRef.current = conversationId
    setActiveConversationId(conversationId)
    saveActiveConversationId(conversationId)
    writeConversationUrl(conversationId)
    if (threadId) sessionIdRef.current = threadId
  }

  const startFreshChat = async () => {
    if (loading) return
    try {
      const created = await createConversation(activeUserId, createSessionId())
      sessionIdRef.current = created.threadId
      applyConversationSelection(created.id, created.threadId)
      setMessages([])
      setActiveTags([])
      setPrefsUsedThisChat(false)
      setLoadingMessage(null)
      setLoadingStage(null)
      setHistoricalTrace([])
      setLatestTrace(null)
      chatsByUserRef.current[activeUserId] = {
        sessionId: created.threadId,
        conversationId: created.id,
        messages: [],
        prefsUsed: false,
        historicalTrace: [],
        latestTrace: null,
      }
      await refreshConversations(activeUserId)
    } catch (err) {
      appendAssistantMessage(`无法创建会话：${err instanceof Error ? err.message : '失败'}`)
    }
  }

  const selectUser = (userId: string) => {
    if (loading || userId === activeUserId) return
    chatsByUserRef.current[activeUserId] = {
      sessionId: sessionIdRef.current,
      conversationId: conversationIdRef.current,
      messages,
      prefsUsed: prefsUsedThisChat,
      historicalTrace,
      latestTrace,
    }
    const cached = chatsByUserRef.current[userId]
    setActiveUserId(userId)
    saveActiveUserId(userId)
    void refreshConversations(userId)
    if (cached) {
      sessionIdRef.current = cached.sessionId
      applyConversationSelection(cached.conversationId, cached.sessionId)
      setMessages(cached.messages)
      setPrefsUsedThisChat(cached.prefsUsed)
      setHistoricalTrace(cached.historicalTrace)
      setLatestTrace(cached.latestTrace)
    } else {
      void (async () => {
        const created = await createConversation(userId, createSessionId())
        sessionIdRef.current = created.threadId
        applyConversationSelection(created.id, created.threadId)
        setMessages([])
        setActiveTags([])
        setPrefsUsedThisChat(false)
        setLoadingMessage(null)
        setLoadingStage(null)
        setHistoricalTrace([])
        setLatestTrace(null)
        await refreshConversations(userId)
      })()
    }
  }

  const restoreConversation = async (conversationId: string) => {
    if (loading) return
    try {
      const detail = await getConversationDetail(conversationId)
      const restored: MessageRecord[] = (detail.messages || []).map((item) => ({
        id: createMessageId(),
        role: item.role,
        content: item.content,
      }))
      // Attach last-known result cards to the last assistant message without re-running tools.
      const lastAssistantIdx = [...restored].map((m) => m.role).lastIndexOf('assistant')
      if (lastAssistantIdx >= 0) {
        restored[lastAssistantIdx] = {
          ...restored[lastAssistantIdx],
          flights: (detail.results?.flights as FlightOption[] | undefined) || undefined,
          hotels: (detail.results?.hotels as HotelStay[] | undefined) || undefined,
          attractions: (detail.results?.attractions as AttractionPlace[] | undefined) || undefined,
          itinerary: (detail.results?.itinerary as ItineraryPlan | undefined) || undefined,
        }
      }
      sessionIdRef.current = detail.conversation.threadId
      applyConversationSelection(detail.conversation.id, detail.conversation.threadId)
      setMessages(restored)
      setPrefsUsedThisChat(restored.length > 0)
      setHistoricalTrace(detail.trace || [])
      setLatestTrace(null)
      setActiveTags([])
    } catch (err) {
      appendAssistantMessage(`无法恢复会话：${err instanceof Error ? err.message : '失败'}`)
    }
  }

  useEffect(() => {
    chatsByUserRef.current[activeUserId] = {
      sessionId: sessionIdRef.current,
      conversationId: conversationIdRef.current,
      messages,
      prefsUsed: prefsUsedThisChat,
      historicalTrace,
      latestTrace,
    }
  }, [activeUserId, messages, prefsUsedThisChat, historicalTrace, latestTrace])

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      await migrateLocalProfilesOnce()
      if (cancelled) return
      try {
        const remote = await fetchProfiles()
        if (!cancelled) setProfiles(remote)
      } catch {
        if (!cancelled) setProfiles([])
      }
      if (!cancelled) await refreshConversations(activeUserId)
      const bootConversation = conversationIdFromUrl() || loadActiveConversationId()
      if (bootConversation && !cancelled) {
        try {
          await restoreConversation(bootConversation)
        } catch {
          // fall through to create
        }
      } else if (!cancelled && !conversationIdRef.current) {
        try {
          const created = await createConversation(activeUserId, sessionIdRef.current)
          sessionIdRef.current = created.threadId
          applyConversationSelection(created.id, created.threadId)
          await refreshConversations(activeUserId)
        } catch {
          // chat can still auto-create on first message
        }
      }
    })()
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    fetch('https://get.geojs.io/v1/ip/geo.json')
      .then((res) => res.json())
      .then((data) => {
        if (data.city && data.country) {
          setUserLocation(`${data.city}, ${data.country}`)
        }
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    const last = messages[messages.length - 1]
    if (last?.role === 'assistant' && last?.flights?.length) {
      scrollToFilters()
    } else {
      scrollToBottom()
    }
  }, [messages])

  useEffect(() => {
    if (!loading) {
      setLoadingElapsedSeconds(0)
      return
    }
    setLoadingElapsedSeconds(0)
    const t1 = window.setTimeout(() => setLoadingElapsedSeconds(6), 6_000)
    const t2 = window.setTimeout(() => setLoadingElapsedSeconds(12), 12_000)
    return () => {
      window.clearTimeout(t1)
      window.clearTimeout(t2)
    }
  }, [loading])

  const handleToggleTag = (tag: FilterTag, isActive: boolean) => {
    setActiveTags((prev) => {
      if (!isActive) return prev.filter((t) => t.id !== tag.id)
      const idx = prev.findIndex((t) => t.id === tag.id)
      if (idx >= 0) {
        const copy = [...prev]
        copy[idx] = tag
        return copy
      }
      return [...prev, tag]
    })
  }

  function appendAssistantMessage(content: string) {
    setMessages((prev) => [...prev, { id: createMessageId(), role: 'assistant', content }])
  }

  const handleBookFlight = (_messageId: string, _resultSetId: string | undefined, flight: FlightOption) => {
    const url = flight.bookingUrl || googleFlightsSearchUrl(flight)
    if (!url) {
      appendAssistantMessage(
        `Unable to open Google Flights for ${getFlightRouteLabel(flight)}: missing search link.`,
      )
      return
    }
    window.open(url, '_blank', 'noopener,noreferrer')
  }

  const sendMessage = async () => {
    const text = input.trim()
    if (!text || loading) return

    const profile = getProfile(profiles, activeUserId)
    const shouldAttach = attachPreferences && !prefsUsedThisChat && activeUserId !== GUEST_ID
    const requestSessionId = sessionIdRef.current
    const requestConversationId = conversationIdRef.current
    const requestUserId = activeUserId

    setInput('')
    setActiveTags([])
    if (shouldAttach) setPrefsUsedThisChat(true)

    setMessages((prev) => [...prev, { id: createMessageId(), role: 'user', content: text }])
    setLoading(true)
    setLoadingMessage('Starting the flight request pipeline...')

    try {
      const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
      const data = await sendChatMessageStream(
        {
          message: text,
          session_id: requestSessionId,
          conversation_id: requestConversationId || undefined,
          context: {
            timeZone,
            location: userLocation,
            filters: activeTags,
            preferences: shouldAttach && profile ? profile.preferences : undefined,
            userId: requestUserId,
            conversationId: requestConversationId || undefined,
            attachPreferences: shouldAttach,
          },
        },
        {
          onProgress: (event) => {
            setLoadingMessage(event.message)
            setLoadingStage(event.stage)
          },
        },
      )

      const assistant: MessageRecord = {
        id: createMessageId(),
        role: 'assistant',
        content: data.reply,
        flights: data.flights ?? undefined,
        hotels: data.hotels ?? undefined,
        attractions: data.attractions ?? undefined,
        itinerary: data.itinerary ?? undefined,
        resultSetId: data.resultSetId ?? undefined,
        descriptionOfRecommendation: data.description_of_recommendation ?? undefined,
        executionTrace: data.executionTrace ?? null,
      }

      const stillCurrent =
        sessionIdRef.current === requestSessionId && conversationIdRef.current === requestConversationId

      if (stillCurrent) {
        if (data.conversationId && data.conversationId !== conversationIdRef.current) {
          applyConversationSelection(data.conversationId, requestSessionId)
        }
        setMessages((prev) => [...prev, assistant])
        setLatestTrace(data.executionTrace ?? null)
        void refreshConversations(requestUserId)
      } else {
        const cached = chatsByUserRef.current[requestUserId]
        if (cached && cached.sessionId === requestSessionId) {
          cached.messages = [...cached.messages, assistant]
          cached.latestTrace = data.executionTrace ?? null
          if (data.conversationId) cached.conversationId = data.conversationId
        }
      }
    } catch (err) {
      const errorMessage = {
        id: createMessageId(),
        role: 'assistant' as const,
        content: `Error: ${err instanceof Error ? err.message : 'Request failed'}`,
      }
      if (sessionIdRef.current === requestSessionId) {
        setMessages((prev) => [...prev, errorMessage])
      }
    } finally {
      setLoading(false)
      setLoadingMessage(null)
      setLoadingStage(null)
    }
  }

  return (
    <div className="app app-with-users">
      <header className="header">
        <h1>SmartFlight</h1>
        <p className="subtitle">Flights, itineraries, hotels, and attractions · NUS CS5260 Project</p>
      </header>

      <div className="app-body">
        <div className="side-rail">
          <UserPanel
            profiles={profiles}
            activeUserId={activeUserId}
            attachPreferences={attachPreferences}
            onSelectUser={(userId) => {
              if (loading) return
              selectUser(userId)
            }}
            onCreateProfile={async (nickname) => {
              const result = await createProfile(nickname)
              if (!('error' in result)) {
                setProfiles((prev) => [...prev, result])
              }
              return result
            }}
            onUpdateProfile={async (userId: string, prefs: UserPreferences) => {
              const result = await updateProfile(userId, prefs)
              if (!('error' in result)) {
                setProfiles((prev) => prev.map((item) => (item.id === userId ? result : item)))
              }
              return result
            }}
            onDeleteProfile={async (userId) => {
              const result = await deleteProfile(userId)
              if (!('error' in result)) {
                setProfiles((prev) => prev.filter((item) => item.id !== userId))
                await refreshConversations(GUEST_ID)
              }
              return result
            }}
            onAttachPreferencesChange={setAttachPreferences}
            onNewChat={() => void startFreshChat()}
          />
          <ConversationList
            conversations={conversations}
            activeConversationId={activeConversationId}
            disabled={loading}
            onSelect={(id) => void restoreConversation(id)}
            onNew={() => void startFreshChat()}
            onRename={async (id, title) => {
              await renameConversation(id, title)
              await refreshConversations(activeUserId)
            }}
            onDelete={async (id) => {
              await deleteConversation(id)
              if (conversationIdRef.current === id) {
                await startFreshChat()
              } else {
                await refreshConversations(activeUserId)
              }
            }}
            onRefresh={() => void refreshConversations(activeUserId)}
          />
        </div>

        <main className="chat-container">
          <div className="messages">
            {messages.length === 0 && (
              <div className="welcome">
                <p>Tell me your travel plans in natural language.</p>
                <p className="hint">
                  e.g. &quot;Plan a 5-day Tokyo trip and book a hotel&quot; or &quot;Find a flight to Paris&quot;
                </p>
              </div>
            )}
            {messages.map((m, i) => (
              <ChatMessage
                key={m.id}
                messageId={m.id}
                role={m.role}
                content={m.content}
                flights={m.flights}
                hotels={m.hotels}
                attractions={m.attractions}
                itinerary={m.itinerary}
                resultSetId={m.resultSetId}
                descriptionOfRecommendation={m.descriptionOfRecommendation}
                filtersRef={i === messages.length - 1 ? filtersRef : undefined}
                onToggleTag={handleToggleTag}
                onBookFlight={handleBookFlight}
              />
            ))}
            {loading && (
              <div className="message assistant">
                <div className="bubble loading-bubble" aria-live="polite">
                  <div className="loading-line">
                    <span className="loading-text">{formatLoadingTitle(loadingMessage)}</span>
                    <span className="loading-dots" aria-hidden="true">
                      <span></span>
                      <span></span>
                      <span></span>
                    </span>
                  </div>
                  <div className="loading-subtext">{getLoadingSubtext(loadingStage, loadingElapsedSeconds)}</div>
                </div>
              </div>
            )}
            <ExecutionPanel trace={latestTrace} historicalEvents={historicalTrace} />
            <div ref={messagesEndRef} />
          </div>

          <div className="input-container">
            <div className="input-area">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && void sendMessage()}
                placeholder={messages.length === 0 ? 'Plan a 5-day Tokyo trip and book a hotel' : ''}
                disabled={loading}
              />
              <button onClick={() => void sendMessage()} disabled={loading || !input.trim()}>
                Send
              </button>
            </div>
          </div>
        </main>
      </div>
    </div>
  )
}
