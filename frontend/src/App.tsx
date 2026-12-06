import { useState, useRef, useEffect } from 'react'
import { ChatMessage } from './components/ChatMessage'
import { UserPanel } from './components/UserPanel'
import './App.css'
import type { AttractionPlace, ChatProgressStage, FilterTag, FlightOption, HotelStay, ItineraryPlan } from './types'
import { fetchBookingUrl, sendChatMessageStream } from './api'
import { getFlightRouteLabel } from './utils/flightRoute'
import {
  GUEST_ID,
  getProfile,
  loadActiveUserId,
  loadProfiles,
  saveActiveUserId,
  saveProfiles,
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

export default function App() {
  const [messages, setMessages] = useState<MessageRecord[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [loadingMessage, setLoadingMessage] = useState<string | null>(null)
  const [loadingStage, setLoadingStage] = useState<ChatProgressStage | null>(null)
  const [loadingElapsedSeconds, setLoadingElapsedSeconds] = useState(0)
  const [activeTags, setActiveTags] = useState<FilterTag[]>([])
  const [userLocation, setUserLocation] = useState<string | undefined>(undefined)
  const [bookingFlightIds, setBookingFlightIds] = useState<Record<string, boolean>>({})
  const [profiles, setProfiles] = useState<UserProfile[]>(() => loadProfiles())
  const [activeUserId, setActiveUserId] = useState<string>(() => loadActiveUserId())
  const [attachPreferences, setAttachPreferences] = useState(true)
  const [prefsUsedThisChat, setPrefsUsedThisChat] = useState(false)

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const sessionIdRef = useRef(createSessionId())
  const chatsByUserRef = useRef<Record<string, { sessionId: string; messages: MessageRecord[] }>>({})

  const filtersRef = useRef<HTMLDivElement>(null)
  const scrollToBottom = () => messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  const scrollToFilters = () => filtersRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  const persistProfiles = (next: UserProfile[]) => {
    saveProfiles(next)
    setProfiles(next)
  }

  const startFreshChat = () => {
    sessionIdRef.current = createSessionId()
    setMessages([])
    setActiveTags([])
    setBookingFlightIds({})
    setPrefsUsedThisChat(false)
    setLoading(false)
    setLoadingMessage(null)
    setLoadingStage(null)
  }

  const selectUser = (userId: string) => {
    chatsByUserRef.current[activeUserId] = {
      sessionId: sessionIdRef.current,
      messages,
    }
    const cached = chatsByUserRef.current[userId]
    setActiveUserId(userId)
    saveActiveUserId(userId)
    if (cached) {
      sessionIdRef.current = cached.sessionId
      setMessages(cached.messages)
    } else {
      startFreshChat()
    }
    setPrefsUsedThisChat(false)
  }

  useEffect(() => {
    fetch('https://get.geojs.io/v1/ip/geo.json')
      .then(res => res.json())
      .then(data => {
        if (data.city && data.country) {
          setUserLocation(`${data.city}, ${data.country}`)
        }
      })
      .catch(() => {
        // Fail silently; we still have timezone as a fallback.
      })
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
    setActiveTags(prev => {
      if (!isActive) {
        return prev.filter(t => t.id !== tag.id)
      }

      const idx = prev.findIndex(t => t.id === tag.id)
      if (idx >= 0) {
        const copy = [...prev]
        copy[idx] = tag
        return copy
      }

      return [...prev, tag]
    })
  }

  const appendAssistantMessage = (content: string) => {
    setMessages(prev => [...prev, { id: createMessageId(), role: 'assistant', content }])
  }

  const cacheBookingUrl = (messageId: string, flightId: string, bookingUrl: string) => {
    setMessages(prev =>
      prev.map(message => {
        if (message.id !== messageId || !message.flights) {
          return message
        }

        return {
          ...message,
          flights: message.flights.map(flight =>
            flight.id === flightId ? { ...flight, bookingUrl } : flight,
          ),
        }
      }),
    )
  }

  const handleBookFlight = async (messageId: string, resultSetId: string | undefined, flight: FlightOption) => {
    const bookingKey = `${messageId}:${flight.id}`
    const routeLabel = getFlightRouteLabel(flight)

    if (!resultSetId) {
      appendAssistantMessage(`Error verifying flight ${routeLabel}: missing result set reference`)
      return
    }

    appendAssistantMessage(
      `Re-checking ${routeLabel} availability and price before opening Google Flights...`,
    )
    setBookingFlightIds(prev => ({ ...prev, [bookingKey]: true }))

    try {
      const result = await fetchBookingUrl({
        session_id: sessionIdRef.current,
        result_set_id: resultSetId,
        flight_id: flight.id,
        expected_price: flight.price,
      })

      cacheBookingUrl(messageId, flight.id, result.bookingUrl)
      window.open(result.bookingUrl, '_blank', 'noopener,noreferrer')
    } catch (err) {
      const detail = err instanceof Error ? err.message : 'Request failed'
      appendAssistantMessage(
        detail.includes('重新选择') || detail.toLowerCase().includes('reselect') || detail.toLowerCase().includes('price changed')
          ? detail
          : `Booking stopped for ${routeLabel}: ${detail}`,
      )
    } finally {
      setBookingFlightIds(prev => {
        const next = { ...prev }
        delete next[bookingKey]
        return next
      })
    }
  }

  const sendMessage = async () => {
    const text = input.trim()
    if (!text || loading) return

    const profile = getProfile(activeUserId)
    const shouldAttach = attachPreferences && !prefsUsedThisChat && activeUserId !== GUEST_ID

    setInput('')
    setActiveTags([])
    if (shouldAttach) {
      setPrefsUsedThisChat(true)
    }

    setMessages(prev => [...prev, { id: createMessageId(), role: 'user', content: text }])
    setLoading(true)
    setLoadingMessage('Starting the flight request pipeline...')

    try {
      const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
      const data = await sendChatMessageStream({
        message: text,
        session_id: sessionIdRef.current,
        context: {
          timeZone,
          location: userLocation,
          filters: activeTags,
          preferences: shouldAttach && profile ? profile.preferences : undefined,
          userId: activeUserId,
        },
      }, {
        onProgress: (event) => {
          setLoadingMessage(event.message)
          setLoadingStage(event.stage)
        },
      })

      setMessages(prev => [
        ...prev,
        {
          id: createMessageId(),
          role: 'assistant',
          content: data.reply,
          flights: data.flights ?? undefined,
          hotels: data.hotels ?? undefined,
          attractions: data.attractions ?? undefined,
          itinerary: data.itinerary ?? undefined,
          resultSetId: data.resultSetId ?? undefined,
          descriptionOfRecommendation: data.description_of_recommendation ?? undefined,
        },
      ])
    } catch (err) {
      setMessages(prev => [
        ...prev,
        {
          id: createMessageId(),
          role: 'assistant',
          content: `Error: ${err instanceof Error ? err.message : 'Request failed'}`,
        },
      ])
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
      <UserPanel
        profiles={profiles}
        activeUserId={activeUserId}
        attachPreferences={attachPreferences}
        onSelectUser={(userId) => {
          if (loading) return
          selectUser(userId)
        }}
        onProfilesChange={persistProfiles}
        onAttachPreferencesChange={setAttachPreferences}
        onNewChat={startFreshChat}
      />

      <main className="chat-container">
        <div className="messages">
          {messages.length === 0 && (
            <div className="welcome">
              <p>Tell me your travel plans in natural language.</p>
              <p className="hint">e.g. &quot;Plan a 5-day Tokyo trip and book a hotel&quot; or &quot;Find a flight to Paris&quot;</p>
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
              bookingState={
                Object.fromEntries(
                  Object.entries(bookingFlightIds)
                    .filter(([key]) => key.startsWith(`${m.id}:`))
                    .map(([key, value]) => [key.slice(m.id.length + 1), value]),
                )
              }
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
                <div className="loading-subtext">
                  {getLoadingSubtext(loadingStage, loadingElapsedSeconds)}
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="input-container">
          <div className="input-area">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
              placeholder={messages.length === 0 ? 'Plan a 5-day Tokyo trip and book a hotel' : ''}
              disabled={loading}
            />
            <button onClick={sendMessage} disabled={loading || !input.trim()}>
              Send
            </button>
          </div>
        </div>
      </main>
      </div>
    </div>
  )
}
