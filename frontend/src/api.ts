import type {
  BookingUrlRequest,
  BookingUrlResponse,
  ChatProgressEvent,
  ChatRequest,
  ChatResponse,
  ConversationSummary,
  TraceEvent,
} from './types'

const API_BASE = import.meta.env.VITE_API_URL || ''

interface ApiErrorPayload {
  detail?: string
}

export async function sendChatMessage(payload: ChatRequest): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    const errorMessage = await getErrorMessage(response)
    throw new Error(errorMessage)
  }

  return response.json() as Promise<ChatResponse>
}

export async function fetchBookingUrl(payload: BookingUrlRequest): Promise<BookingUrlResponse> {
  const response = await fetch(`${API_BASE}/api/chat/booking-url`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    const errorMessage = await getErrorMessage(response)
    throw new Error(errorMessage)
  }

  return response.json() as Promise<BookingUrlResponse>
}

interface ChatStreamHandlers {
  onProgress?: (event: ChatProgressEvent) => void
}

interface StreamEnvelope {
  type?: 'progress' | 'completed' | 'error'
  stage?: ChatProgressEvent['stage']
  message?: string
  data?: ChatResponse
}

export async function sendChatMessageStream(
  payload: ChatRequest,
  handlers: ChatStreamHandlers = {},
): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE}/api/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    const errorMessage = await getErrorMessage(response)
    throw new Error(errorMessage)
  }

  if (!response.body) {
    throw new Error('Streaming is not supported by this browser.')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completedResponse: ChatResponse | null = null

  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done })

    const chunks = buffer.split('\n\n')
    buffer = chunks.pop() ?? ''

    for (const chunk of chunks) {
      const event = parseStreamEvent(chunk)
      if (!event) continue

      if (event.type === 'progress' && event.stage && event.message) {
        handlers.onProgress?.({
          type: 'progress',
          stage: event.stage,
          message: event.message,
        })
      } else if (event.type === 'completed' && event.data) {
        completedResponse = event.data
      } else if (event.type === 'error') {
        throw new Error(event.message || 'Streaming request failed')
      }
    }

    if (done) {
      break
    }
  }

  if (completedResponse) {
    return completedResponse
  }

  throw new Error('Stream ended before a final response was received.')
}

function parseStreamEvent(chunk: string): StreamEnvelope | null {
  const dataLines = chunk
    .split('\n')
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).trim())

  if (dataLines.length === 0) {
    return null
  }

  const payload = dataLines.join('\n')
  try {
    return JSON.parse(payload) as StreamEnvelope
  } catch {
    return null
  }
}

async function getErrorMessage(response: Response): Promise<string> {
  try {
    const error = (await response.json()) as ApiErrorPayload
    if (typeof error.detail === 'string' && error.detail.trim()) {
      return error.detail
    }
  } catch {
    // Fall back to a status-based message when the response is not JSON.
  }

  return `${response.status} ${response.statusText}`.trim()
}

export async function listConversations(profileId: string): Promise<ConversationSummary[]> {
  const params = new URLSearchParams()
  if (profileId) params.set('profileId', profileId)
  const response = await fetch(`${API_BASE}/api/conversations?${params.toString()}`)
  if (!response.ok) throw new Error(await getErrorMessage(response))
  const data = (await response.json()) as { conversations: ConversationSummary[] }
  return data.conversations || []
}

export async function createConversation(profileId: string, threadId?: string): Promise<ConversationSummary> {
  const response = await fetch(`${API_BASE}/api/conversations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ profileId, threadId }),
  })
  if (!response.ok) throw new Error(await getErrorMessage(response))
  const data = (await response.json()) as { conversation: ConversationSummary }
  return data.conversation
}

export async function getConversationDetail(conversationId: string): Promise<{
  conversation: ConversationSummary
  messages: Array<{ role: 'user' | 'assistant'; content: string }>
  results: {
    flights?: ChatResponse['flights']
    hotels?: ChatResponse['hotels']
    attractions?: ChatResponse['attractions']
    itinerary?: ChatResponse['itinerary']
  }
  trace: TraceEvent[]
}> {
  const response = await fetch(`${API_BASE}/api/conversations/${encodeURIComponent(conversationId)}`)
  if (!response.ok) throw new Error(await getErrorMessage(response))
  return response.json()
}

export async function renameConversation(conversationId: string, title: string): Promise<ConversationSummary> {
  const response = await fetch(`${API_BASE}/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
  if (!response.ok) throw new Error(await getErrorMessage(response))
  const data = (await response.json()) as { conversation: ConversationSummary }
  return data.conversation
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  })
  if (!response.ok) throw new Error(await getErrorMessage(response))
}
