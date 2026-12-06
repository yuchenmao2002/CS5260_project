import { TripResults } from './TripResults'
import type { AttractionPlace, FilterTag, FlightOption, HotelStay, ItineraryPlan } from '../types'

interface ChatMessageProps {
  messageId?: string
  role: 'user' | 'assistant'
  content: string
  flights?: FlightOption[]
  hotels?: HotelStay[]
  attractions?: AttractionPlace[]
  itinerary?: ItineraryPlan
  resultSetId?: string
  descriptionOfRecommendation?: string
  filtersRef?: React.Ref<HTMLDivElement>
  onToggleTag?: (tag: FilterTag, isActive: boolean) => void
  onBookFlight?: (messageId: string, resultSetId: string | undefined, flight: FlightOption) => void
  bookingState?: Record<string, boolean>
}

export function ChatMessage({
  messageId,
  role,
  content,
  flights,
  hotels,
  attractions,
  itinerary,
  resultSetId,
  descriptionOfRecommendation,
  filtersRef,
  onToggleTag,
  onBookFlight,
  bookingState,
}: ChatMessageProps) {
  const hasResults = Boolean(
    itinerary ||
      (hotels && hotels.length > 0) ||
      (attractions && attractions.length > 0) ||
      (flights && flights.length > 0),
  )

  return (
    <div className={`message ${role}`}>
      {content?.trim() ? (
        <div className="bubble">
          <p>{content}</p>
        </div>
      ) : null}
      {hasResults ? (
        <TripResults
          itinerary={itinerary}
          hotels={hotels}
          attractions={attractions}
          flights={flights}
          filtersRef={filtersRef}
          onToggleTag={onToggleTag}
          bookingState={bookingState}
          onBookFlight={
            messageId ? (flight) => onBookFlight?.(messageId, resultSetId, flight) : undefined
          }
        />
      ) : null}
      {descriptionOfRecommendation ? (
        <div className="bubble">
          <p>{descriptionOfRecommendation}</p>
        </div>
      ) : null}
    </div>
  )
}
