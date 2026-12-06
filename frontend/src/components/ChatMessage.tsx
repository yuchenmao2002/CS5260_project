import { FlightFilters } from './FlightFilters'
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
  const hasFlights = Boolean(flights && flights.length > 0)
  const hasTrip = Boolean(
    itinerary || (hotels && hotels.length > 0) || (attractions && attractions.length > 0),
  )

  if (hasTrip) {
    return (
      <div className={`message ${role}`}>
        <div className="bubble">
          <p>{content}</p>
        </div>
        <TripResults itinerary={itinerary} hotels={hotels} attractions={attractions} />
        {hasFlights ? (
          <div className="message-flights-block" ref={filtersRef}>
            <FlightFilters
              flights={flights!}
              onToggleTag={onToggleTag}
              bookingState={bookingState}
              onBookFlight={messageId ? (flight) => onBookFlight?.(messageId, resultSetId, flight) : undefined}
            />
          </div>
        ) : null}
        {descriptionOfRecommendation ? (
          <div className="bubble">
            <p>{descriptionOfRecommendation}</p>
          </div>
        ) : null}
      </div>
    )
  }

  return (
    <div className={`message ${role}`}>
      {hasFlights ? (
        <>
          <div className="message-flights-block" ref={filtersRef}>
            <FlightFilters
              flights={flights!}
              content={content}
              onToggleTag={onToggleTag}
              bookingState={bookingState}
              onBookFlight={messageId ? (flight) => onBookFlight?.(messageId, resultSetId, flight) : undefined}
            />
          </div>
          {descriptionOfRecommendation ? (
            <div className="bubble">
              <p>{descriptionOfRecommendation}</p>
            </div>
          ) : null}
        </>
      ) : (
        <div className="bubble">
          <p>{content}</p>
        </div>
      )}
    </div>
  )
}
