export interface FlightLeg {
  airlineCode: string
  departure: string
  arrival: string
  duration: string
  duration_minutes: number
  stops: string
  stopCount: number
  stopAirports: string[]
}

export interface FlightOption {
  id: string
  price: number
  tripType: string
  legs: FlightLeg[]
  bookingUrl?: string
}

export interface BookingUrlRequest {
  session_id: string
  result_set_id: string
  flight_id: string
}

export interface BookingUrlResponse {
  bookingUrl: string
}

export interface ChatRequest {
  message: string
  session_id?: string
  context?: {
    timeZone?: string
    location?: string
    filters?: FilterTag[]
  }
}

export interface FilterTag {
  id: string
  label: string
}

export interface HotelStay {
  id: string
  name: string
  area?: string | null
  pricePerNight?: number | null
  currency?: string | null
  stars?: number | null
  bookingUrl: string
  sourceUrl?: string | null
  summary?: string | null
  searchedAt: string
}

export interface ItineraryDay {
  day: number
  date?: string | null
  title: string
  morning: string
  afternoon: string
  evening: string
  notes?: string | null
}

export interface ItineraryPlan {
  destination: string
  summary: string
  days: ItineraryDay[]
  weather?: string | null
  searchedAt: string
  sources?: string[]
  note?: string | null
}

export interface ChatResponse {
  reply: string
  flights: FlightOption[] | null
  resultSetId?: string | null
  description_of_recommendation?: string | null
  hotels?: HotelStay[] | null
  itinerary?: ItineraryPlan | null
  intent?: Record<string, unknown>
}

export type ChatProgressStage =
  | 'starting_pipeline'
  | 'checking_intent'
  | 'extracting_query'
  | 'extracting_preferences'
  | 'searching_flights'
  | 'ranking_results'
  | 'discussing_trip'
  | 'searching_hotels'
  | 'planning_itinerary'
  | 'preparing_results'
  | 'writing_recommendation'

export interface ChatProgressEvent {
  type: 'progress'
  stage: ChatProgressStage
  message: string
}
