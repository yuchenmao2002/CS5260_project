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
  dataMode?: string | null
  quoteStatus?: string | null
  summary?: string | null
  fromAirport?: string | null
  toAirport?: string | null
  outboundOrigin?: string | null
  outboundDestination?: string | null
  returnOrigin?: string | null
  returnDestination?: string | null
  departureDate?: string | null
  returnDate?: string | null
  currency?: string | null
  priceLow?: number | null
  priceHigh?: number | null
  priceSource?: string | null
  priceBasis?: string | null
  itineraryCompatibility?: string | null
  compatibilityNotes?: string[] | null
  sampleCount?: number | null
}

export interface BookingUrlRequest {
  session_id: string
  result_set_id: string
  flight_id: string
  expected_price?: number
}

export interface BookingUrlResponse {
  bookingUrl: string
  verified?: boolean
  currentPrice?: number | null
}

export interface ChatRequest {
  message: string
  session_id?: string
  conversation_id?: string
  context?: {
    timeZone?: string
    location?: string
    filters?: FilterTag[]
    preferences?: {
      homeCity?: string
      hotelStars?: number | null
      hotelBudgetPerNight?: number | null
      hotelBudgetCurrency?: string
      directOnly?: boolean
      interests?: string
      pace?: string
    }
    userId?: string
    conversationId?: string
    attachPreferences?: boolean
  }
}

export interface TraceEvent {
  trace_id?: string
  conversation_id?: string
  turn_id?: string
  event_type: string
  timestamp?: string
  duration_ms?: number | null
  status?: string | null
  tool_name?: string
  tool_call_id?: string
  tool_round?: number
  effective_arguments?: Record<string, unknown>
  result_count?: number
  result_status?: string
  provider?: string | null
  quote_source?: string | null
  error_code?: string | null
  model?: string
  scope?: string
  input_tokens?: number | null
  output_tokens?: number | null
  tool_call_count?: number
  tool_names?: string[]
  batch_size?: number
}

export interface ExecutionTrace {
  trace_id?: string
  turn_id?: string
  conversation_id?: string
  status?: string
  duration_ms?: number
  llm_calls?: number
  internal_llm_calls?: number
  tool_calls?: number
  tool_batches?: number
  events?: TraceEvent[]
}

export interface ConversationSummary {
  id: string
  profileId: string
  threadId: string
  title: string
  createdAt: string
  updatedAt: string
  archivedAt?: string | null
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
  priceLow?: number | null
  priceHigh?: number | null
  stayTotalLow?: number | null
  stayTotalHigh?: number | null
  nights?: number | null
  rooms?: number | null
  currency?: string | null
  stars?: number | null
  starsSource?: string | null
  guestRating?: number | null
  bookingUrl?: string | null
  googleHotelsUrl?: string | null
  bookingComUrl?: string | null
  sourceUrl?: string | null
  summary?: string | null
  searchedAt?: string | null
  quoteStatus?: string | null
  priceSource?: string | null
  dataMode?: string | null
  checkIn?: string | null
  checkOut?: string | null
  travelers?: number | null
}

export interface AttractionPlace {
  id: string
  name: string
  summary?: string | null
  latitude?: number | null
  longitude?: number | null
  distanceKm?: number | null
  wikiUrl?: string | null
  mapUrl?: string | null
  searchMapUrl?: string | null
  is5A?: boolean
  region?: string | null
  designationYear?: string | null
  officialUrl?: string | null
  searchedAt: string
  catalogUpdatedAt?: string | null
  dataMode?: string | null
  entityId?: string | null
  geoStatus?: string | null
  geoSource?: string | null
  mapLinkKind?: string | null
  coordinateRole?: string | null
  wikipediaTitle?: string | null
  wikipediaPageId?: string | null
  wikidataId?: string | null
  entityRelation?: string | null
  mapTargetLabel?: string | null
  mapTargetTitle?: string | null
  coordinateSource?: string | null
  usedNominatim?: boolean | null
}

export interface ItineraryDay {
  day: number
  date?: string | null
  title: string
  morning: string
  afternoon: string
  evening: string
  notes?: string | null
  morning_entity_id?: string | null
  afternoon_entity_id?: string | null
  evening_entity_id?: string | null
  estimated_hours?: number | null
}

export interface ItineraryPlan {
  destination: string
  summary: string
  days: ItineraryDay[]
  weather?: string | null
  searchedAt?: string | null
  generatedAt?: string | null
  sources?: string[]
  note?: string | null
  task_id?: string | null
  itinerary_id?: string | null
  source_result_set_ids?: string[]
  selected_attraction_ids?: string[]
  brief_version?: string | null
  constraint_unsatisfied?: boolean | null
  dataMode?: string | null
}

export interface ChatResponse {
  reply: string
  flights: FlightOption[] | null
  resultSetId?: string | null
  description_of_recommendation?: string | null
  hotels?: HotelStay[] | null
  attractions?: AttractionPlace[] | null
  itinerary?: ItineraryPlan | null
  intent?: Record<string, unknown>
  taskId?: string | null
  briefVersion?: string | null
  conversationId?: string | null
  executionTrace?: ExecutionTrace | null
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
