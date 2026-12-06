from typing import Any, TypedDict, Optional, List, Literal

try:
    from typing import NotRequired
except ImportError:  # Python < 3.11
    from typing_extensions import NotRequired

class FlightQuery(TypedDict):
    trip: Literal["one_way", "round_trip"]
    from_airport: str                    # IATA 3-letter code
    to_airports: List[str]               # List of IATA codes (could be 5 recommended)
    departure_date: str                  # YYYY-MM-DD
    return_date: Optional[str]           # YYYY-MM-DD, only valid for round_trip
    seat_classes: Literal["business", "economy", "first", "premium-economy"]
    passengers: int
    is_multi_destination: bool           # Determine whether it is a single destination or multiple destinations.
    description_of_recommendation: Optional[str]
    destination_scope: NotRequired[Optional[str]]


class Clarification(TypedDict):
    needed_fields: List[str]
    question: str
    partial_flight_query: dict[str, Any]
    can_search: bool


class FlightPreference(TypedDict):
    direct_only: Optional[bool]               # True=direct only, False=doesn't matter, None=not mentioned
    max_stops: Optional[int]                  # Maximum allowed stops across a leg
    min_stops: Optional[int]                  # Minimum required stops across a leg
    preferred_airlines: Optional[List[str]]   # List of IATA airline codes, e.g. ["CA", "MU"]
    max_price: Optional[float]                # Max price (SGD)
    min_price: Optional[float]                # Min price (SDG)
    max_duration: Optional[int]               # Max flight duration (minutes)
    min_duration: Optional[int]               # Min flight duration (minutes)


class FlightInformation(TypedDict):
    trip: Literal["one_way", "round_trip"]
    from_airport: str
    to_airport: str
    departure_date: str
    return_date: Optional[str]
    booking_url: Optional[str]
    outbound_selection_handle: Optional[str]
    selected_leg: Optional[dict[str, Any]]
    selected_itinerary: Optional[dict[str, Any]]
    # outbound ticket
    is_direct: bool
    airlines: List[str]
    price: float
    duration: int
    flights: list[dict[str, Any]]
    # inbound ticket
    is_direct_2: Optional[bool]
    airlines_2: Optional[List[str]]
    price_2: Optional[float]
    duration_2: Optional[int]
    flights_2: Optional[list[dict[str, Any]]]
    
    
class AgentState(TypedDict):
    session_id: str                                # Session identifier for conversation memory
    progress_id: Optional[str]                     # Request-scoped progress channel identifier
    user_input: str                                # Original user input
    user_context: dict                             # Context passed from frontend (e.g. timezone, location)
    flight_query: Optional[FlightQuery]            # Extracted search parameters
    clarification: Optional[Clarification]         # Follow-up question state when required search fields are missing
    flight_preference: Optional[FlightPreference]  # Extracted user preferences
    alert_request: Optional[dict]                  # Email alert request metadata from conversation
    flight_choices: Optional[List[FlightInformation]]
    error_message: Optional[str]                   # Node error message (e.g. missing origin)
    history: Optional[List[dict]]                  # history of turns
    travel_intent: NotRequired[Optional[dict]]     # flights / itinerary / hotels requested this conversation
    trip_brief: NotRequired[Optional[dict]]        # agreed requirements; never stores live prices or hours
    trip_clarification: NotRequired[Optional[dict]]
    hotel_choices: NotRequired[Optional[List[dict]]]
    # Response-only display cards for this turn (empty list = no cards; never means "clear memory").
    attraction_choices: NotRequired[Optional[List[dict]]]
    itinerary_plan: NotRequired[Optional[dict]]
    # Durable conversation attraction memory (multi result-set).
    attraction_result_sets: NotRequired[Optional[List[dict]]]
    attraction_selection: NotRequired[Optional[dict]]
    pending_clarification: NotRequired[Optional[dict]]
    trip_brief_version: NotRequired[Optional[str]]
    trip_task_id: NotRequired[Optional[str]]
    # Authoritative per-turn semantic decision (Unified TurnDecision).
    turn_decision: NotRequired[Optional[dict]]
