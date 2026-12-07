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
    
    
class AgentState(TypedDict, total=False):
    """Lightweight ReAct state. Travel facts persist; execution intent does not."""

    messages: list
    trip_context: dict
    user_preferences: dict
    # Temporary trip-task preference overlays (stars/budget/stops). Not the durable archive.
    preference_overrides: dict
    pending_action: Optional[dict]
    result_store: dict
    session_id: str
    progress_id: Optional[str]
    user_input: str
    user_context: dict
    # Per user-turn clock snapshot. Reason and Tools in the same turn share it.
    # Never treat checkpoint trip dates as the system clock.
    time_context: dict
    tool_rounds: int
    executed_calls: list
    history_migrated: bool
    # Read once from an older checkpoint, then ignored.
    history: list
    trip_brief: dict
    error_message: Optional[str]
    # Projection of this turn's tool payloads for the existing chat renderer.
    flight_query: Optional[dict]
    flight_choices: Optional[list]
    flight_preference: Optional[dict]
    hotel_choices: Optional[list]
    attraction_choices: Optional[list]
    itinerary_plan: Optional[dict]
