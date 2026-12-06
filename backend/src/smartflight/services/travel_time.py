"""Pluggable travel-time estimates. Default is Haversine-based — not road routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from smartflight.services.geo_resolver import haversine_km

TransportMode = Literal["walk", "transit", "drive"]


@dataclass(frozen=True)
class TravelEstimate:
    duration_minutes: float
    distance_km: float
    method: str
    mode: TransportMode
    uncertainty: str
    is_road_distance: bool = False


class TravelTimeEstimator(Protocol):
    def estimate(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        *,
        mode: TransportMode = "transit",
    ) -> TravelEstimate: ...


# Rough speeds for straight-line estimates only (km/h).
_SPEED_KMH: dict[TransportMode, float] = {
    "walk": 4.5,
    "transit": 22.0,
    "drive": 35.0,
}


class HaversineTravelTimeEstimator:
    """Estimate travel time from great-circle distance × mode factor.

    Explicitly NOT real road distance or measured travel time.
    """

    method = "haversine_estimate"

    def estimate(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        *,
        mode: TransportMode = "transit",
    ) -> TravelEstimate:
        dist = haversine_km(lat1, lon1, lat2, lon2)
        # Detour factor acknowledges that roads are longer than straight line.
        path_km = dist * 1.35
        speed = _SPEED_KMH.get(mode, _SPEED_KMH["transit"])
        minutes = (path_km / max(speed, 1.0)) * 60.0
        return TravelEstimate(
            duration_minutes=round(minutes, 1),
            distance_km=round(path_km, 2),
            method=self.method,
            mode=mode,
            uncertainty="high_straight_line_proxy",
            is_road_distance=False,
        )


DEFAULT_ESTIMATOR: TravelTimeEstimator = HaversineTravelTimeEstimator()
