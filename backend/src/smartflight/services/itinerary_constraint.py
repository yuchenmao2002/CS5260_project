"""Constraint-first itinerary assignment (insert → greedy → light local search)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from smartflight.services.travel_time import DEFAULT_ESTIMATOR, TravelTimeEstimator, TransportMode

# Type-based visit duration defaults (minutes). Not a single global constant for all POIs.
_DURATION_BY_KIND = {
    "scenic_area": 180,
    "poi": 90,
    "museum": 120,
    "park": 90,
    "viewpoint": 45,
}


def estimate_visit_minutes(stop: dict, *, pace: str = "moderate") -> int:
    if stop.get("visitDurationMinutes"):
        try:
            base = int(stop["visitDurationMinutes"])
        except (TypeError, ValueError):
            base = 90
    else:
        kind = str(stop.get("placeKind") or ("scenic_area" if stop.get("is5A") else "poi"))
        base = _DURATION_BY_KIND.get(kind, 90)
    if pace == "relaxed":
        return int(base * 1.25)
    if pace == "packed":
        return int(base * 0.85)
    return base


def plan_constrained_days(
    stops: list[dict],
    *,
    day_count: int,
    selection: dict | None = None,
    pace: str = "moderate",
    transport_mode: TransportMode = "transit",
    daily_budget_hours: float = 10.0,
    daily_count_constraint: int | None = None,
    estimator: TravelTimeEstimator | None = None,
) -> list[dict]:
    """Return day dicts with slot entity ids and estimated hours.

    Idle slots are allowed. Does not invent stops outside `stops` / selection.
    """
    estimator = estimator or DEFAULT_ESTIMATOR
    selection = selection or {}
    day_count = max(int(day_count), 1)
    by_id: dict[str, dict] = {}
    for stop in stops:
        key = str(stop.get("entityId") or stop.get("id") or stop.get("name") or "").strip()
        if key:
            stop = dict(stop)
            stop.setdefault("entityId", key)
            by_id[key] = stop

    must = [sid for sid in (selection.get("must_include_ids") or []) if sid in by_id]
    preferred = [sid for sid in (selection.get("preferred_ids") or []) if sid in by_id]
    selected = [sid for sid in (selection.get("selected_ids") or []) if sid in by_id]
    exclude = set(str(x) for x in (selection.get("must_exclude_ids") or []))

    pool: list[str] = []
    for sid in must + preferred + selected:
        if sid not in exclude and sid not in pool and sid in by_id:
            pool.append(sid)
    if not pool:
        pool = [sid for sid in by_id if sid not in exclude]

    days: list[dict] = [
        {
            "day": i + 1,
            "slots": [None, None, None],
            "estimated_minutes": 0.0,
            "travel_estimates": [],
        }
        for i in range(day_count)
    ]
    daily_cap = daily_count_constraint or 3
    budget_m = daily_budget_hours * 60.0

    # 1) Feasibility insert for must_include first.
    ordered = list(must) + [sid for sid in pool if sid not in must]
    unplaced: list[str] = []
    for sid in ordered:
        if not _insert_stop(days, by_id[sid], sid, estimator, transport_mode, pace, budget_m, daily_cap):
            if sid in must:
                unplaced.append(sid)
            else:
                unplaced.append(sid)

    # One official scenic area across multiple days: one parent slot per day.
    # Do NOT clone the same scenic_area name into morning+afternoon — that is not planning.
    # Internal visit_activity nodes (after expansion) may fill extra slots with distinct ids.
    total_cap = selection.get("total_count_constraint")
    if len(pool) == 1 and day_count > 1:
        sid = pool[0]
        stop = by_id.get(sid) or {}
        kind = str(stop.get("placeKind") or ("scenic_area" if stop.get("is5A") else "poi"))
        if kind == "scenic_area" or (total_cap is not None and int(total_cap) == 1):
            visit = float(estimate_visit_minutes(stop, pace=pace))
            for day in days:
                if day["slots"][0] is None:
                    day["slots"][0] = sid
                    day["estimated_minutes"] += visit * 0.7
                day["activity_notes"] = day.get("activity_notes") or (
                    f"围绕 {stop.get('name') or sid} 安排景区内活动；具体节点待补充检索"
                )

    # Long scenic visits: keep a single parent entity on the day; activity notes carry depth.
    # Afternoon may only reuse the morning id when it is already a distinct visit_activity child.
    for day in days:
        morning = day["slots"][0]
        if not morning or day["slots"][1] is not None:
            continue
        stop = by_id.get(str(morning)) or {}
        kind = str(stop.get("placeKind") or ("scenic_area" if stop.get("is5A") else "poi"))
        if kind == "visit_activity":
            continue
        if kind == "scenic_area" or estimate_visit_minutes(stop, pace=pace) >= 150:
            day["activity_notes"] = day.get("activity_notes") or (
                f"{stop.get('name') or morning}：建议上下午分时段深入，避免重复计为多个景区"
            )

    # 2) Light local search: try swaps across days to cut estimated travel.
    _local_search(days, by_id, estimator, transport_mode, rounds=8)

    # Attach unplaced for validator
    for day in days:
        day["unplaced_overflow"] = list(unplaced)
    return days


def days_to_assignments(days: list[dict], by_id: dict[str, dict]) -> list[list[dict | None]]:
    assignments: list[list[dict | None]] = []
    for day in days:
        row: list[dict | None] = []
        for entity_id in day.get("slots") or [None, None, None]:
            if not entity_id:
                row.append(None)
            else:
                stop = deepcopy(by_id.get(str(entity_id)))
                row.append(stop)
        while len(row) < 3:
            row.append(None)
        assignments.append(row[:3])
    return assignments


def _insert_stop(
    days: list[dict],
    stop: dict,
    entity_id: str,
    estimator: TravelTimeEstimator,
    mode: TransportMode,
    pace: str,
    budget_m: float,
    daily_cap: int,
) -> bool:
    visit = estimate_visit_minutes(stop, pace=pace)
    best = None
    best_cost = 1e18
    for day in days:
        occupied = [s for s in day["slots"] if s]
        if len(occupied) >= daily_cap:
            continue
        # Prefer morning/afternoon before evening
        for slot_index in (0, 1, 2):
            if day["slots"][slot_index] is not None:
                continue
            travel_m = 0.0
            estimates = []
            prev_id = _previous_occupied(day["slots"], slot_index)
            if prev_id:
                prev = _coords(stop)  # placeholder replaced below
                # look up previous stop coords from day context via entity later
            # Compute travel from last occupied slot in day
            last = None
            for sid in day["slots"]:
                if sid:
                    last = sid
            # We only have entity ids in slots; travel computed in _day_cost using by_id — approximate here:
            extra = visit
            if day["estimated_minutes"] + extra > budget_m and occupied:
                continue
            # Score: fill emptier days first, prefer earlier slots
            cost = day["estimated_minutes"] + slot_index * 10 + len(occupied) * 5
            if cost < best_cost:
                best_cost = cost
                best = (day, slot_index, visit, estimates)
            break
    if not best:
        return False
    day, slot_index, visit, estimates = best
    day["slots"][slot_index] = entity_id
    day["estimated_minutes"] += visit
    day["travel_estimates"].extend(estimates)
    return True


def _previous_occupied(slots: list, slot_index: int):
    for i in range(slot_index - 1, -1, -1):
        if slots[i]:
            return slots[i]
    return None


def _coords(stop: dict) -> tuple[float, float] | None:
    if stop.get("latitude") is None or stop.get("longitude") is None:
        return None
    try:
        return float(stop["latitude"]), float(stop["longitude"])
    except (TypeError, ValueError):
        return None


def _local_search(
    days: list[dict],
    by_id: dict[str, dict],
    estimator: TravelTimeEstimator,
    mode: TransportMode,
    *,
    rounds: int,
) -> None:
    def day_travel(day: dict) -> float:
        ids = [sid for sid in day.get("slots") or [] if sid]
        total = 0.0
        for i in range(len(ids) - 1):
            a, b = by_id.get(str(ids[i])), by_id.get(str(ids[i + 1]))
            ca, cb = _coords(a or {}), _coords(b or {})
            if not ca or not cb:
                continue
            est = estimator.estimate(ca[0], ca[1], cb[0], cb[1], mode=mode)
            total += est.duration_minutes
        return total

    for _ in range(rounds):
        improved = False
        for i in range(len(days)):
            for j in range(i + 1, len(days)):
                for si, sid_i in enumerate(days[i]["slots"]):
                    if not sid_i:
                        continue
                    for sj, sid_j in enumerate(days[j]["slots"]):
                        if not sid_j:
                            continue
                        before = day_travel(days[i]) + day_travel(days[j])
                        days[i]["slots"][si], days[j]["slots"][sj] = sid_j, sid_i
                        after = day_travel(days[i]) + day_travel(days[j])
                        if after + 1e-6 < before:
                            improved = True
                        else:
                            days[i]["slots"][si], days[j]["slots"][sj] = sid_i, sid_j
        if not improved:
            break

    # Recompute estimated minutes (visit only + travel note)
    for day in days:
        visit_total = 0.0
        travel_notes = []
        ids = [sid for sid in day.get("slots") or [] if sid]
        for sid in ids:
            visit_total += estimate_visit_minutes(by_id.get(str(sid)) or {}, pace="moderate")
        for i in range(len(ids) - 1):
            a, b = by_id.get(str(ids[i])), by_id.get(str(ids[i + 1]))
            ca, cb = _coords(a or {}), _coords(b or {})
            if not ca or not cb:
                continue
            est = estimator.estimate(ca[0], ca[1], cb[0], cb[1], mode=mode)
            visit_total += est.duration_minutes
            travel_notes.append(
                {
                    "from": ids[i],
                    "to": ids[i + 1],
                    "duration_minutes": est.duration_minutes,
                    "distance_km": est.distance_km,
                    "method": est.method,
                    "mode": est.mode,
                    "uncertainty": est.uncertainty,
                    "is_road_distance": False,
                }
            )
        day["estimated_minutes"] = visit_total
        day["estimated_hours"] = round(visit_total / 60.0, 2)
        day["travel_estimates"] = travel_notes
