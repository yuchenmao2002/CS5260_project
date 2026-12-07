"""Post-plan itinerary validation with structured violations and repair suggestions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["hard", "soft", "uncertainty"]


@dataclass
class Issue:
    code: str
    message: str
    severity: Severity
    entity_ids: list[str] = field(default_factory=list)


@dataclass
class SuggestedRepair:
    kind: str
    message: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    ok: bool
    violations: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    unscheduled_required_ids: list[str] = field(default_factory=list)
    suggested_repairs: list[SuggestedRepair] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [issue.__dict__ for issue in self.violations],
            "warnings": [issue.__dict__ for issue in self.warnings],
            "unscheduled_required_ids": list(self.unscheduled_required_ids),
            "suggested_repairs": [
                {"kind": r.kind, "message": r.message, "payload": r.payload}
                for r in self.suggested_repairs
            ],
        }


def validate_itinerary(
    *,
    plan: dict,
    selection: dict,
    attractions_by_id: dict[str, dict],
    daily_budget_hours: float = 10.0,
    max_day_span_km: float = 120.0,
) -> ValidationResult:
    scheduled_ids: list[str] = []
    for day in plan.get("days") or []:
        for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id"):
            entity_id = day.get(key)
            if entity_id:
                scheduled_ids.append(str(entity_id))
        # Also parse structured stops if present
        for stop in day.get("stops") or []:
            if stop.get("entityId"):
                scheduled_ids.append(str(stop["entityId"]))

    must_include = [str(x) for x in (selection.get("must_include_ids") or [])]
    must_exclude = [str(x) for x in (selection.get("must_exclude_ids") or [])]
    allow_new = selection.get("allow_new")
    selected = [str(x) for x in (selection.get("selected_ids") or [])]
    total_cap = selection.get("total_count_constraint")

    violations: list[Issue] = []
    warnings: list[Issue] = []
    repairs: list[SuggestedRepair] = []

    def _scenic_root(eid: str) -> str:
        snap = attractions_by_id.get(eid) or {}
        parent = snap.get("parentScenicId") or snap.get("parent_entity_id")
        if parent:
            return str(parent)
        return eid

    unique_scheduled = list(dict.fromkeys(scheduled_ids))
    scheduled_roots = list(dict.fromkeys(_scenic_root(eid) for eid in unique_scheduled))
    selected_roots = list(dict.fromkeys(_scenic_root(eid) for eid in selected))
    if total_cap is not None:
        cap = int(total_cap)
        if len(selected_roots) > cap:
            violations.append(
                Issue(
                    code="selection_count_exceeded",
                    message=f"Selection has {len(selected_roots)} scenic areas; cap is {cap}.",
                    severity="hard",
                    entity_ids=list(selected_roots),
                )
            )
            repairs.append(
                SuggestedRepair(
                    kind="narrow_selection",
                    message="Reduce the selected attraction set to satisfy the count constraint.",
                    payload={"cap": cap, "selected_ids": selected},
                )
            )
        if len(scheduled_roots) > cap:
            violations.append(
                Issue(
                    code="total_count_exceeded",
                    message=f"Itinerary uses {len(scheduled_roots)} distinct scenic areas; cap is {cap}.",
                    severity="hard",
                    entity_ids=list(scheduled_roots),
                )
            )
            repairs.append(
                SuggestedRepair(
                    kind="remove_extra_attractions",
                    message="Keep only the allowed number of distinct scenic areas / attractions.",
                    payload={"cap": cap, "scheduled_ids": unique_scheduled},
                )
            )

    # Destination consistency: scheduled stops must not claim a conflicting city.
    plan_dest = str(plan.get("destination") or "").strip().lower()
    if plan_dest:
        for eid in unique_scheduled:
            snap = attractions_by_id.get(eid) or {}
            stop_dest = str(snap.get("destination") or snap.get("region") or "").strip().lower()
            if stop_dest and plan_dest not in stop_dest and stop_dest not in plan_dest:
                # Soft when region labels differ in wording; hard only on clear city mismatch aliases.
                if snap.get("destinationCity") and str(snap["destinationCity"]).strip().lower() not in plan_dest:
                    violations.append(
                        Issue(
                            code="destination_mismatch",
                            message=f"Stop {eid} destination conflicts with plan destination {plan.get('destination')}.",
                            severity="hard",
                            entity_ids=[eid],
                        )
                    )

    unscheduled = [eid for eid in must_include if eid not in scheduled_ids]
    for eid in unscheduled:
        violations.append(
            Issue(
                code="missing_required",
                message=f"Required attraction not scheduled: {eid}",
                severity="hard",
                entity_ids=[eid],
            )
        )
    if unscheduled:
        repairs.append(
            SuggestedRepair(
                kind="extend_days_or_reduce_optional",
                message="Increase trip days or remove optional stops so required attractions fit.",
                payload={"unscheduled_required_ids": unscheduled},
            )
        )

    excluded_hit = [eid for eid in scheduled_ids if eid in must_exclude]
    for eid in excluded_hit:
        violations.append(
            Issue(
                code="excluded_included",
                message=f"Excluded attraction was scheduled: {eid}",
                severity="hard",
                entity_ids=[eid],
            )
        )
        repairs.append(
            SuggestedRepair(
                kind="remove_excluded",
                message="Remove excluded attractions from the plan.",
                payload={"entity_ids": [eid]},
            )
        )

    if allow_new is False:
        unauthorized: list[str] = []
        for eid in scheduled_ids:
            if not eid or eid in selected or eid in must_include:
                continue
            snap = attractions_by_id.get(eid) or {}
            parent = str(snap.get("parentScenicId") or snap.get("parent_entity_id") or "")
            # Grounded visit_activity children of an authorized scenic parent are allowed.
            if parent and (parent in selected or parent in selected_roots):
                continue
            if snap.get("placeKind") == "visit_activity" and _scenic_root(eid) in selected_roots:
                continue
            unauthorized.append(eid)
        for eid in unauthorized:
            violations.append(
                Issue(
                    code="unauthorized_new",
                    message=f"Plan introduced attraction not in selection: {eid}",
                    severity="hard",
                    entity_ids=[eid],
                )
            )
        if unauthorized:
            repairs.append(
                SuggestedRepair(
                    kind="strip_unauthorized",
                    message="Remove attractions that were not authorized by the selection.",
                    payload={"entity_ids": unauthorized},
                )
            )

    # Same-day duplicate of the identical entity is never meaningful planning.
    for day in plan.get("days") or []:
        day_ids = [
            str(day.get(key))
            for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id")
            if day.get(key)
        ]
        if len(day_ids) != len(set(day_ids)):
            violations.append(
                Issue(
                    code="same_day_duplicate",
                    message="The same attraction entity was scheduled more than once on one day.",
                    severity="hard",
                    entity_ids=list(dict.fromkeys(day_ids)),
                )
            )
            repairs.append(
                SuggestedRepair(
                    kind="dedupe_day_slots",
                    message="Keep one slot for that entity and use distinct visit activities or leave blanks.",
                    payload={"entity_ids": list(dict.fromkeys(day_ids))},
                )
            )

    # Cross-day duplicates — soft; multi-day focus on one scenic_area is allowed when capped.
    seen: set[str] = set()
    dupes: list[str] = []
    for eid in scheduled_ids:
        if eid in seen:
            dupes.append(eid)
        seen.add(eid)
    allow_repeat = bool(total_cap is not None and int(total_cap) == 1 and len(selected_roots) <= 1)
    for eid in dupes:
        snap = attractions_by_id.get(eid) or {}
        kind = snap.get("placeKind")
        # Under a one-scenic cap, repeating the parent across days (or its visit children) is OK.
        if allow_repeat and (
            kind == "scenic_area"
            or kind == "visit_activity"
            or snap.get("parentScenicId")
            or _scenic_root(eid) in selected_roots
        ):
            continue
        warnings.append(
            Issue(
                code="duplicate_visit",
                message=f"Attraction scheduled more than once: {eid}",
                severity="soft",
                entity_ids=[eid],
            )
        )

    # Daily count constraint
    daily_cap = selection.get("daily_count_constraint")
    if daily_cap:
        for day in plan.get("days") or []:
            count = sum(
                1
                for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id")
                if day.get(key)
            )
            if count > int(daily_cap):
                violations.append(
                    Issue(
                        code="daily_count_exceeded",
                        message=f"Day {day.get('day')} has {count} stops; cap is {daily_cap}.",
                        severity="hard",
                        entity_ids=[],
                    )
                )
                repairs.append(
                    SuggestedRepair(
                        kind="reduce_daily_density",
                        message="Move stops to other days or extend the trip.",
                        payload={"day": day.get("day"), "cap": daily_cap},
                    )
                )

    # Geo uncertainty
    for eid in scheduled_ids:
        snap = attractions_by_id.get(eid) or {}
        if snap.get("geoStatus") in {"ambiguous", "unresolved"}:
            warnings.append(
                Issue(
                    code="geo_uncertainty",
                    message=f"Scheduled stop has uncertain map resolution: {eid}",
                    severity="uncertainty",
                    entity_ids=[eid],
                )
            )
        if snap.get("openingHoursKnown") is False or snap.get("hoursUnknown"):
            warnings.append(
                Issue(
                    code="hours_unknown",
                    message=f"Opening hours unknown for {eid}",
                    severity="uncertainty",
                    entity_ids=[eid],
                )
            )

    # Cross-region span within a day (soft)
    for day in plan.get("days") or []:
        points = []
        for key in ("morning_entity_id", "afternoon_entity_id", "evening_entity_id"):
            eid = day.get(key)
            snap = attractions_by_id.get(str(eid) if eid else "") or {}
            if snap.get("latitude") is not None and snap.get("longitude") is not None:
                points.append((float(snap["latitude"]), float(snap["longitude"]), str(eid)))
        if len(points) >= 2:
            from smartflight.services.geo_resolver import haversine_km

            span = 0.0
            for i in range(len(points)):
                for j in range(i + 1, len(points)):
                    span = max(span, haversine_km(points[i][0], points[i][1], points[j][0], points[j][1]))
            if span > max_day_span_km:
                warnings.append(
                    Issue(
                        code="day_span_large",
                        message=(
                            f"Day {day.get('day')} estimated straight-line span {span:.0f} km "
                            f"(not road distance); consider splitting days."
                        ),
                        severity="soft",
                        entity_ids=[p[2] for p in points],
                    )
                )

    # Budget note: if plan carries estimated_hours
    for day in plan.get("days") or []:
        hours = day.get("estimated_hours")
        if hours is not None and float(hours) > daily_budget_hours:
            violations.append(
                Issue(
                    code="daily_budget_exceeded",
                    message=f"Day {day.get('day')} estimated {hours}h exceeds budget {daily_budget_hours}h.",
                    severity="hard",
                    entity_ids=[],
                )
            )
            repairs.append(
                SuggestedRepair(
                    kind="extend_days_or_reduce_optional",
                    message="Reduce stops or increase days to fit the daily time budget.",
                    payload={"day": day.get("day")},
                )
            )

    hard = [v for v in violations if v.severity == "hard"]
    return ValidationResult(
        ok=not hard,
        violations=hard,
        warnings=warnings + [v for v in violations if v.severity != "hard"],
        unscheduled_required_ids=unscheduled,
        suggested_repairs=repairs,
    )


def format_validation_for_user(result: ValidationResult, *, chinese: bool = False) -> str:
    if result.ok and not result.warnings:
        return ""
    lines: list[str] = []
    if chinese:
        if result.violations:
            lines.append("行程未能满足以下硬约束：")
            for issue in result.violations:
                lines.append(f"- {issue.message}")
        if result.suggested_repairs:
            lines.append("可行调整：")
            for repair in result.suggested_repairs:
                lines.append(f"- {repair.message}")
        if result.warnings and not result.violations:
            lines.append("行程可用，但有注意事项：")
            for issue in result.warnings[:5]:
                lines.append(f"- {issue.message}")
    else:
        if result.violations:
            lines.append("The itinerary could not satisfy these hard constraints:")
            for issue in result.violations:
                lines.append(f"- {issue.message}")
        if result.suggested_repairs:
            lines.append("Suggested adjustments:")
            for repair in result.suggested_repairs:
                lines.append(f"- {repair.message}")
    return "\n".join(lines)
