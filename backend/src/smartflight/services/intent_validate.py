"""Deterministic product-intent merge and brief/scenic validation.

LLM understands language; this module only applies structured ops and rejects
invalid slot values. No keyword-based product classification lives here.
"""

from __future__ import annotations

import re
from typing import Any, Literal

ProductOp = Literal["keep", "enable", "disable", "add", "remove", "replace"]
PRODUCT_KEYS = ("wants_flights", "wants_hotels", "wants_itinerary", "wants_attractions")
_OP_TO_FLAG = {
    "flights_op": "wants_flights",
    "hotels_op": "wants_hotels",
    "itinerary_op": "wants_itinerary",
    "attractions_op": "wants_attractions",
}

# Category leftovers that must never become scenic_query exact-match needles.
_GENERIC_SCENIC = re.compile(
    r"^(?:级)?(?:旅游)?景区|景点|名录|附近|普通|国家|地方|哪些|什么|旅游|五A|5\s*A$",
    re.I,
)


def empty_travel_intent() -> dict[str, bool]:
    return {key: False for key in PRODUCT_KEYS}


def apply_product_op(previous: bool, op: ProductOp | str | None) -> bool:
    """add/enable → True, remove/disable → False, keep/None → previous.

    ``replace`` is handled at the product-set level in ``merge_product_ops``.
    """
    normalized = (op or "keep").strip().lower()
    if normalized in {"enable", "add"}:
        return True
    if normalized in {"disable", "remove"}:
        return False
    return bool(previous)


def merge_product_ops(
    previous: dict | None,
    ops: dict[str, Any] | None,
    *,
    intent_source: str = "llm",
) -> dict[str, Any]:
    """Merge per-product ops into travel_intent. Does not OR sticky blindly.

    If any op is ``replace``, the product set is rebuilt from explicit add/enable
    flags only (other products start disabled).
    """
    prev = previous or {}
    ops = ops or {}
    replace_set = any(
        str(ops.get(op_key) or "").strip().lower() == "replace" for op_key in _OP_TO_FLAG
    )
    intent: dict[str, Any] = {}
    for op_key, flag in _OP_TO_FLAG.items():
        op = ops.get(op_key)
        if replace_set:
            # Replace product set: only add/enable/replace turn a product on.
            normalized = str(op or "keep").strip().lower()
            intent[flag] = normalized in {"enable", "add", "replace"}
        else:
            intent[flag] = apply_product_op(bool(prev.get(flag)), op)
    intent["intent_source"] = intent_source
    return intent


def flags_to_ops(
    flags: dict[str, bool],
    previous: dict | None = None,
    *,
    message: str = "",
) -> dict[str, ProductOp]:
    """Map emergency heuristic flags to ops.

    Unmentioned products stay ``keep`` (do not treat false as disable).
    Explicit exclusion / attractions-only wording may disable flights/hotels.
    """
    from smartflight.services.trip_discussion import (
        excludes_flights_and_hotels,
        is_attractions_only_request,
    )

    del previous  # relative ops are absolute enables + explicit disables only
    ops: dict[str, ProductOp] = {
        "flights_op": "keep",
        "hotels_op": "keep",
        "itinerary_op": "keep",
        "attractions_op": "keep",
    }
    if flags.get("wants_flights"):
        ops["flights_op"] = "enable"
    if flags.get("wants_hotels"):
        ops["hotels_op"] = "enable"
    if flags.get("wants_itinerary"):
        ops["itinerary_op"] = "enable"
    if flags.get("wants_attractions"):
        ops["attractions_op"] = "enable"

    # Bounded fallback disables — only when heuristics explicitly exclude.
    if excludes_flights_and_hotels(message) or is_attractions_only_request(message):
        if not flags.get("wants_flights"):
            ops["flights_op"] = "disable"
        if not flags.get("wants_hotels"):
            ops["hotels_op"] = "disable"
    if is_attractions_only_request(message) and not flags.get("wants_itinerary"):
        ops["itinerary_op"] = "disable"
    return ops


def merge_bool_patch(intent: dict, patch: dict) -> None:
    """Apply explicit True/False product flags from extract_trip patch (in place)."""
    for key in PRODUCT_KEYS:
        if key not in patch:
            continue
        value = patch.get(key)
        if value is True:
            intent[key] = True
        elif value is False:
            intent[key] = False


def is_concrete_scenic_name(name: str | None) -> bool:
    q = (name or "").strip(" ，,。.?？!！吗嘛的")
    if len(q) < 2:
        return False
    if _GENERIC_SCENIC.fullmatch(q):
        return False
    return True


def sanitize_scenic_fields(patch: dict) -> dict:
    """Drop category fragments from scenic slot fields; keep grade/region filters."""
    data = dict(patch)
    spot = data.get("scenic_spot_name") or data.get("scenic_query")
    if spot is not None and not is_concrete_scenic_name(str(spot)):
        data.pop("scenic_spot_name", None)
        data.pop("scenic_query", None)
    elif spot is not None:
        data["scenic_query"] = str(spot).strip()
        data["scenic_spot_name"] = str(spot).strip()

    grade = data.get("scenic_grade_filter")
    if isinstance(grade, str) and grade.strip().lower() in {"national_5a", "5a", "五a"}:
        data["scenic_5a_only"] = True
    return data


def apply_scenic_patch_to_brief(brief: dict, patch: dict) -> None:
    """Map validated scenic patch fields onto trip brief."""
    from smartflight.services.trip_discussion import _is_plausible_place_token

    clean = sanitize_scenic_fields(patch)
    if clean.get("scenic_query"):
        brief["scenic_query"] = clean["scenic_query"]
    if clean.get("scenic_5a_only"):
        brief["scenic_5a_only"] = True
    if clean.get("scenic_region"):
        brief["scenic_region"] = clean["scenic_region"]
        region = str(clean["scenic_region"]).strip()
        if not brief.get("destination") and _is_plausible_place_token(region):
            brief["destination"] = region
            brief["destination_label"] = region
    if clean.get("scenic_place") and not brief.get("destination"):
        place = str(clean["scenic_place"]).strip()
        if _is_plausible_place_token(place):
            brief["destination"] = place
            brief["destination_label"] = place
    # Reject stale generic scenic_query left on the brief.
    if brief.get("scenic_query") and not is_concrete_scenic_name(str(brief.get("scenic_query"))):
        brief["scenic_query"] = None


def validate_travel_intent(intent: dict) -> dict[str, Any]:
    """Normalize intent; strip non-product metadata keys for any() checks."""
    out = {key: bool(intent.get(key)) for key in PRODUCT_KEYS}
    if intent.get("intent_source"):
        out["intent_source"] = intent["intent_source"]
    return out


def has_any_product(intent: dict | None) -> bool:
    intent = intent or {}
    return any(bool(intent.get(key)) for key in PRODUCT_KEYS)
