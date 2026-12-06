"""Structured attraction selection: entity bind → selection op → AttractionSelection.

Entity references (names/ordinals) are resolved via durable aliases.
Selection ops (set/add/remove/keep/replace) update selected_ids independently.
Result-set membership is candidate_ids — never an implicit user authorization.
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, Field

from smartflight.services.attraction_memory import (
    empty_selection,
    entity_index,
    first_set,
    get_set,
    latest_set,
    latest_set_for_destination,
    resolve_ordinal,
)
from smartflight.services.entity_bind import bind_entities_from_text

logger = logging.getLogger(__name__)

SelectionPolicy = Literal["explicit", "delegated", "system_rank"]
SelectionOp = Literal["set", "add", "remove", "keep", "replace"]
SortBy = Literal["none", "designation_year", "distance", "user_stated"]


class ReplaceOp(BaseModel):
    from_id: str
    to_id: str


class UnresolvedReference(BaseModel):
    text: str | None = None
    kind: str = "unknown"
    detail: str | None = None


class SelectionPatch(BaseModel):
    reference_set_ids: list[str] = Field(default_factory=list)
    # Bound entity ids from this turn's references (names/ordinals). Op decides how to apply.
    add_ids: list[str] = Field(default_factory=list)
    remove_ids: list[str] = Field(default_factory=list)
    replace: list[ReplaceOp] = Field(default_factory=list)
    must_include_ids: list[str] = Field(default_factory=list)
    must_exclude_ids: list[str] = Field(default_factory=list)
    preferred_ids: list[str] = Field(default_factory=list)
    allow_new: bool | None = None
    total_count_constraint: int | None = None
    daily_count_constraint: int | None = None
    selection_policy: SelectionPolicy | None = None
    selection_op: SelectionOp | None = Field(
        default=None,
        description="set|add|remove|keep|replace — how bound ids update selected_ids.",
    )
    unresolved_references: list[UnresolvedReference] = Field(default_factory=list)
    sort_by: SortBy = "none"
    research: bool = False
    use_latest_set: bool = False
    use_first_set: bool = False
    reference_destination: str | None = None
    ordinals: list[int] = Field(default_factory=list)
    needs_clarify: bool = False
    clarify_question: str | None = None
    # True when this turn is answering an open attraction-selection pending.
    answers_pending: bool = False


def default_patch_for_fresh_search() -> SelectionPatch:
    return SelectionPatch(
        research=True,
        allow_new=True,
        selection_policy="system_rank",
        selection_op="keep",
    )


def match_entities_from_user_text(
    user_input: str,
    result_sets: list[dict],
    *,
    preferred_set: dict | None = None,
    candidate_entity_ids: list[str] | None = None,
) -> dict[str, list]:
    """Public bind helper used by discussion fingerprinting and tests."""
    bound = bind_entities_from_text(
        user_input,
        result_sets,
        preferred_set=preferred_set,
        candidate_entity_ids=candidate_entity_ids,
    )
    return {
        "entity_ids": bound.entity_ids,
        "ordinals": list(bound.ordinals),
        "ambiguous": list(bound.ambiguous),
        "unresolved_texts": list(bound.unresolved_texts),
    }


def infer_patch_without_llm(
    *,
    user_input: str,
    intent: dict,
    brief: dict,
    result_sets: list[dict],
    prior_selection: dict | None,
    pending: dict | None = None,
) -> SelectionPatch:
    """Conservative non-LLM patch: bind entities, then choose a selection op."""
    wants_itinerary = bool(intent.get("wants_itinerary"))
    wants_attractions = bool(intent.get("wants_attractions"))
    destination = (brief.get("destination") or "").strip()
    prior_selection = prior_selection or {}

    # Fact verification mentions a place name but is not a selection authorization.
    if looks_like_fact_check(user_input):
        return SelectionPatch(
            research=True,
            allow_new=True,
            selection_policy="system_rank",
            selection_op="keep",
            needs_clarify=False,
        )

    if not result_sets:
        return SelectionPatch(
            research=True,
            allow_new=True,
            selection_policy="system_rank",
            selection_op="keep",
        )

    dest_set = latest_set_for_destination(result_sets, destination)
    latest = latest_set(result_sets)
    if destination and latest and latest_set_for_destination(result_sets, destination) is None:
        return SelectionPatch(
            research=True,
            allow_new=True,
            selection_policy="system_rank",
            selection_op="keep",
            unresolved_references=[
                UnresolvedReference(
                    text=destination,
                    kind="destination_mismatch",
                    detail="No retained result set matches the current destination.",
                )
            ],
        )

    target = dest_set or latest
    candidate_ids = None
    if isinstance(pending, dict) and pending.get("kind") == "attraction_selection":
        candidate_ids = list((pending.get("reference_context") or {}).get("candidate_entity_ids") or [])
        ref_ids = list((pending.get("reference_context") or {}).get("result_set_ids") or [])
        if ref_ids:
            target = get_set(result_sets, ref_ids[0]) or target

    bound = bind_entities_from_text(
        user_input,
        result_sets,
        preferred_set=target,
        candidate_entity_ids=candidate_ids or None,
    )

    # Open pending: name/ordinal answers set the selection; discussion is handled upstream.
    if isinstance(pending, dict) and pending.get("status") == "open" and pending.get("kind") == "attraction_selection":
        expected = (pending.get("reference_context") or {}).get("expected_count")
        if bound.ambiguous and not bound.entity_ids:
            return SelectionPatch(
                reference_set_ids=[target["result_set_id"]] if target else [],
                allow_new=False,
                selection_policy="explicit",
                selection_op="keep",
                research=False,
                answers_pending=True,
                total_count_constraint=int(expected) if expected else prior_selection.get("total_count_constraint"),
                needs_clarify=True,
                clarify_question=(
                    "您提到的名称对应多处候选景点，请改用展示序号，或给出更能区分的名称。"
                ),
                unresolved_references=[
                    UnresolvedReference(text=user_input, kind="ambiguous_name", detail="Multiple alias recalls")
                ],
            )
        if bound.entity_ids or bound.ordinals:
            # Pending subset answers replace the authorized selection (SET), never ADD
            # onto a stale unauthorized pick.
            return SelectionPatch(
                reference_set_ids=[target["result_set_id"]] if target else [],
                add_ids=list(bound.entity_ids),
                ordinals=list(bound.ordinals),
                allow_new=False,
                selection_policy="explicit",
                selection_op="set",
                research=False,
                answers_pending=True,
                total_count_constraint=int(expected) if expected else prior_selection.get("total_count_constraint"),
            )
        if _looks_like_delegated_pick(user_input):
            return SelectionPatch(
                reference_set_ids=[target["result_set_id"]] if target else [],
                allow_new=False,
                selection_policy="delegated",
                selection_op="set",
                research=False,
                answers_pending=True,
                total_count_constraint=int(expected) if expected else prior_selection.get("total_count_constraint"),
            )
        # No bind — keep pending open (caller re-asks). Do not invent a selection.
        return SelectionPatch(
            reference_set_ids=[target["result_set_id"]] if target else [],
            allow_new=False,
            selection_policy="explicit",
            selection_op="keep",
            research=False,
            answers_pending=True,
            total_count_constraint=int(expected) if expected else prior_selection.get("total_count_constraint"),
            needs_clarify=True,
            clarify_question=pending.get("question"),
        )

    if bound.entity_ids or bound.ordinals:
        # Named references outside pending: default ADD unless a count constraint
        # implies the user is specifying the full authorized subset (SET).
        count = extract_subset_count_constraint(user_input)
        prior_count = prior_selection.get("total_count_constraint")
        named_n = len(bound.entity_ids) + len(bound.ordinals)
        effective_count = count if count is not None else prior_count
        selection_op = "add"
        if effective_count is not None and named_n == int(effective_count):
            selection_op = "set"
        return SelectionPatch(
            reference_set_ids=[target["result_set_id"]] if target else [],
            add_ids=list(bound.entity_ids),
            ordinals=list(bound.ordinals),
            allow_new=False,
            selection_policy="explicit",
            selection_op=selection_op,
            research=False,
            total_count_constraint=effective_count if effective_count is not None else None,
        )

    if bound.ambiguous:
        return SelectionPatch(
            reference_set_ids=[target["result_set_id"]] if target else [],
            allow_new=False,
            selection_policy="explicit",
            selection_op="keep",
            research=False,
            needs_clarify=True,
            clarify_question="名称存在歧义，请改用展示序号或更具体的别名。",
            unresolved_references=[
                UnresolvedReference(text=user_input, kind="ambiguous_name", detail="Multiple alias recalls")
            ],
        )

    # Catalog lookup without itinerary — research; do not authorize a selection.
    if wants_attractions and not wants_itinerary:
        return SelectionPatch(
            research=True,
            allow_new=True,
            selection_policy="system_rank",
            selection_op="keep",
        )

    count = extract_subset_count_constraint(user_input)
    daily = extract_daily_count_constraint(user_input)
    if wants_itinerary and target and count is not None and _has_prior_result_deixis(user_input):
        pool_n = len([i for i in (target.get("items") or []) if i.get("entity_id")])
        if pool_n > count and _looks_like_delegated_pick(user_input):
            return SelectionPatch(
                reference_set_ids=[target["result_set_id"]],
                allow_new=False,
                selection_policy="delegated",
                selection_op="set",
                research=False,
                total_count_constraint=count,
                daily_count_constraint=daily,
            )
        if pool_n > count:
            return SelectionPatch(
                reference_set_ids=[target["result_set_id"]],
                allow_new=False,
                selection_policy="explicit",
                selection_op="keep",
                research=False,
                total_count_constraint=count,
                daily_count_constraint=daily,
                needs_clarify=True,
                clarify_question=(
                    f"您希望从当前结果中选择 {count} 处作为行程核心，但未指明具体是哪几处。"
                    "请给出名称、展示序号，或说明由我代为选择。"
                ),
                unresolved_references=[
                    UnresolvedReference(
                        text=f"count={count}",
                        kind="ambiguous_subset",
                        detail="Deictic count constraint without identifiable subset",
                    )
                ],
            )

    # Itinerary with prior authorized selection — keep it.
    if wants_itinerary and prior_selection.get("selected_ids"):
        return SelectionPatch(
            reference_set_ids=list(prior_selection.get("source_result_set_ids") or [])
            or ([target["result_set_id"]] if target else []),
            allow_new=False,
            selection_policy="system_rank",
            selection_op="keep",
            research=False,
            total_count_constraint=prior_selection.get("total_count_constraint"),
            daily_count_constraint=prior_selection.get("daily_count_constraint"),
        )

    # Itinerary against a retained catalog with no subset ask: authorize the full
    # candidate pool for planning (system_rank). Distinct from catalog-only search
    # (selected stays empty) and from count-constrained subset asks (clarify).
    if wants_itinerary and target:
        return SelectionPatch(
            reference_set_ids=[target["result_set_id"]],
            use_latest_set=target is latest,
            allow_new=False,
            selection_policy="system_rank",
            selection_op="set",
            research=False,
        )

    return SelectionPatch(
        research=True,
        allow_new=True,
        selection_policy="system_rank",
        selection_op="keep",
    )


_CN_COUNT = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def extract_subset_count_constraint(user_input: str) -> int | None:
    """Extract an explicit subset size for selection constraints (like ordinals)."""
    text = (user_input or "").strip()
    if not text:
        return None
    match = re.search(
        r"(\d{1,2})\s*(?:处|个|家|座)?\s*(?:5\s*A|五A|景区|景点|核心|地方)",
        text,
        re.I,
    )
    if match:
        value = int(match.group(1))
        if 1 <= value <= 20:
            return value
    match = re.search(
        r"([一二两三四五六七八九十])\s*(?:处|个|家|座)?\s*(?:5\s*A|五A|景区|景点|核心|地方)",
        text,
    )
    if match:
        return _CN_COUNT.get(match.group(1))
    match = re.search(
        r"(?:刚才|上述|这些|其中|围绕).{0,12}([一二两三四五六七八九十]|[1-9]|10)\s*(?:处|个|家|座)",
        text,
    )
    if match:
        token = match.group(1)
        if token.isdigit():
            return int(token)
        return _CN_COUNT.get(token)
    return None


def extract_daily_count_constraint(user_input: str) -> int | None:
    """Extract per-day stop count when stated (每天N个/一日一景)."""
    text = (user_input or "").strip()
    if not text:
        return None
    match = re.search(
        r"(?:每天|每日|一天|一日).{0,6}?([一二两三四五六七八九十]|\d{1,2})\s*(?:处|个|家|景|景点|景区)?",
        text,
    )
    if not match:
        if re.search(r"一日一景|一天一景|每天一景", text):
            return 1
        return None
    token = match.group(1)
    if token.isdigit():
        value = int(token)
    else:
        value = _CN_COUNT.get(token) or 0
    return value if 1 <= value <= 10 else None


def _has_prior_result_deixis(user_input: str) -> bool:
    return bool(re.search(r"刚才|上述|这些|其中|围绕|候选|上一批|当前结果", user_input or ""))


def _looks_like_delegated_pick(user_input: str) -> bool:
    """Structural delegation signal — not a product-routing keyword kill-switch."""
    return bool(
        re.search(
            r"(?:帮我选|替我选|你(?:来|帮)?选|由你选|随便选|代选|你决定|系统选|自动选|"
            r"请(?:你|帮)?选|选一个给我|推荐一个|帮我挑|"
            r"pick\s+for\s+me|you\s+choose|choose\s+for\s+me)",
            user_input or "",
            re.I,
        )
    )


def looks_like_fact_check(user_input: str) -> bool:
    """Structural yes/no attribute verification — not a selection or itinerary ask."""
    text = user_input or ""
    from smartflight.services.trip_discussion import looks_like_live_attraction_query

    if looks_like_live_attraction_query(text):
        return True
    return bool(
        re.search(
            r"(?:是不是|是否|是独立|算不算|属于|持有).{0,24}(?:5\s*A|五A|国家\s*5|"
            r"世界遗产|世界遗产名录|官方等级)|"
            r"(?:5\s*A|五A|国家\s*5|世界遗产).{0,16}(?:是不是|是否|吗|独立|算不算)|"
            r"是[\u4e00-\u9fffA-Za-z0-9·\-]{0,20}吗.{0,8}(?:5\s*A|五A)|"
            r"is\s+.+\s+(?:an?\s+)?(?:independent\s+)?(?:national\s+)?5\s*A|"
            r"(?:does|is)\s+.+\s+(?:hold|have|rated|listed)",
            text,
            re.I,
        )
    )


def extract_selection_patch_llm(
    *,
    user_input: str,
    intent: dict,
    brief: dict,
    result_sets: list[dict],
    prior_selection: dict | None,
    pending: dict | None = None,
) -> SelectionPatch | None:
    """Optional structured LLM patch. Returns None when LLM unavailable."""
    try:
        from smartflight.config import settings
        from smartflight.services.llm import chat_model, get_llm_client
    except Exception:
        return None
    if not getattr(settings, "llm_enabled", False):
        return None
    if not result_sets and not intent.get("wants_attractions"):
        return None

    catalog_lines = []
    for rs in result_sets[-3:]:
        catalog_lines.append(f"set {rs.get('result_set_id')} dest={rs.get('destination')}")
        for item in rs.get("items") or []:
            snap = item.get("snapshot") or {}
            aliases = ",".join((snap.get("aliases") or [])[:4])
            catalog_lines.append(
                f"  #{item.get('display_index')} entity={item.get('entity_id')} "
                f"name={snap.get('name')} wiki={snap.get('wikipediaTitle')} "
                f"aliases=[{aliases}]"
            )
    pending_note = ""
    if isinstance(pending, dict) and pending.get("status") == "open":
        pending_note = (
            f"Open pending clarification: kind={pending.get('kind')} "
            f"question={pending.get('question')} "
            f"expected={((pending.get('reference_context') or {}).get('expected_count'))}\n"
            "If the user is answering that question with names/ordinals, set "
            "answers_pending=true, selection_op=set, selection_policy=explicit.\n"
            "If they only discuss/introduce/cancel/change the count, do not treat it as a final pick: "
            "use selection_op=keep and set needs_clarify accordingly.\n"
        )
    try:
        client = get_llm_client()
        response = client.beta.chat.completions.parse(
            model=chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Emit a SelectionPatch for attraction planning.\n"
                        "Separate entity references from selection ops:\n"
                        "- add_ids / ordinals: which catalog entities the user referred to "
                        "(use catalog entity ids only; never invent ids).\n"
                        "- selection_op: set (replace authorized selection with these ids), "
                        "add, remove, keep (no selection change), replace (use replace pairs).\n"
                        "- selection_policy: explicit | delegated | system_rank.\n"
                        "Delegated means the user asked the system to choose N from the known set "
                        "(paraphrase OK; no fixed catchphrase required).\n"
                        "Catalog rows are candidates, not an authorized selection.\n"
                        "If the user wants N places from a prior result set without naming them, "
                        "set total_count_constraint=N, selection_policy=explicit, "
                        "selection_op=keep, needs_clarify=true.\n"
                        f"{pending_note}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Message: {user_input}\n"
                        f"Intent: {intent}\n"
                        f"Brief destination={brief.get('destination')} days={brief.get('days')}\n"
                        f"Prior selection: {prior_selection}\n"
                        f"Catalog:\n" + "\n".join(catalog_lines)
                    ),
                },
            ],
            response_format=SelectionPatch,
        )
        parsed = response.choices[0].message.parsed
        return parsed
    except Exception:
        logger.info("SelectionPatch LLM extract unavailable", exc_info=True)
        return None


def resolve_reference_sets(patch: SelectionPatch, result_sets: list[dict], brief: dict) -> list[dict]:
    if patch.reference_set_ids:
        found = [get_set(result_sets, sid) for sid in patch.reference_set_ids]
        return [row for row in found if row]
    if patch.use_first_set:
        row = first_set(result_sets)
        return [row] if row else []
    if patch.reference_destination:
        row = latest_set_for_destination(result_sets, patch.reference_destination)
        return [row] if row else []
    if patch.use_latest_set or not patch.reference_set_ids:
        dest = brief.get("destination")
        row = latest_set_for_destination(result_sets, dest) or latest_set(result_sets)
        return [row] if row else []
    return []


def _candidate_ids_from_sets(ref_sets: list[dict]) -> list[str]:
    ids: list[str] = []
    for rs in ref_sets:
        for item in rs.get("items") or []:
            eid = item.get("entity_id")
            if eid and str(eid) not in ids:
                ids.append(str(eid))
    return ids


def apply_selection_patch(
    patch: SelectionPatch,
    *,
    result_sets: list[dict],
    brief: dict,
    prior_selection: dict | None = None,
) -> dict[str, Any]:
    """Apply selection_op deterministically → AttractionSelection (+ clarify metadata)."""
    selection = empty_selection()
    if prior_selection:
        selection.update({k: deepcopy(v) for k, v in prior_selection.items() if k in selection or k == "candidate_ids"})

    ref_sets = resolve_reference_sets(patch, result_sets, brief)
    selection["source_result_set_ids"] = [rs["result_set_id"] for rs in ref_sets if rs.get("result_set_id")]
    candidates = _candidate_ids_from_sets(ref_sets)
    if candidates:
        selection["candidate_ids"] = candidates

    if patch.needs_clarify or (
        patch.unresolved_references and patch.selection_policy == "explicit" and not patch.add_ids and not patch.ordinals
    ):
        selection["unresolved_references"] = [
            ref.model_dump() if hasattr(ref, "model_dump") else dict(ref)
            for ref in patch.unresolved_references
        ]
        selection["policy"] = patch.selection_policy or "explicit"
        selection["total_count_constraint"] = patch.total_count_constraint
        selection["daily_count_constraint"] = patch.daily_count_constraint
        # Clarifying a subset must not inherit an unauthorized full-catalog selection.
        selection["selected_ids"] = []
        selection["_clarify"] = True
        selection["_clarify_question"] = patch.clarify_question or (
            "您提到的景点引用不够明确，请指出具体名称、展示序号，或说明由我代为选择。"
        )
        return selection

    index = entity_index(result_sets)
    ordinal_ids: list[str] = []
    primary = ref_sets[0] if ref_sets else None
    for ordinal in patch.ordinals:
        snap = resolve_ordinal(primary, int(ordinal))
        if snap and snap.get("entityId"):
            ordinal_ids.append(str(snap["entityId"]))
        else:
            selection["unresolved_references"].append(
                {"text": str(ordinal), "kind": "ordinal", "detail": "Ordinal not found in reference set"}
            )

    bound_ids = list(dict.fromkeys(list(patch.add_ids) + ordinal_ids))
    prior_selected = list(selection.get("selected_ids") or [])
    op: SelectionOp = patch.selection_op or _default_selection_op(patch, bound_ids)

    if op == "set":
        selected = list(bound_ids)
    elif op == "add":
        selected = list(prior_selected)
        for entity_id in bound_ids:
            if entity_id not in selected:
                selected.append(entity_id)
    elif op == "remove":
        drop = set(bound_ids) | set(patch.remove_ids)
        selected = [sid for sid in prior_selected if sid not in drop]
    elif op == "replace":
        selected = list(prior_selected)
        for repl in patch.replace:
            from_id = repl.from_id if hasattr(repl, "from_id") else repl.get("from_id")
            to_id = repl.to_id if hasattr(repl, "to_id") else repl.get("to_id")
            selected = [to_id if sid == from_id else sid for sid in selected]
            if to_id not in selected and to_id in index:
                selected.append(str(to_id))
        for entity_id in patch.remove_ids:
            selected = [sid for sid in selected if sid != entity_id]
    else:  # keep
        selected = list(prior_selected)
        for entity_id in patch.remove_ids:
            selected = [sid for sid in selected if sid != entity_id]

    # Validate bound ids exist.
    for entity_id in bound_ids:
        if entity_id not in index:
            selection["unresolved_references"].append(
                {"text": entity_id, "kind": "entity_id", "detail": "Unknown entity id"}
            )

    must_include = list(dict.fromkeys(list(selection.get("must_include_ids") or []) + list(patch.must_include_ids)))
    must_exclude = list(dict.fromkeys(list(selection.get("must_exclude_ids") or []) + list(patch.must_exclude_ids)))
    preferred = list(dict.fromkeys(list(selection.get("preferred_ids") or []) + list(patch.preferred_ids)))

    for entity_id in must_include:
        if entity_id not in selected and entity_id in index:
            selected.append(entity_id)
    selected = [sid for sid in selected if sid not in must_exclude and (sid in index or sid in prior_selected)]

    policy: SelectionPolicy = patch.selection_policy or "system_rank"
    count = patch.total_count_constraint
    if count is None and prior_selection:
        count = prior_selection.get("total_count_constraint")
    daily = patch.daily_count_constraint
    if daily is None and prior_selection:
        daily = prior_selection.get("daily_count_constraint")

    # Delegated: system picks N from candidates (not from an unauthorized prior full select).
    if policy == "delegated" and count is not None and count > 0:
        pool = candidates or [
            str(item.get("entity_id"))
            for rs in ref_sets
            for item in (rs.get("items") or [])
            if item.get("entity_id")
        ]
        pool = [sid for sid in pool if sid not in must_exclude]
        ranked = _rank_ids(pool, index, sort_by=patch.sort_by if patch.sort_by != "none" else "distance")
        chosen = list(must_include)
        for sid in ranked:
            if sid not in chosen:
                chosen.append(sid)
            if len(chosen) >= count:
                break
        selected = chosen[:count]
        op = "set"
    elif policy == "explicit" and count is not None and len(selected) != count:
        if not bound_ids:
            selection["unresolved_references"].append(
                {
                    "text": f"count={count}",
                    "kind": "ambiguous_subset",
                    "detail": "Count constraint without identifiable subset",
                }
            )
            selection["_clarify"] = True
            selection["_clarify_question"] = patch.clarify_question or (
                f"您希望从当前结果中选择 {count} 处，但未指明具体是哪几处。"
                "请给出名称、展示序号，或说明由我代为选择。"
            )
            selection["selected_ids"] = []
            selection["must_include_ids"] = must_include
            selection["must_exclude_ids"] = must_exclude
            selection["preferred_ids"] = preferred
            selection["policy"] = policy
            selection["total_count_constraint"] = count
            selection["daily_count_constraint"] = daily
            selection["candidate_ids"] = candidates
            return selection

    # system_rank + set with no bound ids: authorize the full candidate pool for planning.
    if (
        policy == "system_rank"
        and op == "set"
        and not bound_ids
        and not selected
        and candidates
        and count is None
    ):
        selected = list(candidates)

    if patch.sort_by == "designation_year":
        selected = _rank_ids(selected, index, sort_by="designation_year")

    optional = [sid for sid in selected if sid not in must_include and sid not in preferred]
    allow_new = patch.allow_new
    if allow_new is None:
        allow_new = False if ref_sets and not patch.research else True

    selection.update(
        {
            "selected_ids": selected,
            "candidate_ids": candidates or list(selection.get("candidate_ids") or []),
            "must_include_ids": must_include,
            "must_exclude_ids": must_exclude,
            "preferred_ids": preferred,
            "optional_ids": optional,
            "allow_new": allow_new,
            "policy": policy,
            "total_count_constraint": count,
            "daily_count_constraint": daily,
            "unresolved_references": selection.get("unresolved_references") or [],
        }
    )
    if selection["unresolved_references"] and policy == "explicit" and not selected:
        selection["_clarify"] = True
        selection["_clarify_question"] = patch.clarify_question or (
            "未能解析您引用的景点，请改用展示序号或完整名称。"
        )
    return selection


def _default_selection_op(patch: SelectionPatch, bound_ids: list[str]) -> SelectionOp:
    if patch.replace:
        return "replace"
    if patch.remove_ids and not bound_ids:
        return "remove"
    if bound_ids:
        return "add"
    return "keep"


def materialize_selection(selection: dict, result_sets: list[dict]) -> list[dict]:
    index = entity_index(result_sets)
    rows: list[dict] = []
    for entity_id in selection.get("selected_ids") or []:
        snap = index.get(entity_id)
        if snap:
            rows.append(deepcopy(snap))
    return rows


def _rank_ids(ids: list[str], index: dict[str, dict], *, sort_by: str) -> list[str]:
    def key(entity_id: str):
        snap = index.get(entity_id) or {}
        if sort_by == "designation_year":
            return (str(snap.get("designationYear") or "9999"), str(snap.get("name") or ""))
        if sort_by == "distance":
            dist = snap.get("distanceKm")
            return (dist is None, float(dist) if dist is not None else 1e9, str(snap.get("name") or ""))
        return (str(snap.get("name") or ""),)

    return sorted(ids, key=key)
