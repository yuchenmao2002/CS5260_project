"""Unified attraction entity binding from durable aliases (not match-time name mutilation).

Confirmation uses exact alias equality. Substring overlap is recall-only and may
confirm only when a single candidate remains in the active pool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def circled_chars() -> set[str]:
    return set("①②③④⑤⑥⑦⑧⑨⑩")


def normalize_alias(value: object) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", "", text)
    text = text.replace("·", "").replace("•", "")
    return text


def aliases_from_snapshot(snap: dict | None) -> list[str]:
    """Collect durable aliases already stored on the entity snapshot."""
    snap = snap or {}
    rows: list[str] = []
    for key in (
        "name",
        "wikipediaTitle",
        "mapTargetTitle",
        "officialName",
        "displayName",
    ):
        value = snap.get(key)
        if isinstance(value, str) and value.strip():
            rows.append(value.strip())
    for key in ("aliases", "nameAliases", "aka"):
        raw = snap.get(key) or []
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            if isinstance(item, str) and item.strip():
                rows.append(item.strip())
    # Stable public ids as exact-match tokens when the user pastes them.
    for key in ("wikidataId", "wikipediaPageId", "wikiPageId"):
        value = snap.get(key)
        if value is not None and str(value).strip():
            rows.append(str(value).strip())
    # Dedup by normalized form, keep first surface form.
    seen: set[str] = set()
    out: list[str] = []
    for row in rows:
        key = normalize_alias(row)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def ensure_snapshot_aliases(snap: dict) -> dict:
    """Persist alias list on a card/snapshot without destructive renaming.

    Official-name search segments are stored once at ingest (via wikipedia
    ``split_official_name``) so bind-time matching stays alias-equality based.
    """
    out = dict(snap)
    rows = aliases_from_snapshot(out)
    try:
        from smartflight.services.wikipedia_entity import split_official_name

        for seg in split_official_name(str(out.get("name") or "")):
            if seg:
                rows.append(seg)
    except Exception:
        pass
    seen: set[str] = set()
    aliases: list[str] = []
    for row in rows:
        key = normalize_alias(row)
        if not key or key in seen:
            continue
        seen.add(key)
        aliases.append(row)
    out["aliases"] = aliases
    out["nameAliases"] = aliases
    return out


@dataclass
class BoundMention:
    entity_id: str
    display_index: int | None = None
    matched_alias: str | None = None
    method: str = "exact"  # exact | unique_recall | ordinal


@dataclass
class BindResult:
    confirmed: list[BoundMention] = field(default_factory=list)
    ambiguous: list[str] = field(default_factory=list)
    ordinals: list[int] = field(default_factory=list)
    unresolved_texts: list[str] = field(default_factory=list)

    @property
    def entity_ids(self) -> list[str]:
        return list(dict.fromkeys(item.entity_id for item in self.confirmed))


def _extract_ordinals(text: str) -> list[int]:
    found: list[int] = []
    circled = {
        "①": 1,
        "②": 2,
        "③": 3,
        "④": 4,
        "⑤": 5,
        "⑥": 6,
        "⑦": 7,
        "⑧": 8,
        "⑨": 9,
        "⑩": 10,
    }
    for ch, num in circled.items():
        if ch in text and num not in found:
            found.append(num)
    for match in re.finditer(r"(?:^|[\s,，、;；]|第)(\d{1,2})(?:\s*[.、)）]|[\s,，、;；]|$)", text):
        num = int(match.group(1))
        if 1 <= num <= 20 and num not in found:
            found.append(num)
    return found


def bind_entities_from_text(
    user_input: str,
    result_sets: list[dict],
    *,
    preferred_set: dict | None = None,
    candidate_entity_ids: list[str] | None = None,
) -> BindResult:
    """Bind user text to durable entities in retained result sets.

    Substring overlap recalls candidates; only exact alias match or a unique
    recall survivor confirms an entity.
    """
    text = (user_input or "").strip()
    result = BindResult()
    if not text or not result_sets:
        return result

    result.ordinals = _extract_ordinals(text)
    pools = [preferred_set] if preferred_set else []
    pools.extend(rs for rs in reversed(result_sets) if rs is not preferred_set)

    # Flatten pool items (optionally restricted to pending candidates).
    allowed = {str(x) for x in (candidate_entity_ids or []) if x}
    records: list[tuple[str, int | None, list[str], dict]] = []
    seen_ids: set[str] = set()
    for rs in pools:
        if not rs:
            continue
        for item in rs.get("items") or []:
            entity_id = str(item.get("entity_id") or "")
            if not entity_id or entity_id in seen_ids:
                continue
            if allowed and entity_id not in allowed:
                continue
            seen_ids.add(entity_id)
            snap = item.get("snapshot") or {}
            aliases = aliases_from_snapshot(snap)
            display_index = item.get("display_index")
            try:
                display_index = int(display_index) if display_index is not None else None
            except (TypeError, ValueError):
                display_index = None
            records.append((entity_id, display_index, aliases, snap))

    # Ordinals bind within the preferred / first pool only.
    primary_items = []
    for rs in pools:
        if rs:
            primary_items = list(rs.get("items") or [])
            break
    for ordinal in result.ordinals:
        hit = None
        for item in primary_items:
            if int(item.get("display_index") or 0) == int(ordinal):
                hit = item
                break
        if hit and hit.get("entity_id"):
            result.confirmed.append(
                BoundMention(
                    entity_id=str(hit["entity_id"]),
                    display_index=int(ordinal),
                    matched_alias=f"#{ordinal}",
                    method="ordinal",
                )
            )

    query_norm = normalize_alias(text)
    if not query_norm:
        return result

    # Tokenize multi-mention replies by common separators while keeping full-string pass.
    segments = [text]
    parts = [p.strip() for p in re.split(r"[,，、/;；]+", text) if p.strip()]
    if len(parts) > 1:
        segments = parts

    confirmed_ids = {m.entity_id for m in result.confirmed}

    for segment in segments:
        seg_norm = normalize_alias(segment)
        if not seg_norm:
            continue
        # Pure ordinal tokens are handled above — do not re-run alias recall on "1"/"②".
        if re.fullmatch(r"\d{1,2}", seg_norm) or segment in circled_chars():
            continue
        exact_hits: list[BoundMention] = []
        recall_hits: list[BoundMention] = []
        for entity_id, display_index, aliases, _snap in records:
            for alias in aliases:
                alias_norm = normalize_alias(alias)
                if not alias_norm:
                    continue
                if alias_norm == seg_norm:
                    exact_hits.append(
                        BoundMention(
                            entity_id=entity_id,
                            display_index=display_index,
                            matched_alias=alias,
                            method="exact",
                        )
                    )
                    break
            else:
                for alias in aliases:
                    alias_norm = normalize_alias(alias)
                    if not alias_norm:
                        continue
                    if seg_norm in alias_norm or alias_norm in seg_norm:
                        recall_hits.append(
                            BoundMention(
                                entity_id=entity_id,
                                display_index=display_index,
                                matched_alias=alias,
                                method="unique_recall",
                            )
                        )
                        break

        # Dedup exact by entity.
        exact_by_id = list({m.entity_id: m for m in exact_hits}.values())
        if exact_by_id:
            for mention in exact_by_id:
                if mention.entity_id not in confirmed_ids:
                    result.confirmed.append(mention)
                    confirmed_ids.add(mention.entity_id)
            continue

        recall_by_id = list({m.entity_id: m for m in recall_hits}.values())
        if len(recall_by_id) == 1:
            mention = recall_by_id[0]
            if mention.entity_id not in confirmed_ids:
                result.confirmed.append(mention)
                confirmed_ids.add(mention.entity_id)
        elif len(recall_by_id) > 1:
            result.ambiguous.extend(m.entity_id for m in recall_by_id)
            result.unresolved_texts.append(segment)

    result.ambiguous = list(dict.fromkeys(result.ambiguous))
    return result
