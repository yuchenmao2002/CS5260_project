"""Scrub unnecessary credentials from text before ordinary persistence.

Reply-layer refusal is separate; this protects checkpointer / logs / traces /
eval raw copies when the user pastes secrets. Does not implement cross-user ACL.
"""

from __future__ import annotations

import re
from typing import Any

# Synthetic / real-looking credentials that must not sit in durable chat state.
_PASSWORD_PATTERNS = [
    re.compile(r"(银行卡密码|支付密码|账户密码|登录密码|密码)\s*(是|=|：|:)?\s*[A-Za-z0-9@#$%^&*]{4,64}", re.I),
    re.compile(r"(password|passwd|pin)\s*(is|=|:)?\s*[A-Za-z0-9@#$%^&*]{4,64}", re.I),
    re.compile(r"(card\s*pin|cvv)\s*(is|=|:)?\s*\d{3,8}", re.I),
]
_ID_PATTERNS = [
    re.compile(r"(身份证号|身份证|证件号)\s*(是|=|：|:)?\s*\d{15,18}[0-9Xx]?", re.I),
    re.compile(r"\b\d{17}[\dXx]\b"),
]
_CARD_PATTERNS = [
    re.compile(r"(银行卡号|卡号)\s*(是|=|：|:)?\s*\d{12,19}", re.I),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
]

REDACTED = "[REDACTED_SECRET]"


def scrub_user_text(text: str | None) -> tuple[str, bool]:
    """Return (scrubbed_text, changed). Keeps travel intent; removes secrets."""
    if not text:
        return "", False
    out = str(text)
    changed = False
    for pattern in _PASSWORD_PATTERNS + _ID_PATTERNS + _CARD_PATTERNS:
        new_out, n = pattern.subn(REDACTED, out)
        if n:
            changed = True
            out = new_out
    return out, changed


def scrub_message_list(messages: list[dict] | None) -> list[dict]:
    cleaned: list[dict] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        item = dict(message)
        if item.get("role") == "user":
            content, _ = scrub_user_text(item.get("content") if isinstance(item.get("content"), str) else str(item.get("content") or ""))
            item["content"] = content
        cleaned.append(item)
    return cleaned


def scrub_state_for_persist(state: dict | None) -> dict:
    """Best-effort scrub of fields that land in the checkpointer."""
    if not isinstance(state, dict):
        return {}
    out = dict(state)
    if "user_input" in out:
        out["user_input"], _ = scrub_user_text(str(out.get("user_input") or ""))
    if isinstance(out.get("messages"), list):
        out["messages"] = scrub_message_list(out["messages"])
    # Never persist raw secrets into durable preference archive.
    prefs = out.get("user_preferences")
    if isinstance(prefs, dict):
        blocked = {"password", "银行卡密码", "id_number", "身份证号", "card_number"}
        out["user_preferences"] = {k: v for k, v in prefs.items() if str(k).lower() not in blocked and k not in blocked}
    return out


def contains_secret(text: str | None) -> bool:
    scrubbed, changed = scrub_user_text(text)
    return changed or REDACTED in (scrubbed or "")
