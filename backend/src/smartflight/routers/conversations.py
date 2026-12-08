"""Conversation metadata API. Full history lives in the LangGraph checkpointer."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from smartflight.agent.runtime import delete_thread, get_graph
from smartflight.services import app_store

router = APIRouter()


class CreateConversationBody(BaseModel):
    profileId: str = Field(default="guest")
    title: str | None = None
    threadId: str | None = None
    id: str | None = None


class PatchConversationBody(BaseModel):
    title: str | None = None
    archived: bool | None = None


def _project_messages(values: dict) -> list[dict]:
    messages = []
    for item in values.get("messages") or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = item.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        # Skip empty assistant placeholders that only carried tool_calls.
        if role == "assistant" and not content.strip() and item.get("tool_calls"):
            continue
        messages.append({"role": role, "content": content})
    return messages


def _project_detail(conversation: dict) -> dict:
    graph = get_graph()
    thread_id = conversation["threadId"]
    values = {}
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        raw = getattr(snapshot, "values", None)
        if isinstance(raw, dict):
            values = raw
    except Exception:
        values = {}
    store = values.get("result_store") if isinstance(values.get("result_store"), dict) else {}
    return {
        "conversation": conversation,
        "messages": _project_messages(values),
        "results": {
            "flights": values.get("flight_choices") or store.get("flights"),
            "hotels": values.get("hotel_choices") or store.get("hotels"),
            "attractions": values.get("attraction_choices") or store.get("attractions"),
            "itinerary": values.get("itinerary_plan") or store.get("itinerary"),
        },
        "tripContext": values.get("trip_context") or {},
        "userPreferences": values.get("user_preferences") or {},
        "preferenceOverrides": values.get("preference_overrides") or {},
        "trace": app_store.list_trace_events(conversation_id=conversation["id"], limit=300),
    }


@router.get("/conversations")
def get_conversations(profileId: str | None = Query(default=None), includeArchived: bool = False):
    return {"conversations": app_store.list_conversations(profileId, include_archived=includeArchived)}


@router.post("/conversations")
def post_conversation(body: CreateConversationBody):
    try:
        conversation = app_store.create_conversation(
            body.profileId or "guest",
            title=body.title or "",
            thread_id=body.threadId,
            conversation_id=body.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"conversation": conversation}


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation = app_store.get_conversation(conversation_id)
    if conversation is None or conversation.get("archivedAt"):
        raise HTTPException(status_code=404, detail="会话不存在")
    return _project_detail(conversation)


@router.patch("/conversations/{conversation_id}")
def patch_conversation(conversation_id: str, body: PatchConversationBody):
    conversation = app_store.update_conversation(
        conversation_id,
        title=body.title,
        archived=body.archived,
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"conversation": conversation}


@router.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: str):
    conversation = app_store.delete_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    # Best-effort checkpoint cleanup; safe to retry if metadata already gone.
    delete_thread(conversation.get("threadId") or "")
    return {"ok": True}


@router.get("/conversations/{conversation_id}/trace")
def get_conversation_trace(conversation_id: str, turnId: str | None = None):
    conversation = app_store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "events": app_store.list_trace_events(
            conversation_id=conversation_id,
            turn_id=turnId,
            limit=500,
        )
    }
