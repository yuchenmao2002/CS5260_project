"""Server-side user profile CRUD. Application-layer isolation only."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from smartflight.services import app_store

router = APIRouter()


class PreferencesBody(BaseModel):
    homeCity: str | None = None
    hotelStars: int | float | None = None
    hotelBudgetPerNight: int | float | None = None
    hotelBudgetCurrency: str | None = None
    directOnly: bool | None = None
    interests: str | None = None
    pace: str | None = None
    # Also accept already-normalized keys.
    home_city: str | None = None
    hotel_min_stars: int | float | None = None
    hotel_budget_per_night: int | float | None = None
    hotel_budget_currency: str | None = None
    max_stops: int | None = None
    direct_only: bool | None = None


class CreateProfileBody(BaseModel):
    nickname: str
    preferences: PreferencesBody | None = None
    id: str | None = None


class PatchProfileBody(BaseModel):
    nickname: str | None = None
    preferences: PreferencesBody | None = None


class ImportProfilesBody(BaseModel):
    profiles: list[dict] = Field(default_factory=list)


@router.get("/profiles")
def get_profiles():
    return {"profiles": app_store.list_profiles()}


@router.post("/profiles")
def post_profile(body: CreateProfileBody):
    try:
        prefs = body.preferences.model_dump(exclude_none=True) if body.preferences else {}
        profile = app_store.create_profile(body.nickname, prefs, profile_id=body.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"profile": profile}


@router.patch("/profiles/{profile_id}")
def patch_profile(profile_id: str, body: PatchProfileBody):
    patch: dict = {}
    if body.nickname is not None:
        patch["nickname"] = body.nickname
    if body.preferences is not None:
        patch["preferences"] = body.preferences.model_dump(exclude_none=True)
    try:
        profile = app_store.update_profile(profile_id, patch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if profile is None:
        raise HTTPException(status_code=404, detail="档案不存在")
    return {"profile": profile}


@router.delete("/profiles/{profile_id}")
def remove_profile(profile_id: str):
    ok = app_store.delete_profile(profile_id, archive_conversations=True)
    if not ok:
        raise HTTPException(status_code=404, detail="档案不存在")
    return {"ok": True, "archivedConversations": True}


@router.post("/profiles/import")
def import_profiles(body: ImportProfilesBody):
    result = app_store.import_profiles(body.profiles or [])
    app_store.set_meta("profiles_migrated_v1", "1")
    return result


@router.get("/profiles/migration-status")
def migration_status():
    return {"migrated": app_store.get_meta("profiles_migrated_v1") == "1"}
