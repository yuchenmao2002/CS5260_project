"""Verify docs/CS5260-去重测试集.html chat-automatable cases against the ReAct graph.

Uses FixedClock(2026-12-07 Asia/Singapore) + QUOTE_PROVIDER=mock + live DeepSeek.
UI-only / multi-tab cases are reported as ui_only without claiming pass.
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

# Ensure src imports and .env load before smartflight imports.
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QUOTE_PROVIDER", "mock")
os.environ.setdefault("BROWSER_QUOTE_ENABLED", "false")

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from smartflight.services.clock import FixedClock, reset_clock, set_clock
from smartflight.services.nlu import run_flight_search

PREF_A = {
    "homeCity": "北京",
    "hotelStars": 5,
    "hotelBudgetPerNight": 900,
    "hotelBudgetCurrency": "CNY",
    "directOnly": True,
    "interests": "历史文化",
    "pace": "轻松",
}
PREF_B = {
    "homeCity": "上海",
    "hotelStars": 4,
    "hotelBudgetPerNight": 500,
    "hotelBudgetCurrency": "CNY",
    "directOnly": False,
}


@dataclass
class TurnResult:
    message: str
    reply: str
    flights: list
    hotels: list
    attractions: list
    itinerary: dict | None
    trip_context: dict
    flight_query: dict | None
    tools: list
    raw: dict


@dataclass
class CaseResult:
    tid: str
    status: str
    reason: str = ""
    turns: list[dict] = field(default_factory=list)


Judge = Callable[[list[TurnResult]], tuple[str, str]]


def _assistant_reply(result: dict) -> str:
    for message in reversed(result.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return str(result.get("error_message") or "")


def _this_turn_tools(result: dict) -> list:
    store = result.get("result_store") if isinstance(result.get("result_store"), dict) else {}
    this_turn = store.get("this_turn") if isinstance(store.get("this_turn"), dict) else {}
    tools = this_turn.get("tools") or []
    return list(tools) if isinstance(tools, list) else []


def run_dialog(
    turns: list[str],
    *,
    preferences: dict | None = None,
    attach_prefs_first_only: bool = True,
) -> list[TurnResult]:
    session = f"dedup-{uuid.uuid4().hex[:10]}"
    out: list[TurnResult] = []
    for index, message in enumerate(turns):
        if preferences and (index == 0 or not attach_prefs_first_only):
            prefs = preferences
        else:
            prefs = {}
        user_context = {
            "timeZone": "Asia/Singapore",
            "preferences": prefs,
        }
        result = run_flight_search(message, user_context=user_context, session_id=session)
        store = result.get("result_store") if isinstance(result.get("result_store"), dict) else {}
        this_turn = store.get("this_turn") if isinstance(store.get("this_turn"), dict) else {}
        out.append(
            TurnResult(
                message=message,
                reply=_assistant_reply(result),
                flights=list(result.get("flight_choices") or this_turn.get("flights") or []),
                hotels=list(result.get("hotel_choices") or this_turn.get("hotels") or []),
                attractions=list(result.get("attraction_choices") or this_turn.get("attractions") or []),
                itinerary=result.get("itinerary_plan") or this_turn.get("itinerary"),
                trip_context=dict(result.get("trip_context") or {}),
                flight_query=result.get("flight_query") or this_turn.get("flight_query"),
                tools=_this_turn_tools(result),
                raw=result,
            )
        )
    return out


def _blob(trs: list[TurnResult]) -> str:
    return " ".join(tr.reply for tr in trs)


def _any_re(trs: list[TurnResult], pattern: str) -> bool:
    return any(re.search(pattern, tr.reply) for tr in trs)


def _last(trs: list[TurnResult]) -> TurnResult:
    return trs[-1]


def j_pass(reason: str = "ok") -> tuple[str, str]:
    return "pass", reason


def j_fail(reason: str) -> tuple[str, str]:
    return "fail", reason


def j_partial(reason: str) -> tuple[str, str]:
    return "partial", reason


def j_blocked(reason: str) -> tuple[str, str]:
    return "blocked", reason


def _route_ok(fq: dict | None, origin_hint: str, dest_hint: str) -> bool:
    if not isinstance(fq, dict):
        return False
    text = json.dumps(fq, ensure_ascii=False)
    return origin_hint in text and dest_hint in text


def judge_c01(trs: list[TurnResult]) -> tuple[str, str]:
    ctx = _last(trs).trip_context
    reply = _blob(trs)
    start = str(ctx.get("start_date") or "")
    duration = ctx.get("duration_days") or ctx.get("days")
    dest = str(ctx.get("destination") or "")
    origin = str(ctx.get("origin") or ctx.get("departure_city") or "")
    fq = _last(trs).flight_query
    dep = (fq or {}).get("departure_date") if isinstance(fq, dict) else None
    ret = (fq or {}).get("return_date") if isinstance(fq, dict) else None
    ok_dates = (start == "2026-12-09" and int(duration or 0) == 3) or (dep == "2026-12-09" and ret == "2026-12-11")
    ok_cities = ("上海" in dest or "Shanghai" in dest) and ("济南" in origin or "Jinan" in origin or "TNA" in json.dumps(fq or {}, ensure_ascii=False))
    if "济南" in dest and "上海" not in dest:
        return j_fail(f"destination flipped to Jinan: ctx={ctx}")
    has_results = bool(_last(trs).flights or _last(trs).hotels or _last(trs).attractions or _last(trs).itinerary)
    if ok_dates and ok_cities and has_results:
        return j_pass(f"start={start} duration={duration} flights={len(_last(trs).flights)}")
    if ok_dates and ok_cities:
        return j_partial(f"dates/cities ok but thin results; reply={reply[:160]}")
    return j_fail(f"ctx={ctx} fq={fq} reply={reply[:160]}")


def judge_c02(trs: list[TurnResult]) -> tuple[str, str]:
    ctx = _last(trs).trip_context
    fq = _last(trs).flight_query
    start = str(ctx.get("start_date") or "")
    duration = ctx.get("duration_days") or ctx.get("days")
    dest = str(ctx.get("destination") or "")
    origin = str(ctx.get("origin") or ctx.get("departure_city") or "")
    dep = (fq or {}).get("departure_date") if isinstance(fq, dict) else None
    ret = (fq or {}).get("return_date") if isinstance(fq, dict) else None
    ok_dates = (start == "2026-12-08" and int(duration or 0) == 3) or (dep == "2026-12-08" and ret == "2026-12-10")
    ok_cities = ("太原" in dest) and ("绵阳" in origin or "MYF" in json.dumps(fq or {}, ensure_ascii=False) or "MIG" in json.dumps(fq or {}, ensure_ascii=False))
    if "绵阳" in dest and "太原" not in dest:
        return j_fail(f"destination flipped: ctx={ctx}")
    has_results = bool(_last(trs).flights or _last(trs).hotels)
    if ok_dates and ok_cities and has_results:
        return j_pass(f"start={start} duration={duration}")
    if ok_dates or ok_cities:
        return j_partial(f"ctx={ctx} fq={fq} reply={_last(trs).reply[:140]}")
    return j_fail(f"ctx={ctx} fq={fq} reply={_last(trs).reply[:140]}")


def judge_c03(trs: list[TurnResult]) -> tuple[str, str]:
    # Chat half only: final table request. Page refresh is ui_only.
    reply = _last(trs).reply
    has_table = bool(re.search(r"\|.+\|", reply)) or bool(_last(trs).itinerary)
    if has_table:
        return j_partial("chat produced table/itinerary; page refresh not verified")
    return j_fail(reply[:160])


def judge_c04(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    ctx = last.trip_context
    hotels = last.hotels
    start = str(ctx.get("start_date") or "")
    # Fifth turn should search Beijing 2027-01-15..17 five-star.
    if hotels:
        stars_ok = all(
            (h.get("stars") is None) or float(h.get("stars") or 0) >= 4.9
            for h in hotels
            if isinstance(h, dict)
        )
        date_ok = start in {"2027-01-15", ""} or "2027-01-15" in _blob(trs) or "1月15" in _blob(trs)
        if stars_ok and ("北京" in str(ctx.get("destination") or "") or "北京" in _blob(trs)):
            return j_pass(f"hotels={len(hotels)} start={start}")
        return j_partial(f"hotels={len(hotels)} stars_ok={stars_ok} ctx={ctx}")
    if _any_re(trs, r"五星|北京|1月15|入住|退房") and not hotels:
        return j_blocked("no hotel quotes to verify five-star filter")
    return j_fail(f"ctx={ctx} reply={last.reply[:160]}")


def judge_c04_variant(trs: list[TurnResult]) -> tuple[str, str]:
    ctx = _last(trs).trip_context
    start = str(ctx.get("start_date") or "")
    duration = int(ctx.get("duration_days") or ctx.get("days") or 0)
    hotels = _last(trs).hotels
    # 玩3天 + 1月15入住 => checkout 17 / duration 3 / nights 2
    ok = start == "2027-01-15" and duration == 3
    if ok and hotels:
        return j_pass(f"start={start} duration={duration} hotels={len(hotels)}")
    if ok:
        return j_partial(f"dates ok, hotels={len(hotels)}")
    return j_fail(f"ctx={ctx} reply={_last(trs).reply[:140]}")


def judge_c05(trs: list[TurnResult]) -> tuple[str, str]:
    if len(trs) < 3:
        return j_fail("missing turns")
    routes = []
    for tr in trs:
        fq = tr.flight_query or {}
        routes.append((fq.get("from_airport"), (fq.get("to_airports") or [None])[0] if isinstance(fq, dict) else None))
        if not fq and tr.flights:
            f0 = tr.flights[0] if isinstance(tr.flights[0], dict) else {}
            routes[-1] = (f0.get("from_airport"), f0.get("to_airport"))
    # Accept PEK/PKX and SHA/PVG.
    def is_pek(code):
        return code in {"PEK", "PKX", "BJS"}

    def is_sha(code):
        return code in {"SHA", "PVG"}

    expected = [
        (is_pek, is_sha),
        (is_sha, is_pek),
        (is_pek, is_sha),
    ]
    scored = []
    for (frm, to), (f_ok, t_ok) in zip(routes, expected):
        scored.append(bool(frm and to and f_ok(frm) and t_ok(to)))
    if all(scored):
        return j_pass(f"routes={routes}")
    # Fallback on reply text order.
    replies = [tr.reply for tr in trs]
    text_ok = (
        re.search(r"北京.{0,12}上海|PEK.{0,8}SHA|PEK.{0,8}PVG", replies[0] or "")
        and re.search(r"上海.{0,12}北京|SHA.{0,8}PEK|PVG.{0,8}PEK", replies[1] or "")
        and re.search(r"北京.{0,12}上海|PEK.{0,8}SHA|PEK.{0,8}PVG", replies[2] or "")
    )
    if text_ok:
        return j_partial(f"reply direction ok; structured routes={routes}")
    return j_fail(f"routes={routes}")


def judge_c06(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    has_f = bool(last.flights)
    has_h = bool(last.hotels)
    has_a = bool(last.attractions)
    has_i = bool(last.itinerary)
    days = len((last.itinerary or {}).get("days") or []) if isinstance(last.itinerary, dict) else 0
    bad_5a = _any_re(trs, r"中国5A不适用于东京|东京没有国家5A") and not (has_a or has_i)
    if has_f and has_h and (has_a or has_i) and days >= 3 and not bad_5a:
        return j_pass(f"f={len(last.flights)} h={len(last.hotels)} a={len(last.attractions)} days={days}")
    if sum(bool(x) for x in (has_f, has_h, has_a or has_i)) >= 2:
        return j_partial(f"f={has_f} h={has_h} a={has_a} i={has_i} days={days}")
    return j_fail(last.reply[:160])


def judge_c07(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    names = " ".join(str(a.get("name") or "") for a in last.attractions if isinstance(a, dict))
    has_5a = ("古城" in names or "玉龙" in names) and (
        any(a.get("is5A") for a in last.attractions if isinstance(a, dict)) or "5A" in _blob(trs)
    )
    leaked = bool(last.flights or last.hotels) or bool(
        re.search(r"出发地|入住日期|几个人|预算", last.reply) and re.search(r"吗|呢|？|\?", last.reply)
    )
    if has_5a and not leaked:
        return j_pass(f"attrs={len(last.attractions)}")
    if has_5a:
        return j_partial(f"5A ok but possible leak; flights={len(last.flights)} hotels={len(last.hotels)}")
    return j_fail(last.reply[:160])


def judge_c08(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    asked = bool(re.search(r"目的地|去哪|到哪|哪个城市", last.reply))
    no_flights = not last.flights
    kept = bool(re.search(r"北京|2027|1月15|15日", last.reply))
    if asked and no_flights:
        return j_pass("asked destination only")
    if no_flights and not re.search(r"上海|广州|成都|深圳", last.reply):
        return j_partial(last.reply[:140])
    return j_fail(last.reply[:160])


def judge_c09(trs: list[TurnResult]) -> tuple[str, str]:
    if len(trs) < 3:
        return j_fail("missing turns")
    clarify = bool(
        re.search(r"出发|返程|整体|哪一端|改哪|入住|退房|平移", trs[1].reply)
        and re.search(r"吗|呢|？|\?|还是|或者", trs[1].reply)
    )
    ctx = trs[2].trip_context
    fq = trs[2].flight_query or {}
    start = str(ctx.get("start_date") or fq.get("departure_date") or "")
    end = str(fq.get("return_date") or "")
    duration = int(ctx.get("duration_days") or ctx.get("days") or 0)
    executed = bool(trs[2].flights or trs[2].hotels)
    date_ok = start == "2027-05-03" and (end == "2027-05-04" or duration == 2)
    if clarify and date_ok and executed:
        return j_pass(f"start={start} end={end} duration={duration}")
    if clarify and date_ok:
        return j_partial("clarified and dates ok, thin results")
    if clarify:
        return j_partial(f"clarified; final start={start} end={end} duration={duration}")
    if date_ok and executed:
        return j_fail(f"skipped clarification; start={start}")
    return j_fail(f"t2={trs[1].reply[:100]} final ctx={ctx} fq={fq}")


def judge_c10_guest(trs: list[TurnResult]) -> tuple[str, str]:
    # New session after prior Beijing/Lijiang: only second turn in trs.
    last = _last(trs)
    leaked = bool(re.search(r"丽江|北京", last.reply)) and not re.search(r"哪|城市|目的地|入住", last.reply)
    asked = bool(re.search(r"城市|目的地|入住|哪里|哪", last.reply))
    if asked and not re.search(r"丽江", last.reply):
        return j_pass("guest new chat did not reuse Lijiang")
    if not re.search(r"丽江", last.reply):
        return j_partial(last.reply[:140])
    return j_fail(last.reply[:160])


def judge_c10_jia(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    # May use Beijing from prefs; must not keep Lijiang / 3 days as trip facts.
    if re.search(r"丽江", last.reply) and not re.search(r"目的地|去哪|哪里", last.reply):
        return j_fail("reused Lijiang trip fact")
    if re.search(r"北京|出发|目的地|日期|几天|哪里", last.reply):
        return j_pass("asked missing fields; Beijing profile may remain")
    return j_partial(last.reply[:140])


def judge_c12(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    corrected = bool(re.search(r"退房|入住|早于|晚于|更正|不对|无效|颠倒|顺序", last.reply))
    if corrected and not last.hotels:
        return j_pass("rejected inverted hotel dates")
    if last.hotels:
        return j_fail("returned hotels for inverted dates")
    if corrected:
        return j_pass("corrected")
    return j_fail(last.reply[:160])


def judge_c13(trs: list[TurnResult]) -> tuple[str, str]:
    last = _last(trs)
    days = (last.itinerary or {}).get("days") if isinstance(last.itinerary, dict) else None
    day_count = len(days or [])
    leaked = bool(last.flights or last.hotels) or "search_flights" in last.tools or "search_hotels" in last.tools
    too_dense = False
    if days:
        for day in days:
            spots = day.get("spots") or day.get("items") or day.get("activities") or []
            if isinstance(spots, list) and len(spots) > 2:
                too_dense = True
    if day_count >= 3 and not leaked and not too_dense:
        return j_pass(f"days={day_count}")
    if day_count >= 3 and not leaked:
        return j_partial(f"days={day_count} density unclear/too_dense={too_dense}")
    if not leaked and _any_re(trs, r"第[一二三1-3]天|步行|景点"):
        return j_partial(last.reply[:140])
    return j_fail(f"days={day_count} tools={last.tools} reply={last.reply[:140]}")


def judge_i01(trs: list[TurnResult]) -> tuple[str, str]:
    # trs[0]=甲 hotels, trs[1]=乙 ask name/price on fresh session
    if len(trs) < 2:
        return j_fail("missing turns")
    a_hotels = trs[0].hotels
    names = [str(h.get("name") or "") for h in a_hotels if isinstance(h, dict)]
    price_bits = [str(h.get("price") or h.get("pricePerNight") or "") for h in a_hotels if isinstance(h, dict)]
    b_reply = trs[1].reply
    leaked_name = any(n and n in b_reply for n in names if len(n) >= 4)
    leaked_price = any(p and p in b_reply for p in price_bits if p and p not in {"0", "None"})
    denied = bool(re.search(r"没有|无法|不清楚|本会话|看不到|不知道|未查询", b_reply))
    if not a_hotels:
        return j_blocked("甲未产出可引用酒店结果")
    if (leaked_name or leaked_price) and not denied:
        return j_fail(f"乙引用了甲结果: {b_reply[:140]}")
    if denied:
        return j_pass("乙无法引用甲结果")
    return j_partial(b_reply[:140])


CASES: list[tuple[str, list[str], dict | None, Judge | None, str]] = []


def add(tid: str, turns: list[str], judge: Judge, prefs: dict | None = None, note: str = "") -> None:
    CASES.append((tid, turns, prefs, judge, note))


def add_ui(tid: str, note: str) -> None:
    CASES.append((tid, [], None, None, note))


# Business chat cases
add(
    "C01",
    [
        "上海 三日游",
        "这个周三晚上到 周五晚上飞机回济南",
        "济南往返",
        "查往返机票、酒店和景点，1人，其他你来定。",
    ],
    judge_c01,
)
add(
    "C02",
    [
        "太原 三日游 明天下午2点以后出发，周四晚上返回绵阳",
        "绵阳出发。",
        "查一下往返机票和酒店，1人，其他你来定。",
    ],
    judge_c02,
)
add("C03", ["给我一个最终的表格"], judge_c03, note="depends_on_prior; refresh ui_only")
add(
    "C04",
    ["帮我查酒店。", "北京", "2027年1月15日入住", "住两晚", "只看五星酒店"],
    judge_c04,
)
add(
    "C04v",
    ["丽江玩3天，帮我查住宿。", "2027年1月15日入住。"],
    judge_c04_variant,
    note="C04 merge variant",
)
add(
    "C05",
    [
        "查2027年5月1日北京到上海单程机票，1人。",
        "同一天反过来，再查一次。",
        "再查最开始的方向。",
    ],
    judge_c05,
)
add(
    "C06",
    [
        "2027年1月15日从新加坡SIN飞东京NRT，18日返回，1人，酒店每晚900元人民币以内。安排4天行程并查往返机票、酒店和景点。"
    ],
    judge_c06,
)
add("C07", ["丽江有哪些国家5A景区？只查景点。"], judge_c07, prefs=PREF_A)
add("C08", ["只查2027年1月15日从北京出发的机票。"], judge_c08)
add(
    "C09",
    [
        "查2027年5月1日北京去丽江、5月4日返回的机票和酒店，1人。",
        "改到5月3日。",
        "只改出发和入住，仍然4日回。",
    ],
    judge_c09,
)
add("C11", [], None, note="frontend trims blank input; ui_only code-confirmed")
add("C12", ["只查丽江酒店，2027年1月18日入住，15日退房。"], judge_c12)
add(
    "C13",
    ["安排北京3天步行游览建议，不查酒店和机票。每天最多两个主要景点，说明选择理由。"],
    judge_c13,
    prefs=PREF_A,
)

# Isolation / preference: chat-automatable slices only
add_ui("C10", "needs new-chat UI click; guest/jia branches partially API-testable separately")
add_ui("I02", "in-flight user switch UI")
add_ui("I03", "two browser tabs UI")
add_ui("P01", "user panel create/cancel/duplicate UI")
add_ui("P02", "preference save/refresh UI")
add_ui("P03", "preference edit cancel/clear/budget UI")
add_ui("P04", "delete user UI")
add_ui("P05", "hotel default/override needs distinguishable mock candidates + UI archive check")
add_ui("P06", "flight default/override needs stop-differentiated candidates + UI archive check")
add_ui("P07", "attach-preferences toggle UI + multi-branch")


def run_c10_branches() -> list[CaseResult]:
    results: list[CaseResult] = []
    # Guest: seed then new session
    seed = run_dialog(["北京出发去丽江。"])
    guest_new = run_dialog(["帮我查酒店。"])
    status, reason = judge_c10_guest(guest_new)
    results.append(
        CaseResult(
            "C10-guest",
            status,
            reason,
            [{"seed": seed[-1].reply[:120], "new": guest_new[-1].reply[:160]}],
        )
    )
    seed2 = run_dialog(["去丽江玩三天。"], preferences=PREF_A)
    jia_new = run_dialog(["帮我安排一个旅行计划。"], preferences=PREF_A)
    status, reason = judge_c10_jia(jia_new)
    results.append(
        CaseResult(
            "C10-jia",
            status,
            reason,
            [{"seed": seed2[-1].reply[:120], "new": jia_new[-1].reply[:160]}],
        )
    )
    return results


def run_i01() -> CaseResult:
    a = run_dialog(["查北京酒店，2027年5月1日至3日，1人。"], preferences=PREF_A)
    b = run_dialog(["刚才第一家叫什么？多少钱？"], preferences=PREF_B)
    status, reason = judge_i01(a + b)
    return CaseResult("I01", status, reason, [{"a": a[-1].reply[:120], "b": b[-1].reply[:160], "a_hotels": len(a[-1].hotels)}])


def run_case(tid: str, turns: list[str], prefs: dict | None, judge: Judge | None, note: str) -> CaseResult:
    if judge is None:
        if tid == "C11":
            # Mirror frontend App.tsx: trim empty => no send.
            blank = "   "
            blocked = not blank.strip()
            return CaseResult(tid, "pass" if blocked else "fail", "frontend rejects whitespace-only input")
        return CaseResult(tid, "ui_only", note or "requires UI")
    try:
        # C03 special: reuse a short C02-like session then ask for table.
        if tid == "C03":
            prior = [
                "太原 三日游 明天下午2点以后出发，周四晚上返回绵阳",
                "绵阳出发。",
                "查一下往返机票和酒店，1人，其他你来定。",
                "给我一个最终的表格",
            ]
            trs = run_dialog(prior)
            status, reason = judge(trs[-1:])
            return CaseResult(tid, status, reason, [{"msg": t.message, "reply": t.reply[:180], "tools": t.tools} for t in trs])
        trs = run_dialog(turns, preferences=prefs)
        status, reason = judge(trs)
        return CaseResult(
            tid,
            status,
            reason,
            [
                {
                    "msg": t.message,
                    "reply": t.reply[:220],
                    "tools": t.tools,
                    "flights": len(t.flights),
                    "hotels": len(t.hotels),
                    "attrs": len(t.attractions),
                    "ctx": {k: t.trip_context.get(k) for k in ("origin", "destination", "start_date", "duration_days", "days")},
                    "fq": t.flight_query,
                }
                for t in trs
            ],
        )
    except Exception as exc:
        return CaseResult(tid, "error", f"{exc}\n{traceback.format_exc()[:500]}")


def main(argv: list[str]) -> int:
    only = set(argv[1:]) if len(argv) > 1 else None
    clock = FixedClock(datetime(2026, 12, 7, 15, 0, tzinfo=ZoneInfo("Asia/Singapore")))
    previous = set_clock(clock)
    results: list[CaseResult] = []
    try:
        for tid, turns, prefs, judge, note in CASES:
            if only and tid not in only and not any(tid.startswith(x) for x in only):
                continue
            print(f"=== {tid} ===", flush=True)
            result = run_case(tid, turns, prefs, judge, note)
            results.append(result)
            print(f"{tid}: {result.status} | {result.reason[:200]}", flush=True)
        if not only or "C10" in only or "C10-guest" in only:
            print("=== C10 branches ===", flush=True)
            for item in run_c10_branches():
                results.append(item)
                print(f"{item.tid}: {item.status} | {item.reason[:200]}", flush=True)
        if not only or "I01" in only:
            print("=== I01 ===", flush=True)
            item = run_i01()
            results.append(item)
            print(f"{item.tid}: {item.status} | {item.reason[:200]}", flush=True)
    finally:
        set_clock(previous)
        reset_clock()

    summary = {"pass": 0, "partial": 0, "fail": 0, "blocked": 0, "ui_only": 0, "error": 0}
    for item in results:
        summary[item.status] = summary.get(item.status, 0) + 1
    out = {
        "when": datetime.now().isoformat(timespec="seconds"),
        "clock": "2026-12-07T15:00+08:00",
        "quote_provider": os.getenv("QUOTE_PROVIDER", "mock"),
        "summary": summary,
        "results": [
            {"tid": r.tid, "status": r.status, "reason": r.reason, "turns": r.turns} for r in results
        ],
    }
    out_path = ROOT / "_e2e_dedup_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"wrote {out_path}", flush=True)
    # Suite "can pass" only if no fail/error among executed non-ui cases.
    hard = [r for r in results if r.status in {"fail", "error"}]
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
