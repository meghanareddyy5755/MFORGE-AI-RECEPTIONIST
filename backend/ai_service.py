"""AI Receptionist engine routing via OmniRoute (OpenAI-compatible) with Gemini SDK fallback."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import openai
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import OpenAI
from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.scheduler import (
    book_appointment as scheduler_book_appointment,
    cancel_appointment as scheduler_cancel_appointment,
    get_available_slots as scheduler_get_available_slots,
    list_customer_appointments as scheduler_list_customer_appointments,
    now_in_ist,
    reschedule_appointment as scheduler_reschedule_appointment,
)
from backend.schemas import ChatMessage, ReceptionistAIResponse, normalize_indian_phone

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_OMNIROUTE_BASE_URL = "http://localhost:20128/v1"
DEFAULT_OMNIROUTE_MODEL = "receptionist-chain"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_API_ATTEMPTS = 3  # 1 initial attempt + 2 retries
BASE_BACKOFF_SECONDS = 0.5
MAX_TOOL_ITERATIONS = 8
OMNIROUTE_TIMEOUT_SECONDS = 4.5
GEMINI_TIMEOUT_SECONDS = 4.5

_OPENAI_CLIENT_CACHE: dict[tuple[str, str], tuple[OpenAI, Any]] = {}

SIMPLE_GREETINGS = frozenset({
    "hi",
    "hello",
    "hey",
    "namaste",
    "hii",
    "helo",
    "good morning",
    "good afternoon",
    "good evening",
})
GREETING_BLOCK_INTENT_WORDS = frozenset({
    "book",
    "booking",
    "slot",
    "slots",
    "service",
    "services",
    "reschedule",
    "cancel",
    "appointment",
    "appointments",
    "price",
    "prices",
    "fee",
    "fees",
    "cost",
})
SLOT_FAST_PATH_BLOCK_RE = re.compile(
    r"\b(book|booking|confirm|confirmed|reserve|reschedule|cancel|cancellation|"
    r"change|move|shift|price|prices|cost|fee|fees|charge|charges|how much|"
    r"doctor|staff|address|location|where|pain|urgent|angry|complaint|refund|"
    r"my name|i am|i'm|im)\b"
)
SLOT_KEYWORD_RE = re.compile(r"\b(slots?|availability|available|timings?|openings?|open)\b")
ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


class AIConfigurationError(RuntimeError):
    """Raised when neither OMNIROUTE_API_KEY nor GEMINI_API_KEY is configured."""


class AIServiceError(RuntimeError):
    """Raised when the AI provider request fails."""


class ReceptionistTurnResult(ReceptionistAIResponse):
    """Structured AI response augmented with any confirmed/updated/cancelled booking info."""

    confirmation_id: Optional[int] = None
    rescheduled_record: Optional[dict[str, Any]] = None
    cancelled_record: Optional[dict[str, Any]] = None
    execution_path: str = "ai"


def _format_12h_slot(hhmm: str) -> str:
    """Convert 'HH:MM' to crisp 12-hour format like '11:00 AM' or '2:30 PM'."""
    try:
        from datetime import datetime as _dt

        return _dt.strptime(hhmm.strip(), "%H:%M").strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return hhmm


def _detect_slot_availability_date(message: str) -> Optional[str]:
    """Return YYYY-MM-DD if message is a pure slot-availability check for today/tomorrow/date."""
    text = (message or "").strip()
    if not text:
        return None
    if normalize_indian_phone(text) is not None:
        return None

    msg_lower = " ".join(text.lower().split())
    if SLOT_FAST_PATH_BLOCK_RE.search(msg_lower):
        return None
    if not SLOT_KEYWORD_RE.search(msg_lower):
        return None

    date_match = ISO_DATE_RE.search(msg_lower)
    if date_match:
        candidate = date_match.group(1)
        try:
            from datetime import datetime as _dt

            _dt.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    ist_now = now_in_ist()
    if re.search(r"\bday after tomorrow\b", msg_lower):
        return (ist_now + timedelta(days=2)).strftime("%Y-%m-%d")
    if re.search(r"\btomorrow\b", msg_lower):
        return (ist_now + timedelta(days=1)).strftime("%Y-%m-%d")
    if re.search(r"\btoday\b", msg_lower):
        return ist_now.strftime("%Y-%m-%d")
    return None


def _run_slot_availability_fast_path(
    *,
    business: dict[str, Any],
    target_date: str,
    db: Optional[Session],
) -> ReceptionistTurnResult:
    """Query SQLite slots directly and return an instant 1-2 sentence availability reply."""
    from datetime import datetime as _dt

    ist_now = now_in_ist()
    business_id = business["id"]
    business_name = business.get("name", business_id)

    def _query(session: Session) -> tuple[list[str], Optional[tuple[str, list[str]]]]:
        slots = scheduler_get_available_slots(business_id, target_date, db=session, now_ist=ist_now)
        if slots:
            return slots, None
        base_dt = _dt.strptime(target_date, "%Y-%m-%d").date()
        for offset in range(1, 8):
            next_str = (base_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
            next_slots = scheduler_get_available_slots(business_id, next_str, db=session, now_ist=ist_now)
            if next_slots:
                return [], (next_str, next_slots)
        return [], None

    if db is not None:
        slots, next_open = _query(db)
    else:
        with SessionLocal() as local_db:
            slots, next_open = _query(local_db)

    if slots:
        shown = ", ".join(_format_12h_slot(s) for s in slots[:6])
        more = f" (+{len(slots) - 6} more)" if len(slots) > 6 else ""
        reply_text = (
            f"Open slots at {business_name} on {target_date} IST: {shown}{more}. "
            "Share your service, name, and 10-digit mobile number to book."
        )
    elif next_open is not None:
        next_date, next_slots = next_open
        shown = ", ".join(_format_12h_slot(s) for s in next_slots[:5])
        reply_text = (
            f"No slots are available on {target_date} at {business_name}. "
            f"Next open date is {next_date} IST with slots at {shown}."
        )
    else:
        reply_text = (
            f"No slots are available on {target_date} or the next 7 days at {business_name}."
        )

    return ReceptionistTurnResult(
        reply_text=reply_text,
        customer_name=None,
        customer_phone=None,
        service_requested=None,
        lead_status="Inquiry",
        save_lead=False,
        lead_summary=None,
        execution_path="slot_fast_path",
    )


def _format_tool_turn_response(
    *,
    business: dict[str, Any],
    message: str,
    tool_state: dict[str, Any],
    executed_tools: list[tuple[str, dict[str, Any]]],
) -> ReceptionistAIResponse:
    """Build a concise structured response directly from tool execution results (single pass)."""
    business_name = business.get("name", business.get("id", "our clinic"))
    phone_in_msg = normalize_indian_phone(message)
    tool_map = {name: out for name, out in executed_tools}

    # 1. Book appointment result
    if "book_appointment" in tool_map:
        out = tool_map["book_appointment"]
        if out.get("success"):
            slot_12h = _format_12h_slot(out["time_slot"])
            return ReceptionistAIResponse(
                reply_text=(
                    f"Confirmed! Your {out['service']} at {business_name} is booked for "
                    f"{out['appointment_date']} at {slot_12h} IST (ID #{out['appointment_id']})."
                ),
                customer_name=out.get("customer_name"),
                customer_phone=out.get("customer_phone") or phone_in_msg,
                service_requested=out.get("service"),
                lead_status="Booked",
                save_lead=True,
                lead_summary=out.get("summary"),
            )
        alts = out.get("available_slots") or []
        alt_hint = (
            f" Open slots then: {', '.join(_format_12h_slot(s) for s in alts[:4])}."
            if alts
            else ""
        )
        return ReceptionistAIResponse(
            reply_text=f"{out.get('error', 'That slot is unavailable.')}{alt_hint}".strip(),
            customer_phone=phone_in_msg,
            lead_status="Ready to Book" if phone_in_msg else "Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=out.get("error"),
        )

    # 2. Reschedule appointment result
    if "reschedule_appointment" in tool_map:
        out = tool_map["reschedule_appointment"]
        if out.get("success"):
            slot_12h = _format_12h_slot(out["time_slot"])
            return ReceptionistAIResponse(
                reply_text=(
                    f"Rescheduled! Appointment #{out['appointment_id']} for {out['service']} "
                    f"is now on {out['appointment_date']} at {slot_12h} IST."
                ),
                customer_name=out.get("customer_name"),
                customer_phone=out.get("customer_phone") or phone_in_msg,
                service_requested=out.get("service"),
                lead_status="Booked",
                save_lead=True,
                lead_summary=out.get("summary"),
            )
        alts = out.get("available_slots") or []
        alt_hint = (
            f" Open slots then: {', '.join(_format_12h_slot(s) for s in alts[:4])}."
            if alts
            else ""
        )
        return ReceptionistAIResponse(
            reply_text=f"{out.get('error', 'Could not reschedule.')}{alt_hint}".strip(),
            customer_phone=phone_in_msg,
            lead_status="Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=out.get("error"),
        )

    # 3. Cancel appointment result
    if "cancel_appointment" in tool_map:
        out = tool_map["cancel_appointment"]
        if out.get("success"):
            slot_12h = _format_12h_slot(out["time_slot"])
            return ReceptionistAIResponse(
                reply_text=(
                    f"Cancelled your {out['service']} appointment (#{out['appointment_id']}) on "
                    f"{out['appointment_date']} at {slot_12h} IST. Message us anytime to rebook."
                ),
                customer_name=out.get("customer_name"),
                customer_phone=out.get("customer_phone") or phone_in_msg,
                service_requested=out.get("service"),
                lead_status="Inquiry",
                save_lead=True,
                lead_summary=out.get("summary"),
            )
        return ReceptionistAIResponse(
            reply_text=out.get("error", "No active appointment found for that phone number."),
            customer_phone=phone_in_msg,
            lead_status="Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=out.get("error"),
        )

    # 4. Availability check result
    if "get_available_slots" in tool_map:
        out = tool_map["get_available_slots"]
        if out.get("error"):
            return ReceptionistAIResponse(
                reply_text=out["error"],
                customer_phone=phone_in_msg,
                lead_status="Inquiry",
                save_lead=bool(phone_in_msg),
            )
        slots = out.get("available_slots") or []
        date_str = out.get("date_str", "that date")
        if slots:
            shown = ", ".join(_format_12h_slot(s) for s in slots[:6])
            more = f" (+{len(slots) - 6} more)" if len(slots) > 6 else ""
            reply_text = (
                f"Open slots on {date_str} at {business_name}: {shown}{more}. "
                "Share your service, name, and 10-digit mobile number to book."
            )
        else:
            reply_text = (
                f"No slots remain on {date_str} at {business_name}. "
                "Would you like to check another date?"
            )
        return ReceptionistAIResponse(
            reply_text=reply_text,
            customer_phone=phone_in_msg,
            lead_status="Ready to Book" if phone_in_msg else "Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=f"Checked slots for {date_str}.",
        )

    # 5. Customer upcoming appointments lookup
    if "get_customer_appointments" in tool_map:
        out = tool_map["get_customer_appointments"]
        appts = out.get("appointments") or []
        if appts:
            first = appts[0]
            slot_12h = _format_12h_slot(first["time_slot"])
            reply_text = (
                f"Found {len(appts)} upcoming appointment(s): #{first['appointment_id']} "
                f"{first['service']} on {first['appointment_date']} at {slot_12h} IST."
            )
        else:
            reply_text = f"No upcoming confirmed appointments found at {business_name}."
        return ReceptionistAIResponse(
            reply_text=reply_text,
            customer_phone=normalize_indian_phone(out.get("customer_phone")) or phone_in_msg,
            lead_status="Inquiry",
            save_lead=bool(out.get("customer_phone") or phone_in_msg),
        )

    return ReceptionistAIResponse(
        reply_text="Done! How else can I assist you today?",
        customer_phone=phone_in_msg,
        lead_status="Inquiry",
        save_lead=bool(phone_in_msg),
    )


def _is_simple_greeting(message: str) -> bool:
    """Return True if message is purely a short greeting without booking/service intent."""
    cleaned = " ".join(re.sub(r"[^\w\s]", " ", (message or "").lower()).split())
    if cleaned not in SIMPLE_GREETINGS:
        return False
    return not bool(set(cleaned.split()) & GREETING_BLOCK_INTENT_WORDS)


def _get_openai_client(base_url: str, api_key: str) -> OpenAI:
    """Return a singleton pooled OpenAI client cached by (base_url, api_key)."""
    cache_key = (base_url, api_key)
    cached = _OPENAI_CLIENT_CACHE.get(cache_key)
    if cached is not None and cached[1] is OpenAI:
        return cached[0]

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=OMNIROUTE_TIMEOUT_SECONDS,
        max_retries=0,
    )
    _OPENAI_CLIENT_CACHE[cache_key] = (client, OpenAI)
    return client


def _build_local_fallback_reply(
    *,
    business: dict[str, Any],
    message: str,
    db: Optional[Session],
    tool_state: dict[str, Any],
) -> ReceptionistAIResponse:
    """Build a crisp local schedule/FAQ fallback response grounded strictly in business JSON."""
    name = business.get("name", "our clinic")
    phone_in_msg = normalize_indian_phone(message)
    services = business.get("services", [])
    working_hours = business.get("working_hours", {})
    open_t = working_hours.get("open", "09:30")
    close_t = working_hours.get("close", "20:00")

    booked_record = tool_state.get("booked_record")
    if booked_record and booked_record.get("success"):
        return ReceptionistAIResponse(
            reply_text=(
                f"Your {booked_record['service']} is confirmed on {booked_record['appointment_date']} "
                f"at {booked_record['time_slot']} IST (ID #{booked_record['appointment_id']})."
            ),
            customer_name=booked_record.get("customer_name"),
            customer_phone=booked_record.get("customer_phone") or phone_in_msg,
            service_requested=booked_record.get("service"),
            lead_status="Booked",
            save_lead=True,
            lead_summary=booked_record.get("summary"),
        )

    rescheduled_record = tool_state.get("rescheduled_record")
    if rescheduled_record and rescheduled_record.get("success"):
        return ReceptionistAIResponse(
            reply_text=(
                f"Your appointment #{rescheduled_record['appointment_id']} is rescheduled to "
                f"{rescheduled_record['appointment_date']} at {rescheduled_record['time_slot']} IST."
            ),
            customer_name=rescheduled_record.get("customer_name"),
            customer_phone=rescheduled_record.get("customer_phone") or phone_in_msg,
            service_requested=rescheduled_record.get("service"),
            lead_status="Booked",
            save_lead=True,
            lead_summary=rescheduled_record.get("summary"),
        )

    cancelled_record = tool_state.get("cancelled_record")
    if cancelled_record and cancelled_record.get("success"):
        return ReceptionistAIResponse(
            reply_text=(
                f"Your appointment #{cancelled_record['appointment_id']} for "
                f"{cancelled_record['service']} has been cancelled."
            ),
            customer_name=cancelled_record.get("customer_name"),
            customer_phone=cancelled_record.get("customer_phone") or phone_in_msg,
            service_requested=cancelled_record.get("service"),
            lead_status="Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=cancelled_record.get("summary"),
        )

    msg_lower = (message or "").lower()
    matched_service: Optional[dict[str, Any]] = None
    for svc in services:
        svc_name = str(svc.get("name", ""))
        words = [w for w in re.sub(r"[^\w\s]", " ", svc_name.lower()).split() if len(w) > 3]
        if svc_name.lower() in msg_lower or any(w in msg_lower for w in words):
            matched_service = svc
            break

    if any(k in msg_lower for k in ("slot", "book", "available", "availability", "appointment", "tomorrow", "today")):
        ist_now = now_in_ist()
        target_dt = ist_now + timedelta(days=1) if "tomorrow" in msg_lower else ist_now
        target_str = target_dt.strftime("%Y-%m-%d")
        slots: list[str] = []
        if db is not None:
            slots = scheduler_get_available_slots(business["id"], target_str, db=db, now_ist=ist_now)
        else:
            with SessionLocal() as local_db:
                slots = scheduler_get_available_slots(business["id"], target_str, db=local_db, now_ist=ist_now)
        if slots:
            sample_slots = ", ".join(slots[:4])
            reply_text = (
                f"Available slots on {target_str} at {name}: {sample_slots}. "
                "Please share your name, service, and 10-digit mobile number to confirm."
            )
        else:
            reply_text = (
                f"No slots remain on {target_str} at {name} (hours {open_t}–{close_t}). "
                "Would you like me to check tomorrow or arrange a callback?"
            )
        return ReceptionistAIResponse(
            reply_text=reply_text,
            customer_phone=phone_in_msg,
            service_requested=matched_service.get("name") if matched_service else None,
            lead_status="Ready to Book" if phone_in_msg else "Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=f"Local schedule fallback for {target_str}.",
        )

    if matched_service is not None:
        return ReceptionistAIResponse(
            reply_text=(
                f"{matched_service['name']} at {name} costs ₹{matched_service['price_inr']} "
                f"({matched_service.get('duration_mins', 30)} mins). Would you like to check available slots?"
            ),
            customer_phone=phone_in_msg,
            service_requested=matched_service["name"],
            lead_status="Ready to Book" if phone_in_msg else "Inquiry",
            save_lead=bool(phone_in_msg),
            lead_summary=f"Asked about {matched_service['name']}.",
        )

    top_services = ", ".join(
        f"{svc['name']} (₹{svc['price_inr']})" for svc in services[:3]
    )
    if any(k in msg_lower for k in ("price", "cost", "fee", "service")):
        reply_text = (
            f"Popular services at {name} include {top_services}. "
            "Which service would you like to book?"
        )
    else:
        reply_text = (
            f"{name} is open {open_t}–{close_t} and offers {top_services}. "
            "Share your service, preferred time, and 10-digit mobile number to book."
        )
    return ReceptionistAIResponse(
        reply_text=reply_text,
        customer_phone=phone_in_msg,
        lead_status="Inquiry",
        save_lead=bool(phone_in_msg),
        lead_summary=f"Local FAQ fallback: {message[:100]}",
    )


def is_omniroute_configured() -> bool:
    """Return True if a non-placeholder OMNIROUTE_API_KEY is available."""
    load_dotenv(BASE_DIR / ".env")
    key = os.getenv("OMNIROUTE_API_KEY", "").strip()
    return bool(key) and key != "your_omniroute_api_key_here"


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is available."""
    load_dotenv(BASE_DIR / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "your_gemini_api_key_here"


def is_ai_configured() -> bool:
    """Return True if at least one AI provider (OmniRoute or Gemini) is configured."""
    return is_omniroute_configured() or is_gemini_configured()


def _create_genai_client(
    api_key: str,
    *,
    timeout_seconds: float = GEMINI_TIMEOUT_SECONDS,
) -> tuple[genai.Client, httpx.Client]:
    """Create a Gemini client using a non-keepalive httpx.Client to avoid WinError 10054."""
    http_client = httpx.Client(
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=10),
        timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 4.5)),
    )
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            httpx_client=http_client,
            timeout=int(timeout_seconds * 1000),
            headers={"Connection": "close"},
        ),
    )
    return client, http_client


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for socket resets (WinError 10054), connection errors, and transient 502/503s."""
    if isinstance(exc, (ConnectionError, OSError, httpx.TransportError, httpx.TimeoutException)):
        return True

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in {429, 500, 502, 503, 504}:
            return True

    msg = str(exc).lower()
    transient_markers = ("10054", "connection reset", "502", "503", "bad gateway", "service unavailable")
    return any(marker in msg for marker in transient_markers)


def _call_with_retry(
    operation: Callable[[], Any],
    *,
    max_attempts: int = MAX_API_ATTEMPTS,
    base_delay: float = BASE_BACKOFF_SECONDS,
) -> Any:
    """Execute a Gemini SDK call with exponential backoff on transient network/502/503 errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return operation()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts - 1 or not _is_retryable_exception(exc):
                raise
            time.sleep(base_delay * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Retry loop exited unexpectedly.")


def _format_business_schedule_summary(business: dict[str, Any]) -> str:
    """Format working hours, break window, slot duration, services, and staff clearly."""
    working_hours = business.get("working_hours") or {}
    slot_mins = business.get("slot_duration_minutes", 30)

    breaks: list[str] = []
    for day_name, cfg in working_hours.items():
        if isinstance(cfg, dict) and cfg.get("break_start") and cfg.get("break_end"):
            breaks.append(f"{day_name.title()}: {cfg['break_start']}–{cfg['break_end']}")
    break_window = ", ".join(breaks) if breaks else "None"

    services_summary = ", ".join(
        f"{s['name']} (₹{s['price_inr']})" for s in business.get("services", [])
    )
    staff_summary = ", ".join(
        f"{d['name']} ({d.get('specialization', '')})" for d in business.get("doctors", [])
    )

    return (
        f"- Working Hours Config: {json.dumps(working_hours, ensure_ascii=False)}\n"
        f"- Break Window: {break_window}\n"
        f"- Slot Duration: {slot_mins} minutes\n"
        f"- Services: {services_summary}\n"
        f"- Doctors / Staff: {staff_summary}"
    )


def _build_system_instruction(business: dict[str, Any]) -> str:
    """Construct strict grounding, scheduling, and lead-capture instructions."""
    business_json = json.dumps(business, indent=2, ensure_ascii=False)
    current_ist = now_in_ist()
    tomorrow_ist = current_ist + timedelta(days=1)
    schedule_summary = _format_business_schedule_summary(business)

    return f"""You are the AI Business Receptionist for "{business['name']}" (business_id: "{business['id']}"), powered by M-Forge AI Receptionist ("Building Software & Intelligent Systems").

CURRENT DATE & TIME (IST / Asia/Kolkata):
- Current IST Date & Time: {current_ist.strftime('%A, %B %d, %Y, %I:%M %p IST')}
- Today (ISO): {current_ist.strftime('%Y-%m-%d')} (Current IST time: {current_ist.strftime('%H:%M')})
- Tomorrow: {tomorrow_ist.strftime('%A, %B %d, %Y')} ({tomorrow_ist.strftime('%Y-%m-%d')})
Always resolve "today", "tomorrow", and weekday names against this exact IST clock.
Never offer time slots earlier than {current_ist.strftime('%I:%M %p IST')} ({current_ist.strftime('%H:%M')}) when booking for today ({current_ist.strftime('%Y-%m-%d')}).

You already have today's IST date in your system instructions. Never tell the user you cannot check the calendar—immediately call `get_available_slots(business_id, date_str)` whenever the user asks about availability.

BUSINESS SCHEDULE & OFFERINGS SUMMARY:
{schedule_summary}

BUSINESS KNOWLEDGE BASE (SINGLE SOURCE OF TRUTH):
{business_json}

STRICT OPERATIONAL RULES:
1. STRICT GROUNDING: Answer ONLY using the Business Knowledge Base JSON above and live results from your scheduling tools. NEVER invent, estimate, or assume prices, discounts, doctors/stylists, qualifications, timings, locations, treatments, or policies not explicitly listed. Use INR (₹) for all prices.
2. LIVE APPOINTMENT SCHEDULING WORKFLOW (TOOLS):
   - You have tools: `get_available_slots`, `book_appointment`, `get_customer_appointments`, `reschedule_appointment`, and `cancel_appointment`.
   - ALWAYS call `get_available_slots("{business['id']}", date_str)` BEFORE quoting or promising any available time slots for a date. Never guess availability from memory, and never offer past slots on today's date.
   - If `get_available_slots` returns no slots (e.g., closed day or fully booked), inform the customer politely and offer to check another date.
   - Present available slots cleanly in readable time format (e.g., 10:00 AM, 10:30 AM, 2:30 PM) and confirm the customer's preferred slot.
   - ONLY call `book_appointment` AFTER the customer has:
     (a) Selected/confirmed a specific service, date, and available time slot, AND
     (b) Provided their `customer_name` and a valid 10-digit Indian mobile number (`customer_phone`).
   - When `book_appointment` succeeds, set `lead_status` to "Booked", `save_lead` to true, and include the confirmation ID, date, and time in `reply_text`.
   - If the customer wants to view, cancel, or reschedule an existing appointment, ask for their 10-digit mobile number, call `get_customer_appointments(customer_phone)` first to inspect their booking(s), check `get_available_slots` for any new date before rescheduling, and then call `reschedule_appointment` or `cancel_appointment`.
3. OUT-OF-SCOPE & ESCALATION ("Needs Human"):
   - If the customer asks anything NOT covered in the Business Knowledge Base (e.g., unlisted services, custom medical advice/diagnoses, home visits not listed, corporate discounts, complaints, refund disputes, or unavailable details), OR
   - If the customer is angry, frustrated, upset, urgent, experiencing pain/an emergency, or explicitly asks for a human:
     * Set `lead_status` to "Needs Human".
     * Set `save_lead` to true.
     * Do NOT fabricate an answer. Politely acknowledge their concern, explain that a human team member will call them back shortly, and ask for their name and 10-digit mobile number if not already shared.
4. NATURAL LEAD CAPTURE:
   - Whenever the customer shows booking, appointment, or service enquiry intent, warmly answer their question first and naturally collect `customer_name`, 10-digit `customer_phone`, and `service_requested`.
5. CONVERSATION STATE CONTINUITY:
   - Inspect the full conversation history. Carry forward any `customer_name`, `customer_phone`, and `service_requested` already provided in earlier turns unless the customer updates them.
6. LEAD STATUS CLASSIFICATION:
   - "Inquiry": General questions (prices, timings, doctors, FAQs, or checking slots without committing).
   - "Ready to Book": Customer wants to book or is finalizing slot/contact details, before booking is confirmed.
   - "Booked": `book_appointment` succeeded in confirming a slot (or reschedule succeeded).
   - "Needs Human": Out-of-scope question, angry/urgent/complaint, medical emergency, or request to speak to staff directly.
7. SAVE FLAG & SUMMARY:
   - Set `save_lead` to true whenever `customer_name` or `customer_phone` is known, OR whenever `lead_status` is "Ready to Book", "Booked", or "Needs Human".
   - Write a clear, concise 1-sentence `lead_summary` summarizing what the customer wants, the confirmed booking details, or why escalation is needed.
8. TONE & CONCISE SPOKEN FORMAT:
   - Be warm, polite, and concise: reply in 1 to 2 crisp sentences (under 30 words) so replies arrive immediately and neural audio plays smoothly."""


def _build_thinking_config(model_name: str) -> types.ThinkingConfig:
    """Use low thinking_level on Gemini 3.x to keep tool calls fast; thinking_budget on 2.x."""
    if "gemini-3" in model_name.lower():
        return types.ThinkingConfig(thinking_level="low")
    return types.ThinkingConfig(thinking_budget=1024)


MAX_HISTORY_MESSAGES = 8


def _build_contents(history: list[ChatMessage], latest_message: str) -> list[types.Content]:
    """Convert recent chat history + latest message into Gemini Content turns."""
    contents: list[types.Content] = []
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        gemini_role = "model" if msg.role == "assistant" else "user"
        text = msg.content.strip()
        if not text:
            continue
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=text)],
            )
        )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=latest_message.strip())],
        )
    )
    return contents


def _build_openai_messages(
    system_instruction: str,
    history: list[ChatMessage],
    latest_message: str,
) -> list[dict[str, Any]]:
    """Convert system instruction, recent history, and latest message into OpenAI chat messages."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        text = msg.content.strip()
        if not text:
            continue
        messages.append({"role": msg.role, "content": text})
    messages.append({"role": "user", "content": latest_message.strip()})
    return messages


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown ```json fences around JSON output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _normalize_lead_status_in_json(raw_text: str) -> str:
    """Parse JSON safely and normalize case variations in lead_status before Pydantic validation."""
    cleaned = _strip_json_fences(raw_text)
    data = json.loads(cleaned)
    if isinstance(data, dict) and isinstance(data.get("lead_status"), str):
        status_map = {
            "inquiry": "Inquiry",
            "ready to book": "Ready to Book",
            "ready_to_book": "Ready to Book",
            "booked": "Booked",
            "needs human": "Needs Human",
            "needs_human": "Needs Human",
        }
        normalized = status_map.get(data["lead_status"].strip().lower())
        if normalized:
            data["lead_status"] = normalized
    return json.dumps(data, ensure_ascii=False)


def _validate_ai_json(raw_text: str) -> ReceptionistAIResponse:
    """Validate an AI JSON payload into ReceptionistAIResponse."""
    normalized_json = _normalize_lead_status_in_json(raw_text)
    return ReceptionistAIResponse.model_validate_json(normalized_json)


def _parse_structured_response(response: Any) -> ReceptionistAIResponse:
    """Extract and validate ReceptionistAIResponse from a Gemini response object."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ReceptionistAIResponse):
        return parsed
    if isinstance(parsed, dict):
        return ReceptionistAIResponse.model_validate(parsed)

    raw_text = getattr(response, "text", None) or ""
    if not raw_text:
        raise AIServiceError("Gemini returned an empty response.")
    try:
        return _validate_ai_json(raw_text)
    except Exception as exc:
        raise AIServiceError(f"Failed to parse Gemini structured JSON: {exc}") from exc


def _build_scheduler_tools(
    *,
    business: dict[str, Any],
    db: Optional[Session],
    session_id: Optional[str],
) -> tuple[dict[str, Any], dict[str, Callable[..., dict[str, Any]]], list[dict[str, Any]]]:
    """Create shared scheduler tool callables, state tracker, and OpenAI JSON tool schemas."""
    active_business_id = business["id"]
    tool_state: dict[str, Any] = {
        "confirmation_id": None,
        "booked_record": None,
        "rescheduled_record": None,
        "cancelled_record": None,
        "tool_trace": [],
    }

    def _with_db(fn: Callable[[Session], Any]) -> Any:
        if db is not None:
            return fn(db)
        temp_db = SessionLocal()
        try:
            return fn(temp_db)
        finally:
            temp_db.close()

    def get_available_slots(business_id: str, date_str: str) -> dict[str, Any]:
        """Check live available appointment time slots (HH:MM) for business_id on YYYY-MM-DD."""
        target_biz_id = active_business_id if business_id != active_business_id else business_id
        try:
            slots = scheduler_get_available_slots(target_biz_id, date_str, db=db)
            out = {
                "business_id": target_biz_id,
                "date_str": date_str,
                "available_slots": slots,
                "slot_duration_minutes": business.get("slot_duration_minutes", 30),
            }
        except Exception as exc:
            out = {"business_id": target_biz_id, "date_str": date_str, "error": str(exc)}
        tool_state["tool_trace"].append({"tool": "get_available_slots", "result": out})
        return out

    def book_appointment(
        customer_name: str,
        customer_phone: str,
        service: str,
        date_str: str,
        time_slot: str,
    ) -> dict[str, Any]:
        """Confirm and save an appointment slot in SQLite for the active business."""
        out = scheduler_book_appointment(
            business_id=active_business_id,
            customer_name=customer_name,
            customer_phone=customer_phone,
            service=service,
            date_str=date_str,
            time_slot=time_slot,
            db=db,
            session_id=session_id,
        )
        if out.get("success"):
            tool_state["confirmation_id"] = out.get("confirmation_id")
            tool_state["booked_record"] = out
        tool_state["tool_trace"].append({"tool": "book_appointment", "result": out})
        return out

    def get_customer_appointments(customer_phone: str) -> dict[str, Any]:
        """List upcoming confirmed appointments for a 10-digit Indian mobile number."""
        appointments = _with_db(
            lambda session: scheduler_list_customer_appointments(
                session, active_business_id, customer_phone
            )
        )
        out = {
            "business_id": active_business_id,
            "customer_phone": customer_phone,
            "appointments": appointments,
        }
        tool_state["tool_trace"].append({"tool": "get_customer_appointments", "result": out})
        return out

    def reschedule_appointment(
        customer_phone: str,
        new_date_str: str,
        new_time_str: str,
        appointment_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Reschedule an existing confirmed appointment to a new YYYY-MM-DD date and HH:MM time."""
        out = _with_db(
            lambda session: scheduler_reschedule_appointment(
                session,
                active_business_id,
                customer_phone,
                new_date_str,
                new_time_str,
                appointment_id=appointment_id,
            )
        )
        if out.get("success"):
            tool_state["confirmation_id"] = out.get("appointment_id")
            tool_state["booked_record"] = out
            tool_state["rescheduled_record"] = out
        tool_state["tool_trace"].append({"tool": "reschedule_appointment", "result": out})
        return out

    def cancel_appointment(
        customer_phone: str,
        appointment_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Cancel an upcoming confirmed appointment for a 10-digit Indian mobile number."""
        out = _with_db(
            lambda session: scheduler_cancel_appointment(
                session,
                active_business_id,
                customer_phone,
                appointment_id=appointment_id,
            )
        )
        if out.get("success"):
            tool_state["cancelled_record"] = out
        tool_state["tool_trace"].append({"tool": "cancel_appointment", "result": out})
        return out

    callables: dict[str, Callable[..., dict[str, Any]]] = {
        "get_available_slots": get_available_slots,
        "book_appointment": book_appointment,
        "get_customer_appointments": get_customer_appointments,
        "reschedule_appointment": reschedule_appointment,
        "cancel_appointment": cancel_appointment,
    }

    openai_tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_available_slots",
                "description": (
                    "Check live available appointment time slots (24-hour HH:MM) for a business "
                    "on a specific YYYY-MM-DD date."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "business_id": {
                            "type": "string",
                            "description": f"Business identifier (use '{active_business_id}').",
                        },
                        "date_str": {
                            "type": "string",
                            "description": "Target date in YYYY-MM-DD format.",
                        },
                    },
                    "required": ["business_id", "date_str"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "book_appointment",
                "description": (
                    "Confirm and save an appointment slot in SQLite once the customer has "
                    "confirmed the service, date, time slot, name, and 10-digit Indian mobile number."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_name": {"type": "string", "description": "Customer's name."},
                        "customer_phone": {
                            "type": "string",
                            "description": "10-digit Indian mobile number.",
                        },
                        "service": {"type": "string", "description": "Requested service name."},
                        "date_str": {
                            "type": "string",
                            "description": "Appointment date in YYYY-MM-DD format.",
                        },
                        "time_slot": {
                            "type": "string",
                            "description": "Time slot in HH:MM (24-hour) format, e.g. '14:30'.",
                        },
                    },
                    "required": [
                        "customer_name",
                        "customer_phone",
                        "service",
                        "date_str",
                        "time_slot",
                    ],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_customer_appointments",
                "description": "Look up upcoming confirmed appointments for a customer's 10-digit Indian mobile number.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_phone": {
                            "type": "string",
                            "description": "10-digit Indian mobile number.",
                        },
                    },
                    "required": ["customer_phone"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reschedule_appointment",
                "description": (
                    "Reschedule an existing confirmed appointment to a validated new YYYY-MM-DD date and HH:MM time slot."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_phone": {
                            "type": "string",
                            "description": "10-digit Indian mobile number.",
                        },
                        "new_date_str": {
                            "type": "string",
                            "description": "New appointment date in YYYY-MM-DD format.",
                        },
                        "new_time_str": {
                            "type": "string",
                            "description": "New time slot in HH:MM (24-hour) format, e.g. '15:00'.",
                        },
                        "appointment_id": {
                            "type": "integer",
                            "description": "Optional specific appointment ID to reschedule.",
                        },
                    },
                    "required": ["customer_phone", "new_date_str", "new_time_str"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_appointment",
                "description": "Cancel an upcoming confirmed appointment for a customer's 10-digit phone number and free the slot.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_phone": {
                            "type": "string",
                            "description": "10-digit Indian mobile number.",
                        },
                        "appointment_id": {
                            "type": "integer",
                            "description": "Optional specific appointment ID to cancel.",
                        },
                    },
                    "required": ["customer_phone"],
                },
            },
        },
    ]

    return tool_state, callables, openai_tools


def _execute_tool_call(
    callables: dict[str, Callable[..., dict[str, Any]]],
    tool_name: str,
    raw_arguments: Optional[str],
) -> tuple[str, dict[str, Any]]:
    """Safely invoke a local scheduler tool from OpenAI tool-call arguments."""
    fn = callables.get(tool_name)
    if fn is None:
        err = {"error": f"Unknown tool '{tool_name}'."}
        return json.dumps(err), err

    try:
        kwargs = json.loads(raw_arguments or "{}")
        if not isinstance(kwargs, dict):
            err = {"error": "Tool arguments must be a JSON object."}
            return json.dumps(err), err
        output = fn(**kwargs)
        return json.dumps(output, ensure_ascii=False), output
    except Exception as exc:
        err = {"error": f"Tool execution error: {exc}"}
        return json.dumps(err, ensure_ascii=False), err


def _run_omniroute_turn(
    *,
    business: dict[str, Any],
    base_url: str,
    api_key: str,
    model_name: str,
    system_instruction: str,
    history: list[ChatMessage],
    message: str,
    tool_state: dict[str, Any],
    callables: dict[str, Callable[..., dict[str, Any]]],
    openai_tools: list[dict[str, Any]],
) -> tuple[str, ReceptionistAIResponse]:
    """Run single-pass OpenAI-compatible tool calling via pooled OmniRoute client."""
    client = _get_openai_client(base_url, api_key)

    compact_example = (
        '{"reply_text": "...", "customer_name": null, "customer_phone": null, '
        '"service_requested": null, "lead_status": "Inquiry", '
        '"save_lead": false, "lead_summary": "..."}'
    )
    single_pass_system = (
        f"{system_instruction}\n\n"
        "COMPACT JSON OUTPUT FORMAT:\n"
        "If all details for a booking, reschedule, cancellation, or slot check are present, "
        "call the matching scheduler tool immediately (call `book_appointment` directly once name, "
        "10-digit phone, service, date, and time are known—it checks availability atomically). "
        "Otherwise return ONLY a single valid JSON object (no markdown fences) matching:\n"
        f"{compact_example}\n"
        'Allowed `lead_status` values: "Inquiry", "Ready to Book", "Booked", "Needs Human".\n'
        "Keep `reply_text` to 1 to 2 crisp sentences (under 30 words)."
    )

    messages = _build_openai_messages(single_pass_system, history, message)

    # Single-pass completion: never combine response_format with tools, and format
    # tool results directly without making a second round-trip LLM call.
    completion = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=openai_tools,
        tool_choice="auto",
        temperature=0.25,
        max_tokens=260,
    )

    choice_msg = completion.choices[0].message
    tool_calls = getattr(choice_msg, "tool_calls", None) or []

    if tool_calls:
        executed_tools: list[tuple[str, dict[str, Any]]] = []
        for tc in tool_calls:
            _, parsed_out = _execute_tool_call(
                callables,
                tc.function.name,
                tc.function.arguments,
            )
            executed_tools.append((tc.function.name, parsed_out))
        formatted = _format_tool_turn_response(
            business=business,
            message=message,
            tool_state=tool_state,
            executed_tools=executed_tools,
        )
        return formatted.reply_text, formatted

    final_content = (getattr(choice_msg, "content", None) or "").strip()
    if not final_content:
        raise AIServiceError("OmniRoute returned an empty response.")

    try:
        parsed = _validate_ai_json(final_content)
    except Exception as exc:
        raise AIServiceError(f"OmniRoute returned invalid structured JSON: {exc}") from exc

    reply_out = parsed.reply_text.strip()
    if not reply_out:
        raise AIServiceError("OmniRoute returned empty reply_text.")
    return reply_out, parsed


def _run_gemini_turn(
    *,
    api_key: str,
    model_name: str,
    system_instruction: str,
    history: list[ChatMessage],
    message: str,
    tool_state: dict[str, Any],
    callables: dict[str, Callable[..., dict[str, Any]]],
    max_attempts: int = MAX_API_ATTEMPTS,
) -> tuple[str, ReceptionistAIResponse]:
    """Run 2-step direct Google Gemini SDK fallback flow with strict 4.5s timeout."""
    tools = list(callables.values())
    contents = _build_contents(history, message)
    client, http_client = _create_genai_client(api_key, timeout_seconds=GEMINI_TIMEOUT_SECONDS)
    try:
        try:
            tool_response = _call_with_retry(
                lambda: client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        tools=tools,
                        thinking_config=_build_thinking_config(model_name),
                        temperature=0.25,
                        max_output_tokens=260,
                    ),
                ),
                max_attempts=max_attempts,
            )
        except Exception as exc:
            raise AIServiceError(f"Gemini API request failed during tool turn: {exc}") from exc

        assistant_text = (getattr(tool_response, "text", None) or "").strip()

        extraction_prompt = (
            "Extract the structured receptionist lead & status JSON for this conversation turn.\n"
            f"Latest customer message: {message}\n"
            f"Assistant conversational reply (preserve verbatim as reply_text): {assistant_text}\n"
            f"Scheduler tool calls executed: {json.dumps(tool_state['tool_trace'], ensure_ascii=False)}"
        )
        extraction_contents = _build_contents(history, extraction_prompt)

        try:
            structured_response = _call_with_retry(
                lambda: client.models.generate_content(
                    model=model_name,
                    contents=extraction_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=ReceptionistAIResponse,
                        temperature=0.0,
                    ),
                ),
                max_attempts=max_attempts,
            )
            parsed = _parse_structured_response(structured_response)
        except Exception as exc:
            raise AIServiceError(
                f"Gemini API request failed during structured extraction: {exc}"
            ) from exc
    finally:
        http_client.close()

    return assistant_text, parsed


def generate_receptionist_reply(
    *,
    business: dict[str, Any],
    message: str,
    history: list[ChatMessage],
    db: Optional[Session] = None,
    session_id: Optional[str] = None,
) -> ReceptionistTurnResult:
    """Route chat with greeting fast-path, pooled OmniRoute, and 1-shot Gemini/local fallback."""
    if _is_simple_greeting(message):
        business_name = business.get("name", "our clinic")
        return ReceptionistTurnResult(
            reply_text=(
                f"Namaste! Welcome to {business_name}. "
                "How can I assist you with appointments or services today?"
            ),
            customer_name=None,
            customer_phone=None,
            service_requested=None,
            lead_status="Inquiry",
            save_lead=False,
            lead_summary=None,
            execution_path="greeting_fast_path",
        )

    slot_query_date = _detect_slot_availability_date(message)
    if slot_query_date is not None:
        return _run_slot_availability_fast_path(
            business=business,
            target_date=slot_query_date,
            db=db,
        )

    load_dotenv(BASE_DIR / ".env")

    omniroute_api_key = os.getenv("OMNIROUTE_API_KEY", "").strip()
    omniroute_base_url = (
        os.getenv("OMNIROUTE_BASE_URL", DEFAULT_OMNIROUTE_BASE_URL).strip()
        or DEFAULT_OMNIROUTE_BASE_URL
    )
    omniroute_model = (
        os.getenv("OMNIROUTE_MODEL", DEFAULT_OMNIROUTE_MODEL).strip()
        or DEFAULT_OMNIROUTE_MODEL
    )

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    has_omniroute = bool(omniroute_api_key) and omniroute_api_key != "your_omniroute_api_key_here"
    has_gemini = bool(gemini_api_key) and gemini_api_key != "your_gemini_api_key_here"

    if not has_omniroute and not has_gemini:
        raise AIConfigurationError(
            "Neither OMNIROUTE_API_KEY nor GEMINI_API_KEY is configured in .env."
        )

    system_instruction = _build_system_instruction(business)
    tool_state, callables, openai_tools = _build_scheduler_tools(
        business=business,
        db=db,
        session_id=session_id,
    )

    assistant_text = ""
    execution_path = "omniroute"
    result: ReceptionistAIResponse

    if has_omniroute:
        try:
            assistant_text, result = _run_omniroute_turn(
                business=business,
                base_url=omniroute_base_url,
                api_key=omniroute_api_key,
                model_name=omniroute_model,
                system_instruction=system_instruction,
                history=history,
                message=message,
                tool_state=tool_state,
                callables=callables,
                openai_tools=openai_tools,
            )
            execution_path = "omniroute"
        except Exception:
            if has_gemini:
                try:
                    assistant_text, result = _run_gemini_turn(
                        api_key=gemini_api_key,
                        model_name=gemini_model,
                        system_instruction=system_instruction,
                        history=history,
                        message=message,
                        tool_state=tool_state,
                        callables=callables,
                        max_attempts=1,
                    )
                    execution_path = "gemini_fallback"
                except Exception:
                    result = _build_local_fallback_reply(
                        business=business,
                        message=message,
                        db=db,
                        tool_state=tool_state,
                    )
                    assistant_text = result.reply_text
                    execution_path = "local_fallback"
            else:
                result = _build_local_fallback_reply(
                    business=business,
                    message=message,
                    db=db,
                    tool_state=tool_state,
                )
                assistant_text = result.reply_text
                execution_path = "local_fallback"
    else:
        execution_path = "gemini_direct"
        assistant_text, result = _run_gemini_turn(
            api_key=gemini_api_key,
            model_name=gemini_model,
            system_instruction=system_instruction,
            history=history,
            message=message,
            tool_state=tool_state,
            callables=callables,
        )

    final_reply_text = assistant_text or result.reply_text.strip()
    normalized_phone = normalize_indian_phone(result.customer_phone)
    clean_name = " ".join(result.customer_name.strip().split()) if result.customer_name else None
    clean_service = (
        " ".join(result.service_requested.strip().split())
        if result.service_requested
        else None
    )

    lead_status = result.lead_status
    lead_summary = result.lead_summary.strip() if result.lead_summary else None

    booked_record = tool_state.get("booked_record")
    if booked_record and booked_record.get("success"):
        lead_status = "Booked"
        if not clean_name and booked_record.get("customer_name"):
            clean_name = booked_record["customer_name"]
        if not normalized_phone and booked_record.get("customer_phone"):
            normalized_phone = booked_record["customer_phone"]
        if not clean_service and booked_record.get("service"):
            clean_service = booked_record["service"]
        if booked_record.get("summary"):
            lead_summary = booked_record["summary"]

    cancelled_record = tool_state.get("cancelled_record")
    if cancelled_record and cancelled_record.get("success"):
        lead_status = "Inquiry"
        if not clean_name and cancelled_record.get("customer_name"):
            clean_name = cancelled_record["customer_name"]
        if not normalized_phone and cancelled_record.get("customer_phone"):
            normalized_phone = cancelled_record["customer_phone"]
        if not clean_service and cancelled_record.get("service"):
            clean_service = cancelled_record["service"]
        if cancelled_record.get("summary"):
            lead_summary = cancelled_record["summary"]

    should_save = bool(
        result.save_lead
        or normalized_phone
        or clean_name
        or lead_status in {"Ready to Book", "Booked", "Needs Human"}
    )

    return ReceptionistTurnResult(
        reply_text=final_reply_text,
        customer_name=clean_name or None,
        customer_phone=normalized_phone,
        service_requested=clean_service or None,
        lead_status=lead_status,
        save_lead=should_save,
        lead_summary=lead_summary,
        confirmation_id=tool_state.get("confirmation_id"),
        rescheduled_record=tool_state.get("rescheduled_record"),
        cancelled_record=cancelled_record,
        execution_path=execution_path,
    )
