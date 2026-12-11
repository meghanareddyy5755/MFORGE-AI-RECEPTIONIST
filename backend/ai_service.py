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


class AIConfigurationError(RuntimeError):
    """Raised when neither OMNIROUTE_API_KEY nor GEMINI_API_KEY is configured."""


class AIServiceError(RuntimeError):
    """Raised when the AI provider request fails."""


class ReceptionistTurnResult(ReceptionistAIResponse):
    """Structured AI response augmented with any confirmed/updated/cancelled booking info."""

    confirmation_id: Optional[int] = None
    rescheduled_record: Optional[dict[str, Any]] = None
    cancelled_record: Optional[dict[str, Any]] = None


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


def _create_genai_client(api_key: str) -> tuple[genai.Client, httpx.Client]:
    """Create a Gemini client using a non-keepalive httpx.Client to avoid WinError 10054."""
    http_client = httpx.Client(
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=10),
        timeout=httpx.Timeout(25.0, connect=10.0),
    )
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            httpx_client=http_client,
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
) -> str:
    """Safely invoke a local scheduler tool from OpenAI tool-call arguments."""
    fn = callables.get(tool_name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool '{tool_name}'."})

    try:
        kwargs = json.loads(raw_arguments or "{}")
        if not isinstance(kwargs, dict):
            return json.dumps({"error": "Tool arguments must be a JSON object."})
        output = fn(**kwargs)
        return json.dumps(output, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"Tool execution error: {exc}"}, ensure_ascii=False)


def _run_omniroute_turn(
    *,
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
    """Run OpenAI-compatible tool calling via OmniRoute without mixing tools + response_format."""
    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=12.0,
        max_retries=0,
    )

    compact_example = (
        '{"reply_text": "...", "customer_name": null, "customer_phone": null, '
        '"service_requested": null, "lead_status": "Inquiry", '
        '"save_lead": false, "lead_summary": "..."}'
    )
    single_pass_system = (
        f"{system_instruction}\n\n"
        "COMPACT JSON OUTPUT FORMAT:\n"
        "First execute any needed scheduler tool calls. When ready to answer the customer, "
        "return ONLY a single valid JSON object (no markdown fences) matching this shape:\n"
        f"{compact_example}\n"
        'Allowed `lead_status` values: "Inquiry", "Ready to Book", "Booked", "Needs Human".\n'
        "Keep `reply_text` to 1 to 2 crisp sentences (under 30 words)."
    )

    messages = _build_openai_messages(single_pass_system, history, message)
    final_content = ""

    # Never combine response_format={"type": "json_object"} with tools on the same request.
    for _ in range(MAX_TOOL_ITERATIONS):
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

        if not tool_calls:
            final_content = (getattr(choice_msg, "content", None) or "").strip()
            break

        messages.append(
            {
                "role": "assistant",
                "content": getattr(choice_msg, "content", None) or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )
        for tc in tool_calls:
            tool_output = _execute_tool_call(
                callables,
                tc.function.name,
                tc.function.arguments,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )
    else:
        raise AIServiceError("OmniRoute tool-calling loop exceeded maximum iterations.")

    if final_content:
        try:
            parsed = _validate_ai_json(final_content)
            return parsed.reply_text.strip(), parsed
        except Exception:
            pass

    # Retry once WITHOUT tools (safe to use response_format here) if content was empty,
    # truncated JSON, or plain conversational text.
    is_truncated_or_empty = (not final_content) or final_content.lstrip().startswith("{")
    if is_truncated_or_empty:
        retry_prompt = (
            f"Customer message: {message}\n"
            f"Scheduler tool results already executed: {json.dumps(tool_state['tool_trace'], ensure_ascii=False)}\n"
            "Respond to the customer now using the compact JSON object format with 1 to 2 short sentences in `reply_text`."
        )
    else:
        retry_prompt = (
            "Convert this assistant reply into the required compact JSON object.\n"
            f"Latest customer message: {message}\n"
            f"Assistant reply (preserve as reply_text): {final_content}\n"
            f"Scheduler tool results executed: {json.dumps(tool_state['tool_trace'], ensure_ascii=False)}"
        )

    retry_messages = _build_openai_messages(single_pass_system, history, retry_prompt)
    try:
        retry_resp = client.chat.completions.create(
            model=model_name,
            messages=retry_messages,
            response_format={"type": "json_object"},
            temperature=0.25,
            max_tokens=260,
        )
    except openai.BadRequestError:
        retry_resp = client.chat.completions.create(
            model=model_name,
            messages=retry_messages,
            temperature=0.25,
            max_tokens=260,
        )

    raw_json = (getattr(retry_resp.choices[0].message, "content", None) or "").strip()
    if not raw_json:
        if not is_truncated_or_empty and final_content:
            fallback_parsed = ReceptionistAIResponse(
                reply_text=final_content,
                lead_status="Inquiry",
                save_lead=False,
            )
            return final_content, fallback_parsed
        raise AIServiceError("OmniRoute returned an empty response after retry.")

    try:
        parsed = _validate_ai_json(raw_json)
    except Exception as exc:
        if not is_truncated_or_empty and final_content:
            fallback_parsed = ReceptionistAIResponse(
                reply_text=final_content,
                lead_status="Inquiry",
                save_lead=False,
            )
            return final_content, fallback_parsed
        raise AIServiceError(f"Failed to parse OmniRoute structured JSON: {exc}") from exc

    reply_out = parsed.reply_text.strip() or ("" if is_truncated_or_empty else final_content)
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
) -> tuple[str, ReceptionistAIResponse]:
    """Run 2-step direct Google Gemini SDK fallback flow."""
    tools = list(callables.values())
    contents = _build_contents(history, message)
    client, http_client = _create_genai_client(api_key)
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
                )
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
                )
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
    """Route chat via OmniRoute (`receptionist-chain`) with automatic Gemini SDK fallback."""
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
    result: ReceptionistAIResponse

    if has_omniroute:
        try:
            assistant_text, result = _run_omniroute_turn(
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
        except Exception as exc:
            if not has_gemini:
                raise AIServiceError(f"OmniRoute request failed: {exc}") from exc
            assistant_text, result = _run_gemini_turn(
                api_key=gemini_api_key,
                model_name=gemini_model,
                system_instruction=system_instruction,
                history=history,
                message=message,
                tool_state=tool_state,
                callables=callables,
            )
    else:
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
    )
