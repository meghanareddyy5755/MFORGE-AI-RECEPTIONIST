"""Streamlit SaaS Frontend for M-Forge AI Receptionist."""

from __future__ import annotations

import csv
import html
import io
import os
import re
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

try:
    from frontend.voice_component import render_voice_controls, sanitize_text_for_speech
except ImportError:
    from voice_component import render_voice_controls, sanitize_text_for_speech

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
IST_TZ = ZoneInfo("Asia/Kolkata")

STATUS_BADGE = {
    "Inquiry": "🔵 Inquiry",
    "Ready to Book": "🟢 Ready to Book",
    "Booked": "✅ Booked",
    "Needs Human": "🔴 Needs Human",
}

APPT_STATUS_BADGE = {
    "Confirmed": "🟢 Confirmed",
    "Cancelled": "⚪ Cancelled",
}

NOTIF_STATUS_BADGE = {
    "sent": "✅ Sent",
    "logged_dry_run": "🧪 Dry Run",
    "failed": "❌ Failed",
}

DEMO_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "smilecare_dental": [
        ("Ask Root Canal price", "Hi, how much does a painless root canal cost and who performs it?"),
        ("Check Tomorrow's Slots", "What appointment slots do you have available tomorrow for Teeth Cleaning?"),
        ("Book Teeth Whitening", "Please book Laser Teeth Whitening tomorrow at 11:00 AM. I'm Priya Nair, 9876543210."),
        ("Test Escalation (Urgent)", "I have severe tooth pain and swelling right now, and I want an emergency home visit!"),
    ],
    "glowcraft_salon": [
        ("Ask HydraGlow Facial", "Hello! What is the price and duration of the HydraGlow Medi-Facial?"),
        ("Check Today's Slots", "Which slots are free today for an Executive Haircut?"),
        ("Book Haircut & Styling", "Book an Executive Haircut for tomorrow at 4:00 PM for Rahul Menon, phone 9123456789."),
        ("Test Escalation (Out-of-Scope)", "I'm really upset about a previous hair color billing error and want an immediate refund!"),
    ],
}


def api_get(path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any] | list[Any]:
    """Perform GET request against FastAPI backend."""
    resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Perform POST request against FastAPI backend."""
    resp = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=120)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"API Error ({resp.status_code}): {detail}")
    return resp.json()


def api_patch(path: str) -> dict[str, Any]:
    """Perform PATCH request against FastAPI backend."""
    resp = requests.patch(f"{BACKEND_URL}{path}", timeout=15)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"API Error ({resp.status_code}): {detail}")
    return resp.json()


def format_ist_timestamp(iso_str: str) -> str:
    """Convert ISO-8601 timestamp to readable IST string."""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.strftime("%d %b %Y, %I:%M %p")
        return dt.astimezone(IST_TZ).strftime("%d %b %Y, %I:%M %p IST")
    except Exception:
        return iso_str


def build_welcome_greeting(business: dict[str, Any]) -> str:
    """Return a short, voice-friendly welcome greeting for the active business."""
    if business.get("id") == "smilecare_dental":
        return (
            "Namaste! Welcome to SmileCare Dental Studio, Jubilee Hills. "
            "How can I help you with your dental visit or appointment today?"
        )
    return (
        f"Namaste! Welcome to {business['name']}. "
        "How can I help you with your visit or appointment today?"
    )


def init_business_chat_state(business: dict[str, Any]) -> None:
    """Ensure chat history, session ID, telemetry, and welcome audio exist for a business."""
    biz_id = business["id"]
    if "chats" not in st.session_state:
        st.session_state["chats"] = {}
    if "sessions" not in st.session_state:
        st.session_state["sessions"] = {}
    if "latest_telemetry" not in st.session_state:
        st.session_state["latest_telemetry"] = {}
    if "latest_audio_base64" not in st.session_state:
        st.session_state["latest_audio_base64"] = {}

    if biz_id not in st.session_state["sessions"]:
        st.session_state["sessions"][biz_id] = f"{biz_id}-{uuid.uuid4().hex[:10]}"

    if biz_id not in st.session_state["chats"]:
        welcome_text = build_welcome_greeting(business)
        st.session_state["chats"][biz_id] = [
            {"role": "assistant", "content": welcome_text}
        ]
        locale = str(st.session_state.get("voice_locale", "en-IN"))
        try:
            tts_resp = requests.get(
                f"{BACKEND_URL}/tts",
                params={"text": welcome_text, "lang": locale},
                timeout=8,
            )
            if tts_resp.ok:
                st.session_state["latest_audio_base64"][biz_id] = tts_resp.json().get("audio_base64")
            else:
                st.session_state["latest_audio_base64"][biz_id] = None
        except Exception:
            st.session_state["latest_audio_base64"][biz_id] = None

    if biz_id not in st.session_state["latest_telemetry"]:
        st.session_state["latest_telemetry"][biz_id] = None
    if biz_id not in st.session_state["latest_audio_base64"]:
        st.session_state["latest_audio_base64"][biz_id] = None


def reset_business_chat(business: dict[str, Any]) -> None:
    """Start a fresh chat session for the given business."""
    biz_id = business["id"]
    st.session_state["sessions"].pop(biz_id, None)
    st.session_state["chats"].pop(biz_id, None)
    st.session_state["latest_telemetry"].pop(biz_id, None)
    st.session_state["latest_audio_base64"].pop(biz_id, None)
    init_business_chat_state(business)


def send_chat_message(business: dict[str, Any], user_text: str) -> None:
    """Send customer message to FastAPI /chat and update session state."""
    biz_id = business["id"]
    history_before = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state["chats"][biz_id][1:]  # exclude initial synthetic greeting
    ]
    st.session_state["chats"][biz_id].append({"role": "user", "content": user_text})

    try:
        result = api_post(
            "/chat",
            {
                "business_id": biz_id,
                "session_id": st.session_state["sessions"][biz_id],
                "message": user_text,
                "history": history_before,
                "language": str(st.session_state.get("voice_locale", "en-IN")),
            },
        )
        st.session_state["chats"][biz_id].append(
            {"role": "assistant", "content": result["reply_text"]}
        )
        st.session_state["latest_telemetry"][biz_id] = result
        st.session_state["latest_audio_base64"][biz_id] = result.get("audio_base64")
    except Exception as exc:
        st.session_state["latest_audio_base64"][biz_id] = None
        st.session_state["chats"][biz_id].append(
            {
                "role": "assistant",
                "content": (
                    "Sorry, I could not reach the AI Receptionist service right now. "
                    f"Details: {exc}"
                ),
            }
        )


def render_sidebar(businesses: list[dict[str, Any]], health: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Render SaaS sidebar with live business switcher and demo utilities."""
    with st.sidebar:
        st.markdown("## M-Forge AI Receptionist")
        st.caption("Building Software & Intelligent Systems")
        st.divider()

        if health:
            ai_ok = health.get("ai_configured", health.get("gemini_configured", False))
            omni_ok = health.get("omniroute_configured", False)
            if omni_ok:
                st.success("Backend Connected (OmniRoute)")
            elif ai_ok:
                st.success("Backend Connected (Gemini Fallback)")
            else:
                st.warning("Backend Connected (Set OMNIROUTE_API_KEY or GEMINI_API_KEY in `.env`)")
        else:
            st.error("Backend Offline")

        biz_map = {biz["name"]: biz for biz in businesses}
        pending_biz_name = st.session_state.pop("pending_business_select", None)
        if pending_biz_name and pending_biz_name in biz_map:
            st.session_state["selected_business_name"] = pending_biz_name

        selected_name = st.selectbox(
            "Active Business Profile (Live Demo)",
            options=list(biz_map.keys()),
            key="selected_business_name",
        )
        selected_biz = biz_map[selected_name]
        init_business_chat_state(selected_biz)

        st.markdown("### Business Snapshot")
        location = selected_biz.get("location", {})
        contact = selected_biz.get("contact", {})
        hours = selected_biz.get("hours", {})
        st.markdown(f"**Category:** {selected_biz.get('category', 'N/A')}")
        st.markdown(f"**Address:** {location.get('address', 'N/A')}")
        st.markdown(f"**Phone:** {contact.get('phone', 'N/A')}")

        with st.expander("Hours, Services & Staff Reference"):
            st.markdown("**Hours**")
            for k, v in hours.items():
                st.write(f"- {k.replace('_', ' ').title()}: {v}")
            st.markdown("**Services (INR)**")
            for svc in selected_biz.get("services", []):
                st.write(f"- {svc['name']}: ₹{svc['price_inr']:,}")
            st.markdown("**Doctors / Staff**")
            for doc in selected_biz.get("doctors", []):
                st.write(f"- {doc['name']} — {doc['specialization']}")

        st.divider()
        st.markdown("### Voice Receptionist (V4)")
        st.toggle("Auto-Speak AI Replies", value=True, key="voice_auto_speak")
        st.selectbox(
            "Voice Locale",
            options=["en-IN", "en-US"],
            index=0,
            key="voice_locale",
        )

        st.divider()
        st.markdown("### Quick Demo Prompts")
        for label, prompt_text in DEMO_PROMPTS.get(selected_biz["id"], []):
            if st.button(label, use_container_width=True, key=f"demo_{selected_biz['id']}_{label}"):
                st.session_state["pending_prompt"] = prompt_text

        if st.button("New Chat Session", type="secondary", use_container_width=True):
            reset_business_chat(selected_biz)
            st.rerun()

        return selected_biz


def render_receptionist_tab(business: dict[str, Any]) -> None:
    """Render Tab 1: Customer Receptionist Widget."""
    biz_id = business["id"]
    location = business.get("location", {})

    st.subheader(business["name"])
    st.caption(
        f"{business.get('category', '')}  •  {location.get('address', '')}  •  "
        f"WhatsApp: {business.get('contact', {}).get('whatsapp', '')}"
    )

    chat_col, info_col = st.columns([2.2, 1.0], gap="large")

    with chat_col:
        messages = st.session_state["chats"][biz_id]
        session_id = st.session_state["sessions"][biz_id]
        chat_box = st.container(height=470, border=True)
        with chat_box:
            for msg in messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        latest_assistant_reply = next(
            (m["content"] for m in reversed(messages) if m["role"] == "assistant"),
            None,
        )
        cleaned_reply = sanitize_text_for_speech(latest_assistant_reply)
        reply_id = f"{session_id}:{len(messages)}" if latest_assistant_reply else ""
        render_voice_controls(
            cleaned_reply,
            auto_speak=bool(st.session_state.get("voice_auto_speak", True)),
            language=str(st.session_state.get("voice_locale", "en-IN")),
            reply_id=reply_id,
            audio_base64=st.session_state.get("latest_audio_base64", {}).get(biz_id),
        )

        pending = st.session_state.pop("pending_prompt", None)
        typed_input = st.chat_input(f"Ask {business['name']} anything or book an appointment...")
        user_message = pending or typed_input

        if user_message:
            send_chat_message(business, user_message)
            st.rerun()

    with info_col:
        st.markdown("#### Live AI Extraction")
        st.caption("Structured Pydantic output returned via OmniRoute (`receptionist-chain`) on the latest turn.")
        telemetry = st.session_state["latest_telemetry"].get(biz_id)

        if not telemetry:
            st.info(
                "Start chatting or click a **Quick Demo Prompt** in the sidebar to see "
                "live lead extraction, intent classification, and SQLite persistence."
            )
        else:
            status_val = telemetry.get("lead_status", "Inquiry")
            st.markdown(f"**Intent Status:** {STATUS_BADGE.get(status_val, status_val)}")
            st.markdown(f"**Customer Name:** {telemetry.get('customer_name') or '—'}")
            st.markdown(f"**Phone (10-digit):** {telemetry.get('customer_phone') or '—'}")
            st.markdown(f"**Service Needed:** {telemetry.get('service_requested') or '—'}")
            if telemetry.get("confirmation_id"):
                st.success(f"Appointment Confirmed (#{telemetry['confirmation_id']})")
                if telemetry.get("whatsapp_receipt_url"):
                    st.link_button(
                        "📲 Send / Open WhatsApp Receipt",
                        telemetry["whatsapp_receipt_url"],
                        use_container_width=True,
                    )
            st.markdown(
                f"**Lead Saved to DB:** {'✅ Yes (ID #' + str(telemetry.get('lead_id')) + ')' if telemetry.get('lead_saved') else '⏳ Waiting for name/phone'}"
            )
            if telemetry.get("lead_summary"):
                st.markdown("**AI Summary:**")
                st.caption(telemetry["lead_summary"])

            with st.expander("Raw Structured JSON"):
                st.json(
                    {
                        "reply_text": telemetry.get("reply_text"),
                        "customer_name": telemetry.get("customer_name"),
                        "customer_phone": telemetry.get("customer_phone"),
                        "service_requested": telemetry.get("service_requested"),
                        "lead_status": telemetry.get("lead_status"),
                        "save_lead": telemetry.get("save_lead"),
                    }
                )


def build_leads_csv(rows: list[dict[str, str]]) -> bytes:
    """Serialize lead rows into UTF-8 CSV bytes using Python's built-in csv module."""
    if not rows:
        return b""
    buffer = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def render_html_table(rows: list[dict[str, str]], badge_map: Optional[dict[str, str]] = None, badge_col: Optional[str] = None) -> None:
    """Render rows as a clean HTML table without triggering pandas/pyarrow imports."""
    headers = list(rows[0].keys())
    header_html = "".join(f"<th>{html.escape(col)}</th>" for col in headers)

    body_rows = []
    for row in rows:
        cells = []
        for col in headers:
            raw_val = str(row.get(col, ""))
            if badge_col and col == badge_col and badge_map:
                badge_text = badge_map.get(raw_val, raw_val)
                cells.append(f"<td>{html.escape(badge_text)}</td>")
            else:
                cells.append(f"<td>{html.escape(raw_val)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    table_html = f"""
    <div style="overflow-x: auto; border: 1px solid rgba(128, 128, 128, 0.25); border-radius: 8px; margin-bottom: 1rem;">
      <table style="width: 100%; border-collapse: collapse; font-size: 0.9rem; text-align: left;">
        <thead>
          <tr style="background-color: rgba(128, 128, 128, 0.12); border-bottom: 1px solid rgba(128, 128, 128, 0.25);">
            {header_html}
          </tr>
        </thead>
        <tbody>
          {''.join(body_rows)}
        </tbody>
      </table>
    </div>
    <style>
      table th, table td {{
        padding: 0.65rem 0.85rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.15);
        vertical-align: top;
      }}
    </style>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def render_leads_table(rows: list[dict[str, str]]) -> None:
    """Render leads table without pandas."""
    render_html_table(rows, badge_map=STATUS_BADGE, badge_col="Intent Status")


def render_appointments_section(scope_id: str) -> None:
    """Render Confirmed Appointments Schedule section without using pandas."""
    st.markdown("### Confirmed Appointments Schedule")
    st.caption("Live SQLite bookings created by the AI Smart Scheduler. Cancel any slot to free it immediately.")

    f_col1, f_col2, f_col3 = st.columns([1.1, 1.2, 1.2])
    with f_col1:
        appt_status_filter = st.selectbox(
            "Booking Status",
            options=["Confirmed", "Cancelled", "All"],
            key="appt_status_filter",
        )
    with f_col2:
        filter_by_date = st.checkbox("Filter by specific date", value=False, key="appt_filter_date_toggle")
    with f_col3:
        selected_date_str: Optional[str] = None
        if filter_by_date:
            chosen_date = st.date_input(
                "Appointment Date",
                value=datetime.now(IST_TZ).date(),
                key="appt_date_picker",
            )
            selected_date_str = chosen_date.strftime("%Y-%m-%d")

    params: dict[str, Any] = {
        "business_id": scope_id,
        "status": appt_status_filter,
    }
    if selected_date_str:
        params["date"] = selected_date_str

    try:
        appt_data = api_get("/appointments", params=params)
        appointments = appt_data.get("appointments", []) if isinstance(appt_data, dict) else []
    except Exception as exc:
        st.error(f"Could not load appointments from backend: {exc}")
        return

    if not appointments:
        st.info("No appointments found for the selected filters.")
        return

    # Header row
    h_cols = st.columns([0.55, 1.0, 0.75, 1.6, 1.5, 1.0, 1.25, 1.05])
    h_cols[0].markdown("**ID**")
    h_cols[1].markdown("**Date**")
    h_cols[2].markdown("**Slot (IST)**")
    h_cols[3].markdown("**Service**")
    h_cols[4].markdown("**Customer**")
    h_cols[5].markdown("**Status**")
    h_cols[6].markdown("**WhatsApp Receipt**")
    h_cols[7].markdown("**Action**")

    for appt in appointments:
        row_cols = st.columns([0.55, 1.0, 0.75, 1.6, 1.5, 1.0, 1.25, 1.05])
        row_cols[0].write(f"#{appt['id']}")
        row_cols[1].write(appt["appointment_date"])
        row_cols[2].write(appt["time_slot"])
        svc_label = appt["service"]
        if scope_id == "all" and appt.get("business_name"):
            svc_label = f"{svc_label} ({appt['business_name']})"
        row_cols[3].write(svc_label)
        row_cols[4].write(f"{appt['customer_name']} ({appt['customer_phone']})")
        status_text = appt.get("status", "Confirmed")
        row_cols[5].write(APPT_STATUS_BADGE.get(status_text, status_text))

        if status_text == "Confirmed" and appt.get("whatsapp_url"):
            row_cols[6].link_button(
                "WhatsApp Receipt",
                appt["whatsapp_url"],
                use_container_width=True,
            )
        else:
            row_cols[6].caption("—")

        if status_text == "Confirmed":
            if row_cols[7].button(
                "Cancel Slot",
                key=f"cancel_appt_{appt['id']}",
                use_container_width=True,
            ):
                try:
                    api_patch(f"/appointments/{appt['id']}/cancel")
                    st.toast(f"Cancelled appointment #{appt['id']} and freed slot {appt['time_slot']}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to cancel #{appt['id']}: {exc}")
        else:
            row_cols[7].caption("Slot freed")


def render_reminders_section(scope_id: str) -> None:
    """Render Tomorrow's Reminders Queue with one-click WhatsApp reminder links."""
    st.markdown("### Tomorrow's Reminders Queue")
    try:
        data = api_get("/reminders/upcoming", params={"business_id": scope_id})
        target_date = data.get("date", "") if isinstance(data, dict) else ""
        reminders = data.get("reminders", []) if isinstance(data, dict) else []
    except Exception as exc:
        st.error(f"Could not load tomorrow's reminders: {exc}")
        return

    st.caption(f"Confirmed appointments scheduled for tomorrow ({target_date} IST). Click to send a pre-filled WhatsApp reminder.")
    if not reminders:
        st.info(f"No confirmed appointments scheduled for tomorrow ({target_date}).")
        return

    h_cols = st.columns([0.6, 0.9, 1.8, 1.7, 1.5])
    h_cols[0].markdown("**ID**")
    h_cols[1].markdown("**Slot (IST)**")
    h_cols[2].markdown("**Service**")
    h_cols[3].markdown("**Customer**")
    h_cols[4].markdown("**Reminder**")

    for rem in reminders:
        r_cols = st.columns([0.6, 0.9, 1.8, 1.7, 1.5])
        r_cols[0].write(f"#{rem['appointment_id']}")
        r_cols[1].write(rem["time_slot"])
        svc = rem["service"]
        if scope_id == "all":
            svc = f"{svc} ({rem['business_name']})"
        r_cols[2].write(svc)
        r_cols[3].write(f"{rem['customer_name']} ({rem['customer_phone']})")
        if rem.get("whatsapp_reminder_url"):
            r_cols[4].link_button(
                "📲 Send WhatsApp Reminder",
                rem["whatsapp_reminder_url"],
                use_container_width=True,
            )
        else:
            r_cols[4].caption("Invalid phone")


def render_notifications_section(scope_id: str) -> None:
    """Render Notification & Alert Audit Log without using pandas."""
    st.markdown("### Notification & Alert Audit Log")
    st.caption("Persistent audit trail of owner booking alerts, urgent escalations, and cancellations.")

    try:
        data = api_get("/notifications", params={"business_id": scope_id, "limit": 50})
        logs = data.get("notifications", []) if isinstance(data, dict) else []
    except Exception as exc:
        st.error(f"Could not load notification logs: {exc}")
        return

    if not logs:
        st.info("No owner notifications logged yet.")
        return

    rows = []
    for item in logs:
        row = {
            "Event": item.get("event_type", "").replace("_", " ").title(),
            "Status": item.get("status", ""),
            "Recipient": item.get("recipient", ""),
            "Subject": item.get("subject", ""),
            "Timestamp": format_ist_timestamp(item.get("created_at", "")),
        }
        if scope_id == "all":
            row = {"Business": item.get("business_name", ""), **row}
        rows.append(row)

    render_html_table(rows, badge_map=NOTIF_STATUS_BADGE, badge_col="Status")


def parse_services_input(raw_services: str) -> list[dict[str, Any]]:
    """Parse 'Name:PriceINR' comma/newline-separated services into structured payloads."""
    items: list[dict[str, Any]] = []
    for entry in re.split(r"[,;\n]+", raw_services or ""):
        part = entry.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Service '{part}' must use 'Name:PriceINR' format (e.g. Consultation:500).")
        name_part, price_part = part.rsplit(":", 1)
        svc_name = name_part.strip()
        price_digits = re.sub(r"[^\d]", "", price_part)
        if not svc_name or not price_digits:
            raise ValueError(f"Invalid service entry '{part}'.")
        items.append({"name": svc_name, "price_inr": int(price_digits), "duration_mins": 30})
    if not items:
        raise ValueError("Please add at least one service in 'Name:PriceINR' format.")
    return items


def _match_service_price(
    service_name: str,
    business_id: str,
    catalog_by_biz: dict[str, dict[str, int]],
    global_catalog: dict[str, int],
) -> int:
    """Resolve INR price for an appointment's service name without pandas."""
    key = (service_name or "").strip().lower()
    biz_catalog = catalog_by_biz.get(business_id, {})
    if key in biz_catalog:
        return biz_catalog[key]
    for cat_name, price in biz_catalog.items():
        if cat_name in key or key in cat_name:
            return price
    if key in global_catalog:
        return global_catalog[key]
    for cat_name, price in global_catalog.items():
        if cat_name in key or key in cat_name:
            return price
    return 0


def render_analytics_section(
    businesses: list[dict[str, Any]],
    scope_id: str,
    kpis: dict[str, Any],
) -> None:
    """Render Revenue & Booking Analytics using plotly.graph_objects and standard Python dicts/Counter."""
    st.markdown("### 📊 Revenue & Booking Analytics")
    st.caption("Estimated INR revenue and peak booking hours computed directly from SQLite bookings (zero pandas).")

    try:
        appt_data = api_get(
            "/appointments",
            params={"business_id": scope_id, "status": "Confirmed"},
        )
        confirmed_appts = appt_data.get("appointments", []) if isinstance(appt_data, dict) else []
    except Exception as exc:
        st.error(f"Could not load analytics data: {exc}")
        return

    catalog_by_biz: dict[str, dict[str, int]] = {}
    global_catalog: dict[str, int] = {}
    for biz in businesses:
        b_id = biz.get("id", "")
        svc_map: dict[str, int] = {}
        for svc in biz.get("services", []):
            sname = str(svc.get("name", "")).strip().lower()
            price = int(svc.get("price_inr") or 0)
            if sname:
                svc_map[sname] = price
                global_catalog.setdefault(sname, price)
        catalog_by_biz[b_id] = svc_map

    service_counts: Counter[str] = Counter()
    service_revenue: dict[str, int] = {}
    hour_counts: Counter[str] = Counter()
    total_revenue_inr = 0

    for appt in confirmed_appts:
        svc_label = str(appt.get("service") or "Other").strip()
        biz_id = str(appt.get("business_id") or "")
        price = _match_service_price(svc_label, biz_id, catalog_by_biz, global_catalog)

        service_counts[svc_label] += 1
        service_revenue[svc_label] = service_revenue.get(svc_label, 0) + price
        total_revenue_inr += price

        slot_raw = str(appt.get("time_slot") or "").strip()
        if len(slot_raw) >= 2 and slot_raw[:2].isdigit():
            hour_label = f"{slot_raw[:2]}:00"
            hour_counts[hour_label] += 1

    total_confirmed = len(confirmed_appts)
    total_enquiries = int(kpis.get("total_enquiries") or 0)
    conversion_pct = (
        round((total_confirmed / total_enquiries) * 100, 1)
        if total_enquiries > 0
        else 0.0
    )

    a1, a2, a3 = st.columns(3)
    a1.metric("Total Confirmed Bookings", total_confirmed)
    a2.metric("Estimated INR Revenue", f"₹{total_revenue_inr:,}")
    a3.metric("Lead-to-Booking Conversion", f"{conversion_pct:.1f}%")

    if not confirmed_appts:
        st.info("No confirmed appointments yet to plot revenue and peak-hour charts.")
        return

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        services_sorted = sorted(
            service_counts.keys(),
            key=lambda name: (service_revenue.get(name, 0), service_counts[name]),
            reverse=True,
        )
        counts_y = [service_counts[name] for name in services_sorted]
        revenues_y = [service_revenue.get(name, 0) for name in services_sorted]

        fig_services = go.Figure(
            data=[
                go.Bar(
                    name="Bookings",
                    x=services_sorted,
                    y=counts_y,
                    yaxis="y",
                    offsetgroup=1,
                    marker_color="#0f766e",
                ),
                go.Bar(
                    name="Est. Revenue (₹)",
                    x=services_sorted,
                    y=revenues_y,
                    yaxis="y2",
                    offsetgroup=2,
                    marker_color="#f59e0b",
                ),
            ]
        )
        fig_services.update_layout(
            title="Bookings & Estimated Revenue (₹) by Service",
            barmode="group",
            yaxis={"title": "Bookings"},
            yaxis2={"title": "Revenue (₹)", "overlaying": "y", "side": "right"},
            legend={"orientation": "h", "y": 1.15},
            margin={"l": 20, "r": 20, "t": 55, "b": 40},
            height=340,
        )
        st.plotly_chart(fig_services, use_container_width=True)

    with chart_col2:
        hours_sorted = sorted(hour_counts.keys())
        hour_y = [hour_counts[h] for h in hours_sorted]

        fig_hours = go.Figure(
            data=[
                go.Bar(
                    name="Bookings",
                    x=hours_sorted,
                    y=hour_y,
                    marker_color="#2563eb",
                    text=hour_y,
                    textposition="auto",
                )
            ]
        )
        fig_hours.update_layout(
            title="Bookings by Hour of Day (Peak Reception Hours)",
            xaxis={"title": "Hour (IST)"},
            yaxis={"title": "Confirmed Bookings"},
            margin={"l": 20, "r": 20, "t": 55, "b": 40},
            height=340,
        )
        st.plotly_chart(fig_hours, use_container_width=True)


def render_onboarding_wizard() -> None:
    """Render Self-Serve Multi-Business Onboarding Wizard inside Tab 2."""
    with st.expander("➕ Add New Business Profile (SaaS Onboarding)"):
        st.caption(
            "Launch an AI Receptionist for a new clinic, salon, or studio in seconds. "
            "Saved directly to `data/businesses.json`."
        )
        with st.form("saas_onboarding_form", clear_on_submit=False):
            c1, c2, c3 = st.columns(3)
            biz_id = c1.text_input("Business ID *", placeholder="e.g. zenith_physio")
            biz_name = c2.text_input("Business Name *", placeholder="e.g. Zenith Physio Care, Hyderabad")
            category = c3.text_input("Category *", placeholder="e.g. Physiotherapy & Rehab")

            c4, c5, c6 = st.columns(3)
            phone = c4.text_input("Phone *", placeholder="+91 40 2300 4455")
            whatsapp = c5.text_input("WhatsApp Number *", placeholder="+91 98480 44550")
            owner_email = c6.text_input("Owner Alert Email *", placeholder="owner@zenithphysio.in")

            address = st.text_input(
                "Clinic / Studio Address *",
                placeholder="Plot 18, Madhapur, Hyderabad, Telangana 500081",
            )

            h1, h2, h3, h4 = st.columns(4)
            open_time = h1.text_input("Open Time (HH:MM)", value="09:30")
            close_time = h2.text_input("Close Time (HH:MM)", value="20:00")
            break_window = h3.text_input("Break Window (optional)", placeholder="13:30-14:30")
            slot_mins = h4.number_input("Slot Duration (mins)", min_value=10, max_value=180, value=30, step=5)

            closed_days_raw = st.text_input(
                "Closed Days (optional, comma-separated)",
                placeholder="e.g. sunday",
            )
            staff_raw = st.text_input(
                "Doctors / Staff (comma-separated)",
                placeholder="Dr. Kavya Rao, Dr. Arjun Mehta",
            )
            services_raw = st.text_area(
                "Services & INR Prices (`Name:PriceINR`, comma-separated) *",
                placeholder="General Consultation:500, Physiotherapy Session:1200, Sports Rehab:1800",
                height=80,
            )

            submitted = st.form_submit_button("Create & Launch Business AI", type="primary")
            if submitted:
                if not all([biz_id.strip(), biz_name.strip(), category.strip(), address.strip(), phone.strip(), whatsapp.strip(), owner_email.strip()]):
                    st.error("Please fill in all required (*) business fields.")
                    return
                try:
                    parsed_services = parse_services_input(services_raw)
                except ValueError as exc:
                    st.error(str(exc))
                    return

                closed_days = [
                    d.strip().lower()
                    for d in closed_days_raw.split(",")
                    if d.strip()
                ]
                staff_list = [s.strip() for s in staff_raw.split(",") if s.strip()]
                payload = {
                    "business_id": biz_id.strip(),
                    "name": biz_name.strip(),
                    "category": category.strip(),
                    "address": address.strip(),
                    "phone": phone.strip(),
                    "whatsapp_number": whatsapp.strip(),
                    "owner_email": owner_email.strip(),
                    "working_hours": {
                        "open": open_time.strip() or "09:30",
                        "close": close_time.strip() or "20:00",
                        "closed_days": closed_days,
                    },
                    "break_window": break_window.strip() or None,
                    "slot_duration_minutes": int(slot_mins),
                    "services": parsed_services,
                    "staff": staff_list,
                }
                try:
                    created = api_post("/businesses", payload)
                    st.session_state["pending_business_select"] = created["name"]
                    st.success(f"Created '{created['name']}'! Switching active business...")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Onboarding failed: {exc}")


def render_dashboard_tab(businesses: list[dict[str, Any]], selected_biz: dict[str, Any]) -> None:
    """Render Tab 2: Business Owner Dashboard with KPIs, Searchable Table, CSV Export, and Appointments."""
    st.subheader("Business Owner Dashboard")
    st.caption("Real-time enquiry tracking, confirmed appointments schedule, and human escalation queue.")

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns([1.4, 1.1, 1.6, 0.7])
    with filter_col1:
        scope_options = {
            f"Current: {selected_biz['name']}": selected_biz["id"],
            "All Businesses": "all",
        }
        scope_label = st.selectbox("Business Scope", options=list(scope_options.keys()))
        scope_id = scope_options[scope_label]

    with filter_col2:
        status_filter = st.selectbox(
            "Intent Status",
            options=["All", "Inquiry", "Ready to Book", "Booked", "Needs Human"],
        )

    with filter_col3:
        search_query = st.text_input(
            "Search Leads",
            placeholder="Search by name, phone, service, or summary...",
        )

    with filter_col4:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("Refresh", use_container_width=True)

    try:
        dashboard_data = api_get(
            "/leads",
            params={
                "business_id": scope_id,
                "status": status_filter,
                "search": search_query,
            },
        )
    except Exception as exc:
        st.error(f"Could not load leads from backend: {exc}")
        return

    kpis = dashboard_data.get("kpis", {})
    leads = dashboard_data.get("leads", [])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Enquiries", kpis.get("total_enquiries", 0))
    m2.metric("Ready to Book", kpis.get("ready_to_book", 0))
    m3.metric("Booked Appointments", kpis.get("booked_appointments", 0))
    m4.metric("Escalations (Needs Human)", kpis.get("escalations", 0))

    st.divider()
    render_analytics_section(businesses, scope_id, kpis)
    st.divider()
    render_appointments_section(scope_id)
    st.divider()
    render_reminders_section(scope_id)
    st.divider()
    render_onboarding_wizard()
    st.divider()

    st.markdown("### Customer Leads & Enquiries")
    if not leads:
        st.info("No leads match the current filters yet. Chat in Tab 1 to capture leads!")
    else:
        rows = []
        for item in leads:
            row = {
                "Name": item.get("customer_name") or "—",
                "Phone": item.get("customer_phone") or "—",
                "Service": item.get("service_requested") or "—",
                "Intent Status": item.get("lead_status") or "Inquiry",
                "Summary": item.get("summary") or "—",
                "Timestamp": format_ist_timestamp(item.get("updated_at") or item.get("created_at") or ""),
            }
            if scope_id == "all":
                row = {"Business": item.get("business_name", ""), **row}
            rows.append(row)

        render_leads_table(rows)

        csv_bytes = build_leads_csv(rows)
        file_slug = "all_businesses" if scope_id == "all" else scope_id
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name=f"mforge_leads_{file_slug}.csv",
            mime="text/csv",
            type="primary",
        )

    st.divider()
    render_notifications_section(scope_id)


def main() -> None:
    st.set_page_config(
        page_title="M-Forge AI Receptionist",
        page_icon="🤖",
        layout="wide",
    )

    health: Optional[dict[str, Any]] = None
    businesses: list[dict[str, Any]] = []

    try:
        health = api_get("/health")  # type: ignore[assignment]
        businesses = api_get("/businesses")  # type: ignore[assignment]
    except Exception as exc:
        st.title("M-Forge AI Receptionist")
        st.caption("Building Software & Intelligent Systems")
        st.error(
            f"Unable to connect to the FastAPI backend at `{BACKEND_URL}`.\n\n"
            f"Error: `{exc}`\n\n"
            "Start the backend server first using:\n"
            "`uvicorn backend.main:app --reload`"
        )
        st.stop()

    if not businesses:
        st.warning("No business profiles found in data/businesses.json.")
        st.stop()

    selected_biz = render_sidebar(businesses, health)

    st.markdown("# M-Forge AI Receptionist")
    st.caption("Building Software & Intelligent Systems  •  Multi-Business SaaS Receptionist MVP")

    tab1, tab2 = st.tabs(
        ["💬 Customer Receptionist Widget", "📊 Business Owner Dashboard"]
    )
    with tab1:
        render_receptionist_tab(selected_biz)
    with tab2:
        render_dashboard_tab(businesses, selected_biz)


if __name__ == "__main__":
    main()
