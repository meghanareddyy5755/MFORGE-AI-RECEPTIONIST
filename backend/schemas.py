"""Pydantic schemas for Gemini Structured Outputs, API requests, and responses."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Optional
from urllib.parse import quote

from pydantic import BaseModel, Field

LeadStatus = Literal["Inquiry", "Ready to Book", "Booked", "Needs Human"]


def normalize_indian_phone(raw_phone: Optional[str]) -> Optional[str]:
    """Normalize an Indian 10-digit mobile number if present, otherwise return None."""
    if not raw_phone:
        return None
    digits = re.sub(r"\D", "", raw_phone)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10 and digits[0] in {"6", "7", "8", "9"}:
        return digits
    if len(digits) == 10:
        return digits
    return None


def build_whatsapp_url(phone: Optional[str], message: str) -> Optional[str]:
    """Build a formatted Indian click-to-chat WhatsApp URL (https://wa.me/91<10digits>?text=...)."""
    digits = normalize_indian_phone(phone)
    if not digits:
        return None
    return f"https://wa.me/91{digits}?text={quote(message, safe='')}"


def build_whatsapp_receipt_url(
    *,
    phone: Optional[str],
    business_name: str,
    customer_name: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    confirmation_id: int,
) -> Optional[str]:
    """Build a WhatsApp booking confirmation receipt link for an Indian mobile number."""
    msg = (
        f"Namaste {customer_name}! Your appointment at {business_name} is confirmed.\n"
        f"Confirmation ID: #{confirmation_id}\n"
        f"Service: {service}\n"
        f"Date: {appointment_date}\n"
        f"Time: {time_slot} IST\n"
        f"Reply here if you need to reschedule. Thank you!"
    )
    return build_whatsapp_url(phone, msg)


def build_whatsapp_reminder_url(
    *,
    phone: Optional[str],
    business_name: str,
    customer_name: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    confirmation_id: int,
) -> Optional[str]:
    """Build a WhatsApp next-day appointment reminder link for an Indian mobile number."""
    msg = (
        f"Hi {customer_name}, friendly reminder from {business_name} about your appointment tomorrow!\n"
        f"Booking ID: #{confirmation_id}\n"
        f"Service: {service}\n"
        f"Date: {appointment_date}\n"
        f"Time: {time_slot} IST\n"
        f"Please arrive 10 minutes early. See you soon!"
    )
    return build_whatsapp_url(phone, msg)


class ReceptionistAIResponse(BaseModel):
    """Structured output contract enforced on Gemini."""

    reply_text: str = Field(
        ...,
        description="Helpful, polite receptionist reply grounded strictly in the business JSON and live tool outputs.",
    )
    customer_name: Optional[str] = Field(
        default=None,
        description="Customer's full or first name if shared anywhere in the conversation; else null.",
    )
    customer_phone: Optional[str] = Field(
        default=None,
        description="Customer's 10-digit Indian mobile number (digits only) if shared; else null.",
    )
    service_requested: Optional[str] = Field(
        default=None,
        description="Specific service or treatment requested by the customer; else null.",
    )
    lead_status: LeadStatus = Field(
        default="Inquiry",
        description="Lead intent classification: 'Inquiry', 'Ready to Book', 'Booked', or 'Needs Human'.",
    )
    save_lead: bool = Field(
        default=False,
        description="True whenever customer_name or customer_phone is captured, or status is 'Ready to Book', 'Booked', or 'Needs Human'.",
    )
    lead_summary: Optional[str] = Field(
        default=None,
        description="Concise 1-sentence owner-facing summary of the customer's enquiry, booking confirmation, or escalation reason.",
    )


class ChatMessage(BaseModel):
    """Single message turn in the conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Payload sent from Streamlit widget to FastAPI /chat endpoint."""

    business_id: str = Field(..., min_length=1)
    session_id: Optional[str] = Field(default=None)
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    language: str = Field(default="en-IN")


class ChatResponse(ReceptionistAIResponse):
    """API response returned to the client after AI generation and lead persistence."""

    business_id: str
    business_name: str
    lead_saved: bool = False
    lead_id: Optional[int] = None
    confirmation_id: Optional[int] = None
    whatsapp_receipt_url: Optional[str] = None
    audio_base64: Optional[str] = None


class LeadOut(BaseModel):
    """Serialized lead item for the Business Owner Dashboard."""

    id: int
    business_id: str
    business_name: str
    session_id: Optional[str] = None
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    service_requested: Optional[str] = None
    lead_status: str
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class KPIStats(BaseModel):
    """Dashboard KPI summary counts."""

    total_enquiries: int
    ready_to_book: int
    booked_appointments: int = 0
    escalations: int


class LeadsDashboardResponse(BaseModel):
    """Combined KPI metrics and filtered lead rows."""

    kpis: KPIStats
    leads: list[LeadOut]


class AppointmentOut(BaseModel):
    """Serialized appointment item for the Business Owner Dashboard."""

    id: int
    business_id: str
    business_name: Optional[str] = None
    customer_name: str
    customer_phone: str
    service: str
    appointment_date: str
    time_slot: str
    status: str
    whatsapp_url: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class AppointmentsListResponse(BaseModel):
    """List of appointments returned by GET /appointments."""

    appointments: list[AppointmentOut]


class NotificationLogOut(BaseModel):
    """Serialized notification log record for the Business Owner Dashboard."""

    id: int
    business_id: str
    business_name: Optional[str] = None
    appointment_id: Optional[int] = None
    lead_id: Optional[int] = None
    event_type: str
    channel: str
    recipient: str
    subject: str
    status: str
    detail: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class NotificationsListResponse(BaseModel):
    """List of notification logs returned by GET /notifications."""

    notifications: list[NotificationLogOut]


class UpcomingReminderOut(BaseModel):
    """Confirmed appointment scheduled for tomorrow (IST) with WhatsApp reminder URL."""

    appointment_id: int
    business_id: str
    business_name: str
    customer_name: str
    customer_phone: str
    service: str
    appointment_date: str
    time_slot: str
    whatsapp_reminder_url: Optional[str] = None


class UpcomingRemindersResponse(BaseModel):
    """Tomorrow's IST reminder queue returned by GET /reminders/upcoming."""

    date: str
    reminders: list[UpcomingReminderOut]


class RescheduleAppointmentRequest(BaseModel):
    """Payload for POST /appointments/reschedule."""

    business_id: str = Field(..., min_length=1)
    customer_phone: str = Field(..., min_length=10)
    new_date_str: str = Field(..., min_length=10, max_length=10)
    new_time_str: str = Field(..., min_length=4, max_length=20)
    appointment_id: Optional[int] = None


class CancelAppointmentRequest(BaseModel):
    """Payload for POST /appointments/cancel."""

    business_id: str = Field(..., min_length=1)
    customer_phone: str = Field(..., min_length=10)
    appointment_id: Optional[int] = None


class BusinessServiceInput(BaseModel):
    """Service entry in POST /businesses onboarding payload."""

    name: str = Field(..., min_length=1, max_length=150)
    price_inr: int = Field(..., ge=0)
    duration_mins: int = Field(default=30, ge=5, le=480)
    description: Optional[str] = None


class BusinessCreateRequest(BaseModel):
    """Self-serve multi-business onboarding payload for POST /businesses."""

    business_id: str = Field(..., min_length=2, max_length=80)
    name: str = Field(..., min_length=2, max_length=200)
    category: str = Field(..., min_length=2, max_length=150)
    address: str = Field(..., min_length=3, max_length=300)
    phone: str = Field(..., min_length=5, max_length=40)
    whatsapp_number: str = Field(..., min_length=5, max_length=40)
    owner_email: str = Field(..., min_length=5, max_length=200)
    working_hours: dict | str = Field(
        default_factory=lambda: {"open": "09:30", "close": "20:00", "closed_days": []}
    )
    break_window: Optional[str] = Field(default=None)
    slot_duration_minutes: int = Field(default=30, ge=10, le=180)
    services: list[BusinessServiceInput] = Field(..., min_length=1)
    staff: list[str] = Field(default_factory=list)
