"""FastAPI backend for M-Forge AI Receptionist."""

from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.ai_service import (
    AIConfigurationError,
    AIServiceError,
    generate_receptionist_reply,
    is_ai_configured,
    is_gemini_configured,
    is_omniroute_configured,
)
from backend.database import (
    Appointment,
    Lead,
    NotificationLog,
    get_db,
    init_db,
    query_appointments,
    query_leads,
    query_notifications,
    upsert_lead,
)
from backend.knowledge import (
    add_business_profile,
    get_business_by_id,
    load_businesses,
    normalize_working_hours_payload,
)
from backend.notification_service import (
    notify_appointment_cancelled,
    notify_booking_cancelled,
    notify_booking_confirmed,
    notify_booking_updated,
    notify_escalation_alert,
)
from backend.scheduler import (
    cancel_appointment as scheduler_cancel_appointment,
    cancel_appointment_by_id,
    now_in_ist,
    reschedule_appointment as scheduler_reschedule_appointment,
)
from backend.tts_service import (
    synthesize_speech_base64,
    synthesize_speech_bytes,
)
from backend.schemas import (
    AppointmentOut,
    AppointmentsListResponse,
    BusinessCreateRequest,
    CancelAppointmentRequest,
    ChatRequest,
    ChatResponse,
    KPIStats,
    LeadOut,
    LeadsDashboardResponse,
    NotificationLogOut,
    NotificationsListResponse,
    RescheduleAppointmentRequest,
    UpcomingReminderOut,
    UpcomingRemindersResponse,
    build_whatsapp_receipt_url,
    build_whatsapp_reminder_url,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure SQLite/PostgreSQL schema exists at server startup."""
    init_db()
    yield


app = FastAPI(
    title="M-Forge AI Receptionist API",
    description="Building Software & Intelligent Systems — Multi-business AI Receptionist V5",
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict:
    """Service health and AI provider configuration status."""
    return {
        "status": "ok",
        "version": "5.0.0",
        "service": "M-Forge AI Receptionist",
        "tagline": "Building Software & Intelligent Systems",
        "ai_configured": is_ai_configured(),
        "omniroute_configured": is_omniroute_configured(),
        "gemini_configured": is_gemini_configured(),
    }


@app.get("/businesses")
def list_businesses() -> list[dict]:
    """Return all configured business profiles."""
    try:
        return load_businesses()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/businesses/{business_id}")
def get_business(business_id: str) -> dict:
    """Return a single business profile by ID."""
    business = get_business_by_id(business_id)
    if not business:
        raise HTTPException(status_code=404, detail=f"Business '{business_id}' not found.")
    return business


@app.post("/businesses", status_code=status.HTTP_201_CREATED)
def create_business(payload: BusinessCreateRequest) -> dict:
    """Onboard a new business profile, persist to businesses.json, and reload registry."""
    clean_id = re.sub(r"[^a-z0-9_-]+", "_", payload.business_id.strip().lower()).strip("_")
    if not clean_id:
        raise HTTPException(status_code=400, detail="Invalid business_id.")

    hours_display, structured_working_hours = normalize_working_hours_payload(
        payload.working_hours,
        break_window=payload.break_window,
    )
    availability_label = (
        hours_display.get("open_hours")
        or hours_display.get("monday_to_sunday")
        or hours_display.get("schedule")
        or "Business working hours"
    )
    profile = {
        "id": clean_id,
        "name": payload.name.strip(),
        "category": payload.category.strip(),
        "owner_email": payload.owner_email.strip(),
        "location": {
            "address": payload.address.strip(),
            "landmark": "",
            "city": "Hyderabad",
        },
        "contact": {
            "phone": payload.phone.strip(),
            "whatsapp": payload.whatsapp_number.strip(),
            "email": payload.owner_email.strip(),
        },
        "hours": hours_display,
        "slot_duration_minutes": payload.slot_duration_minutes,
        "working_hours": structured_working_hours,
        "services": [
            {
                "name": svc.name.strip(),
                "price_inr": svc.price_inr,
                "duration_mins": svc.duration_mins,
                "description": (
                    svc.description or f"{svc.name.strip()} at {payload.name.strip()}"
                ).strip(),
            }
            for svc in payload.services
        ],
        "doctors": [
            {
                "name": staff_name.strip(),
                "qualification": "Specialist",
                "experience_years": 5,
                "specialization": payload.category.strip(),
                "availability": availability_label,
            }
            for staff_name in payload.staff
            if staff_name.strip()
        ],
        "policies": {
            "cancellation_rescheduling": "Appointments can be rescheduled or cancelled prior to the scheduled slot.",
            "payment_methods": "UPI, Credit/Debit Cards, and Cash.",
        },
        "faqs": [],
    }
    try:
        return add_business_profile(profile)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/tts")
async def text_to_speech(
    text: str = Query(..., min_length=1, max_length=2000),
    lang: str = Query(default="en-IN"),
    stream: bool = Query(default=False),
):
    """Synthesize neural MP3 audio via edge-tts (base64 JSON or raw audio/mpeg stream)."""
    if stream:
        audio_bytes = await synthesize_speech_bytes(text, language=lang)
        if not audio_bytes:
            return Response(status_code=204)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Cache-Control": "no-store"},
        )
    audio_b64 = await synthesize_speech_base64(text, language=lang)
    return {"audio_base64": audio_b64, "language": lang}


@app.post("/chat", response_model=ChatResponse)
def chat_with_receptionist(
    payload: ChatRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Handle a customer message, run AI + scheduler tools, upsert lead, and dispatch alerts."""
    req_start = time.perf_counter()
    exec_path = "error"
    try:
        business = get_business_by_id(payload.business_id)
        if not business:
            exec_path = "not_found"
            raise HTTPException(
                status_code=404,
                detail=f"Business '{payload.business_id}' not found.",
            )

        try:
            ai_result = generate_receptionist_reply(
                business=business,
                message=payload.message,
                history=payload.history,
                db=db,
                session_id=payload.session_id,
            )
        except AIConfigurationError as exc:
            exec_path = "config_error"
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except AIServiceError as exc:
            exec_path = "ai_error"
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        exec_path = getattr(ai_result, "execution_path", "ai")

        lead_saved = False
        lead_id: Optional[int] = None
        confirmation_id: Optional[int] = getattr(ai_result, "confirmation_id", None)
        whatsapp_receipt_url: Optional[str] = None

        should_upsert = bool(
            ai_result.customer_phone
            or ai_result.customer_name
            or ai_result.save_lead
            or confirmation_id is not None
        )
        if should_upsert:
            summary_text = ai_result.lead_summary or f"{ai_result.lead_status}: {payload.message[:140]}"
            saved = upsert_lead(
                db,
                business_id=business["id"],
                business_name=business["name"],
                session_id=payload.session_id,
                customer_name=ai_result.customer_name,
                customer_phone=ai_result.customer_phone,
                service_requested=ai_result.service_requested,
                lead_status=ai_result.lead_status,
                summary=summary_text,
            )
            lead_saved = True
            lead_id = saved.id

        db_bind = db.get_bind()
        rescheduled_record = getattr(ai_result, "rescheduled_record", None)
        cancelled_record = getattr(ai_result, "cancelled_record", None)

        if rescheduled_record and rescheduled_record.get("success"):
            whatsapp_receipt_url = rescheduled_record.get("whatsapp_receipt_url")
            background_tasks.add_task(
                notify_booking_updated,
                business,
                appointment_id=rescheduled_record["appointment_id"],
                lead_id=lead_id,
                customer_name=rescheduled_record["customer_name"],
                customer_phone=rescheduled_record["customer_phone"],
                service=rescheduled_record["service"],
                appointment_date=rescheduled_record["appointment_date"],
                time_slot=rescheduled_record["time_slot"],
                previous_date=rescheduled_record.get("previous_date"),
                previous_time=rescheduled_record.get("previous_time"),
                db_bind=db_bind,
            )
        elif confirmation_id is not None:
            booked_appt = (
                db.query(Appointment).filter(Appointment.id == confirmation_id).first()
            )
            if booked_appt is not None:
                whatsapp_receipt_url = build_whatsapp_receipt_url(
                    phone=booked_appt.customer_phone,
                    business_name=business["name"],
                    customer_name=booked_appt.customer_name,
                    service=booked_appt.service,
                    appointment_date=booked_appt.appointment_date,
                    time_slot=booked_appt.time_slot,
                    confirmation_id=booked_appt.id,
                )
                background_tasks.add_task(
                    notify_booking_confirmed,
                    business,
                    appointment_id=booked_appt.id,
                    lead_id=lead_id,
                    customer_name=booked_appt.customer_name,
                    customer_phone=booked_appt.customer_phone,
                    service=booked_appt.service,
                    appointment_date=booked_appt.appointment_date,
                    time_slot=booked_appt.time_slot,
                    db_bind=db_bind,
                )
            else:
                whatsapp_receipt_url = build_whatsapp_receipt_url(
                    phone=ai_result.customer_phone,
                    business_name=business["name"],
                    customer_name=ai_result.customer_name or "Customer",
                    service=ai_result.service_requested or "Appointment",
                    appointment_date="Confirmed",
                    time_slot="Scheduled",
                    confirmation_id=confirmation_id,
                )
                background_tasks.add_task(
                    notify_booking_confirmed,
                    business,
                    appointment_id=confirmation_id,
                    lead_id=lead_id,
                    customer_name=ai_result.customer_name or "Customer",
                    customer_phone=ai_result.customer_phone or "Not provided",
                    service=ai_result.service_requested or "Appointment",
                    appointment_date="Scheduled",
                    time_slot="Confirmed",
                    db_bind=db_bind,
                )

        if cancelled_record and cancelled_record.get("success"):
            background_tasks.add_task(
                notify_booking_cancelled,
                business,
                appointment_id=cancelled_record["appointment_id"],
                lead_id=lead_id,
                customer_name=cancelled_record["customer_name"],
                customer_phone=cancelled_record["customer_phone"],
                service=cancelled_record["service"],
                appointment_date=cancelled_record["appointment_date"],
                time_slot=cancelled_record["time_slot"],
                db_bind=db_bind,
            )

        if ai_result.lead_status == "Needs Human":
            background_tasks.add_task(
                notify_escalation_alert,
                business,
                lead_id=lead_id,
                customer_name=ai_result.customer_name,
                customer_phone=ai_result.customer_phone,
                service_requested=ai_result.service_requested,
                lead_summary=ai_result.lead_summary,
                customer_message=payload.message,
                db_bind=db_bind,
            )

        return ChatResponse(
            reply_text=ai_result.reply_text,
            customer_name=ai_result.customer_name,
            customer_phone=ai_result.customer_phone,
            service_requested=ai_result.service_requested,
            lead_status=ai_result.lead_status,
            save_lead=ai_result.save_lead,
            lead_summary=ai_result.lead_summary,
            business_id=business["id"],
            business_name=business["name"],
            lead_saved=lead_saved,
            lead_id=lead_id,
            confirmation_id=confirmation_id,
            whatsapp_receipt_url=whatsapp_receipt_url,
            audio_base64=None,
        )
    finally:
        elapsed_ms = (time.perf_counter() - req_start) * 1000.0
        print(f"[TIMING] path={exec_path} elapsed_ms={elapsed_ms:.2f}")


@app.get("/leads", response_model=LeadsDashboardResponse)
def list_leads(
    business_id: Optional[str] = Query(default=None, description="Business ID or 'all'"),
    status: Optional[str] = Query(default=None, description="Filter by lead_status"),
    search: Optional[str] = Query(default=None, description="Search name, phone, service, or summary"),
    db: Session = Depends(get_db),
) -> LeadsDashboardResponse:
    """Return KPI metrics and searchable leads for the Business Owner Dashboard."""
    scope_leads: list[Lead] = query_leads(db, business_id=business_id)
    kpis = KPIStats(
        total_enquiries=len(scope_leads),
        ready_to_book=sum(1 for item in scope_leads if item.lead_status == "Ready to Book"),
        booked_appointments=sum(1 for item in scope_leads if item.lead_status == "Booked"),
        escalations=sum(1 for item in scope_leads if item.lead_status == "Needs Human"),
    )

    filtered_leads = query_leads(
        db,
        business_id=business_id,
        status=status,
        search=search,
    )

    return LeadsDashboardResponse(
        kpis=kpis,
        leads=[LeadOut.model_validate(item) for item in filtered_leads],
    )


def _serialize_appointment(appt: Appointment, biz_names: dict[str, str]) -> AppointmentOut:
    biz_name = biz_names.get(appt.business_id, appt.business_id)
    whatsapp_url = (
        build_whatsapp_receipt_url(
            phone=appt.customer_phone,
            business_name=biz_name,
            customer_name=appt.customer_name,
            service=appt.service,
            appointment_date=appt.appointment_date,
            time_slot=appt.time_slot,
            confirmation_id=appt.id,
        )
        if appt.status == "Confirmed"
        else None
    )
    return AppointmentOut(
        id=appt.id,
        business_id=appt.business_id,
        business_name=biz_name,
        customer_name=appt.customer_name,
        customer_phone=appt.customer_phone,
        service=appt.service,
        appointment_date=appt.appointment_date,
        time_slot=appt.time_slot,
        status=appt.status,
        whatsapp_url=whatsapp_url,
        created_at=appt.created_at,
    )


@app.get("/appointments", response_model=AppointmentsListResponse)
def list_appointments(
    business_id: Optional[str] = Query(default=None, description="Business ID or 'all'"),
    date: Optional[str] = Query(default=None, description="Filter by YYYY-MM-DD appointment date"),
    status: Optional[str] = Query(default=None, description="Filter by status (Confirmed, Cancelled, All)"),
    db: Session = Depends(get_db),
) -> AppointmentsListResponse:
    """List appointments filtered by business, date, and status."""
    biz_names = {b["id"]: b["name"] for b in load_businesses()}
    rows = query_appointments(
        db,
        business_id=business_id,
        date_str=date,
        status=status,
    )
    return AppointmentsListResponse(
        appointments=[_serialize_appointment(item, biz_names) for item in rows]
    )


@app.patch("/appointments/{appointment_id}/cancel", response_model=AppointmentOut)
def cancel_appointment(
    appointment_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> AppointmentOut:
    """Cancel a confirmed appointment by ID, free up its slot, and notify the owner."""
    existing = db.query(Appointment).filter(Appointment.id == appointment_id).first()
    if not existing:
        raise HTTPException(
            status_code=404,
            detail=f"Appointment #{appointment_id} not found.",
        )
    was_confirmed = existing.status == "Confirmed"

    appt = cancel_appointment_by_id(appointment_id, db=db)
    if not appt:
        raise HTTPException(
            status_code=404,
            detail=f"Appointment #{appointment_id} not found.",
        )

    if was_confirmed:
        business = get_business_by_id(appt.business_id) or {
            "id": appt.business_id,
            "name": appt.business_id,
        }
        background_tasks.add_task(
            notify_appointment_cancelled,
            business,
            appointment_id=appt.id,
            customer_name=appt.customer_name,
            customer_phone=appt.customer_phone,
            service=appt.service,
            appointment_date=appt.appointment_date,
            time_slot=appt.time_slot,
            db_bind=db.get_bind(),
        )

    biz_names = {b["id"]: b["name"] for b in load_businesses()}
    return _serialize_appointment(appt, biz_names)


@app.post("/appointments/reschedule")
def reschedule_customer_appointment(
    payload: RescheduleAppointmentRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """Reschedule a customer's upcoming appointment and notify the business owner."""
    business = get_business_by_id(payload.business_id)
    if not business:
        raise HTTPException(status_code=404, detail=f"Business '{payload.business_id}' not found.")

    result = scheduler_reschedule_appointment(
        db,
        payload.business_id,
        payload.customer_phone,
        payload.new_date_str,
        payload.new_time_str,
        appointment_id=payload.appointment_id,
    )
    if not result.get("success"):
        err = result.get("error", "Unable to reschedule appointment.")
        code = (
            404
            if "no active" in err.lower()
            else (409 if "unavailable" in err.lower() or "already booked" in err.lower() else 400)
        )
        raise HTTPException(status_code=code, detail=err)

    background_tasks.add_task(
        notify_booking_updated,
        business,
        appointment_id=result["appointment_id"],
        customer_name=result["customer_name"],
        customer_phone=result["customer_phone"],
        service=result["service"],
        appointment_date=result["appointment_date"],
        time_slot=result["time_slot"],
        previous_date=result.get("previous_date"),
        previous_time=result.get("previous_time"),
        db_bind=db.get_bind(),
    )
    return result


@app.post("/appointments/cancel")
def cancel_customer_appointment(
    payload: CancelAppointmentRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """Cancel a customer's upcoming appointment, free its slot, and notify the owner."""
    business = get_business_by_id(payload.business_id)
    if not business:
        raise HTTPException(status_code=404, detail=f"Business '{payload.business_id}' not found.")

    result = scheduler_cancel_appointment(
        db,
        payload.business_id,
        payload.customer_phone,
        appointment_id=payload.appointment_id,
    )
    if not result.get("success"):
        err = result.get("error", "Unable to cancel appointment.")
        code = 404 if "no active" in err.lower() else 400
        raise HTTPException(status_code=code, detail=err)

    background_tasks.add_task(
        notify_booking_cancelled,
        business,
        appointment_id=result["appointment_id"],
        customer_name=result["customer_name"],
        customer_phone=result["customer_phone"],
        service=result["service"],
        appointment_date=result["appointment_date"],
        time_slot=result["time_slot"],
        db_bind=db.get_bind(),
    )
    return result


@app.get("/notifications", response_model=NotificationsListResponse)
def list_notifications(
    business_id: Optional[str] = Query(default=None, description="Business ID or 'all'"),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> NotificationsListResponse:
    """Return owner alert & notification audit logs."""
    biz_names = {b["id"]: b["name"] for b in load_businesses()}
    rows: list[NotificationLog] = query_notifications(
        db,
        business_id=business_id,
        limit=limit,
    )
    items = [
        NotificationLogOut(
            id=row.id,
            business_id=row.business_id,
            business_name=biz_names.get(row.business_id, row.business_id),
            appointment_id=row.appointment_id,
            lead_id=row.lead_id,
            event_type=row.event_type,
            channel=row.channel,
            recipient=row.recipient,
            subject=row.subject,
            status=row.status,
            detail=row.detail,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return NotificationsListResponse(notifications=items)


@app.get("/reminders/upcoming", response_model=UpcomingRemindersResponse)
def list_upcoming_reminders(
    business_id: Optional[str] = Query(default=None, description="Business ID or 'all'"),
    db: Session = Depends(get_db),
) -> UpcomingRemindersResponse:
    """Return tomorrow's (IST) confirmed appointments with pre-filled WhatsApp reminder links."""
    tomorrow_str = (now_in_ist() + timedelta(days=1)).strftime("%Y-%m-%d")
    biz_names = {b["id"]: b["name"] for b in load_businesses()}
    rows = query_appointments(
        db,
        business_id=business_id,
        date_str=tomorrow_str,
        status="Confirmed",
    )
    reminders = [
        UpcomingReminderOut(
            appointment_id=appt.id,
            business_id=appt.business_id,
            business_name=biz_names.get(appt.business_id, appt.business_id),
            customer_name=appt.customer_name,
            customer_phone=appt.customer_phone,
            service=appt.service,
            appointment_date=appt.appointment_date,
            time_slot=appt.time_slot,
            whatsapp_reminder_url=build_whatsapp_reminder_url(
                phone=appt.customer_phone,
                business_name=biz_names.get(appt.business_id, appt.business_id),
                customer_name=appt.customer_name,
                service=appt.service,
                appointment_date=appt.appointment_date,
                time_slot=appt.time_slot,
                confirmation_id=appt.id,
            ),
        )
        for appt in rows
    ]
    return UpcomingRemindersResponse(date=tomorrow_str, reminders=reminders)
