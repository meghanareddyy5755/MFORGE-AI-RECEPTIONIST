"""Built-in SQLite smart appointment scheduler for M-Forge AI Receptionist."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database import Appointment, SessionLocal, upsert_lead
from backend.knowledge import get_business_by_id
from backend.schemas import build_whatsapp_receipt_url, normalize_indian_phone

IST_TZ = ZoneInfo("Asia/Kolkata")
WEEKDAY_NAMES = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def now_in_ist() -> datetime:
    """Return current timezone-aware datetime in IST (Asia/Kolkata)."""
    return datetime.now(IST_TZ)


def _parse_date(date_str: str) -> date:
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid date '{date_str}'. Expected YYYY-MM-DD format.") from exc


def _parse_hhmm(value: str) -> time:
    return datetime.strptime(value.strip(), "%H:%M").time()


def normalize_time_slot(raw_slot: str) -> str:
    """Normalize time strings like '14:30', '2:30 PM', or '09:30 AM' to 'HH:MM'."""
    cleaned = " ".join(raw_slot.strip().upper().split())
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%H:%M")
        except ValueError:
            continue
    raise ValueError(
        f"Invalid time_slot '{raw_slot}'. Expected 24-hour HH:MM (e.g., '14:30') or '02:30 PM'."
    )


def _generate_business_day_slots(business: dict[str, Any], target_date: date) -> list[str]:
    """Generate all configured slots for a business on a specific weekday."""
    working_hours = business.get("working_hours")
    if not isinstance(working_hours, dict):
        return []

    weekday_name = WEEKDAY_NAMES[target_date.weekday()]
    closed_days = {str(d).strip().lower() for d in working_hours.get("closed_days", [])}
    if weekday_name in closed_days:
        return []

    if weekday_name in working_hours:
        day_cfg = working_hours.get(weekday_name)
    elif "open" in working_hours and "close" in working_hours:
        day_cfg = working_hours
    else:
        day_cfg = None

    if not isinstance(day_cfg, dict):
        return []

    open_str = day_cfg.get("open")
    close_str = day_cfg.get("close")
    if not open_str or not close_str:
        return []

    slot_minutes = int(business.get("slot_duration_minutes") or 30)
    if slot_minutes <= 0:
        slot_minutes = 30

    open_dt = datetime.combine(target_date, _parse_hhmm(open_str))
    close_dt = datetime.combine(target_date, _parse_hhmm(close_str))

    break_start_t = _parse_hhmm(day_cfg["break_start"]) if day_cfg.get("break_start") else None
    break_end_t = _parse_hhmm(day_cfg["break_end"]) if day_cfg.get("break_end") else None

    slots: list[str] = []
    cursor = open_dt
    delta = timedelta(minutes=slot_minutes)

    while cursor + delta <= close_dt:
        slot_t = cursor.time()
        in_break = (
            break_start_t is not None
            and break_end_t is not None
            and break_start_t <= slot_t < break_end_t
        )
        if not in_break:
            slots.append(cursor.strftime("%H:%M"))
        cursor += delta

    return slots


def _compute_available_slots(
    db: Session,
    *,
    business: dict[str, Any],
    date_str: str,
    now_ist: Optional[datetime] = None,
) -> list[str]:
    target_date = _parse_date(date_str)
    current_ist = now_ist.astimezone(IST_TZ) if now_ist else now_in_ist()

    if target_date < current_ist.date():
        return []

    candidate_slots = _generate_business_day_slots(business, target_date)
    if not candidate_slots:
        return []

    if target_date == current_ist.date():
        current_time = current_ist.time()
        candidate_slots = [s for s in candidate_slots if _parse_hhmm(s) > current_time]

    booked_rows = (
        db.query(Appointment.time_slot)
        .filter(
            Appointment.business_id == business["id"],
            Appointment.appointment_date == target_date.strftime("%Y-%m-%d"),
            Appointment.status == "Confirmed",
        )
        .all()
    )
    booked_slots = {row[0] for row in booked_rows}
    return [slot for slot in candidate_slots if slot not in booked_slots]


def get_available_slots(
    business_id: str,
    date_str: str,
    *,
    db: Optional[Session] = None,
    now_ist: Optional[datetime] = None,
) -> list[str]:
    """Return available HH:MM appointment slots for a business on `date_str` (YYYY-MM-DD)."""
    business = get_business_by_id(business_id)
    if not business:
        raise ValueError(f"Business '{business_id}' not found.")

    owns_session = db is None
    session = db or SessionLocal()
    try:
        return _compute_available_slots(
            session,
            business=business,
            date_str=date_str,
            now_ist=now_ist,
        )
    finally:
        if owns_session:
            session.close()


def book_appointment(
    business_id: str,
    customer_name: str,
    customer_phone: str,
    service: str,
    date_str: str,
    time_slot: str,
    *,
    db: Optional[Session] = None,
    session_id: Optional[str] = None,
    now_ist: Optional[datetime] = None,
) -> dict[str, Any]:
    """Atomically verify availability, book the appointment, and mark the lead as Booked."""
    business = get_business_by_id(business_id)
    if not business:
        return {"success": False, "error": f"Business '{business_id}' not found."}

    clean_name = " ".join((customer_name or "").strip().split())
    if not clean_name:
        return {"success": False, "error": "Customer name is required to confirm a booking."}

    clean_phone = normalize_indian_phone(customer_phone)
    if not clean_phone:
        return {
            "success": False,
            "error": "A valid 10-digit Indian mobile number is required to confirm a booking.",
        }

    clean_service = " ".join((service or "").strip().split())
    if not clean_service:
        return {"success": False, "error": "Service name is required to confirm a booking."}

    try:
        target_date = _parse_date(date_str).strftime("%Y-%m-%d")
        normalized_slot = normalize_time_slot(time_slot)
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    owns_session = db is None
    session = db or SessionLocal()
    try:
        # Ensure we work inside a transaction boundary so availability check + insert
        # cannot double-book.
        available = _compute_available_slots(
            session,
            business=business,
            date_str=target_date,
            now_ist=now_ist,
        )
        if normalized_slot not in available:
            return {
                "success": False,
                "error": f"Slot {normalized_slot} on {target_date} is unavailable.",
                "available_slots": available,
            }

        appt = Appointment(
            business_id=business_id,
            customer_name=clean_name,
            customer_phone=clean_phone,
            service=clean_service,
            appointment_date=target_date,
            time_slot=normalized_slot,
            status="Confirmed",
        )
        session.add(appt)
        session.flush()

        summary = (
            f"Booked {clean_service} on {target_date} at {normalized_slot} IST "
            f"(Confirmation #{appt.id})."
        )
        upsert_lead(
            session,
            business_id=business_id,
            business_name=business["name"],
            session_id=session_id,
            customer_name=clean_name,
            customer_phone=clean_phone,
            service_requested=clean_service,
            lead_status="Booked",
            summary=summary,
            auto_commit=False,
        )
        session.commit()
        session.refresh(appt)

        return {
            "success": True,
            "confirmation_id": appt.id,
            "appointment_id": appt.id,
            "business_id": business_id,
            "business_name": business["name"],
            "customer_name": appt.customer_name,
            "customer_phone": appt.customer_phone,
            "service": appt.service,
            "appointment_date": appt.appointment_date,
            "time_slot": appt.time_slot,
            "status": appt.status,
            "summary": summary,
        }
    except IntegrityError:
        session.rollback()
        refreshed_available = _compute_available_slots(
            session,
            business=business,
            date_str=target_date,
            now_ist=now_ist,
        )
        return {
            "success": False,
            "error": f"Slot {normalized_slot} on {target_date} was just booked by another customer.",
            "available_slots": refreshed_available,
        }
    finally:
        if owns_session:
            session.close()


def cancel_or_reschedule_appointment(
    business_id: str,
    customer_phone: str,
    *,
    action: str = "cancel",
    appointment_id: Optional[int] = None,
    new_date_str: Optional[str] = None,
    new_time_slot: Optional[str] = None,
    db: Optional[Session] = None,
    now_ist: Optional[datetime] = None,
) -> dict[str, Any]:
    """Cancel or reschedule an existing Confirmed appointment looked up by phone number."""
    business = get_business_by_id(business_id)
    if not business:
        return {"success": False, "error": f"Business '{business_id}' not found."}

    clean_phone = normalize_indian_phone(customer_phone)
    if not clean_phone:
        return {
            "success": False,
            "error": "A valid 10-digit Indian mobile number is required to look up your booking.",
        }

    normalized_action = action.strip().lower()
    if normalized_action not in {"cancel", "reschedule"}:
        return {"success": False, "error": "Action must be 'cancel' or 'reschedule'."}

    owns_session = db is None
    session = db or SessionLocal()
    try:
        query = session.query(Appointment).filter(
            Appointment.business_id == business_id,
            Appointment.customer_phone == clean_phone,
            Appointment.status == "Confirmed",
        )
        if appointment_id is not None:
            query = query.filter(Appointment.id == appointment_id)

        appt = query.order_by(
            Appointment.appointment_date.asc(),
            Appointment.time_slot.asc(),
            Appointment.id.desc(),
        ).first()

        if not appt:
            return {
                "success": False,
                "error": f"No active confirmed appointment found for {clean_phone} at {business['name']}.",
            }

        if normalized_action == "cancel":
            appt.status = "Cancelled"
            summary = (
                f"Cancelled appointment #{appt.id} ({appt.service} on "
                f"{appt.appointment_date} at {appt.time_slot} IST)."
            )
            upsert_lead(
                session,
                business_id=business_id,
                business_name=business["name"],
                session_id=None,
                customer_name=appt.customer_name,
                customer_phone=appt.customer_phone,
                service_requested=appt.service,
                lead_status="Inquiry",
                summary=summary,
                auto_commit=False,
            )
            session.commit()
            session.refresh(appt)
            return {
                "success": True,
                "action": "cancelled",
                "appointment_id": appt.id,
                "status": appt.status,
                "summary": summary,
            }

        # Reschedule flow
        if not new_date_str or not new_time_slot:
            return {
                "success": False,
                "error": "Both new_date_str (YYYY-MM-DD) and new_time_slot (HH:MM) are required to reschedule.",
            }

        try:
            target_date = _parse_date(new_date_str).strftime("%Y-%m-%d")
            normalized_slot = normalize_time_slot(new_time_slot)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        available = _compute_available_slots(
            session,
            business=business,
            date_str=target_date,
            now_ist=now_ist,
        )
        if normalized_slot not in available:
            return {
                "success": False,
                "error": f"Slot {normalized_slot} on {target_date} is unavailable.",
                "available_slots": available,
            }

        old_ref = f"#{appt.id} ({appt.appointment_date} {appt.time_slot})"
        appt.status = "Cancelled"
        session.flush()

        new_appt = Appointment(
            business_id=business_id,
            customer_name=appt.customer_name,
            customer_phone=appt.customer_phone,
            service=appt.service,
            appointment_date=target_date,
            time_slot=normalized_slot,
            status="Confirmed",
        )
        session.add(new_appt)
        session.flush()

        summary = (
            f"Rescheduled from {old_ref} to {target_date} at {normalized_slot} IST "
            f"(Confirmation #{new_appt.id})."
        )
        upsert_lead(
            session,
            business_id=business_id,
            business_name=business["name"],
            session_id=None,
            customer_name=new_appt.customer_name,
            customer_phone=new_appt.customer_phone,
            service_requested=new_appt.service,
            lead_status="Booked",
            summary=summary,
            auto_commit=False,
        )
        session.commit()
        session.refresh(new_appt)

        return {
            "success": True,
            "action": "rescheduled",
            "previous_appointment_id": appt.id,
            "confirmation_id": new_appt.id,
            "appointment_id": new_appt.id,
            "appointment_date": new_appt.appointment_date,
            "time_slot": new_appt.time_slot,
            "status": new_appt.status,
            "summary": summary,
        }
    except IntegrityError:
        session.rollback()
        return {
            "success": False,
            "error": "The requested reschedule slot was just booked by another customer.",
        }
    finally:
        if owns_session:
            session.close()


def cancel_appointment_by_id(
    appointment_id: int,
    *,
    db: Session,
) -> Optional[Appointment]:
    """Cancel a confirmed appointment by its primary key ID (used by Owner Dashboard)."""
    appt = db.query(Appointment).filter(Appointment.id == appointment_id).first()
    if not appt:
        return None
    if appt.status == "Cancelled":
        return appt

    appt.status = "Cancelled"
    business = get_business_by_id(appt.business_id)
    business_name = business["name"] if business else appt.business_id
    summary = (
        f"Appointment #{appt.id} ({appt.service} on {appt.appointment_date} "
        f"at {appt.time_slot} IST) cancelled by business owner."
    )
    upsert_lead(
        db,
        business_id=appt.business_id,
        business_name=business_name,
        session_id=None,
        customer_name=appt.customer_name,
        customer_phone=appt.customer_phone,
        service_requested=appt.service,
        lead_status="Inquiry",
        summary=summary,
        auto_commit=False,
    )
    db.commit()
    db.refresh(appt)
    return appt


def list_customer_appointments(
    db: Session,
    business_id: str,
    customer_phone: str,
    *,
    now_ist: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    """Return upcoming Confirmed appointments for a normalized 10-digit Indian phone."""
    business = get_business_by_id(business_id)
    business_name = business["name"] if business else business_id

    clean_phone = normalize_indian_phone(customer_phone)
    if not clean_phone:
        return []

    current_ist = now_ist.astimezone(IST_TZ) if now_ist else now_in_ist()
    today_str = current_ist.strftime("%Y-%m-%d")

    rows = (
        db.query(Appointment)
        .filter(
            Appointment.business_id == business_id,
            Appointment.customer_phone == clean_phone,
            Appointment.status == "Confirmed",
            Appointment.appointment_date >= today_str,
        )
        .order_by(
            Appointment.appointment_date.asc(),
            Appointment.time_slot.asc(),
            Appointment.id.asc(),
        )
        .all()
    )

    return [
        {
            "appointment_id": appt.id,
            "business_id": appt.business_id,
            "business_name": business_name,
            "customer_name": appt.customer_name,
            "customer_phone": appt.customer_phone,
            "service": appt.service,
            "appointment_date": appt.appointment_date,
            "appointment_time": appt.time_slot,
            "time_slot": appt.time_slot,
            "status": appt.status,
            "whatsapp_receipt_url": build_whatsapp_receipt_url(
                phone=appt.customer_phone,
                business_name=business_name,
                customer_name=appt.customer_name,
                service=appt.service,
                appointment_date=appt.appointment_date,
                time_slot=appt.time_slot,
                confirmation_id=appt.id,
            ),
        }
        for appt in rows
    ]


def reschedule_appointment(
    db: Session,
    business_id: str,
    customer_phone: str,
    new_date_str: str,
    new_time_str: str,
    appointment_id: Optional[int] = None,
    *,
    now_ist: Optional[datetime] = None,
) -> dict[str, Any]:
    """Validate new slot and update an existing Confirmed appointment in-place."""
    business = get_business_by_id(business_id)
    if not business:
        return {"success": False, "error": f"Business '{business_id}' not found."}

    clean_phone = normalize_indian_phone(customer_phone)
    if not clean_phone:
        return {
            "success": False,
            "error": "A valid 10-digit Indian mobile number is required to reschedule.",
        }

    try:
        target_date = _parse_date(new_date_str).strftime("%Y-%m-%d")
        normalized_slot = normalize_time_slot(new_time_str)
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    current_ist = now_ist.astimezone(IST_TZ) if now_ist else now_in_ist()
    today_str = current_ist.strftime("%Y-%m-%d")

    query = db.query(Appointment).filter(
        Appointment.business_id == business_id,
        Appointment.customer_phone == clean_phone,
        Appointment.status == "Confirmed",
    )
    if appointment_id is not None:
        query = query.filter(Appointment.id == appointment_id)
    else:
        query = query.filter(Appointment.appointment_date >= today_str)

    appt = query.order_by(
        Appointment.appointment_date.asc(),
        Appointment.time_slot.asc(),
        Appointment.id.asc(),
    ).first()

    if not appt:
        return {
            "success": False,
            "error": f"No active confirmed appointment found for {clean_phone} at {business['name']}.",
        }

    if appt.appointment_date == target_date and appt.time_slot == normalized_slot:
        receipt_url = build_whatsapp_receipt_url(
            phone=appt.customer_phone,
            business_name=business["name"],
            customer_name=appt.customer_name,
            service=appt.service,
            appointment_date=appt.appointment_date,
            time_slot=appt.time_slot,
            confirmation_id=appt.id,
        )
        return {
            "success": True,
            "action": "rescheduled",
            "appointment_id": appt.id,
            "confirmation_id": appt.id,
            "business_id": business_id,
            "business_name": business["name"],
            "customer_name": appt.customer_name,
            "customer_phone": appt.customer_phone,
            "service": appt.service,
            "appointment_date": appt.appointment_date,
            "appointment_time": appt.time_slot,
            "time_slot": appt.time_slot,
            "status": appt.status,
            "whatsapp_receipt_url": receipt_url,
            "summary": f"Appointment #{appt.id} remains at {appt.appointment_date} {appt.time_slot} IST.",
        }

    available = _compute_available_slots(
        db,
        business=business,
        date_str=target_date,
        now_ist=now_ist,
    )
    if normalized_slot not in available:
        return {
            "success": False,
            "error": f"Slot {normalized_slot} on {target_date} is unavailable.",
            "available_slots": available,
        }

    old_date = appt.appointment_date
    old_slot = appt.time_slot

    try:
        appt.appointment_date = target_date
        appt.time_slot = normalized_slot
        db.flush()

        summary = (
            f"Rescheduled appointment #{appt.id} from {old_date} {old_slot} "
            f"to {target_date} at {normalized_slot} IST."
        )
        upsert_lead(
            db,
            business_id=business_id,
            business_name=business["name"],
            session_id=None,
            customer_name=appt.customer_name,
            customer_phone=appt.customer_phone,
            service_requested=appt.service,
            lead_status="Booked",
            summary=summary,
            auto_commit=False,
        )
        db.commit()
        db.refresh(appt)
    except IntegrityError:
        db.rollback()
        refreshed = _compute_available_slots(
            db,
            business=business,
            date_str=target_date,
            now_ist=now_ist,
        )
        return {
            "success": False,
            "error": f"Slot {normalized_slot} on {target_date} is already booked.",
            "available_slots": refreshed,
        }

    receipt_url = build_whatsapp_receipt_url(
        phone=appt.customer_phone,
        business_name=business["name"],
        customer_name=appt.customer_name,
        service=appt.service,
        appointment_date=appt.appointment_date,
        time_slot=appt.time_slot,
        confirmation_id=appt.id,
    )
    return {
        "success": True,
        "action": "rescheduled",
        "appointment_id": appt.id,
        "confirmation_id": appt.id,
        "business_id": business_id,
        "business_name": business["name"],
        "customer_name": appt.customer_name,
        "customer_phone": appt.customer_phone,
        "service": appt.service,
        "previous_date": old_date,
        "previous_time": old_slot,
        "appointment_date": appt.appointment_date,
        "appointment_time": appt.time_slot,
        "time_slot": appt.time_slot,
        "status": appt.status,
        "whatsapp_receipt_url": receipt_url,
        "summary": summary,
    }


def cancel_appointment(
    db: Session,
    business_id: str,
    customer_phone: str,
    appointment_id: Optional[int] = None,
    *,
    now_ist: Optional[datetime] = None,
) -> dict[str, Any]:
    """Cancel an upcoming Confirmed appointment for a customer phone and free the slot."""
    business = get_business_by_id(business_id)
    if not business:
        return {"success": False, "error": f"Business '{business_id}' not found."}

    clean_phone = normalize_indian_phone(customer_phone)
    if not clean_phone:
        return {
            "success": False,
            "error": "A valid 10-digit Indian mobile number is required to cancel.",
        }

    current_ist = now_ist.astimezone(IST_TZ) if now_ist else now_in_ist()
    today_str = current_ist.strftime("%Y-%m-%d")

    query = db.query(Appointment).filter(
        Appointment.business_id == business_id,
        Appointment.customer_phone == clean_phone,
        Appointment.status == "Confirmed",
    )
    if appointment_id is not None:
        query = query.filter(Appointment.id == appointment_id)
    else:
        query = query.filter(Appointment.appointment_date >= today_str)

    appt = query.order_by(
        Appointment.appointment_date.asc(),
        Appointment.time_slot.asc(),
        Appointment.id.asc(),
    ).first()

    if not appt:
        return {
            "success": False,
            "error": f"No active confirmed appointment found for {clean_phone} at {business['name']}.",
        }

    appt.status = "Cancelled"
    summary = (
        f"Cancelled appointment #{appt.id} ({appt.service} on "
        f"{appt.appointment_date} at {appt.time_slot} IST)."
    )
    upsert_lead(
        db,
        business_id=business_id,
        business_name=business["name"],
        session_id=None,
        customer_name=appt.customer_name,
        customer_phone=appt.customer_phone,
        service_requested=appt.service,
        lead_status="Inquiry",
        summary=summary,
        auto_commit=False,
    )
    db.commit()
    db.refresh(appt)

    return {
        "success": True,
        "action": "cancelled",
        "appointment_id": appt.id,
        "business_id": business_id,
        "business_name": business["name"],
        "customer_name": appt.customer_name,
        "customer_phone": appt.customer_phone,
        "service": appt.service,
        "appointment_date": appt.appointment_date,
        "appointment_time": appt.time_slot,
        "time_slot": appt.time_slot,
        "status": appt.status,
        "summary": summary,
    }
