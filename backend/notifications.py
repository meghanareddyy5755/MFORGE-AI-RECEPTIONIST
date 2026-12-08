"""Automated SMTP email notification service with dry-run audit logging."""

from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from sqlalchemy.orm import Session, sessionmaker

from backend.database import NotificationLog, SessionLocal, create_notification_log

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("mforge.notifications")


def _get_smtp_config() -> dict[str, Any]:
    load_dotenv(BASE_DIR / ".env")
    host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    port_raw = os.getenv("SMTP_PORT", "587").strip() or "587"
    try:
        port = int(port_raw)
    except ValueError:
        port = 587
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    from_name = os.getenv("SMTP_FROM_NAME", "M-Forge AI Receptionist").strip() or "M-Forge AI Receptionist"
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "from_name": from_name,
    }


def _resolve_owner_email(business: dict[str, Any]) -> str:
    owner_email = str(business.get("owner_email") or "").strip()
    if owner_email:
        return owner_email
    contact_email = str(business.get("contact", {}).get("email") or "").strip()
    return contact_email or "owner@mforge.local"


def _open_session(db: Optional[Session], db_bind: Any = None) -> tuple[Session, bool]:
    if db is not None:
        return db, False
    if db_bind is not None:
        factory = sessionmaker(autocommit=False, autoflush=False, bind=db_bind)
        return factory(), True
    return SessionLocal(), True


def send_email_notification(
    *,
    business_id: str,
    recipient: str,
    subject: str,
    body: str,
    event_type: str,
    appointment_id: Optional[int] = None,
    lead_id: Optional[int] = None,
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send an email via SMTP STARTTLS or record a dry-run entry in NotificationLog."""
    cfg = _get_smtp_config()
    msg = EmailMessage()
    sender_addr = cfg["user"] or "noreply@mforge.local"
    msg["From"] = f"{cfg['from_name']} <{sender_addr}>"
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)

    status: str
    detail: str

    if cfg["user"] and cfg["password"]:
        try:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=15) as server:
                server.ehlo()
                if cfg["port"] == 587:
                    server.starttls()
                    server.ehlo()
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
            status = "sent"
            detail = f"Email sent to {recipient} via {cfg['host']}:{cfg['port']}."
            logger.info("[%s] %s", event_type, detail)
        except (smtplib.SMTPException, OSError) as exc:
            status = "failed"
            detail = f"SMTP delivery error: {exc}"
            logger.warning("[%s] %s", event_type, detail)
    else:
        status = "logged_dry_run"
        detail = f"[DRY RUN] SMTP credentials unset. Body:\n{body}"
        logger.info("[%s] Dry-run email to %s | Subject: %s", event_type, recipient, subject)

    session, owns_session = _open_session(db, db_bind)
    try:
        return create_notification_log(
            session,
            business_id=business_id,
            event_type=event_type,
            channel="email",
            recipient=recipient,
            subject=subject,
            status=status,
            appointment_id=appointment_id,
            lead_id=lead_id,
            detail=detail,
        )
    finally:
        if owns_session:
            session.close()


def notify_booking_confirmed(
    business: dict[str, Any],
    *,
    appointment_id: int,
    lead_id: Optional[int] = None,
    customer_name: str,
    customer_phone: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send booking confirmation alert to the business owner."""
    recipient = _resolve_owner_email(business)
    subject = f"[Booking Confirmed #{appointment_id}] {service} — {appointment_date} {time_slot} IST"
    body = (
        f"New Appointment Confirmed for {business['name']}\n"
        f"Confirmation ID: #{appointment_id}\n"
        f"Customer: {customer_name}\n"
        f"Phone: {customer_phone}\n"
        f"Service: {service}\n"
        f"Date: {appointment_date}\n"
        f"Time Slot: {time_slot} IST\n"
    )
    return send_email_notification(
        business_id=business["id"],
        recipient=recipient,
        subject=subject,
        body=body,
        event_type="booking_confirmed",
        appointment_id=appointment_id,
        lead_id=lead_id,
        db=db,
        db_bind=db_bind,
    )


def notify_escalation_alert(
    business: dict[str, Any],
    *,
    lead_id: Optional[int] = None,
    customer_name: Optional[str] = None,
    customer_phone: Optional[str] = None,
    service_requested: Optional[str] = None,
    lead_summary: Optional[str] = None,
    customer_message: str = "",
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send urgent escalation alert to the business owner when Needs Human is triggered."""
    recipient = _resolve_owner_email(business)
    who = customer_name or customer_phone or "Unknown Customer"
    subject = f"[URGENT Escalation] {business['name']} — Callback Needed ({who})"
    body = (
        f"Human Callback / Escalation Required for {business['name']}\n"
        f"Lead ID: {lead_id if lead_id is not None else 'N/A'}\n"
        f"Customer Name: {customer_name or 'Not provided'}\n"
        f"Phone: {customer_phone or 'Not provided'}\n"
        f"Service: {service_requested or 'Not specified'}\n"
        f"AI Summary: {lead_summary or 'Customer requires human assistance.'}\n"
        f"Latest Customer Message: {customer_message}\n"
    )
    return send_email_notification(
        business_id=business["id"],
        recipient=recipient,
        subject=subject,
        body=body,
        event_type="escalation_alert",
        lead_id=lead_id,
        db=db,
        db_bind=db_bind,
    )


def notify_appointment_cancelled(
    business: dict[str, Any],
    *,
    appointment_id: int,
    lead_id: Optional[int] = None,
    customer_name: str,
    customer_phone: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send cancellation alert to the business owner when an appointment is cancelled."""
    recipient = _resolve_owner_email(business)
    subject = f"[Appointment Cancelled #{appointment_id}] {service} — {appointment_date} {time_slot} IST"
    body = (
        f"Appointment Cancelled for {business['name']}\n"
        f"Appointment ID: #{appointment_id}\n"
        f"Customer: {customer_name}\n"
        f"Phone: {customer_phone}\n"
        f"Service: {service}\n"
        f"Original Date: {appointment_date}\n"
        f"Freed Slot: {time_slot} IST\n"
    )
    return send_email_notification(
        business_id=business["id"],
        recipient=recipient,
        subject=subject,
        body=body,
        event_type="appointment_cancelled",
        appointment_id=appointment_id,
        lead_id=lead_id,
        db=db,
        db_bind=db_bind,
    )


def notify_booking_updated(
    business: dict[str, Any],
    *,
    appointment_id: int,
    lead_id: Optional[int] = None,
    customer_name: str,
    customer_phone: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    previous_date: Optional[str] = None,
    previous_time: Optional[str] = None,
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send booking rescheduled/updated alert to the business owner."""
    recipient = _resolve_owner_email(business)
    subject = f"[Booking Updated #{appointment_id}] {service} — {appointment_date} {time_slot} IST"
    prev_line = (
        f"Previous Slot: {previous_date} at {previous_time} IST\n"
        if previous_date and previous_time
        else ""
    )
    body = (
        f"Appointment Rescheduled for {business['name']}\n"
        f"Confirmation ID: #{appointment_id}\n"
        f"Customer: {customer_name}\n"
        f"Phone: {customer_phone}\n"
        f"Service: {service}\n"
        f"{prev_line}"
        f"New Date: {appointment_date}\n"
        f"New Time Slot: {time_slot} IST\n"
    )
    return send_email_notification(
        business_id=business["id"],
        recipient=recipient,
        subject=subject,
        body=body,
        event_type="booking_updated",
        appointment_id=appointment_id,
        lead_id=lead_id,
        db=db,
        db_bind=db_bind,
    )


def notify_booking_cancelled(
    business: dict[str, Any],
    *,
    appointment_id: int,
    lead_id: Optional[int] = None,
    customer_name: str,
    customer_phone: str,
    service: str,
    appointment_date: str,
    time_slot: str,
    db: Optional[Session] = None,
    db_bind: Any = None,
) -> NotificationLog:
    """Send booking_cancelled alert to the business owner when a customer cancels."""
    recipient = _resolve_owner_email(business)
    subject = f"[Booking Cancelled #{appointment_id}] {service} — {appointment_date} {time_slot} IST"
    body = (
        f"Customer Cancelled Appointment for {business['name']}\n"
        f"Appointment ID: #{appointment_id}\n"
        f"Customer: {customer_name}\n"
        f"Phone: {customer_phone}\n"
        f"Service: {service}\n"
        f"Original Date: {appointment_date}\n"
        f"Freed Slot: {time_slot} IST\n"
    )
    return send_email_notification(
        business_id=business["id"],
        recipient=recipient,
        subject=subject,
        body=body,
        event_type="booking_cancelled",
        appointment_id=appointment_id,
        lead_id=lead_id,
        db=db,
        db_bind=db_bind,
    )
