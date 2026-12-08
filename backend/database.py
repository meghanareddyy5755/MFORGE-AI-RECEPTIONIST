"""Database setup, SQLAlchemy models, and lead/appointment persistence utilities.

Configured for local SQLite (`mforge.db`) by default, with seamless PostgreSQL
migration support via the `DATABASE_URL` environment variable.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import DateTime, Index, Integer, String, Text, create_engine, or_, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_SQLITE_URL = f"sqlite:///{(BASE_DIR / 'mforge.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL).strip() or DEFAULT_SQLITE_URL

engine_kwargs: dict = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    engine_kwargs["connect_args"] = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class Lead(Base):
    """Customer enquiry / booking / escalation lead record."""

    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    business_name: Mapped[str] = mapped_column(String(200), nullable=False)
    session_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True, index=True)
    customer_name: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    customer_phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, index=True)
    service_requested: Mapped[Optional[str]] = mapped_column(String(250), nullable=True)
    lead_status: Mapped[str] = mapped_column(String(50), nullable=False, default="Inquiry", index=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )


class Appointment(Base):
    """Confirmed or cancelled appointment slot stored in SQLite/PostgreSQL."""

    __tablename__ = "appointments"
    __table_args__ = (
        Index(
            "uq_confirmed_appointment_slot",
            "business_id",
            "appointment_date",
            "time_slot",
            unique=True,
            sqlite_where=text("status = 'Confirmed'"),
            postgresql_where=text("status = 'Confirmed'"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    customer_name: Mapped[str] = mapped_column(String(150), nullable=False)
    customer_phone: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    service: Mapped[str] = mapped_column(String(250), nullable=False)
    appointment_date: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    time_slot: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="Confirmed", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class NotificationLog(Base):
    """Persistent audit log for owner email alerts and notifications."""

    __tablename__ = "notification_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    appointment_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    lead_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    channel: Mapped[str] = mapped_column(String(30), nullable=False, default="email")
    recipient: Mapped[str] = mapped_column(String(250), nullable=False)
    subject: Mapped[str] = mapped_column(String(300), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _clean_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = " ".join(value.strip().split())
    return cleaned if cleaned else None


def upsert_lead(
    db: Session,
    *,
    business_id: str,
    business_name: str,
    session_id: Optional[str],
    customer_name: Optional[str],
    customer_phone: Optional[str],
    service_requested: Optional[str],
    lead_status: str,
    summary: Optional[str],
    auto_commit: bool = True,
) -> Lead:
    """Create or update a lead record in SQLite/PostgreSQL.

    Deduplicates cleanly by `(business_id, customer_phone)` first, and falls back
    to `(business_id, session_id)` so multi-turn conversations enrich a single
    lead record rather than creating duplicates.
    """
    clean_name = _clean_text(customer_name)
    clean_phone = _clean_text(customer_phone)
    clean_service = _clean_text(service_requested)
    clean_summary = _clean_text(summary)
    clean_session = _clean_text(session_id)

    phone_lead: Optional[Lead] = None
    session_lead: Optional[Lead] = None

    if clean_phone:
        phone_lead = (
            db.query(Lead)
            .filter(Lead.business_id == business_id, Lead.customer_phone == clean_phone)
            .order_by(Lead.updated_at.desc())
            .first()
        )

    if clean_session:
        session_lead = (
            db.query(Lead)
            .filter(Lead.business_id == business_id, Lead.session_id == clean_session)
            .order_by(Lead.updated_at.desc())
            .first()
        )

    target: Optional[Lead] = None

    if phone_lead and session_lead and phone_lead.id != session_lead.id:
        if not clean_name and session_lead.customer_name:
            clean_name = session_lead.customer_name
        if not clean_service and session_lead.service_requested:
            clean_service = session_lead.service_requested
        if not session_lead.customer_phone:
            db.delete(session_lead)
        target = phone_lead
    elif phone_lead:
        target = phone_lead
    elif session_lead:
        target = session_lead
    elif clean_name:
        target = (
            db.query(Lead)
            .filter(
                Lead.business_id == business_id,
                Lead.customer_name == clean_name,
                Lead.customer_phone.is_(None),
            )
            .order_by(Lead.updated_at.desc())
            .first()
        )

    if target is None:
        target = Lead(
            business_id=business_id,
            business_name=business_name,
            session_id=clean_session,
            customer_name=clean_name,
            customer_phone=clean_phone,
            service_requested=clean_service,
            lead_status=lead_status,
            summary=clean_summary,
        )
        db.add(target)
    else:
        target.business_name = business_name
        if clean_session:
            target.session_id = clean_session
        if clean_name:
            target.customer_name = clean_name
        if clean_phone:
            target.customer_phone = clean_phone
        if clean_service:
            target.service_requested = clean_service
        if lead_status:
            target.lead_status = lead_status
        if clean_summary:
            target.summary = clean_summary
        target.updated_at = utc_now()

    if auto_commit:
        db.commit()
        db.refresh(target)
    else:
        db.flush()
    return target


def query_leads(
    db: Session,
    *,
    business_id: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
) -> list[Lead]:
    """Return leads filtered by business, status, and text search."""
    q = db.query(Lead)

    if business_id and business_id != "all":
        q = q.filter(Lead.business_id == business_id)

    if status and status != "All":
        q = q.filter(Lead.lead_status == status)

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Lead.customer_name.ilike(pattern),
                Lead.customer_phone.ilike(pattern),
                Lead.service_requested.ilike(pattern),
                Lead.summary.ilike(pattern),
                Lead.business_name.ilike(pattern),
            )
        )

    return q.order_by(Lead.updated_at.desc(), Lead.id.desc()).all()


def query_appointments(
    db: Session,
    *,
    business_id: Optional[str] = None,
    date_str: Optional[str] = None,
    status: Optional[str] = None,
) -> list[Appointment]:
    """Return appointments filtered by business, date, and status."""
    q = db.query(Appointment)

    if business_id and business_id != "all":
        q = q.filter(Appointment.business_id == business_id)

    if date_str and date_str.strip():
        q = q.filter(Appointment.appointment_date == date_str.strip())

    if status and status != "All":
        q = q.filter(Appointment.status == status)

    return q.order_by(
        Appointment.appointment_date.asc(),
        Appointment.time_slot.asc(),
        Appointment.id.desc(),
    ).all()


def create_notification_log(
    db: Session,
    *,
    business_id: str,
    event_type: str,
    recipient: str,
    subject: str,
    status: str,
    channel: str = "email",
    appointment_id: Optional[int] = None,
    lead_id: Optional[int] = None,
    detail: Optional[str] = None,
) -> NotificationLog:
    """Persist a notification dispatch attempt in notification_logs."""
    entry = NotificationLog(
        business_id=business_id,
        appointment_id=appointment_id,
        lead_id=lead_id,
        event_type=event_type,
        channel=channel,
        recipient=recipient,
        subject=subject,
        status=status,
        detail=detail,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def query_notifications(
    db: Session,
    *,
    business_id: Optional[str] = None,
    limit: int = 100,
) -> list[NotificationLog]:
    """Return recent notification logs ordered newest-first."""
    q = db.query(NotificationLog)
    if business_id and business_id != "all":
        q = q.filter(NotificationLog.business_id == business_id)
    return (
        q.order_by(NotificationLog.created_at.desc(), NotificationLog.id.desc())
        .limit(limit)
        .all()
    )
