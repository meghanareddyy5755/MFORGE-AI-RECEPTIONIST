"""Compatibility module re-exporting notification helpers from backend.notifications."""

from backend.notifications import (
    notify_appointment_cancelled,
    notify_booking_cancelled,
    notify_booking_confirmed,
    notify_booking_updated,
    notify_escalation_alert,
    send_email_notification,
)

__all__ = [
    "notify_appointment_cancelled",
    "notify_booking_cancelled",
    "notify_booking_confirmed",
    "notify_booking_updated",
    "notify_escalation_alert",
    "send_email_notification",
]
