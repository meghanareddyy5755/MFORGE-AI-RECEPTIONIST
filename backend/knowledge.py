"""Business knowledge base loader, writer, and in-memory registry for M-Forge AI Receptionist."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BUSINESSES_PATH = BASE_DIR / "data" / "businesses.json"

BUSINESS_REGISTRY: dict[str, dict[str, Any]] = {}


def _resolve_path(path: Optional[Path]) -> Path:
    return path if path is not None else DEFAULT_BUSINESSES_PATH


def load_businesses(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Load all business profiles from JSON config and sync in-memory registry."""
    target = _resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Business configuration file not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("businesses.json must contain a JSON array of business objects.")
    if path is None:
        BUSINESS_REGISTRY.clear()
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                BUSINESS_REGISTRY[item["id"]] = item
    return data


def reload_businesses(path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Reload businesses.json into BUSINESS_REGISTRY and return it."""
    items = load_businesses(path)
    BUSINESS_REGISTRY.clear()
    for item in items:
        if isinstance(item, dict) and item.get("id"):
            BUSINESS_REGISTRY[item["id"]] = item
    return BUSINESS_REGISTRY


def get_business_by_id(
    business_id: str,
    path: Optional[Path] = None,
) -> dict[str, Any] | None:
    """Retrieve a single business profile by its `id`."""
    for biz in load_businesses(path):
        if biz.get("id") == business_id:
            return biz
    return None


def _parse_time_range(raw: str) -> tuple[str, str] | None:
    parts = re.findall(r"\d{1,2}:\d{2}", raw or "")
    if len(parts) >= 2:
        h1, m1 = parts[0].split(":")
        h2, m2 = parts[1].split(":")
        return f"{int(h1):02d}:{int(m1):02d}", f"{int(h2):02d}:{int(m2):02d}"
    return None


def normalize_working_hours_payload(
    working_hours: dict[str, Any] | str,
    break_window: Optional[str] = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build human-readable `hours` and scheduler `working_hours` structures."""
    weekdays = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    break_pair = _parse_time_range(break_window) if break_window else None

    if isinstance(working_hours, str):
        parsed_range = _parse_time_range(working_hours) or ("09:30", "20:00")
        open_t, close_t = parsed_range
        structured: dict[str, Any] = {"closed_days": []}
        for day in weekdays:
            day_cfg: dict[str, str] = {"open": open_t, "close": close_t}
            if break_pair:
                day_cfg["break_start"] = break_pair[0]
                day_cfg["break_end"] = break_pair[1]
            structured[day] = day_cfg
        hours_display = {
            "monday_to_sunday": f"{open_t} – {close_t}",
            **({"break_window": f"{break_pair[0]} – {break_pair[1]}"} if break_pair else {}),
        }
        return hours_display, structured

    # Dict payload (either flat {"open": ..., "close": ..., "closed_days": [...]} or per-day)
    closed_days = [str(d).strip().lower() for d in working_hours.get("closed_days", [])]
    has_per_day = any(day in working_hours for day in weekdays)

    if has_per_day:
        structured = dict(working_hours)
        structured["closed_days"] = closed_days
        if break_pair:
            for day in weekdays:
                if isinstance(structured.get(day), dict):
                    structured[day].setdefault("break_start", break_pair[0])
                    structured[day].setdefault("break_end", break_pair[1])
        open_sample = next(
            (structured[d] for d in weekdays if isinstance(structured.get(d), dict)),
            {"open": "09:30", "close": "20:00"},
        )
        hours_display = {
            "schedule": f"{open_sample.get('open', '09:30')} – {open_sample.get('close', '20:00')}",
            **({"closed_days": ", ".join(d.title() for d in closed_days)} if closed_days else {}),
            **({"break_window": f"{break_pair[0]} – {break_pair[1]}"} if break_pair else {}),
        }
        return hours_display, structured

    open_t = str(working_hours.get("open", "09:30"))
    close_t = str(working_hours.get("close", "20:00"))
    b_start = working_hours.get("break_start") or (break_pair[0] if break_pair else None)
    b_end = working_hours.get("break_end") or (break_pair[1] if break_pair else None)

    structured = {"closed_days": closed_days}
    for day in weekdays:
        if day in closed_days:
            structured[day] = None
        else:
            day_cfg = {"open": open_t, "close": close_t}
            if b_start and b_end:
                day_cfg["break_start"] = str(b_start)
                day_cfg["break_end"] = str(b_end)
            structured[day] = day_cfg

    hours_display = {
        "open_hours": f"{open_t} – {close_t}",
        **({"closed_days": ", ".join(d.title() for d in closed_days)} if closed_days else {}),
        **({"break_window": f"{b_start} – {b_end}"} if b_start and b_end else {}),
    }
    return hours_display, structured


def add_business_profile(
    profile: dict[str, Any],
    path: Optional[Path] = None,
) -> dict[str, Any]:
    """Persist a new business profile to businesses.json and reload the registry."""
    target = _resolve_path(path)
    businesses = load_businesses(target)
    biz_id = profile.get("id", "")
    if any(item.get("id") == biz_id for item in businesses):
        raise ValueError(f"Business with id '{biz_id}' already exists.")

    businesses.append(profile)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(businesses, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    reload_businesses(target)
    return profile
