"""Unit and integration tests for M-Forge AI Receptionist V2 backend and smart scheduler."""

from __future__ import annotations

import base64
import json
import smtplib
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from google.genai import types
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Appointment, Base, Lead, NotificationLog, get_db
from backend.knowledge import get_business_by_id, load_businesses
from backend.main import app
from backend.scheduler import (
    book_appointment,
    cancel_or_reschedule_appointment,
    get_available_slots,
    now_in_ist,
)
from backend.schemas import (
    ReceptionistAIResponse,
    build_whatsapp_receipt_url,
    build_whatsapp_reminder_url,
    build_whatsapp_url,
    normalize_indian_phone,
)

IST_TZ = ZoneInfo("Asia/Kolkata")


@pytest.fixture()
def test_client(tmp_path):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_mforge.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, TestingSessionLocal
    app.dependency_overrides.clear()


def test_businesses_config_loads_both_hyderabad_profiles_and_slot_config():
    businesses = load_businesses()
    assert len(businesses) == 2
    names = {b["name"] for b in businesses}
    assert "SmileCare Dental Studio, Hyderabad" in names
    assert "GlowCraft Skin & Salon, Hyderabad" in names

    dental = get_business_by_id("smilecare_dental")
    salon = get_business_by_id("glowcraft_salon")
    assert dental is not None and dental["slot_duration_minutes"] == 30
    assert "working_hours" in dental
    assert salon is not None and salon["slot_duration_minutes"] == 30
    assert "monday" in salon["working_hours"]["closed_days"]


def test_normalize_indian_phone():
    assert normalize_indian_phone("+91 98765-43210") == "9876543210"
    assert normalize_indian_phone("09876543210") == "9876543210"
    assert normalize_indian_phone("9123456789") == "9123456789"
    assert normalize_indian_phone("12345") is None
    assert normalize_indian_phone(None) is None


def test_health_and_business_endpoints(test_client):
    client, _ = test_client
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    res = client.get("/businesses")
    assert res.status_code == 200
    assert len(res.json()) == 2

    missing = client.get("/businesses/nonexistent")
    assert missing.status_code == 404


def test_chat_upserts_lead_across_turns_without_duplicates(test_client):
    client, SessionLocal = test_client

    turn1 = ReceptionistAIResponse(
        reply_text="Hi Priya! Laser Teeth Whitening is ₹8,500. Could you share your 10-digit mobile number?",
        customer_name="Priya Nair",
        customer_phone=None,
        service_requested="Laser Teeth Whitening (In-Clinic)",
        lead_status="Inquiry",
        save_lead=True,
        lead_summary="Priya Nair enquired about Laser Teeth Whitening.",
    )
    turn2 = ReceptionistAIResponse(
        reply_text="Thanks Priya! We have noted your request on 9876543210 and will confirm your slot.",
        customer_name="Priya Nair",
        customer_phone="9876543210",
        service_requested="Laser Teeth Whitening (In-Clinic)",
        lead_status="Ready to Book",
        save_lead=True,
        lead_summary="Priya Nair is ready to book Laser Teeth Whitening (9876543210).",
    )

    with patch("backend.main.generate_receptionist_reply", side_effect=[turn1, turn2]):
        r1 = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-1",
                "message": "Hi, I'm Priya Nair. Interested in Laser Teeth Whitening.",
                "history": [],
            },
        )
        assert r1.status_code == 200
        assert r1.json()["lead_saved"] is True
        lead_id_1 = r1.json()["lead_id"]

        r2 = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-1",
                "message": "My number is 9876543210, please book it.",
                "history": [
                    {"role": "user", "content": "Hi, I'm Priya Nair. Interested in Laser Teeth Whitening."},
                    {"role": "assistant", "content": turn1.reply_text},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["lead_id"] == lead_id_1
        assert r2.json()["lead_status"] == "Ready to Book"

    with SessionLocal() as db:
        rows = db.query(Lead).all()
        assert len(rows) == 1
        assert rows[0].customer_name == "Priya Nair"
        assert rows[0].customer_phone == "9876543210"
        assert rows[0].lead_status == "Ready to Book"


def test_escalation_and_dashboard_kpis(test_client):
    client, _ = test_client

    escalation = ReceptionistAIResponse(
        reply_text="I understand this is urgent. Let me arrange a callback from our team.",
        customer_name="Arjun",
        customer_phone="9000011111",
        service_requested="Emergency Dental Callback",
        lead_status="Needs Human",
        save_lead=True,
        lead_summary="Urgent toothache escalation requesting immediate callback.",
    )

    with patch("backend.main.generate_receptionist_reply", return_value=escalation):
        res = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-esc",
                "message": "Severe pain, call Arjun at 9000011111 immediately!",
                "history": [],
            },
        )
        assert res.status_code == 200

    dash = client.get("/leads", params={"business_id": "smilecare_dental", "search": "Arjun"})
    assert dash.status_code == 200
    body = dash.json()
    assert body["kpis"]["total_enquiries"] == 1
    assert body["kpis"]["escalations"] == 1
    assert body["kpis"]["ready_to_book"] == 0
    assert body["kpis"]["booked_appointments"] == 0
    assert len(body["leads"]) == 1
    assert body["leads"][0]["customer_phone"] == "9000011111"


def test_scheduler_slots_past_filtering_lunch_and_closed_days(test_client):
    _, SessionLocal = test_client
    fake_now = datetime(2026, 12, 5, 11, 15, tzinfo=IST_TZ)  # Saturday 11:15 AM IST

    with SessionLocal() as db:
        # Today (Saturday) should exclude <= 11:15 and lunch 13:30-14:30
        today_slots = get_available_slots(
            "smilecare_dental",
            "2026-12-05",
            db=db,
            now_ist=fake_now,
        )
        assert "11:00" not in today_slots
        assert "11:30" in today_slots
        assert "13:30" not in today_slots
        assert "14:00" not in today_slots
        assert "14:30" in today_slots
        assert "20:00" in today_slots
        assert "20:30" not in today_slots

        # GlowCraft is closed on Monday (2026-12-07)
        monday_slots = get_available_slots(
            "glowcraft_salon",
            "2026-12-07",
            db=db,
            now_ist=fake_now,
        )
        assert monday_slots == []


def test_scheduler_book_prevent_double_book_reschedule_and_cancel_api(test_client):
    client, SessionLocal = test_client
    fake_now = datetime(2026, 12, 4, 10, 0, tzinfo=IST_TZ)

    with SessionLocal() as db:
        booking = book_appointment(
            business_id="smilecare_dental",
            customer_name="Sneha Reddy",
            customer_phone="+91 98765 43210",
            service="Laser Teeth Whitening (In-Clinic)",
            date_str="2026-12-05",
            time_slot="11:00 AM",
            db=db,
            session_id="sess-book",
            now_ist=fake_now,
        )
        assert booking["success"] is True
        assert booking["time_slot"] == "11:00"
        assert booking["customer_phone"] == "9876543210"
        conf_id = booking["confirmation_id"]

        # Lead should now be Booked
        lead = db.query(Lead).filter(Lead.customer_phone == "9876543210").first()
        assert lead is not None
        assert lead.lead_status == "Booked"

        # Double booking the same slot must fail
        duplicate = book_appointment(
            business_id="smilecare_dental",
            customer_name="Another Person",
            customer_phone="9123456789",
            service="Dental Consultation & Digital X-Ray",
            date_str="2026-12-05",
            time_slot="11:00",
            db=db,
            now_ist=fake_now,
        )
        assert duplicate["success"] is False

        # Reschedule to 12:00
        resched = cancel_or_reschedule_appointment(
            business_id="smilecare_dental",
            customer_phone="9876543210",
            action="reschedule",
            new_date_str="2026-12-05",
            new_time_slot="12:00",
            db=db,
            now_ist=fake_now,
        )
        assert resched["success"] is True
        assert resched["time_slot"] == "12:00"
        new_conf_id = resched["confirmation_id"]
        assert new_conf_id != conf_id

        # 11:00 should be available again after reschedule
        slots_after = get_available_slots("smilecare_dental", "2026-12-05", db=db, now_ist=fake_now)
        assert "11:00" in slots_after
        assert "12:00" not in slots_after

    # Verify GET /appointments and PATCH /appointments/{id}/cancel
    appts_resp = client.get(
        "/appointments",
        params={"business_id": "smilecare_dental", "date": "2026-12-05", "status": "Confirmed"},
    )
    assert appts_resp.status_code == 200
    appts = appts_resp.json()["appointments"]
    assert len(appts) == 1
    assert appts[0]["id"] == new_conf_id
    assert appts[0]["time_slot"] == "12:00"

    cancel_resp = client.patch(f"/appointments/{new_conf_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "Cancelled"

    # Slot 12:00 is freed after dashboard cancellation
    with SessionLocal() as db:
        slots_freed = get_available_slots("smilecare_dental", "2026-12-05", db=db, now_ist=fake_now)
        assert "12:00" in slots_freed
        row = db.query(Appointment).filter(Appointment.id == new_conf_id).first()
        assert row is not None and row.status == "Cancelled"


def test_ai_service_two_step_flow_and_system_prompt():
    from backend.ai_service import _build_system_instruction, generate_receptionist_reply

    dental = get_business_by_id("smilecare_dental")
    assert dental is not None
    prompt = _build_system_instruction(dental)
    assert "You already have today's IST date in your system instructions." in prompt
    assert "get_available_slots(business_id, date_str)" in prompt
    assert "Current IST Date & Time:" in prompt
    assert "Break Window:" in prompt
    assert "Slot Duration: 30 minutes" in prompt

    step1_resp = SimpleNamespace(text="We have 10:00 AM and 10:30 AM available tomorrow.")
    step2_resp = SimpleNamespace(
        parsed=ReceptionistAIResponse(
            reply_text="We have 10:00 AM and 10:30 AM available tomorrow.",
            customer_name="Priya",
            customer_phone=None,
            service_requested="Teeth Cleaning",
            lead_status="Inquiry",
            save_lead=True,
            lead_summary="Priya asked about slots for Teeth Cleaning tomorrow.",
        )
    )

    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [step1_resp, step2_resp]
    mock_client = SimpleNamespace(models=mock_models)

    captured_http_options = {}

    def fake_genai_client(*, api_key, http_options=None):
        captured_http_options["http_options"] = http_options
        return mock_client

    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else d),
        patch("backend.ai_service.genai.Client", side_effect=fake_genai_client),
    ):
        result = generate_receptionist_reply(
            business=dental,
            message="Hi, I am Priya. Can you check tomorrow slots for Teeth Cleaning?",
            history=[],
        )

    assert result.reply_text == "We have 10:00 AM and 10:30 AM available tomorrow."
    assert result.customer_name == "Priya"
    assert result.lead_status == "Inquiry"
    assert mock_models.generate_content.call_count == 2

    # Step 1 uses tools + thinking_level="low" (no thinking_budget) and NO response_schema
    step1_cfg = mock_models.generate_content.call_args_list[0].kwargs["config"]
    assert step1_cfg.tools is not None and len(step1_cfg.tools) == 5
    assert step1_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert step1_cfg.thinking_config.thinking_budget is None
    assert step1_cfg.response_schema is None

    # Step 2 uses response_schema and NO tools
    step2_cfg = mock_models.generate_content.call_args_list[1].kwargs["config"]
    assert step2_cfg.tools is None
    assert step2_cfg.response_schema is ReceptionistAIResponse
    assert step2_cfg.response_mime_type == "application/json"

    # Non-keepalive httpx.Client configured in HttpOptions with strict 4.5s timeout
    http_opts = captured_http_options["http_options"]
    assert http_opts is not None
    assert http_opts.httpx_client is not None
    assert http_opts.httpx_client.timeout.read == 4.5
    assert http_opts.timeout == 4500
    assert http_opts.headers.get("Connection") == "close"


def test_ai_service_retries_winerror_10054_and_transient_errors():
    from backend.ai_service import AIServiceError, generate_receptionist_reply

    dental = get_business_by_id("smilecare_dental")
    assert dental is not None

    step1_resp = SimpleNamespace(text="Slots available at 11:00 AM.")
    step2_resp = SimpleNamespace(
        parsed=ReceptionistAIResponse(
            reply_text="Slots available at 11:00 AM.",
            lead_status="Inquiry",
            save_lead=False,
        )
    )

    win_reset_err = ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
    transient_503 = RuntimeError("503 Service Unavailable")

    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [
        win_reset_err,
        transient_503,
        step1_resp,
        step2_resp,
    ]
    mock_client = SimpleNamespace(models=mock_models)

    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else d),
        patch("backend.ai_service.genai.Client", return_value=mock_client),
        patch("backend.ai_service.time.sleep") as mock_sleep,
    ):
        result = generate_receptionist_reply(
            business=dental,
            message="How much is a root canal consultation?",
            history=[],
        )

    assert result.reply_text == "Slots available at 11:00 AM."
    assert mock_models.generate_content.call_count == 4
    assert [call.args[0] for call in mock_sleep.call_args_list] == [0.5, 1.0]

    # Exhausting all 3 attempts raises AIServiceError
    mock_models.generate_content.side_effect = [win_reset_err, win_reset_err, win_reset_err]
    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else d),
        patch("backend.ai_service.genai.Client", return_value=mock_client),
        patch("backend.ai_service.time.sleep"),
        pytest.raises(AIServiceError),
    ):
        generate_receptionist_reply(
            business=dental,
            message="How much is a root canal consultation?",
            history=[],
        )


def test_omniroute_tool_calling_loop_and_structured_extraction(test_client):
    _, SessionLocal = test_client
    from backend.ai_service import generate_receptionist_reply

    dental = get_business_by_id("smilecare_dental")
    assert dental is not None
    target_dt = now_in_ist() + timedelta(days=1)
    if target_dt.weekday() == 6:
        target_dt += timedelta(days=1)
    target_date = target_dt.strftime("%Y-%m-%d")

    # Single-pass booking turn: OmniRoute returns book_appointment tool call and response formats directly without a 2nd LLM call
    tc_book = SimpleNamespace(
        id="call_book_1",
        function=SimpleNamespace(
            name="book_appointment",
            arguments=json.dumps(
                {
                    "customer_name": "Priya Nair",
                    "customer_phone": "9876543210",
                    "service": "Laser Teeth Whitening (In-Clinic)",
                    "date_str": target_date,
                    "time_slot": "11:00",
                }
            ),
        ),
    )
    resp_book = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc_book]))]
    )

    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = [resp_book]
    captured_init = {}

    def fake_openai_cls(*, base_url, api_key, timeout, max_retries):
        captured_init.update(
            {"base_url": base_url, "api_key": api_key, "timeout": timeout, "max_retries": max_retries}
        )
        return mock_openai_instance

    env_map = {
        "OMNIROUTE_API_KEY": "omni-secret-key",
        "OMNIROUTE_BASE_URL": "http://localhost:20128/v1",
        "OMNIROUTE_MODEL": "receptionist-chain",
    }

    with SessionLocal() as db:
        with (
            patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_map.get(k, d)),
            patch("backend.ai_service.OpenAI", side_effect=fake_openai_cls),
        ):
            result = generate_receptionist_reply(
                business=dental,
                message=f"Book Laser Teeth Whitening on {target_date} at 11:00 AM. I'm Priya Nair, 9876543210.",
                history=[],
                db=db,
                session_id="omni-sess-1",
            )

        assert captured_init == {
            "base_url": "http://localhost:20128/v1",
            "api_key": "omni-secret-key",
            "timeout": 4.5,
            "max_retries": 0,
        }
        assert result.lead_status == "Booked"
        assert result.customer_phone == "9876543210"
        assert result.confirmation_id is not None
        assert "11:00 AM" in result.reply_text

        calls = mock_openai_instance.chat.completions.create.call_args_list
        assert len(calls) == 1
        assert calls[0].kwargs["model"] == "receptionist-chain"
        assert calls[0].kwargs["tool_choice"] == "auto"
        assert calls[0].kwargs["max_tokens"] == 260
        assert calls[0].kwargs["temperature"] == 0.25
        assert len(calls[0].kwargs["tools"]) == 5
        assert "response_format" not in calls[0].kwargs

        # Verify SQLite persistence from OmniRoute tool call
        appt = db.query(Appointment).filter(Appointment.id == result.confirmation_id).first()
        assert appt is not None
        assert appt.status == "Confirmed"
        assert appt.time_slot == "11:00"
        lead = db.query(Lead).filter(Lead.customer_phone == "9876543210").first()
        assert lead is not None and lead.lead_status == "Booked"

        # Single-turn query without tool calls executes in exactly 1 API round-trip
        single_turn_json = json.dumps(
            {
                "reply_text": "Scaling and polishing costs ₹1,500.",
                "customer_name": None,
                "customer_phone": None,
                "service_requested": "Ultrasonic Scaling & Polishing (Teeth Cleaning)",
                "lead_status": "Inquiry",
                "save_lead": False,
                "lead_summary": "Enquired about Teeth Cleaning price.",
            }
        )
        mock_openai_instance.chat.completions.create.reset_mock()
        mock_openai_instance.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=single_turn_json, tool_calls=None))])
        ]
        with (
            patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_map.get(k, d)),
            patch("backend.ai_service.OpenAI", return_value=mock_openai_instance),
        ):
            faq_result = generate_receptionist_reply(
                business=dental,
                message="How much is teeth cleaning?",
                history=[],
                db=db,
            )
        assert faq_result.reply_text == "Scaling and polishing costs ₹1,500."
        assert mock_openai_instance.chat.completions.create.call_count == 1


def test_omniroute_unreachable_falls_back_to_gemini():
    from backend.ai_service import generate_receptionist_reply

    dental = get_business_by_id("smilecare_dental")
    assert dental is not None

    mock_openai_instance = MagicMock()
    req = httpx.Request("POST", "http://localhost:20128/v1/chat/completions")
    mock_openai_instance.chat.completions.create.side_effect = openai.APIConnectionError(request=req)

    step1_resp = SimpleNamespace(text="Fallback Gemini response: Scaling costs ₹1,500.")
    step2_resp = SimpleNamespace(
        parsed=ReceptionistAIResponse(
            reply_text="Fallback Gemini response: Scaling costs ₹1,500.",
            service_requested="Ultrasonic Scaling & Polishing (Teeth Cleaning)",
            lead_status="Inquiry",
            save_lead=False,
        )
    )
    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [step1_resp, step2_resp]
    mock_gemini_client = SimpleNamespace(models=mock_models)

    env_map = {
        "OMNIROUTE_API_KEY": "omni-secret-key",
        "GEMINI_API_KEY": "gemini-fallback-key",
    }

    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_map.get(k, d)),
        patch("backend.ai_service.OpenAI", return_value=mock_openai_instance),
        patch("backend.ai_service.genai.Client", return_value=mock_gemini_client),
    ):
        result = generate_receptionist_reply(
            business=dental,
            message="How much is teeth cleaning?",
            history=[],
        )

    assert "1,500" in result.reply_text
    assert mock_models.generate_content.call_count == 2


def test_omniroute_empty_or_truncated_retries_and_falls_back_to_gemini():
    from backend.ai_service import generate_receptionist_reply

    dental = get_business_by_id("smilecare_dental")
    assert dental is not None

    # Scenario A: truncated `{ "reply` without Gemini skips OmniRoute retries and returns crisp local FAQ fallback
    truncated_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{ "reply', tool_calls=None))]
    )

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [truncated_resp]
    env_omni_only = {"OMNIROUTE_API_KEY": "omni-secret-key"}

    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_omni_only.get(k, d)),
        patch("backend.ai_service.OpenAI", return_value=mock_openai),
    ):
        res_a = generate_receptionist_reply(
            business=dental,
            message="What is the consultation fee?",
            history=[],
        )

    assert res_a.execution_path == "local_fallback"
    assert "500" in res_a.reply_text
    assert res_a.lead_status == "Inquiry"
    assert mock_openai.chat.completions.create.call_count == 1

    # Scenario B: empty OmniRoute response immediately falls back once to Gemini (no OmniRoute retry loop)
    empty_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=None))]
    )
    mock_openai.chat.completions.create.reset_mock()
    mock_openai.chat.completions.create.side_effect = [empty_resp]

    gemini_step1 = SimpleNamespace(text="Dental consultation is ₹500.")
    gemini_step2 = SimpleNamespace(
        parsed=ReceptionistAIResponse(
            reply_text="Dental consultation is ₹500.",
            service_requested="Dental Consultation & Digital X-Ray",
            lead_status="Inquiry",
            save_lead=False,
        )
    )
    mock_models = MagicMock()
    mock_models.generate_content.side_effect = [gemini_step1, gemini_step2]
    mock_gemini = SimpleNamespace(models=mock_models)

    env_both = {
        "OMNIROUTE_API_KEY": "omni-secret-key",
        "GEMINI_API_KEY": "gemini-fallback-key",
    }
    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_both.get(k, d)),
        patch("backend.ai_service.OpenAI", return_value=mock_openai),
        patch("backend.ai_service.genai.Client", return_value=mock_gemini),
    ):
        res_b = generate_receptionist_reply(
            business=dental,
            message="What is the consultation fee?",
            history=[],
        )

    assert res_b.reply_text == "Dental consultation is ₹500."
    assert res_b.execution_path == "gemini_fallback"
    assert mock_openai.chat.completions.create.call_count == 1
    assert mock_models.generate_content.call_count == 2


def test_instant_greeting_fast_path_and_singleton_client(test_client, capsys):
    from backend.ai_service import _OPENAI_CLIENT_CACHE, generate_receptionist_reply

    client, _ = test_client
    dental = get_business_by_id("smilecare_dental")
    assert dental is not None

    mock_openai_cls = MagicMock(side_effect=AssertionError("External LLM should not be called on greetings"))
    with patch("backend.ai_service.OpenAI", mock_openai_cls):
        for greeting in ("Hi", "Hello!!", "  Namaste, ", "Good morning!"):
            resp = client.post(
                "/chat",
                json={
                    "business_id": "smilecare_dental",
                    "session_id": "sess-greet",
                    "message": greeting,
                    "history": [],
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert "SmileCare Dental Studio" in body["reply_text"]
            assert body["lead_status"] == "Inquiry"
            assert body["save_lead"] is False
            assert body["lead_saved"] is False
            assert mock_openai_cls.call_count == 0

    captured = capsys.readouterr()
    assert "[TIMING] path=greeting_fast_path elapsed_ms=" in captured.out

    # Greeting + booking intent must NOT take the greeting fast-path, and client is pooled as a singleton
    _OPENAI_CLIENT_CACHE.clear()
    single_json = json.dumps(
        {
            "reply_text": "Scaling costs ₹1,500. Share a date to check slots.",
            "customer_name": None,
            "customer_phone": None,
            "service_requested": "Ultrasonic Scaling & Polishing (Teeth Cleaning)",
            "lead_status": "Inquiry",
            "save_lead": False,
            "lead_summary": "Asked about teeth cleaning.",
        }
    )
    pooled_instance = MagicMock()
    pooled_instance.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=single_json, tool_calls=None))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=single_json, tool_calls=None))]),
    ]
    pooled_factory = MagicMock(return_value=pooled_instance)
    env_omni = {
        "OMNIROUTE_API_KEY": "omni-secret-key",
        "OMNIROUTE_BASE_URL": "http://localhost:20128/v1",
        "OMNIROUTE_MODEL": "receptionist-chain",
    }
    with (
        patch("backend.ai_service.os.getenv", side_effect=lambda k, d="": env_omni.get(k, d)),
        patch("backend.ai_service.OpenAI", pooled_factory),
    ):
        r1 = generate_receptionist_reply(
            business=dental,
            message="Hi, I want to book teeth cleaning",
            history=[],
        )
        r2 = generate_receptionist_reply(
            business=dental,
            message="How much is a root canal?",
            history=[],
        )

    assert r1.execution_path == "omniroute"
    assert r2.execution_path == "omniroute"
    assert pooled_factory.call_count == 1
    assert pooled_factory.call_args.kwargs["timeout"] == 4.5
    assert pooled_factory.call_args.kwargs["max_retries"] == 0
    assert pooled_instance.chat.completions.create.call_count == 2


def test_slot_availability_fast_path_without_llm(test_client, capsys):
    client, SessionLocal = test_client
    dental = get_business_by_id("smilecare_dental")
    assert dental is not None

    tomorrow_str = (now_in_ist() + timedelta(days=1)).strftime("%Y-%m-%d")

    with SessionLocal() as db:
        expected_slots_before = get_available_slots("smilecare_dental", tomorrow_str, db=db)
        if expected_slots_before:
            first_slot = expected_slots_before[0]
            booked = book_appointment(
                business_id="smilecare_dental",
                customer_name="Slot Check User",
                customer_phone="9876500001",
                service="Dental Consultation & Digital X-Ray",
                date_str=tomorrow_str,
                time_slot=first_slot,
                db=db,
            )
            assert booked["success"] is True

    mock_openai_cls = MagicMock(side_effect=AssertionError("OmniRoute should not be called on slot_fast_path"))
    mock_gemini_cls = MagicMock(side_effect=AssertionError("Gemini should not be called on slot_fast_path"))

    with (
        patch("backend.ai_service.OpenAI", mock_openai_cls),
        patch("backend.ai_service.genai.Client", mock_gemini_cls),
    ):
        resp = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-slot-fast",
                "message": "What slots are open tomorrow?",
                "history": [],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["lead_status"] == "Inquiry"
        assert body["save_lead"] is False
        assert body["lead_saved"] is False
        assert "SmileCare Dental Studio" in body["reply_text"]
        if len(expected_slots_before) >= 2:
            from backend.ai_service import _format_12h_slot

            assert _format_12h_slot(expected_slots_before[0]) not in body["reply_text"]
            assert _format_12h_slot(expected_slots_before[1]) in body["reply_text"]
        assert mock_openai_cls.call_count == 0
        assert mock_gemini_cls.call_count == 0

        # Ensure a booking intent message does NOT trigger slot_fast_path
        from backend.ai_service import _detect_slot_availability_date

        assert _detect_slot_availability_date("What slots are open tomorrow?") == tomorrow_str
        assert _detect_slot_availability_date("Book a slot tomorrow at 11:00 AM, my phone is 9876543210") is None
        assert _detect_slot_availability_date("Reschedule my slot tomorrow") is None

    captured = capsys.readouterr()
    assert "[TIMING] path=slot_fast_path elapsed_ms=" in captured.out


def test_whatsapp_url_formatting():
    url = build_whatsapp_url("+91 98765 43210", "Hello Priya!")
    assert url == "https://wa.me/919876543210?text=Hello%20Priya%21"
    assert build_whatsapp_url("12345", "Hello") is None

    receipt_url = build_whatsapp_receipt_url(
        phone="09876543210",
        business_name="SmileCare Dental Studio, Hyderabad",
        customer_name="Priya",
        service="Teeth Cleaning",
        appointment_date="2026-12-09",
        time_slot="11:00",
        confirmation_id=7,
    )
    assert receipt_url is not None
    assert receipt_url.startswith("https://wa.me/919876543210?text=")
    assert "%237" in receipt_url

    reminder_url = build_whatsapp_reminder_url(
        phone="9876543210",
        business_name="SmileCare Dental Studio, Hyderabad",
        customer_name="Priya",
        service="Teeth Cleaning",
        appointment_date="2026-12-09",
        time_slot="11:00",
        confirmation_id=7,
    )
    assert reminder_url is not None
    assert reminder_url.startswith("https://wa.me/919876543210?text=")
    assert "tomorrow" in reminder_url.lower()


def test_notifications_dry_run_sent_and_failed(test_client):
    from backend.notifications import send_email_notification

    _, SessionLocal = test_client

    with SessionLocal() as db:
        # Dry run when SMTP_USER/SMTP_PASSWORD are unset
        with patch("backend.notifications.os.getenv", side_effect=lambda k, d="": d):
            dry_log = send_email_notification(
                business_id="smilecare_dental",
                recipient="desk@smilecaredental.in",
                subject="Test Dry Run",
                body="Booking details",
                event_type="booking_confirmed",
                appointment_id=1,
                db=db,
            )
        assert dry_log.status == "logged_dry_run"

        # Sent when SMTP succeeds
        smtp_env = {
            "SMTP_HOST": "smtp.gmail.com",
            "SMTP_PORT": "587",
            "SMTP_USER": "sender@example.com",
            "SMTP_PASSWORD": "app-password",
            "SMTP_FROM_NAME": "M-Forge AI Receptionist",
        }
        mock_smtp = MagicMock()
        mock_smtp.__enter__.return_value = mock_smtp
        with (
            patch("backend.notifications.os.getenv", side_effect=lambda k, d="": smtp_env.get(k, d)),
            patch("backend.notifications.smtplib.SMTP", return_value=mock_smtp),
        ):
            sent_log = send_email_notification(
                business_id="smilecare_dental",
                recipient="desk@smilecaredental.in",
                subject="Test Sent",
                body="Booking details",
                event_type="booking_confirmed",
                db=db,
            )
        assert sent_log.status == "sent"
        mock_smtp.starttls.assert_called_once()
        mock_smtp.login.assert_called_once_with("sender@example.com", "app-password")
        mock_smtp.send_message.assert_called_once()

        # Failed when SMTP raises SMTPException (does not crash)
        with (
            patch("backend.notifications.os.getenv", side_effect=lambda k, d="": smtp_env.get(k, d)),
            patch("backend.notifications.smtplib.SMTP", side_effect=smtplib.SMTPException("Auth failed")),
        ):
            failed_log = send_email_notification(
                business_id="smilecare_dental",
                recipient="desk@smilecaredental.in",
                subject="Test Failed",
                body="Booking details",
                event_type="escalation_alert",
                db=db,
            )
        assert failed_log.status == "failed"
        assert "Auth failed" in (failed_log.detail or "")


def test_v3_notifications_background_tasks_and_upcoming_reminders(test_client):
    from backend.ai_service import ReceptionistTurnResult

    client, SessionLocal = test_client

    # Pick a date tomorrow in IST (SmileCare is open 7 days a week)
    tomorrow_str = (now_in_ist() + timedelta(days=1)).strftime("%Y-%m-%d")

    with SessionLocal() as db:
        booking = book_appointment(
            business_id="smilecare_dental",
            customer_name="Kavya Sharma",
            customer_phone="9876501234",
            service="Dental Consultation & Digital X-Ray",
            date_str=tomorrow_str,
            time_slot="11:30",
            db=db,
            session_id="sess-v3-book",
        )
        assert booking["success"] is True
        conf_id = booking["confirmation_id"]

    booked_turn = ReceptionistTurnResult(
        reply_text=f"Your appointment (#{conf_id}) is confirmed for {tomorrow_str} at 11:30.",
        customer_name="Kavya Sharma",
        customer_phone="9876501234",
        service_requested="Dental Consultation & Digital X-Ray",
        lead_status="Booked",
        save_lead=True,
        lead_summary=f"Booked consultation for Kavya Sharma on {tomorrow_str} at 11:30.",
        confirmation_id=conf_id,
    )

    escalation_turn = ReceptionistTurnResult(
        reply_text="I'm sorry you're in pain. Our clinic manager will call you back shortly.",
        customer_name="Vikram Rao",
        customer_phone="9111122222",
        service_requested="Emergency Callback",
        lead_status="Needs Human",
        save_lead=True,
        lead_summary="Urgent dental emergency escalation for Vikram Rao.",
        confirmation_id=None,
    )

    with (
        patch("backend.notifications.os.getenv", side_effect=lambda k, d="": d),
        patch("backend.main.generate_receptionist_reply", side_effect=[booked_turn, escalation_turn]),
    ):
        r_book = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-v3-book",
                "message": "Book consultation tomorrow at 11:30 AM.",
                "history": [],
            },
        )
        assert r_book.status_code == 200
        book_body = r_book.json()
        assert book_body["confirmation_id"] == conf_id
        assert book_body["whatsapp_receipt_url"] is not None
        assert book_body["whatsapp_receipt_url"].startswith("https://wa.me/919876501234?text=")

        r_esc = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-v3-esc",
                "message": "Severe bleeding! Call Vikram at 9111122222 now!",
                "history": [],
            },
        )
        assert r_esc.status_code == 200

        # Cancel the appointment to also verify cancellation notification log
        r_cancel = client.patch(f"/appointments/{conf_id}/cancel")
        assert r_cancel.status_code == 200

    # Verify NotificationLog entries via GET /notifications
    notif_resp = client.get("/notifications", params={"business_id": "smilecare_dental"})
    assert notif_resp.status_code == 200
    notifs = notif_resp.json()["notifications"]
    event_types = {n["event_type"] for n in notifs}
    assert {"booking_confirmed", "escalation_alert", "appointment_cancelled"}.issubset(event_types)
    assert all(n["status"] == "logged_dry_run" for n in notifs)
    assert all(n["recipient"] == "meghanareddyy5755@gmail.com" for n in notifs)

    # Book a fresh tomorrow appointment and verify GET /reminders/upcoming
    with SessionLocal() as db:
        tomorrow_booking = book_appointment(
            business_id="smilecare_dental",
            customer_name="Ananya Verma",
            customer_phone="9988776655",
            service="Ultrasonic Scaling & Polishing (Teeth Cleaning)",
            date_str=tomorrow_str,
            time_slot="15:00",
            db=db,
        )
        assert tomorrow_booking["success"] is True

    rem_resp = client.get("/reminders/upcoming", params={"business_id": "smilecare_dental"})
    assert rem_resp.status_code == 200
    rem_body = rem_resp.json()
    assert rem_body["date"] == tomorrow_str
    assert len(rem_body["reminders"]) == 1
    assert rem_body["reminders"][0]["customer_name"] == "Ananya Verma"
    assert rem_body["reminders"][0]["whatsapp_reminder_url"].startswith("https://wa.me/919988776655?text=")


def test_v4_voice_sanitizer_and_component_html():
    from frontend.voice_component import render_voice_controls, sanitize_text_for_speech

    raw = (
        "### Booking Summary 🎉\n\n"
        "- **Laser Teeth Whitening** — ₹8,500\n"
        "- *Consultation* -- ₹800 (`20 mins`) ✅\n\n"
        "• Receipt: https://wa.me/919876543210?text=Confirmed%20#1"
    )
    cleaned = sanitize_text_for_speech(raw)
    assert "\n" not in cleaned
    assert "**" not in cleaned
    assert "*" not in cleaned
    assert "#" not in cleaned
    assert "`" not in cleaned
    assert "•" not in cleaned
    assert "—" not in cleaned
    assert "--" not in cleaned
    assert "🎉" not in cleaned
    assert "✅" not in cleaned
    assert "https://" not in cleaned
    assert "wa.me" not in cleaned
    assert "Booking Summary, Laser Teeth Whitening, 8500 rupees" in cleaned
    assert "Consultation, 800 rupees (20 mins), Receipt:" in cleaned

    with patch("frontend.voice_component.components.html") as mock_html:
        html_out = render_voice_controls(
            "Hello Priya, your scaling is ₹1,500.",
            auto_speak=True,
            language="en-IN",
            reply_id="sess-1:2",
            audio_base64="SUQzdummyMP3==",
            tts_base_url="http://127.0.0.1:8000",
        )

    mock_html.assert_called_once()
    assert mock_html.call_args.kwargs.get("height") == 96
    assert "SpeechRecognition" in html_out
    assert "webkitSpeechRecognition" in html_out
    assert "speechSynthesis" in html_out
    assert "__mforgeLastSpokenId" in html_out
    assert "stChatInputTextArea" in html_out
    assert "1500 rupees" in html_out
    assert "data:audio/mp3;base64," in html_out
    assert "SUQzdummyMP3==" in html_out
    assert "http://127.0.0.1:8000/tts?text=" in html_out
    assert "stream=true" in html_out
    assert "continuous = true" in html_out
    assert "interimResults = true" in html_out
    assert "committedTranscript" in html_out
    assert "userStopped" in html_out
    assert "Send Now" in html_out
    assert "2200" in html_out
    assert "speechEndTimer" in html_out
    assert "submittedThisTurn" in html_out
    assert "utterance.rate = 1.15" in html_out
    assert "utterance.pitch = 1.06" in html_out
    assert "onspeechstart" in html_out
    assert "not-allowed" in html_out
    assert "aborted" in html_out


def test_v4_edge_tts_synthesis_and_chat_audio_base64(test_client):
    import asyncio
    from backend.tts_service import synthesize_speech_base64

    captured_calls = []

    class FakeCommunicate:
        def __init__(self, text, *, voice, rate, pitch):
            captured_calls.append({"text": text, "voice": voice, "rate": rate, "pitch": pitch})

        async def stream(self):
            yield {"type": "audio", "data": b"FAKE_MP3_HEADER_"}
            yield {"type": "WordBoundary", "data": b""}
            yield {"type": "audio", "data": b"PAYLOAD"}

    with patch("backend.tts_service.edge_tts.Communicate", FakeCommunicate):
        b64_in = asyncio.run(synthesize_speech_base64("Consultation is ₹800.", language="en-IN"))
        b64_us = asyncio.run(synthesize_speech_base64("Hello!", language="en-US"))

    assert b64_in == base64.b64encode(b"FAKE_MP3_HEADER_PAYLOAD").decode("ascii")
    assert base64.b64decode(b64_in) == b"FAKE_MP3_HEADER_PAYLOAD"
    assert captured_calls[0] == {
        "text": "Consultation is 800 rupees.",
        "voice": "en-IN-NeerjaNeural",
        "rate": "+14%",
        "pitch": "+2Hz",
    }
    assert captured_calls[1]["voice"] == "en-US-JennyNeural"
    assert b64_us is not None

    # Graceful None return on edge_tts error
    class BrokenCommunicate:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self):
            raise RuntimeError("Network unreachable")
            yield {}  # pragma: no cover

    with patch("backend.tts_service.edge_tts.Communicate", BrokenCommunicate):
        failed = asyncio.run(synthesize_speech_base64("Test failure", language="en-IN"))
    assert failed is None

    # POST /chat returns immediately without invoking TTS (audio_base64 is None); GET /tts serves JSON or MP3 stream
    client, _ = test_client
    turn = ReceptionistAIResponse(
        reply_text="Scaling costs ₹1,500.",
        service_requested="Ultrasonic Scaling & Polishing (Teeth Cleaning)",
        lead_status="Inquiry",
        save_lead=False,
    )
    captured_calls.clear()
    with (
        patch("backend.tts_service.edge_tts.Communicate", FakeCommunicate),
        patch("backend.main.generate_receptionist_reply", return_value=turn),
    ):
        chat_resp = client.post(
            "/chat",
            json={
                "business_id": "smilecare_dental",
                "session_id": "sess-tts",
                "message": "How much is scaling?",
                "history": [],
                "language": "en-IN",
            },
        )
        assert chat_resp.status_code == 200
        assert chat_resp.json()["audio_base64"] is None
        assert len(captured_calls) == 0

        tts_resp = client.get("/tts", params={"text": "Welcome!", "lang": "en-IN"})
        assert tts_resp.status_code == 200
        assert tts_resp.json()["audio_base64"] == b64_in

        tts_stream_resp = client.get(
            "/tts",
            params={"text": "Welcome!", "lang": "en-IN", "stream": "true"},
        )
        assert tts_stream_resp.status_code == 200
        assert tts_stream_resp.headers["content-type"].startswith("audio/mpeg")
        assert tts_stream_resp.content == b"FAKE_MP3_HEADER_PAYLOAD"


def test_history_window_trimmed_to_last_eight_messages():
    from backend.ai_service import MAX_HISTORY_MESSAGES, _build_contents, _build_openai_messages
    from backend.schemas import ChatMessage

    assert MAX_HISTORY_MESSAGES == 8
    history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"turn-{i}")
        for i in range(14)
    ]

    openai_msgs = _build_openai_messages("sys", history, "latest-msg")
    # 1 system + 8 history + 1 latest = 10
    assert len(openai_msgs) == 10
    assert openai_msgs[0]["role"] == "system"
    assert [m["content"] for m in openai_msgs[1:-1]] == [f"turn-{i}" for i in range(6, 14)]
    assert openai_msgs[-1]["content"] == "latest-msg"

    gemini_contents = _build_contents(history, "latest-msg")
    # 8 history + 1 latest = 9
    assert len(gemini_contents) == 9
    assert [c.parts[0].text for c in gemini_contents[:-1]] == [f"turn-{i}" for i in range(6, 14)]
    assert gemini_contents[-1].parts[0].text == "latest-msg"


def test_v4_frontend_zero_pandas_and_health_v4(test_client):
    import backend.tts_service as tts_service
    import frontend.app as frontend_app
    import frontend.voice_component as voice_component

    assert hasattr(frontend_app, "render_voice_controls")
    assert hasattr(voice_component, "sanitize_text_for_speech")
    assert hasattr(tts_service, "synthesize_speech_base64")
    assert "pandas" not in sys.modules

    dental = get_business_by_id("smilecare_dental")
    salon = get_business_by_id("glowcraft_salon")
    assert dental is not None and salon is not None
    assert (
        frontend_app.build_welcome_greeting(dental)
        == "Namaste! Welcome to SmileCare Dental Studio, Jubilee Hills. How can I help you with your dental visit or appointment today?"
    )
    assert (
        frontend_app.build_welcome_greeting(salon)
        == "Namaste! Welcome to GlowCraft Skin & Salon, Hyderabad. How can I help you with your visit or appointment today?"
    )

    client, _ = test_client
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["version"] == "5.0.0"


def test_v5_reschedule_conflict_and_cancel_frees_slot(test_client):
    from backend.scheduler import list_customer_appointments

    client, SessionLocal = test_client
    tomorrow_str = (now_in_ist() + timedelta(days=1)).strftime("%Y-%m-%d")

    with SessionLocal() as db:
        b1 = book_appointment(
            business_id="smilecare_dental",
            customer_name="Aarav Mehta",
            customer_phone="9876543210",
            service="Dental Consultation & Digital X-Ray",
            date_str=tomorrow_str,
            time_slot="11:00",
            db=db,
        )
        b2 = book_appointment(
            business_id="smilecare_dental",
            customer_name="Meera Iyer",
            customer_phone="9123456789",
            service="Ultrasonic Scaling & Polishing (Teeth Cleaning)",
            date_str=tomorrow_str,
            time_slot="12:00",
            db=db,
        )
        assert b1["success"] and b2["success"]
        appt1_id = b1["appointment_id"]

        upcoming = list_customer_appointments(db, "smilecare_dental", "+91 98765 43210")
        assert len(upcoming) == 1
        assert upcoming[0]["appointment_id"] == appt1_id

    # Rescheduling onto an already-booked slot (12:00) must fail with 409 Conflict
    with patch("backend.notifications.os.getenv", side_effect=lambda k, d="": d):
        conflict_resp = client.post(
            "/appointments/reschedule",
            json={
                "business_id": "smilecare_dental",
                "customer_phone": "9876543210",
                "new_date_str": tomorrow_str,
                "new_time_str": "12:00",
            },
        )
        assert conflict_resp.status_code == 409

        # Rescheduling to free slot 15:00 succeeds
        ok_resp = client.post(
            "/appointments/reschedule",
            json={
                "business_id": "smilecare_dental",
                "customer_phone": "9876543210",
                "new_date_str": tomorrow_str,
                "new_time_str": "15:00",
                "appointment_id": appt1_id,
            },
        )
        assert ok_resp.status_code == 200
        ok_body = ok_resp.json()
        assert ok_body["appointment_id"] == appt1_id
        assert ok_body["time_slot"] == "15:00"
        assert ok_body["whatsapp_receipt_url"].startswith("https://wa.me/919876543210?text=")

        # Old slot 11:00 is freed and 15:00 is taken
        with SessionLocal() as db:
            slots = get_available_slots("smilecare_dental", tomorrow_str, db=db)
            assert "11:00" in slots
            assert "15:00" not in slots

        # Cancel Aarav's rescheduled appointment
        cancel_resp = client.post(
            "/appointments/cancel",
            json={
                "business_id": "smilecare_dental",
                "customer_phone": "9876543210",
                "appointment_id": appt1_id,
            },
        )
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "Cancelled"

    # Freed slot 15:00 is bookable again by another customer
    with SessionLocal() as db:
        slots_after_cancel = get_available_slots("smilecare_dental", tomorrow_str, db=db)
        assert "15:00" in slots_after_cancel
        rebook = book_appointment(
            business_id="smilecare_dental",
            customer_name="Divya Nair",
            customer_phone="9999888877",
            service="Dental Consultation & Digital X-Ray",
            date_str=tomorrow_str,
            time_slot="15:00",
            db=db,
        )
        assert rebook["success"] is True

    # Notification logs include booking_updated and booking_cancelled
    notifs = client.get("/notifications", params={"business_id": "smilecare_dental"}).json()["notifications"]
    events = {n["event_type"] for n in notifs}
    assert "booking_updated" in events
    assert "booking_cancelled" in events


def test_v5_create_business_onboarding_and_reload(test_client, tmp_path, monkeypatch):
    import backend.knowledge as knowledge

    client, SessionLocal = test_client
    temp_json = tmp_path / "businesses.json"
    temp_json.write_text(
        knowledge.DEFAULT_BUSINESSES_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(knowledge, "DEFAULT_BUSINESSES_PATH", temp_json)
    knowledge.reload_businesses(temp_json)

    payload = {
        "business_id": "zenith_physio",
        "name": "Zenith Physio Care, Hyderabad",
        "category": "Physiotherapy & Rehab",
        "address": "Plot 18, Madhapur, Hyderabad, Telangana 500081",
        "phone": "+91 40 2300 4455",
        "whatsapp_number": "+91 98480 44550",
        "owner_email": "owner@zenithphysio.in",
        "working_hours": {"open": "09:30", "close": "20:00", "closed_days": ["sunday"]},
        "break_window": "13:30-14:30",
        "slot_duration_minutes": 30,
        "services": [
            {"name": "General Consultation", "price_inr": 500, "duration_mins": 30},
            {"name": "Sports Rehab", "price_inr": 1800, "duration_mins": 45},
        ],
        "staff": ["Dr. Kavya Rao", "Dr. Arjun Mehta"],
    }

    create_resp = client.post("/businesses", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["id"] == "zenith_physio"
    assert created["owner_email"] == "owner@zenithphysio.in"

    list_resp = client.get("/businesses")
    assert list_resp.status_code == 200
    assert any(b["id"] == "zenith_physio" for b in list_resp.json())

    # Duplicate ID rejected with 409
    dup_resp = client.post("/businesses", json=payload)
    assert dup_resp.status_code == 409

    # New business supports slot generation immediately (Monday 2026-12-07)
    with SessionLocal() as db:
        fake_now = datetime(2026, 12, 7, 9, 0, tzinfo=IST_TZ)
        slots = get_available_slots("zenith_physio", "2026-12-07", db=db, now_ist=fake_now)
        assert "09:30" in slots
        assert "13:30" not in slots


def test_v5_launcher_bat_health_v5_and_zero_pandas_with_plotly(test_client):
    from pathlib import Path
    import frontend.app as frontend_app

    bat_path = Path(__file__).resolve().parent.parent / "start_mforge.bat"
    assert bat_path.exists()
    bat_text = bat_path.read_text(encoding="utf-8")
    assert "20128" in bat_text
    assert "8000" in bat_text
    assert "8501" in bat_text
    assert "http://localhost:8501" in bat_text

    parsed_services = frontend_app.parse_services_input("General Consultation:500, Teeth Whitening:3500")
    assert len(parsed_services) == 2
    assert parsed_services[0]["price_inr"] == 500
    assert parsed_services[1]["price_inr"] == 3500

    assert hasattr(frontend_app, "render_analytics_section")
    assert hasattr(frontend_app, "render_onboarding_wizard")
    assert "pandas" not in sys.modules

    client, _ = test_client
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["version"] == "5.0.0"
