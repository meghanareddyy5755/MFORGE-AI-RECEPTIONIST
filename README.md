# M-Forge AI Receptionist — V5 Multi-Tenant SaaS Edition

> **Building Software & Intelligent Systems**

A production-structured, multi-tenant **AI Business Receptionist SaaS** built with **Python, FastAPI, Streamlit, SQLAlchemy (SQLite / PostgreSQL-ready), Pydantic, Plotly, `edge-tts`, and OmniRoute**.

Customers can ask grounded questions (pricing in INR, specialists, timings, policies), check live IST appointment slots, book, reschedule, or cancel appointments by text or natural voice—while business owners get a real-time dashboard with revenue analytics, WhatsApp receipts & reminders, email alert logs, and self-serve onboarding.

---

## 1. Project Overview & Architecture

### Zero-Cost Local-First AI & Zero-Pandas Architecture
- **OmniRoute Primary Gateway (`http://localhost:20128/v1`):** Routes OpenAI-compatible chat & tool-calling requests through the `receptionist-chain` combo pooling free-tier Gemini + Groq models, with automatic failover to the direct Google Gemini SDK (`gemini-3.5-flash-lite`) if OmniRoute is unreachable or returns an empty response.
- **Zero-`pandas` Frontend:** The Streamlit dashboard (`frontend/app.py`) renders tables with HTML-escaped components, exports CSV via Python's built-in `csv` + `io.StringIO`, and plots interactive revenue/peak-hour charts via `plotly.graph_objects` using standard Python `dict`s and `collections.Counter`—completely avoiding `pandas`/`pyarrow` DLL blocks under Windows Smart App Control.
- **₹0 Neural Voice Pipeline:** Uses Microsoft Edge neural voices (`en-IN-NeerjaNeural` / `en-US-JennyNeural`) via `edge-tts` streamed as base64 MP3 directly inside `POST /chat` and `GET /tts`, paired with continuous Web Speech API `SpeechRecognition` (with browser `speechSynthesis` fallback when offline).

### Architecture Diagram

```text
+-----------------------------------------------------------------------------+
|                        Streamlit Frontend (Port 8501)                       |
|  Tab 1: Customer Widget + Voice Bar (frontend/voice_component.py)           |
|    - Continuous SpeechRecognition (2.2s silence auto-submit / Send Now)     |
|    - edge-tts MP3 Audio Player (fallback: browser SpeechSynthesis)          |
|  Tab 2: Owner Dashboard (Zero-Pandas HTML Tables + Plotly Analytics)        |
|    - KPIs, Revenue/Hour Charts, Appointments, Reminders, SaaS Onboarding    |
+--------------------------------------+--------------------------------------+
                                       | HTTP (REST / JSON)
                                       v
+-----------------------------------------------------------------------------+
|                         FastAPI Backend (Port 8000)                         |
|  backend/main.py  <-->  backend/ai_service.py  <-->  OmniRoute (:20128/v1)  |
|        |                        |                       (Gemini + Groq)     |
|        |                        |                    Fallback: google-genai |
|        v                        v                                           |
|  backend/scheduler.py     backend/tts_service.py     backend/notifications  |
|  (IST slots, double-book  (edge-tts NeerjaNeural     (SMTP STARTTLS +       |
|   guard, reschedule/      base64 MP3 + sanitizer)     dry-run audit logs)   |
|   cancel, wa.me links)                                                      |
+--------------------------------------+--------------------------------------+
                                       | SQLAlchemy ORM
                                       v
+-----------------------------------------------------------------------------+
|                  SQLite (mforge.db) / PostgreSQL-ready                      |
|   Tables: leads | appointments (unique active slot index) | notification_logs|
|   Config: data/businesses.json (multi-tenant profiles + live registry)      |
+-----------------------------------------------------------------------------+
```

---

## 2. Version Evolution (V1 → V5)

- **V1 — Core Multi-Business Receptionist:**
  - Multi-business profile switching (`SmileCare Dental Studio, Hyderabad` and `GlowCraft Skin & Salon, Hyderabad`) from `data/businesses.json`.
  - Strict JSON-grounded answers, 10-digit Indian phone normalization, session/phone lead deduplication in SQLite, and a two-tab Customer Widget + Business Owner Dashboard with CSV export.
- **V2 — Built-In SQLite Smart Scheduler:**
  - Structured `working_hours`, `break_window`, and `slot_duration_minutes` per business (`Asia/Kolkata` IST clock).
  - Transactional booking with partial unique active-slot constraint (`uq_confirmed_appointment_slot`) preventing double-booking, past-slot filtering for today, and LLM function calling.
- **V3 — Automated Notifications & WhatsApp Workflows:**
  - FastAPI `BackgroundTasks` dispatching SMTP STARTTLS email alerts (with safe `"logged_dry_run"` fallback when SMTP credentials are unset) persisted in `notification_logs`.
  - One-click `https://wa.me/91<10-digit>?text=...` WhatsApp booking receipts and tomorrow's IST appointment reminders queue (`GET /reminders/upcoming`).
- **V4 / V4.1 — Voice Receptionist Mode:**
  - `edge-tts` neural Indian female voice (`en-IN-NeerjaNeural` at `+14%` rate, `+2Hz` pitch; `en-US-JennyNeural` for `en-US`) returned inline as `audio_base64` on `/chat` and `/tts`.
  - Speech sanitizer stripping Markdown/URLs/emojis and converting `₹` amounts to spoken rupees, paired with continuous `SpeechRecognition` across mid-sentence pauses (`2.2s` silence timer + **Send Now** button).
- **V5 — Complete Multi-Tenant SaaS Edition:**
  - Customer self-service **Reschedule & Cancel Engine** (`list_customer_appointments`, `reschedule_appointment`, `cancel_appointment`, `POST /appointments/reschedule`, `POST /appointments/cancel`) with `booking_updated` / `booking_cancelled` alerts.
  - **Self-Serve Business Onboarding Wizard** (`POST /businesses` + Tab 2 `st.form` wizard) persisting new profiles to `data/businesses.json` and reloading the live registry.
  - **Zero-Pandas Revenue & Peak-Hour Analytics** using `plotly.graph_objects` (`Bookings & Estimated Revenue (₹) by Service` and `Bookings by Hour of Day`).
  - One-click **`start_mforge.bat`** Windows launcher.

---

## 3. Project Structure

```text
M-Forge AI Receptionist/
├── backend/
│   ├── __init__.py
│   ├── ai_service.py           # OmniRoute OpenAI-compatible 1-pass/tool engine + Gemini fallback
│   ├── database.py             # SQLAlchemy models (Lead, Appointment, NotificationLog)
│   ├── knowledge.py            # Multi-tenant JSON loader, writer & BUSINESS_REGISTRY
│   ├── main.py                 # FastAPI app & V1–V5 REST endpoints
│   ├── notification_service.py # Compatibility re-export of notification helpers
│   ├── notifications.py        # SMTP STARTTLS + dry-run audit logging
│   ├── scheduler.py            # IST slot generator, booking, reschedule & cancel engine
│   ├── schemas.py              # Pydantic contracts & WhatsApp URL builders
│   └── tts_service.py          # edge-tts neural MP3 synthesis & speech sanitizer
├── data/
│   └── businesses.json         # Multi-business profiles (services, hours, staff, owner_email)
├── frontend/
│   ├── app.py                  # Zero-pandas Streamlit SaaS UI (Tabs, Onboarding, Plotly)
│   └── voice_component.py      # Neural MP3 + Web Speech API continuous voice bar
├── tests/
│   └── test_app.py             # 21 automated unit & FastAPI integration tests
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .env, .venv/, __pycache__/, .pytest_cache/, *.db
├── requirements.txt
├── start_mforge.bat            # One-click Windows launcher
└── README.md
```

---

## 4. Quickstart (Windows)

### Step 1: Virtual Environment & Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 2: Configure `.env`

Copy `.env.example` to `.env` (never commit `.env` to Git) and configure your provider keys:

```env
# Primary AI Gateway (OmniRoute)
OMNIROUTE_BASE_URL=http://localhost:20128/v1
OMNIROUTE_API_KEY=your_omniroute_api_key_here
OMNIROUTE_MODEL=receptionist-chain

# Fallback AI Engine (Google Gemini direct SDK)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Optional SMTP (leave blank for safe logged_dry_run mode)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
```

### Step 3A: One-Click Launch

Double-click **`start_mforge.bat`** or run from PowerShell:

```powershell
.\start_mforge.bat
```

It checks ports `20128` (OmniRoute), `8000` (FastAPI), and `8501` (Streamlit), starts any missing service, and opens `http://localhost:8501`.

### Step 3B: Manual 3-Service Startup

**Terminal 1 — OmniRoute Proxy (Port 20128):**
```powershell
omniroute
```

**Terminal 2 — FastAPI Backend (Port 8000):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 3 — Streamlit Frontend (Port 8501):**
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

---

## 5. API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Service status, API version (`5.0.0`), and AI provider configuration flags |
| `GET /businesses` | List all configured multi-tenant business profiles |
| `GET /businesses/{business_id}` | Fetch a single business profile by ID |
| `POST /businesses` | Onboard a new business profile, persist to `data/businesses.json`, and reload registry |
| `POST /chat` | Process chat/voice turn with tool calling, lead upsert, alerts, WhatsApp link & `audio_base64` |
| `GET /appointments` | List appointments filtered by `business_id`, `date` (`YYYY-MM-DD`), and `status` |
| `POST /appointments/reschedule` | Reschedule an upcoming confirmed appointment (validates hours, breaks & conflicts) |
| `POST /appointments/cancel` | Cancel an upcoming confirmed appointment by phone/ID and free the time slot |
| `PATCH /appointments/{id}/cancel` | Cancel a confirmed appointment from the Owner Dashboard by ID |
| `GET /leads` | Fetch dashboard KPI metrics and searchable/filterable customer leads |
| `GET /notifications` | Fetch persistent email & dry-run notification audit logs (`notification_logs`) |
| `GET /reminders/upcoming` | Fetch tomorrow's (IST) confirmed appointments with pre-filled WhatsApp reminder links |
| `GET /tts?text=...&lang=en-IN` | Synthesize base64 MP3 audio via `edge-tts` (`en-IN-NeerjaNeural` / `en-US-JennyNeural`) |

---

## 6. Verification & Test Suite

Run syntax compilation and the full 21-test `pytest` suite:

```powershell
.\.venv\Scripts\python.exe -m py_compile backend\main.py backend\ai_service.py backend\database.py backend\notifications.py backend\notification_service.py backend\scheduler.py backend\schemas.py backend\knowledge.py backend\tts_service.py frontend\app.py frontend\voice_component.py tests\test_app.py
.\.venv\Scripts\python.exe -m pytest -v
```
