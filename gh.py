#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  N.E.X.U.S — Neural EXtended Unified System  |  Single-File Edition         ║
║  Based on: https://github.com/nazirlouis/ada_local                          ║
║                                                                              ║
║  All original modules consolidated into one file:                           ║
║    config · llm · history · router · function_executor · weather · news     ║
║    tasks · calendar_manager · tts · stt · kasa_control · voice_assistant    ║
║    gui (app · handlers · tabs: dashboard, chat, planner, briefing,          ║
║          home_automation, settings · image_gen · components)                ║
║                                                                              ║
║  NEW FEATURES:                                                               ║
║    • TTS active → STT fully muted (no echo / confusion)                     ║
║    • STT only starts when Voice tab is open (not on app launch)             ║
║    • Stable Diffusion image generation (stabilityai/sd-turbo)               ║
║      "generate a image of …" / "make a image of …"                         ║
║    • Selenium + ChromeDriver for browser automation ("open google",         ║
║      "order …", etc.) – activatable by Tab key or by speech                ║
║    • phi4-mini web-searches before every reply for up-to-date context       ║
║    • Current time/date always injected into system prompt                   ║
║    • "clear history" voice command wipes .db and starts fresh session       ║
║    • 5-second post-response grace window: no "hey nexus" needed if you      ║
║      speak within 5 s of TTS finishing; silence > 5 s → wake word required ║
║    • Whisper large-v3 (or large-v2 fallback) for sharper STT accuracy       ║
║                                                                              ║
║  Requirements (pip install):                                                 ║
║    PySide6 requests duckduckgo-search python-kasa tqdm                      ║
║    transformers torch pyaudio diffusers accelerate Pillow                   ║
║    selenium webdriver-manager soundfile kokoro                              ║
║                                                                              ║
║  Ollama must be running: https://ollama.com  (model: phi4-mini:latest)      ║
║  Wake word: "Hey Nexus"                                                      ║
║  Router model auto-downloads from HuggingFace on first run.                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 · IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import math
import sys
import os
import json
import sqlite3
import threading
import datetime
import time
import re
import logging
import subprocess
import tempfile
import platform
import urllib.request
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable
import numpy as np
from difflib import SequenceMatcher
from PySide6.QtGui import (
    QPainter,
    QColor,
    QBrush,
    QRadialGradient,
    QPen
)
from PySide6.QtCore import QPointF, QRectF
try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ── Third-party (all optional-guarded where reasonable) ──────────────────────
try:
    import requests
except ImportError:
    requests = None  # type: ignore

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None  # type: ignore

# ── Stable Diffusion (sd-turbo) ───────────────────────────────────────────────
try:
    from diffusers import AutoPipelineForText2Image
    import torch as _sd_torch
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False

# ── PIL for image display ─────────────────────────────────────────────────────
try:
    from PIL import Image as _PIL_Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ── Selenium + ChromeDriver ───────────────────────────────────────────────────
try:
    from selenium import webdriver as _selenium_webdriver
    from selenium.webdriver.chrome.service import Service as _ChromeService
    from selenium.webdriver.chrome.options import Options as _ChromeOptions
    from webdriver_manager.chrome import ChromeDriverManager as _ChromeDriverManager
    HAS_SELENIUM = True
except ImportError:
    HAS_SELENIUM = False

try:
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry as retry_requests
    HAS_OPENMETEO = True
except ImportError:
    HAS_OPENMETEO = False

try:
    from kasa import Discover
    from kasa.iot import IotBulb, IotPlug, IotStrip
    import asyncio as _kasa_asyncio
    HAS_KASA = True
except ImportError:
    HAS_KASA = False

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


try:
    from piper.voice import PiperVoice
    import wave, io as _io
    HAS_PIPER = True
except ImportError:
    HAS_PIPER = False

try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False

HAS_STT = HAS_TRANSFORMERS and HAS_PYAUDIO  # STT now uses transformers + pyaudio directly

# GUI imports
try:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QTextEdit, QLineEdit, QPushButton, QScrollArea,
        QFrame, QSplitter, QStackedWidget, QListWidget, QListWidgetItem,
        QDialog, QFormLayout, QDialogButtonBox, QSizePolicy, QTabWidget,
        QProgressBar, QGroupBox, QCheckBox, QComboBox, QSpinBox,
        QDoubleSpinBox, QSlider, QMessageBox, QSystemTrayIcon, QMenu,
    )
    from PySide6.QtCore import (
        Qt, QThread, Signal, QTimer, QSize, QPropertyAnimation,
        QEasingCurve, QPoint, Slot,
    )
    from PySide6.QtGui import (
        QFont, QColor, QPalette, QIcon, QPixmap, QTextCursor, QAction,
    )
    HAS_GUI = True
except ImportError:
    HAS_GUI = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("ada")

# Suppress noisy HuggingFace warnings on Windows (symlinks, unauthenticated)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Silence chatty third-party loggers
for _noisy in ("httpx", "huggingface_hub", "huggingface_hub.utils._http",
               "urllib3", "filelock", "transformers"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 · CONFIG  (merged from config.py)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_URL           = "http://localhost:11434"
RESPONDER_MODEL      = "phi4-mini:latest"

# ── Router (FunctionGemma) ────────────────────────────────────────────────────
ROUTER_MODEL_ID      = "nlouis/pocket-ai-router"   # HuggingFace model id
ROUTER_MODEL_DIR     = Path.home() / ".nexus" / "router_model"
ROUTER_CONFIDENCE    = 0.5           # minimum confidence to use classified intent
ROUTER_LABELS        = [
    "chat",          # 0 – general LLM conversation
    "weather",       # 1 – weather query
    "news",          # 2 – daily briefing / news
    "calendar",      # 3 – calendar / schedule
    "alarm",         # 4 – alarms / timers
    "task",          # 5 – to-do / tasks
    "smart_home",    # 6 – Kasa lights / plugs
    "web_search",    # 7 – search the web
    "shopping",      # 8 – product/price search (no API, DuckDuckGo)
    "system",        # 9 – system info
]

# ── TTS (Piper) ───────────────────────────────────────────────────────────────
TTS_VOICE_MODEL      = "en_GB-northern_english_male-medium"
TTS_MODEL_DIR        = Path.home() / ".nexus" / "tts"
TTS_MODEL_URL        = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main"
    "/en/en_GB/northern_english_male/medium"
    "/en_GB-northern_english_male-medium.onnx"
)
TTS_CONFIG_URL       = TTS_MODEL_URL + ".json"

# ── STT / Voice ───────────────────────────────────────────────────────────────
VOICE_ASSISTANT_ENABLED     = True
WAKE_WORD = "nexus"

WAKE_VARIANTS = [
    "hey nexus",
    "hey next us",
    "hey nexis",
    "hey neck sauce",
    "nexus",
    "next us",
    "nexis",
    "neck sauce",
    "nextis",
    "a nexus",
    "okay nexus",
]

WAKE_WORD_SENSITIVITY = 0.68
WAKE_WORD_CONFIRMATION_COUNT = 1

# Seconds of silence after TTS finishes before wake word is needed again
POST_RESPONSE_GRACE_SECS = 5.0

RECORD_SECS = 4

# ── Stable Diffusion ──────────────────────────────────────────────────────────
SD_MODEL_ID  = "stabilityai/sd-turbo"
SD_IMAGE_DIR = Path.home() / ".nexus" / "images"
SD_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# ── Selenium ──────────────────────────────────────────────────────────────────
SELENIUM_HEADLESS = False   # set True to run browser in background


def is_wake_word(text: str) -> bool:
    text = text.lower().strip()

    # Exact / common Whisper mistakes
    for variant in WAKE_VARIANTS:
        if variant in text:
            return True

    # Fuzzy similarity match against "hey nexus" and "nexus"
    for target in ("hey nexus", WAKE_WORD):
        similarity = SequenceMatcher(None, text, target).ratio()
        if similarity > WAKE_WORD_SENSITIVITY:
            return True
    return False
USE_PORCUPINE_WAKE_WORD     = False
PORCUPINE_ACCESS_KEY        = None   # https://console.picovoice.ai/

# ── Weather (auto-detected or fallback) ───────────────────────────────────────
WEATHER_LATITUDE     = 40.7128       # fallback: New York City
WEATHER_LONGITUDE    = -74.0060
WEATHER_TIMEZONE     = "America/New_York"

# ── Smart Home ────────────────────────────────────────────────────────────────
KASA_DISCOVER_TIMEOUT = 5            # seconds

# ── Chat History ─────────────────────────────────────────────────────────────
HISTORY_DB_PATH      = Path.home() / ".nexus" / "chat_history.db"
MAX_CONTEXT_MESSAGES = 20

# ── UI ────────────────────────────────────────────────────────────────────────
APP_NAME             = "N.E.X.U.S"
APP_VERSION          = "1.0.0 (single-file)"
WINDOW_WIDTH         = 1200
WINDOW_HEIGHT        = 800
DARK_MODE            = True

# Function schemas (used by router / executor)
FUNCTION_SCHEMAS = {
    "set_light": {
        "description": "Control a smart light",
        "parameters": {
            "action": {"type": "string", "description": "on, off, or dim"},
            "room":   {"type": "string", "description": "room name"},
            "brightness": {"type": "integer", "description": "0-100 percent"},
        },
    },
    "set_timer": {
        "description": "Set a countdown timer",
        "parameters": {
            "duration_seconds": {"type": "integer"},
            "label": {"type": "string"},
        },
    },
    "add_task": {
        "description": "Add a to-do item",
        "parameters": {
            "text": {"type": "string"},
        },
    },
    "add_event": {
        "description": "Add a calendar event",
        "parameters": {
            "title": {"type": "string"},
            "date":  {"type": "string", "description": "YYYY-MM-DD"},
            "time":  {"type": "string", "description": "HH:MM"},
        },
    },
}

# Ensure data dirs exist
Path.home().joinpath(".nexus").mkdir(parents=True, exist_ok=True)
HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1b · AUTO LOCATION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _tqdm_bar(desc: str, total: int = 100, unit: str = "%"):
    """Return a tqdm bar (or a no-op context if tqdm not installed)."""
    if HAS_TQDM:
        return _tqdm(total=total, desc=desc, unit=unit, ncols=70,
                     bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} {unit}")
    class _Noop:
        def update(self, n=1): pass
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
    return _Noop()


def detect_location() -> bool:
    """
    Attempt to auto-detect lat/lon via ip-api.com (free, no key needed).
    Updates WEATHER_LATITUDE / WEATHER_LONGITUDE globals.
    Returns True on success.
    """
    global WEATHER_LATITUDE, WEATHER_LONGITUDE, WEATHER_TIMEZONE
    if not requests:
        return False
    bar = _tqdm_bar("📍 Detecting location", total=3, unit="step")
    try:
        bar.update(1)
        r = requests.get("http://ip-api.com/json/?fields=lat,lon,timezone,status", timeout=5)
        bar.update(1)
        data = r.json()
        if data.get("status") == "success":
            WEATHER_LATITUDE  = data["lat"]
            WEATHER_LONGITUDE = data["lon"]
            WEATHER_TIMEZONE  = data.get("timezone", WEATHER_TIMEZONE)
            bar.update(1)
            bar.close()
            log.info(f"Location detected: {WEATHER_LATITUDE:.4f}, {WEATHER_LONGITUDE:.4f} ({WEATHER_TIMEZONE})")
            return True
        bar.close()
        return False
    except Exception as e:
        bar.close()
        log.warning(f"Location detection failed: {e}")
        return False



class OllamaLLM:
    """Thin wrapper around the Ollama /api/chat endpoint with streaming."""

    def __init__(self, model: str = RESPONDER_MODEL, url: str = OLLAMA_URL):
        self.model = model
        self.base_url = url.rstrip("/")   # e.g. http://localhost:11434
        self._base_system = (
            "You are N.E.X.U.S (Neural EXtended Unified System), a helpful, concise, "
            "friendly AI assistant running entirely on the user's local machine. "
            "Keep responses clear and to the point. Never refer to yourself as A.D.A. "
            "You always know the current date and time because it is injected into your context. "
            "Use web search results provided in the context to stay up-to-date on current events."
        )

    def _system_prompt(self) -> str:
        """Build system prompt with live date/time."""
        now = datetime.datetime.now()
        return (
            f"{self._base_system}\n\n"
            f"CURRENT DATE: {now.strftime('%A, %B %d, %Y')}\n"
            f"CURRENT TIME: {now.strftime('%I:%M %p')} ({now.strftime('%Z') or 'local time'})"
        )

    def _web_search_context(self, query: str, max_results: int = 3) -> str:
        """Run a quick DuckDuckGo search and return formatted snippets for context."""
        if DDGS is None:
            return ""
        try:
            with DDGS() as ddg:
                results = list(ddg.text(query, max_results=max_results))
            if not results:
                return ""
            snippets = "\n".join(
                f"- {r.get('title','')}: {r.get('body','')[:200]}"
                for r in results
            )
            return f"\n\nWEB SEARCH CONTEXT (for '{query}'):\n{snippets}"
        except Exception as e:
            log.debug(f"Web search context error: {e}")
            return ""

    def chat(
        self,
        messages: List[Dict],
        stream_callback: Optional[Callable[[str], None]] = None,
        search_query: Optional[str] = None,
    ) -> str:
        """Send a conversation via /api/chat and return the full response string."""
        if not requests:
            return "[Error: 'requests' library not installed]"

        system = self._system_prompt()
        if search_query:
            system += self._web_search_context(search_query)

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": stream_callback is not None,
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=stream_callback is not None,
                timeout=120,
            )
            resp.raise_for_status()
        except Exception as e:
            err = f"[Ollama error: {e}]"
            log.error(err)
            return err

        if stream_callback is None:
            data = resp.json()
            return data.get("message", {}).get("content", "")

        # Streaming
        full = []
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    full.append(token)
                    stream_callback(token)
                if chunk.get("done"):
                    break
            except json.JSONDecodeError:
                continue
        return "".join(full)

    def generate(self, prompt: str, search_query: Optional[str] = None) -> str:
        """Single-turn generation via /api/generate (faster for one-shot prompts)."""
        if not requests:
            return "[Error: 'requests' library not installed]"
        system = self._system_prompt()
        if search_query:
            system += self._web_search_context(search_query)
        payload = {
            "model": self.model,
            "prompt": f"{system}\n\n{prompt}",
            "stream": False,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            err = f"[Ollama generate error: {e}]"
            log.error(err)
            return err

    def is_available(self) -> bool:
        if not requests:
            return False
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        if not requests:
            return []
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            data = r.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 · CHAT HISTORY  (merged from core/history.py)
# ─────────────────────────────────────────────────────────────────────────────

class ChatHistory:
    def __init__(
        self,
        db_path: Path = (
            Path.home()
            / ".nexus"
            / "chat_history.db"
        ),
    ):
        self.db_path = db_path

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._init_db()

    # ──────────────────────────────────────────────────────────────────
    # Initialize SQLite database
    # ──────────────────────────────────────────────────────────────────
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:

            # Sessions table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Messages table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    role TEXT,
                    content TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            conn.commit()

            # Validate sessions schema
            cols = conn.execute(
                "PRAGMA table_info(sessions)"
            ).fetchall()

            col_names = [c[1] for c in cols]

            if "created_at" not in col_names:
                print(
                    "[ChatHistory] Old schema detected. "
                    "Rebuilding database..."
                )

                conn.execute("DROP TABLE IF EXISTS sessions")
                conn.execute("DROP TABLE IF EXISTS messages")

                conn.execute(
                    """
                    CREATE TABLE sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                conn.execute(
                    """
                    CREATE TABLE messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER,
                        role TEXT,
                        content TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                conn.commit()

    # ──────────────────────────────────────────────────────────────────
    # Create new chat session
    # ──────────────────────────────────────────────────────────────────
    def new_session(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO sessions DEFAULT VALUES"
            )

            conn.commit()

            return cur.lastrowid

    # ──────────────────────────────────────────────────────────────────
    # Add message
    # ──────────────────────────────────────────────────────────────────
    def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
    ):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    session_id,
                    role,
                    content
                )
                VALUES (?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                ),
            )

            conn.commit()

    # ──────────────────────────────────────────────────────────────────
    # Get conversation messages
    # ──────────────────────────────────────────────────────────────────
    def get_messages(
        self,
        session_id: int,
        limit: int = 20,
    ) -> list:

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    session_id,
                    limit,
                ),
            ).fetchall()

        rows.reverse()

        return [
            {
                "role": role,
                "content": content,
            }
            for role, content in rows
        ]

    # ──────────────────────────────────────────────────────────────────
    # Get latest session
    # ──────────────────────────────────────────────────────────────────
    def latest_session(self):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT id
                FROM sessions
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

        return row[0] if row else None

    # ──────────────────────────────────────────────────────────────────
    # Clear all history
    # ──────────────────────────────────────────────────────────────────
    def clear_all(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")

            conn.commit()

    # ──────────────────────────────────────────────────────────────────
    # Delete one session
    # ──────────────────────────────────────────────────────────────────
    def delete_session(
        self,
        session_id: int,
    ):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )

            conn.execute(
                "DELETE FROM sessions WHERE id = ?",
                (session_id,),
            )

            conn.commit()

    # ──────────────────────────────────────────────────────────────────
    # Get all sessions
    # ──────────────────────────────────────────────────────────────────
    def list_sessions(self):
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at
                FROM sessions
                ORDER BY id DESC
                """
            ).fetchall()

        return rows

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 · INTENT ROUTER  (merged from core/router.py)
# ─────────────────────────────────────────────────────────────────────────────

class FunctionRouter:
    """
    Downloads the fine-tuned FunctionGemma classifier from HuggingFace on first
    run, then classifies user input into one of ROUTER_LABELS.
    Falls back to 'chat' if the model is unavailable.
    """

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._labels = ROUTER_LABELS
        self._loaded = False
        self._load_thread = threading.Thread(target=self._load, daemon=True)
        self._load_thread.start()

    def _load(self):
        if not HAS_TRANSFORMERS:
            log.warning("Router: transformers not installed — will fall back to 'chat'")
            return
        try:
            log.info(f"Router: loading {ROUTER_MODEL_ID} …")
            ROUTER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            self._tokenizer = AutoTokenizer.from_pretrained(
                ROUTER_MODEL_ID, cache_dir=str(ROUTER_MODEL_DIR)
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                ROUTER_MODEL_ID, cache_dir=str(ROUTER_MODEL_DIR)
            )
            self._model.eval()
            self._loaded = True
            log.info("Router: model ready.")
        except Exception as e:
            log.error(f"Router: failed to load model — {e}")

    def classify(self, text: str) -> tuple[str, float]:
        """Return (intent_label, confidence)."""
        if not self._loaded or self._model is None:
            return "chat", 0.0
        try:
            inputs = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=128
            )
            with torch.no_grad():
                logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            idx = int(probs.argmax())
            conf = float(probs[idx])
            label = self._labels[idx] if idx < len(self._labels) else "chat"
            if conf < ROUTER_CONFIDENCE:
                return "chat", conf
            return label, conf
        except Exception as e:
            log.error(f"Router classify error: {e}")
            return "chat", 0.0

    def is_ready(self) -> bool:
        return self._loaded


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 · WEATHER  (merged from core/weather.py)
# ─────────────────────────────────────────────────────────────────────────────

class WeatherService:
    """Fetches current weather and hourly forecast from Open-Meteo (free, no key)."""

    WMO_CODES = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Icy fog", 51: "Light drizzle", 53: "Moderate drizzle",
        55: "Dense drizzle", 61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
        95: "Thunderstorm", 96: "Thunderstorm + hail", 99: "Heavy thunderstorm",
    }

    def __init__(self):
        self._cache: Optional[Dict] = None
        self._cache_time: float = 0
        self._cache_ttl = 600  # 10 minutes

    def _fetch(self) -> Optional[Dict]:
        if not requests:
            return None
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={WEATHER_LATITUDE}&longitude={WEATHER_LONGITUDE}"
            f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,"
            f"weather_code,wind_speed_10m,precipitation"
            f"&hourly=temperature_2m,weather_code"
            f"&timezone={WEATHER_TIMEZONE}&forecast_days=1"
        )
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            log.error(f"Weather fetch error: {e}")
            return None

    def get(self) -> Optional[Dict]:
        now = time.time()
        if self._cache and (now - self._cache_time) < self._cache_ttl:
            return self._cache
        data = self._fetch()
        if data:
            self._cache = data
            self._cache_time = now
        return data

    def summary(self) -> str:
        data = self.get()
        if not data:
            return "Weather data unavailable."
        c = data.get("current", {})
        code = c.get("weather_code", 0)
        desc = self.WMO_CODES.get(code, "Unknown")
        temp = c.get("temperature_2m", "?")
        feels = c.get("apparent_temperature", "?")
        humidity = c.get("relative_humidity_2m", "?")
        wind = c.get("wind_speed_10m", "?")
        return (
            f"{desc}, {temp}°C (feels like {feels}°C). "
            f"Humidity {humidity}%, Wind {wind} km/h."
        )


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 · NEWS  (merged from core/news.py)
# ─────────────────────────────────────────────────────────────────────────────

class NewsService:
    """DuckDuckGo news search + optional Ollama curation."""

    TOPICS = ["Technology", "Science", "Top Stories"]

    def __init__(self, llm: OllamaLLM):
        self._llm = llm
        self._cache: Dict[str, List[Dict]] = {}
        self._cache_time: Dict[str, float] = {}
        self._cache_ttl = 1800  # 30 minutes

    def fetch_topic(self, topic: str, max_results: int = 5) -> List[Dict]:
        now = time.time()
        if topic in self._cache and (now - self._cache_time.get(topic, 0)) < self._cache_ttl:
            return self._cache[topic]

        if DDGS is None:
            return [{"title": "duckduckgo-search not installed", "url": "", "body": ""}]

        try:
            with DDGS() as ddg:
                results = list(ddg.news(topic, max_results=max_results))
            self._cache[topic] = results
            self._cache_time[topic] = now
            return results
        except Exception as e:
            log.error(f"News fetch error ({topic}): {e}")
            return []

    def curated_briefing(self) -> str:
        """AI-curated daily briefing across all topics."""
        snippets = []
        for topic in self.TOPICS:
            articles = self.fetch_topic(topic, max_results=3)
            for a in articles:
                snippets.append(f"[{topic}] {a.get('title','')} — {a.get('body','')[:120]}")

        if not snippets:
            return "No news available."

        prompt = (
            "You are a news editor. Summarise the following headlines into a "
            "concise, engaging daily briefing in 3-5 sentences:\n\n"
            + "\n".join(snippets)
        )
        return self._llm.generate(prompt)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6b · SHOPPING SEARCH  (no API key — DuckDuckGo only)
# ─────────────────────────────────────────────────────────────────────────────

class ShoppingService:
    """
    Product search using DuckDuckGo's free text search — zero API keys needed.
    Scrapes shopping-intent results and optionally asks the LLM to summarise.
    """

    SHOPPING_SUFFIXES = ["buy", "price", "deal", "review", "cheap", "best"]

    def __init__(self, llm: OllamaLLM):
        self._llm = llm

    def search(self, query: str, max_results: int = 5) -> str:
        if DDGS is None:
            return "Shopping search unavailable (install duckduckgo-search)."

        # Enrich query for shopping intent
        if not any(s in query.lower() for s in self.SHOPPING_SUFFIXES):
            query = query + " buy price"

        bar = _tqdm_bar(f"🛒 Searching '{query[:30]}…'", total=max_results, unit="result")
        results = []
        try:
            with DDGS() as ddg:
                for r in ddg.text(query, max_results=max_results):
                    results.append(r)
                    bar.update(1)
        except Exception as e:
            bar.close()
            return f"Shopping search error: {e}"
        bar.close()

        if not results:
            return "No shopping results found."

        snippets = "\n".join(
            f"• {r.get('title', '')} — {r.get('body', '')[:200]}\n  🔗 {r.get('href', '')}"
            for r in results
        )

        # Ask LLM to summarise prices/recommendations
        prompt = (
            f"A user wants to buy: {query}\n\n"
            f"Here are some search results:\n{snippets}\n\n"
            "Summarise the options in 3-5 bullet points. "
            "Mention approximate prices if visible, and highlight the best value option."
        )
        summary = self._llm.generate(prompt)
        return f"**Shopping results for:** {query}\n\n{summary}\n\n---\n{snippets}"



class TaskManager:

    def __init__(self, db_path: Path = HISTORY_DB_PATH):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS tasks (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    text      TEXT NOT NULL,
                    done      INTEGER DEFAULT 0,
                    created   TEXT NOT NULL
                )"""
            )

    def add(self, text: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO tasks (text, done, created) VALUES (?,0,?)",
                (text, datetime.datetime.now().isoformat()),
            )
            return cur.lastrowid

    def complete(self, task_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE tasks SET done=1 WHERE id=?", (task_id,))

    def delete(self, task_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))

    def list_tasks(self, include_done: bool = False) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            if include_done:
                rows = conn.execute(
                    "SELECT id, text, done, created FROM tasks ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, text, done, created FROM tasks WHERE done=0 ORDER BY id"
                ).fetchall()
        return [{"id": r[0], "text": r[1], "done": bool(r[2]), "created": r[3]} for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 · CALENDAR  (merged from core/calendar_manager.py)
# ─────────────────────────────────────────────────────────────────────────────

class CalendarManager:
    """SQLite-backed local calendar."""

    def __init__(self, db_path: Path = HISTORY_DB_PATH):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS events (
                    id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    title   TEXT NOT NULL,
                    date    TEXT NOT NULL,
                    time    TEXT,
                    notes   TEXT,
                    created TEXT NOT NULL
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS alarms (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    label     TEXT,
                    fire_at   TEXT NOT NULL,
                    fired     INTEGER DEFAULT 0,
                    created   TEXT NOT NULL
                )"""
            )

    def add_event(self, title: str, date: str, time_str: str = "", notes: str = "") -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO events (title,date,time,notes,created) VALUES (?,?,?,?,?)",
                (title, date, time_str, notes, datetime.datetime.now().isoformat()),
            )
            return cur.lastrowid

    def get_events(self, date: Optional[str] = None) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            if date:
                rows = conn.execute(
                    "SELECT id,title,date,time,notes FROM events WHERE date=? ORDER BY time",
                    (date,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id,title,date,time,notes FROM events ORDER BY date,time"
                ).fetchall()
        return [{"id": r[0], "title": r[1], "date": r[2], "time": r[3], "notes": r[4]} for r in rows]

    def delete_event(self, event_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM events WHERE id=?", (event_id,))

    def today_summary(self) -> str:
        today = datetime.date.today().isoformat()
        events = self.get_events(today)
        if not events:
            return "No events today."
        lines = [f"  • {e['time'] or '(all day)'} — {e['title']}" for e in events]
        return "Today's events:\n" + "\n".join(lines)

    def set_timer(self, duration_seconds: int, label: str = "Timer") -> None:
        """Non-blocking countdown timer that logs when done."""
        def _run():
            log.info(f"Timer '{label}' started for {duration_seconds}s")
            time.sleep(duration_seconds)
            log.info(f"⏰ Timer '{label}' finished!")
            # If GUI available, we'll emit a signal; for now just log
        t = threading.Thread(target=_run, daemon=True)
        t.start()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 · KASA SMART HOME  (merged from core/kasa_control.py)
# ─────────────────────────────────────────────────────────────────────────────

class KasaController:
    """Discovers and controls TP-Link Kasa smart devices on the LAN."""

    def __init__(self):
        self._devices: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def _run_async(self, coro):
        """Run a coroutine in a new event loop (safe to call from any thread)."""
        loop = _kasa_asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def discover(self) -> Dict[str, Any]:
        if not HAS_KASA:
            log.warning("python-kasa not installed.")
            return {}
        try:
            devices = self._run_async(Discover.discover(timeout=KASA_DISCOVER_TIMEOUT))
            with self._lock:
                self._devices = {str(ip): dev for ip, dev in devices.items()}
            log.info(f"Kasa: found {len(self._devices)} device(s)")
            return self._devices
        except Exception as e:
            log.error(f"Kasa discover error: {e}")
            return {}

    def get_devices(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._devices)

    def control(self, action: str, room: Optional[str] = None, brightness: int = 100) -> str:
        """action: 'on' | 'off' | 'dim'.  room: partial name match or None for all."""
        if not HAS_KASA:
            return "Smart home library not available."

        with self._lock:
            targets = list(self._devices.values())

        if room:
            targets = [d for d in targets if room.lower() in getattr(d, "alias", "").lower()]

        if not targets:
            return f"No devices found{' in ' + room if room else ''}."

        async def _ctrl():
            results = []
            for device in targets:
                try:
                    await device.update()
                    if action == "on":
                        await device.turn_on()
                        results.append(f"{device.alias}: on")
                    elif action == "off":
                        await device.turn_off()
                        results.append(f"{device.alias}: off")
                    elif action == "dim" and hasattr(device, "set_brightness"):
                        await device.set_brightness(brightness)
                        results.append(f"{device.alias}: {brightness}%")
                except Exception as e:
                    results.append(f"{device.alias}: error ({e})")
            return results

        try:
            results = self._run_async(_ctrl())
            return ", ".join(results)
        except Exception as e:
            return f"Control error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 · TTS  (merged from core/tts.py)
# ─────────────────────────────────────────────────────────────────────────────

class KokoroTTS:

    def __init__(self):

        self._pipeline = None
        self._ready = False
        self._loading = False

        threading.Thread(
            target=self.load,
            daemon=True,
        ).start()

    # ─────────────────────────────────────────────
    # Load Kokoro
    # ─────────────────────────────────────────────

    def load(self):

        if self._loading or self._ready:
            return

        self._loading = True

        try:

            from kokoro import KPipeline

            print(
                "[TTS] Loading Kokoro...",
                flush=True,
            )

            self._pipeline = KPipeline(
                lang_code="a",
            )

            self._ready = True

            print(
                "[TTS] Kokoro ready",
                flush=True,
            )

        except Exception as e:

            print(
                f"[TTS ERROR] {e}",
                flush=True,
            )

        finally:

            self._loading = False

    # ─────────────────────────────────────────────
    # Speak
    # ─────────────────────────────────────────────

    def speak(self, text: str):

        if not text:
            return

        if not self._ready:

            print(
                "[TTS] Not ready",
                flush=True,
            )

            return

        try:

            import soundfile as sf
            import tempfile
            import os
            import winsound

            print(
                f"[TTS] Speaking: {text}",
                flush=True,
            )

            generator = self._pipeline(
                text,
                voice="af_heart",
            )

            for (
                _gs,
                _ps,
                audio,
            ) in generator:

                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    delete=False,
                ) as f:

                    temp_path = f.name

                sf.write(
                    temp_path,
                    audio,
                    24000,
                )

                winsound.PlaySound(
                    temp_path,
                    winsound.SND_FILENAME,
                )

                os.remove(temp_path)

            print(
                "[TTS] Done",
                flush=True,
            )

        except Exception as e:

            print(
                f"[TTS ERROR] {e}",
                flush=True,
            )
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 · STT  (HuggingFace Whisper via transformers — no RealtimeSTT dep)
# ─────────────────────────────────────────────────────────────────────────────

class SpeechListener:
    """
    Reliable microphone -> Whisper STT -> wake word -> callback.

    Features:
    - Whisper STT
    - WebRTC VAD
    - Wake-word confirmations
    - Rolling transcript memory
    - Echo suppression
    - TTS feedback blocking
    - Silence rejection
    - Stable continuous listening
    """

    SAMPLE_RATE = 16000
    CHUNK = 1024

    # Audio window size
    RECORD_SECS = 2

    # Ignore quiet noise
    SILENCE_THRESH = 500

    # Conversation mode timeout
    POST_WAKE_TIMEOUT = 3

    def __init__(
        self,
        on_wake_word: Optional[Callable] = None,
        on_transcription: Optional[
            Callable[[str], None]
        ] = None,
    ):

        self._on_wake = on_wake_word
        self._on_text = on_transcription

        self._running = False

        self._waiting_for_wake = True

        self._confirmations = 0

        self._pipe = None
        self._pipe_ready = False

        self._wake_time = 0

        # Rolling transcript memory
        self._recent_text = []

        # Assistant reference
        self._assistant = None

        # WebRTC VAD
        self.vad = None

        try:

            import webrtcvad

            self.vad = webrtcvad.Vad(3)

            log.info(
                "STT: webrtcvad enabled"
            )

        except Exception as e:

            log.warning(
                f"STT: webrtcvad unavailable: {e}"
            )

    # ─────────────────────────────────────────────
    # Whisper pipeline
    # ─────────────────────────────────────────────

    def _load_pipeline(self):

        if not HAS_TRANSFORMERS:

            log.warning(
                "STT: transformers not installed."
            )

            return

        try:

            from transformers import (
                pipeline,
            )

            import torch

            device = (
                0
                if torch.cuda.is_available()
                else -1
            )

            log.info(
                "STT: loading Whisper..."
            )

            self._pipe = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-base",
                device=device,
            )

            self._pipe_ready = True

            log.info(
                "STT: Whisper ready."
            )

        except Exception as e:

            log.error(
                f"STT load error: {e}"
            )

    # ─────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────

    @staticmethod
    def _rms(data: bytes) -> float:

        import array
        import math

        shorts = array.array(
            "h",
            data,
        )

        if not shorts:
            return 0.0

        return math.sqrt(
            sum(s * s for s in shorts)
            / len(shorts)
        )

    def _record_chunk(
        self,
        stream,
    ) -> bytes:

        frames = []

        n = int(
            self.SAMPLE_RATE
            / self.CHUNK
            * self.RECORD_SECS
        )

        for _ in range(n):

            frames.append(
                stream.read(
                    self.CHUNK,
                    exception_on_overflow=False,
                )
            )

        return b"".join(frames)

    # ─────────────────────────────────────────────
    # WebRTC VAD
    # ─────────────────────────────────────────────

    def _contains_speech(
        self,
        raw: bytes,
    ) -> bool:

        if not self.vad:
            return True

        try:

            frame_ms = 30

            frame_size = int(
                self.SAMPLE_RATE
                * frame_ms
                / 1000
            ) * 2

            speech_frames = 0

            for i in range(
                0,
                len(raw) - frame_size,
                frame_size,
            ):

                frame = raw[
                    i : i + frame_size
                ]

                try:

                    if self.vad.is_speech(
                        frame,
                        self.SAMPLE_RATE,
                    ):
                        speech_frames += 1

                except Exception:
                    pass

            return speech_frames >= 4

        except Exception as e:

            log.debug(
                f"VAD error: {e}"
            )

            return True

    # ─────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────

    def start(self):

        if self._running:
            return

        if not HAS_PYAUDIO:

            log.warning(
                "STT: pyaudio not installed."
            )

            return

        self._running = True

        threading.Thread(
            target=self._load_pipeline,
            daemon=True,
        ).start()

        threading.Thread(
            target=self._run,
            daemon=True,
        ).start()

    def stop(self):

        self._running = False

    # ─────────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────────

    def _run(self):

        import numpy as np
        import difflib

        waited = 0

        while (
            not self._pipe_ready
            and waited < 60
        ):

            time.sleep(1)

            waited += 1

        if not self._pipe_ready:

            log.error(
                "STT failed to initialize."
            )

            return

        pa = pyaudio.PyAudio()

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.SAMPLE_RATE,
            input=True,
            frames_per_buffer=self.CHUNK,
        )

        log.info(
            f"STT listening for "
            f"'{WAKE_WORD}'"
        )

        try:

            while self._running:

                # ─────────────────────────────
                # HARD BLOCK DURING TTS
                # ─────────────────────────────

                if self._assistant:

                    if (
                        self._assistant._is_speaking
                        or time.time()
                        < self._assistant._speak_until
                    ):

                        # Flush mic buffer
                        try:

                            stream.read(
                                self.CHUNK * 8,
                                exception_on_overflow=False,
                            )

                        except Exception:
                            pass

                        time.sleep(0.2)

                        continue

                # ─────────────────────────────
                # Record audio
                # ─────────────────────────────

                raw = self._record_chunk(
                    stream
                )

                # ─────────────────────────────
                # Silence rejection
                # ─────────────────────────────

                rms = self._rms(raw)

                if rms < self.SILENCE_THRESH:
                    continue

                # ─────────────────────────────
                # VAD
                # ─────────────────────────────

                if not self._contains_speech(
                    raw
                ):
                    continue

                # ─────────────────────────────
                # Convert audio
                # ─────────────────────────────

                audio_np = (
                    np.frombuffer(
                        raw,
                        dtype=np.int16,
                    ).astype(np.float32)
                    / 32768.0
                )

                volume = np.sqrt(
                    np.mean(audio_np ** 2)
                )

                if volume < 0.015:
                    continue

                # ─────────────────────────────
                # Whisper inference
                # ─────────────────────────────

                try:

                    result = self._pipe(
                        {
                            "array": audio_np,
                            "sampling_rate": (
                                self.SAMPLE_RATE
                            ),
                        },
                        generate_kwargs={
                            "language": "english",
                        },
                    )

                    text = (
                        result.get(
                            "text",
                            "",
                        )
                        .strip()
                        .lower()
                    )

                except Exception as e:

                    log.debug(
                        f"STT inference error: {e}"
                    )

                    continue

                if not text:
                    continue

                # ─────────────────────────────
                # Ignore garbage fragments
                # ─────────────────────────────

                BAD_FRAGMENTS = [
                    "humidity",
                    "degrees",
                    "feels like",
                    "wind",
                    "overcast",
                    "celsius",
                    "fahrenheit",
                ]

                if len(text.split()) <= 3:

                    if any(
                        frag in text
                        for frag in BAD_FRAGMENTS
                    ):

                        print(
                            f"[STT] Ignored echo "
                            f"fragment: {text}",
                            flush=True,
                        )

                        continue

                # ─────────────────────────────
                # Similarity echo rejection
                # ─────────────────────────────

                if self._assistant:

                    last = (
                        self._assistant
                        ._last_response
                        .lower()
                        .strip()
                    )

                    if last:

                        similarity = (
                            difflib.SequenceMatcher(
                                None,
                                text,
                                last,
                            ).ratio()
                        )

                        if similarity > 0.40:

                            print(
                                "[STT] Ignored "
                                "assistant echo",
                                flush=True,
                            )

                            continue

                print(
                    f"[STT] Heard: {text}",
                    flush=True,
                )

                # ─────────────────────────────
                # Rolling memory
                # ─────────────────────────────

                self._recent_text.append(
                    text
                )

                if len(self._recent_text) > 3:

                    self._recent_text.pop(0)

                combined = " ".join(
                    self._recent_text
                )

                # ─────────────────────────────
                # Wake detection
                # ─────────────────────────────

                if self._waiting_for_wake:

                    if is_wake_word(
                        combined
                    ):

                        self._confirmations += 1

                        print(
                            f"[STT] Wake "
                            f"{self._confirmations}/"
                            f"{WAKE_WORD_CONFIRMATION_COUNT}",
                            flush=True,
                        )

                        if (
                            self._confirmations
                            >= WAKE_WORD_CONFIRMATION_COUNT
                        ):

                            self._confirmations = 0

                            self._waiting_for_wake = False

                            self._wake_time = (
                                time.time()
                            )

                            print(
                                "[STT] Wake detected!",
                                flush=True,
                            )

                            if self._on_wake:
                                self._on_wake()

                    else:

                        self._confirmations = 0

                # ─────────────────────────────
                # Conversation mode
                # ─────────────────────────────

                else:

                    if (
                        time.time()
                        - self._wake_time
                        > self.POST_WAKE_TIMEOUT
                    ):

                        print(
                            "[STT] Returning "
                            "to wake mode",
                            flush=True,
                        )

                        self._waiting_for_wake = True

                        continue

                    command = text

                    # Remove wake variants
                    for variant in WAKE_VARIANTS:

                        command = re.sub(
                            variant,
                            "",
                            command,
                            flags=re.IGNORECASE,
                        )

                    command = command.strip()

                    # Ignore tiny garbage
                    if len(command) < 3:
                        continue

                    print(
                        f"[STT] Command: "
                        f"{command}",
                        flush=True,
                    )

                    self._wake_time = time.time()

                    if self._on_text:

                        self._on_text(
                            command
                        )

        except Exception as e:

            log.error(
                f"STT runtime error: {e}"
            )

        finally:

            stream.stop_stream()

            stream.close()

            pa.terminate()

            log.info(
                "STT: mic closed."
            )
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 · FUNCTION EXECUTOR  (merged from core/function_executor.py)
# ─────────────────────────────────────────────────────────────────────────────

class FunctionExecutor:
    """
    Given an intent label, executes the appropriate function and returns
    a natural-language result string.
    """

    def __init__(
        self,
        llm: OllamaLLM,
        weather: "WeatherService",
        news: "NewsService",
        tasks: "TaskManager",
        calendar: "CalendarManager",
        kasa: "KasaController",
        shopping: "ShoppingService",
    ):
        self._llm = llm
        self._weather = weather
        self._news = news
        self._tasks = tasks
        self._calendar = calendar
        self._kasa = kasa
        self._shopping = shopping

    def execute(self, intent: str, user_text: str, history: List[Dict]) -> str:
        """Dispatch intent → action → response string."""
        try:
            if intent == "weather":
                with _tqdm_bar("🌤 Fetching weather", total=1, unit="req") as bar:
                    result = self._weather.summary()
                    bar.update(1)
                return result

            elif intent == "news":
                with _tqdm_bar("📰 Generating briefing", total=3, unit="topic") as bar:
                    # Patch news to update bar
                    snippets = []
                    for topic in ["Technology", "Science", "Top Stories"]:
                        articles = self._news.fetch_topic(topic, max_results=3)
                        for a in articles:
                            snippets.append(f"[{topic}] {a.get('title','')} — {a.get('body','')[:120]}")
                        bar.update(1)
                if not snippets:
                    return "No news available."
                prompt = (
                    "You are a news editor. Summarise the following headlines into a "
                    "concise, engaging daily briefing in 3-5 sentences:\n\n"
                    + "\n".join(snippets)
                )
                return self._llm.generate(prompt)

            elif intent == "calendar":
                return self._calendar.today_summary()

            elif intent == "task":
                lower = user_text.lower()
                if any(w in lower for w in ("add", "create", "new", "remind")):
                    task_text = re.sub(
                        r"(add|create|new|remind me to|put|note)\s*", "", user_text, flags=re.I
                    ).strip()
                    if task_text:
                        with _tqdm_bar("✅ Saving task", total=1, unit="task") as bar:
                            tid = self._tasks.add(task_text)
                            bar.update(1)
                        return f"Task added: '{task_text}' (#{tid})"
                all_tasks = self._tasks.list_tasks()
                if not all_tasks:
                    return "No pending tasks."
                return "Pending tasks:\n" + "\n".join(f"  #{t['id']} {t['text']}" for t in all_tasks)

            elif intent == "alarm":
                match = re.search(r"(\d+)\s*(second|minute|hour|sec|min|hr)", user_text, re.I)
                if match:
                    n = int(match.group(1))
                    unit = match.group(2).lower()
                    if unit.startswith("sec"):
                        secs = n
                    elif unit.startswith("min"):
                        secs = n * 60
                    else:
                        secs = n * 3600
                    label = "Timer"
                    self._calendar.set_timer(secs, label)

                    # Show countdown bar in a background thread
                    def _show_bar():
                        with _tqdm_bar(f"⏱ {label} ({n} {unit})", total=secs, unit="s") as bar:
                            for _ in range(secs):
                                time.sleep(1)
                                bar.update(1)
                        print(f"\n🔔  {label} finished!")

                    threading.Thread(target=_show_bar, daemon=True).start()
                    return f"{label} set for {n} {unit}(s)."
                return "I couldn't understand the timer duration. Try 'set a timer for 5 minutes'."

            elif intent == "smart_home":
                lower = user_text.lower()
                action = "on" if "on" in lower else ("off" if "off" in lower else "dim")
                room_match = re.search(r"(?:in|the)\s+([\w\s]+?)(?:\s+light|$)", lower)
                room = room_match.group(1).strip() if room_match else None
                brightness_match = re.search(r"(\d+)\s*%", user_text)
                brightness = int(brightness_match.group(1)) if brightness_match else 100
                with _tqdm_bar("🏠 Controlling devices", total=1, unit="cmd") as bar:
                    result = self._kasa.control(action, room, brightness)
                    bar.update(1)
                return result

            elif intent == "web_search":
                if DDGS is None:
                    return "Web search unavailable (install duckduckgo-search)."
                query = re.sub(r"(search|look up|find|google)\s*", "", user_text, flags=re.I).strip()
                with _tqdm_bar(f"🔍 Searching '{query[:30]}'", total=3, unit="result") as bar:
                    with DDGS() as ddg:
                        results = list(ddg.text(query, max_results=3))
                    bar.update(3)
                if not results:
                    return "No results found."
                snippets = "\n".join(
                    f"• {r.get('title','')}: {r.get('body','')[:150]}" for r in results
                )
                return f"Search results for '{query}':\n{snippets}"

            elif intent == "shopping":
                query = re.sub(
                    r"(find|search|buy|shop for|look for|price of|how much is)\s*",
                    "", user_text, flags=re.I
                ).strip() or user_text
                return self._shopping.search(query)

            elif intent == "system":
                with _tqdm_bar("🖥 Reading system stats", total=2, unit="stat") as bar:
                    try:
                        import psutil
                        cpu = psutil.cpu_percent(interval=0.5)
                        bar.update(1)
                        mem = psutil.virtual_memory()
                        bar.update(1)
                        return (
                            f"CPU: {cpu}%  |  RAM: {mem.percent}% used "
                            f"({mem.used // 1024**2} MB / {mem.total // 1024**2} MB)"
                        )
                    except ImportError:
                        bar.update(2)
                        return f"System: {platform.system()} {platform.release()}"

            else:  # "chat" — fall through to LLM
                return self._llm.chat(history + [{"role": "user", "content": user_text}])

        except Exception as e:
            log.error(f"Executor error ({intent}): {e}")
            return f"[Error executing {intent}: {e}]"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 · VOICE ASSISTANT ORCHESTRATOR  (merged from core/voice_assistant.py)
# ─────────────────────────────────────────────────────────────────────────────
import difflib
class VoiceAssistant:
    """
    Conversational voice assistant.

    STT -> LLM/tools -> TTS
    """

    def __init__(
        self,
        router: FunctionRouter,
        executor: FunctionExecutor,
        history: ChatHistory,
        tts: KokoroTTS,
        session_id: str,
        on_user_text: Optional[Callable[[str], None]] = None,
        on_response: Optional[Callable[[str], None]] = None,
        on_wake: Optional[Callable] = None,
    ):

        self._router = router
        self._executor = executor
        self._history = history
        self._tts = tts
        self._session = session_id

        self._on_user_text = on_user_text
        self._on_response = on_response

        self._is_speaking = False

        # LAST TTS RESPONSE
        self._last_response = ""

        # SPEAK COOLDOWN
        self._speak_until = 0.0

        self._stt = SpeechListener(
            on_wake_word=(
                on_wake
                or (lambda: log.info("Wake word detected"))
            ),
            on_transcription=self._handle_speech,
        )

        # Give listener access to assistant state
        self._stt._assistant = self

    # ─────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────

    def start(self):

        if VOICE_ASSISTANT_ENABLED:

            log.info(
                "Voice assistant starting..."
            )

            self._tts.load()

            self._stt.start()

    def stop(self):

        log.info(
            "Voice assistant stopping..."
        )

        self._stt.stop()

    # ─────────────────────────────────────────────
    # Main text processing
    # ─────────────────────────────────────────────

    def process_text(
        self,
        text: str,
    ) -> str:

        print(
            f"[USER] {text}",
            flush=True,
        )

        messages = self._history.get_messages(
            self._session
        )

        lower = text.lower().strip()

        try:

            # WEATHER

            if any(
                word in lower
                for word in [
                    "weather",
                    "forecast",
                    "temperature",
                    "rain",
                    "snow",
                    "wind",
                    "outside",
                    "hot",
                    "cold",
                ]
            ):

                response = self._executor.execute(
                    "weather",
                    text,
                    messages,
                )

            # SMART HOME

            elif any(
                word in lower
                for word in [
                    "light",
                    "lights",
                    "lamp",
                    "plug",
                    "brightness",
                    "turn on",
                    "turn off",
                ]
            ):

                response = self._executor.execute(
                    "smart_home",
                    text,
                    messages,
                )

            # TASKS

            elif any(
                word in lower
                for word in [
                    "remind",
                    "todo",
                    "task",
                    "remember to",
                    "shopping list",
                ]
            ):

                response = self._executor.execute(
                    "task",
                    text,
                    messages,
                )

            # TIMERS

            elif any(
                word in lower
                for word in [
                    "timer",
                    "alarm",
                    "countdown",
                ]
            ):

                response = self._executor.execute(
                    "alarm",
                    text,
                    messages,
                )

            # NEWS

            elif any(
                word in lower
                for word in [
                    "news",
                    "headlines",
                    "briefing",
                ]
            ):

                response = self._executor.execute(
                    "news",
                    text,
                    messages,
                )

            # SEARCH

            elif any(
                word in lower
                for word in [
                    "search",
                    "look up",
                    "google",
                    "find online",
                ]
            ):

                response = self._executor.execute(
                    "web_search",
                    text,
                    messages,
                )

            else:

                response = self._executor._llm.chat(
                    messages
                    + [
                        {
                            "role": "user",
                            "content": text,
                        }
                    ]
                )

            self._history.add_message(
                self._session,
                "user",
                text,
            )

            self._history.add_message(
                self._session,
                "assistant",
                response,
            )

            print(
                f"[NEXUS RESPONSE] {response}",
                flush=True,
            )

            return response

        except Exception as e:

            log.error(
                f"VoiceAssistant error: {e}"
            )

            return (
                "Sorry, something went wrong."
            )

    # ─────────────────────────────────────────────
    # Speech callback
    # ─────────────────────────────────────────────

    def _handle_speech(
        self,
        text: str,
    ):

        text = text.strip()

        if not text:
            return

        print(
            f"[VOICE INPUT] {text}",
            flush=True,
        )

        # HARD BLOCK DURING TTS
        if self._is_speaking:
            return

        # COOLDOWN BLOCK
        if time.time() < self._speak_until:
            return

        # ECHO REJECTION
        if self._last_response:

            similarity = difflib.SequenceMatcher(
                None,
                text.lower(),
                self._last_response.lower(),
            ).ratio()

            if similarity > 0.55:

                print(
                    "[STT] Ignored assistant echo",
                    flush=True,
                )

                return

        if self._on_user_text:
            self._on_user_text(text)

        try:

            self._stt._waiting_for_wake = True

            response = self.process_text(text)

            self._last_response = response

            if self._on_response:
                self._on_response(response)

            threading.Thread(
                target=self._speak_response,
                args=(response,),
                daemon=True,
            ).start()

        except Exception as e:

            log.error(
                f"Speech pipeline error: {e}"
            )

    # ─────────────────────────────────────────────
    # TTS
    # ─────────────────────────────────────────────

    def _speak_response(
        self,
        response: str,
    ):

        self._is_speaking = True

        # BLOCK MIC BASED ON RESPONSE LENGTH
        words = len(response.split())

        estimated_seconds = max(
            3,
            words * 0.42,
        )

        self._speak_until = (
            time.time()
            + estimated_seconds
            + 2.0
        )

        try:

            print(
                f"[TTS] Speaking: {response}",
                flush=True,
            )

            self._tts.speak(response)

            print(
                "[TTS] Finished",
                flush=True,
            )

        except Exception as e:

            log.error(
                f"TTS error: {e}"
            )

        finally:

            # EXTRA BUFFER FLUSH TIME
            time.sleep(2.0)

            self._is_speaking = False

            self._stt._waiting_for_wake = True
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 · GUI  (merged from gui/)
# ─────────────────────────────────────────────────────────────────────────────
#
# All PySide6 GUI code lives below. If PySide6 is not installed the app falls
# back to a simple terminal REPL (section 15).
# ─────────────────────────────────────────────────────────────────────────────

if HAS_GUI:

    # ── Dark palette ──────────────────────────────────────────────────────────

    def _apply_dark_palette(app: QApplication):
        palette = QPalette()
        palette.setColor(QPalette.Window,          QColor(30, 30, 30))
        palette.setColor(QPalette.WindowText,      QColor(220, 220, 220))
        palette.setColor(QPalette.Base,            QColor(22, 22, 22))
        palette.setColor(QPalette.AlternateBase,   QColor(40, 40, 40))
        palette.setColor(QPalette.ToolTipBase,     QColor(0, 0, 0))
        palette.setColor(QPalette.ToolTipText,     QColor(220, 220, 220))
        palette.setColor(QPalette.Text,            QColor(220, 220, 220))
        palette.setColor(QPalette.Button,          QColor(45, 45, 45))
        palette.setColor(QPalette.ButtonText,      QColor(220, 220, 220))
        palette.setColor(QPalette.BrightText,      QColor(255, 100, 100))
        palette.setColor(QPalette.Link,            QColor(80, 160, 255))
        palette.setColor(QPalette.Highlight,       QColor(50, 120, 220))
        palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
        app.setPalette(palette)
        app.setStyleSheet("""
            QMainWindow, QDialog { background: #1e1e1e; }
            QTabWidget::pane { border: 1px solid #333; background: #1e1e1e; }
            QTabBar::tab { background: #2d2d2d; color: #ccc; padding: 8px 18px;
                           border: 1px solid #333; border-bottom: none; }
            QTabBar::tab:selected { background: #3c3c3c; color: #fff; }
            QTabBar::tab:hover { background: #383838; }
            QPushButton { background: #3a6bc4; color: #fff; border: none;
                          border-radius: 6px; padding: 7px 16px; font-size: 13px; }
            QPushButton:hover { background: #4a7bd4; }
            QPushButton:pressed { background: #2a5ab4; }
            QPushButton#danger { background: #c44a3a; }
            QPushButton#danger:hover { background: #d45a4a; }
            QLineEdit, QTextEdit { background: #2a2a2a; color: #ddd;
                                   border: 1px solid #444; border-radius: 6px;
                                   padding: 6px; font-size: 13px; }
            QScrollBar:vertical { background: #2a2a2a; width: 8px; }
            QScrollBar::handle:vertical { background: #555; border-radius: 4px; }
            QLabel { color: #ccc; }
            QGroupBox { color: #aaa; border: 1px solid #444; border-radius: 6px;
                        margin-top: 12px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; }
            QListWidget { background: #232323; color: #ccc; border: 1px solid #444; }
            QListWidget::item:selected { background: #3a6bc4; }
            QComboBox { background: #2a2a2a; color: #ddd; border: 1px solid #444;
                        border-radius: 5px; padding: 5px; }
            QCheckBox { color: #ccc; }
            QSlider::groove:horizontal { background: #444; height: 4px; }
            QSlider::handle:horizontal { background: #3a6bc4; width: 14px;
                                         height: 14px; border-radius: 7px; margin: -5px 0; }
        """)

    # ── Worker thread for async LLM calls ─────────────────────────────────────

    class ChatWorker(QThread):
        token_received = Signal(str)
        done = Signal(str)

        def __init__(self, voice_assistant: VoiceAssistant, text: str):
            super().__init__()
            self._va = voice_assistant
            self._text = text

        def run(self):
            response = self._va.process_text(self._text)
            self.done.emit(response)

    # ── Chat tab  (WhatsApp-style bubble layout) ──────────────────────────────

    class ChatBubble(QFrame):
        """A single chat message bubble."""
        def __init__(self, text: str, timestamp: str, is_user: bool, parent=None):
            super().__init__(parent)
            self.setObjectName("userBubble" if is_user else "botBubble")

            outer = QHBoxLayout(self)
            outer.setContentsMargins(8, 2, 8, 2)
            outer.setSpacing(0)

            bubble = QFrame()
            bubble.setObjectName("userBubbleInner" if is_user else "botBubbleInner")
            bubble.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Minimum)
            bubble.setMaximumWidth(520)

            inner = QVBoxLayout(bubble)
            inner.setContentsMargins(12, 8, 12, 6)
            inner.setSpacing(3)

            msg_label = QLabel(text)
            msg_label.setWordWrap(True)
            msg_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            msg_label.setFont(QFont("Segoe UI", 11))
            msg_label.setObjectName("userText" if is_user else "botText")
            inner.addWidget(msg_label)

            ts_label = QLabel(timestamp)
            ts_label.setFont(QFont("Segoe UI", 8))
            ts_label.setObjectName("tsLabel")
            ts_label.setAlignment(Qt.AlignRight)
            inner.addWidget(ts_label)

            if is_user:
                outer.addStretch()
                outer.addWidget(bubble)
            else:
                outer.addWidget(bubble)
                outer.addStretch()

    class ChatTab(QWidget):
        def __init__(self, voice_assistant: VoiceAssistant):
            super().__init__()
            self._va = voice_assistant
            self._worker: Optional[ChatWorker] = None
            self._thinking_bubble = None
            self._build_ui()

        def _build_ui(self):
            root = QVBoxLayout(self)
            root.setSpacing(0)
            root.setContentsMargins(0, 0, 0, 0)

            # ── Top bar ───────────────────────────────────────────────────────
            header = QFrame()
            header.setFixedHeight(56)
            header.setStyleSheet("""
                QFrame { background: #1565C0; border-bottom: 1px solid #0d47a1; }
            """)
            hrow = QHBoxLayout(header)
            hrow.setContentsMargins(16, 0, 16, 0)

            avatar = QLabel("🤖")
            avatar.setFont(QFont("Segoe UI", 20))
            hrow.addWidget(avatar)

            name_col = QVBoxLayout()
            name_col.setSpacing(0)
            name_lbl = QLabel("N.E.X.U.S")
            name_lbl.setFont(QFont("Segoe UI", 13, QFont.Bold))
            name_lbl.setStyleSheet("color: white;")
            self._status_lbl = QLabel("online · phi4-mini:latest")
            self._status_lbl.setFont(QFont("Segoe UI", 9))
            self._status_lbl.setStyleSheet("color: #90caf9;")
            name_col.addWidget(name_lbl)
            name_col.addWidget(self._status_lbl)
            hrow.addLayout(name_col)
            hrow.addStretch()

            clear_btn = QPushButton("🗑")
            clear_btn.setToolTip("Clear chat")
            clear_btn.setFixedSize(36, 36)
            clear_btn.setStyleSheet("""
                QPushButton { background: transparent; color: white;
                              font-size: 16px; border: none; border-radius: 18px; }
                QPushButton:hover { background: rgba(255,255,255,0.15); }
            """)
            clear_btn.clicked.connect(self._clear_chat)
            hrow.addWidget(clear_btn)
            root.addWidget(header)

            # ── Scroll area for bubbles ───────────────────────────────────────
            self._scroll = QScrollArea()
            self._scroll.setWidgetResizable(True)
            self._scroll.setFrameShape(QFrame.NoFrame)
            self._scroll.setStyleSheet("""
                QScrollArea { background: #0d1b2a; border: none; }
                QScrollBar:vertical { background: #0d1b2a; width: 6px; }
                QScrollBar::handle:vertical { background: #1e3a5f; border-radius: 3px; }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            """)

            self._bubble_container = QWidget()
            self._bubble_container.setStyleSheet("background: #0d1b2a;")
            self._bubble_layout = QVBoxLayout(self._bubble_container)
            self._bubble_layout.setSpacing(4)
            self._bubble_layout.setContentsMargins(0, 12, 0, 12)
            self._bubble_layout.addStretch()

            self._scroll.setWidget(self._bubble_container)
            root.addWidget(self._scroll, stretch=1)

            # ── Bottom input bar ──────────────────────────────────────────────
            input_frame = QFrame()
            input_frame.setFixedHeight(64)
            input_frame.setStyleSheet("""
                QFrame { background: #0a1628; border-top: 1px solid #1e3a5f; }
            """)
            irow = QHBoxLayout(input_frame)
            irow.setContentsMargins(12, 10, 12, 10)
            irow.setSpacing(8)

            self._input = QLineEdit()
            self._input.setPlaceholderText("Message N.E.X.U.S …")
            self._input.setFont(QFont("Segoe UI", 12))
            self._input.returnPressed.connect(self._send)
            self._input.setStyleSheet("""
                QLineEdit {
                    background: #1a2e4a;
                    color: #e8f4fd;
                    border: 1px solid #2a4a6e;
                    border-radius: 22px;
                    padding: 8px 18px;
                    font-size: 12px;
                }
                QLineEdit:focus { border: 1px solid #2196F3; }
            """)
            irow.addWidget(self._input, stretch=1)

            self._send_btn = QPushButton("➤")
            self._send_btn.setFixedSize(44, 44)
            self._send_btn.setFont(QFont("Segoe UI", 14))
            self._send_btn.clicked.connect(self._send)
            self._send_btn.setStyleSheet("""
                QPushButton {
                    background: #1976D2;
                    color: white;
                    border: none;
                    border-radius: 22px;
                    font-size: 16px;
                }
                QPushButton:hover { background: #2196F3; }
                QPushButton:pressed { background: #0d47a1; }
                QPushButton:disabled { background: #1e3a5f; color: #555; }
            """)
            irow.addWidget(self._send_btn)
            root.addWidget(input_frame)

            # Bubble stylesheet
            self._bubble_container.setStyleSheet("""
                QFrame#userBubble, QFrame#botBubble { background: transparent; }
                QFrame#userBubbleInner {
                    background: #1565C0;
                    border-radius: 18px;
                    border-bottom-right-radius: 4px;
                }
                QFrame#botBubbleInner {
                    background: #1a2e4a;
                    border-radius: 18px;
                    border-bottom-left-radius: 4px;
                    border: 1px solid #2a4a6e;
                }
                QLabel#userText { color: #ffffff; }
                QLabel#botText  { color: #e0f0ff; }
                QLabel#tsLabel  { color: rgba(255,255,255,0.45); font-size: 9px; }
            """)

        def _add_bubble(self, text: str, is_user: bool):
            ts = datetime.datetime.now().strftime("%H:%M")
            bubble = ChatBubble(text, ts, is_user, self._bubble_container)

            count = self._bubble_layout.count()
            self._bubble_layout.insertWidget(count - 1, bubble)

            QTimer.singleShot(50, self._scroll_to_bottom)
            return bubble

        def _scroll_to_bottom(self):
            sb = self._scroll.verticalScrollBar()
            sb.setValue(sb.maximum())

        def _add_thinking(self):
            self._thinking_bubble = self._add_bubble("⬤  ⬤  ⬤", is_user=False)

        def _remove_thinking(self):
            if self._thinking_bubble:
                self._bubble_layout.removeWidget(self._thinking_bubble)
                self._thinking_bubble.deleteLater()
                self._thinking_bubble = None

        def _send(self):
            text = self._input.text().strip()
            if not text:
                return
            self._input.clear()
            self._add_bubble(text, is_user=True)
            self._send_btn.setEnabled(False)
            self._status_lbl.setText("typing …")
            self._add_thinking()

            self._worker = ChatWorker(self._va, text)
            self._worker.done.connect(self._on_done)
            self._worker.start()

        @Slot(str)
        def _on_done(self, response: str):
            self._remove_thinking()
            self._add_bubble(response, is_user=False)
            self._send_btn.setEnabled(True)
            self._status_lbl.setText("online · phi4-mini:latest")

        def _clear_chat(self):
            # Remove all bubbles (everything except the trailing stretch)
            while self._bubble_layout.count() > 1:
                item = self._bubble_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

        def inject_voice_text(self, user_text: str, response: str):
            self._add_bubble(f"🎤 {user_text}", is_user=True)
            self._add_bubble(response, is_user=False)

    # ── Dashboard tab ─────────────────────────────────────────────────────────

    class DashboardTab(QWidget):
        def __init__(self, weather: WeatherService, calendar: CalendarManager):
            super().__init__()
            self._weather = weather
            self._calendar = calendar
            self._build_ui()
            self._refresh()
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._refresh)
            self._timer.start(60_000)

        def _build_ui(self):
            layout = QVBoxLayout(self)
            layout.setSpacing(12)
            layout.setContentsMargins(16, 16, 16, 16)

            title = QLabel("🏠  Dashboard")
            title.setFont(QFont("Segoe UI", 14, QFont.Bold))
            layout.addWidget(title)

            # Weather card
            w_group = QGroupBox("🌤  Current Weather")
            wl = QVBoxLayout(w_group)
            self._weather_label = QLabel("Loading …")
            self._weather_label.setWordWrap(True)
            self._weather_label.setFont(QFont("Segoe UI", 12))
            wl.addWidget(self._weather_label)
            layout.addWidget(w_group)

            # Calendar card
            c_group = QGroupBox("📅  Today's Schedule")
            cl = QVBoxLayout(c_group)
            self._calendar_label = QLabel("Loading …")
            self._calendar_label.setWordWrap(True)
            self._calendar_label.setFont(QFont("Segoe UI", 12))
            cl.addWidget(self._calendar_label)
            layout.addWidget(c_group)

            layout.addStretch()

            btn = QPushButton("⟳  Refresh")
            btn.clicked.connect(self._refresh)
            layout.addWidget(btn)

        def _refresh(self):
            self._weather_label.setText(self._weather.summary())
            self._calendar_label.setText(self._calendar.today_summary())

    # ── Planner tab ───────────────────────────────────────────────────────────

    class PlannerTab(QWidget):
        def __init__(self, tasks: TaskManager, calendar: CalendarManager):
            super().__init__()
            self._tasks = tasks
            self._calendar = calendar
            self._build_ui()
            self._refresh()

        def _build_ui(self):
            layout = QVBoxLayout(self)
            layout.setSpacing(10)
            layout.setContentsMargins(12, 12, 12, 12)

            title = QLabel("📅  Planner")
            title.setFont(QFont("Segoe UI", 14, QFont.Bold))
            layout.addWidget(title)

            # ── Tasks ─────────────────────────────────────────────────────────
            t_group = QGroupBox("✅  To-Do List")
            tl = QVBoxLayout(t_group)

            row = QHBoxLayout()
            self._task_input = QLineEdit()
            self._task_input.setPlaceholderText("New task …")
            self._task_input.returnPressed.connect(self._add_task)
            row.addWidget(self._task_input, stretch=1)
            add_btn = QPushButton("Add")
            add_btn.clicked.connect(self._add_task)
            row.addWidget(add_btn)
            tl.addLayout(row)

            self._task_list = QListWidget()
            tl.addWidget(self._task_list)

            done_btn = QPushButton("Mark Done")
            done_btn.clicked.connect(self._mark_done)
            tl.addWidget(done_btn)
            layout.addWidget(t_group)

            # ── Events ────────────────────────────────────────────────────────
            e_group = QGroupBox("📆  Events")
            el = QVBoxLayout(e_group)

            erow = QHBoxLayout()
            self._event_title = QLineEdit()
            self._event_title.setPlaceholderText("Event title")
            erow.addWidget(self._event_title, stretch=2)
            self._event_date = QLineEdit()
            self._event_date.setPlaceholderText("YYYY-MM-DD")
            erow.addWidget(self._event_date, stretch=1)
            self._event_time = QLineEdit()
            self._event_time.setPlaceholderText("HH:MM")
            erow.addWidget(self._event_time, stretch=1)
            add_e_btn = QPushButton("Add Event")
            add_e_btn.clicked.connect(self._add_event)
            erow.addWidget(add_e_btn)
            el.addLayout(erow)

            self._event_list = QListWidget()
            el.addWidget(self._event_list)
            layout.addWidget(e_group)

        def _refresh(self):
            self._task_list.clear()
            for t in self._tasks.list_tasks():
                self._task_list.addItem(f"#{t['id']}  {t['text']}")
            self._event_list.clear()
            for e in self._calendar.get_events():
                self._event_list.addItem(f"{e['date']} {e['time'] or '     '}  {e['title']}")

        def _add_task(self):
            text = self._task_input.text().strip()
            if text:
                self._tasks.add(text)
                self._task_input.clear()
                self._refresh()

        def _mark_done(self):
            item = self._task_list.currentItem()
            if item:
                tid = int(item.text().split()[0].lstrip("#"))
                self._tasks.complete(tid)
                self._refresh()

        def _add_event(self):
            title = self._event_title.text().strip()
            date  = self._event_date.text().strip()
            ttime = self._event_time.text().strip()
            if title and date:
                self._calendar.add_event(title, date, ttime)
                self._event_title.clear()
                self._event_date.clear()
                self._event_time.clear()
                self._refresh()

    # ── Briefing tab ──────────────────────────────────────────────────────────

    class BriefingTab(QWidget):
        def __init__(self, news: NewsService):
            super().__init__()
            self._news = news
            self._worker: Optional[QThread] = None
            self._build_ui()

        def _build_ui(self):
            layout = QVBoxLayout(self)
            layout.setSpacing(10)
            layout.setContentsMargins(12, 12, 12, 12)

            title = QLabel("📰  Daily Briefing")
            title.setFont(QFont("Segoe UI", 14, QFont.Bold))
            layout.addWidget(title)

            self._briefing_text = QTextEdit()
            self._briefing_text.setReadOnly(True)
            self._briefing_text.setFont(QFont("Segoe UI", 12))
            layout.addWidget(self._briefing_text, stretch=1)

            self._refresh_btn = QPushButton("⟳  Generate Briefing")
            self._refresh_btn.clicked.connect(self._refresh)
            layout.addWidget(self._refresh_btn)

        def _refresh(self):
            self._refresh_btn.setEnabled(False)
            self._briefing_text.setPlainText("Fetching news and generating briefing …")

            class _Worker(QThread):
                done = Signal(str)
                def __init__(self, news):
                    super().__init__()
                    self._n = news
                def run(self):
                    self.done.emit(self._n.curated_briefing())

            self._worker = _Worker(self._news)
            self._worker.done.connect(self._on_done)
            self._worker.start()

        @Slot(str)
        def _on_done(self, text: str):
            self._briefing_text.setPlainText(text)
            self._refresh_btn.setEnabled(True)

    # ── Home automation tab ───────────────────────────────────────────────────

    class HomeAutomationTab(QWidget):
        def __init__(self, kasa: KasaController):
            super().__init__()
            self._kasa = kasa
            self._build_ui()

        def _build_ui(self):
            layout = QVBoxLayout(self)
            layout.setSpacing(10)
            layout.setContentsMargins(12, 12, 12, 12)

            title = QLabel("🏠  Home Automation")
            title.setFont(QFont("Segoe UI", 14, QFont.Bold))
            layout.addWidget(title)

            if not HAS_KASA:
                layout.addWidget(QLabel("⚠  python-kasa not installed.\nRun: pip install python-kasa"))
                return

            self._device_list = QListWidget()
            layout.addWidget(self._device_list)

            btn_row = QHBoxLayout()
            refresh_btn = QPushButton("⟳  Discover Devices")
            refresh_btn.clicked.connect(self._discover)
            btn_row.addWidget(refresh_btn)

            on_btn = QPushButton("💡  All On")
            on_btn.clicked.connect(lambda: self._control("on"))
            btn_row.addWidget(on_btn)

            off_btn = QPushButton("🌑  All Off")
            off_btn.clicked.connect(lambda: self._control("off"))
            btn_row.addWidget(off_btn)

            layout.addLayout(btn_row)

            self._status = QLabel("")
            layout.addWidget(self._status)

        def _discover(self):
            self._status.setText("Discovering …")
            self._device_list.clear()

            class _Worker(QThread):
                done = Signal(dict)
                def __init__(self, kasa):
                    super().__init__()
                    self._k = kasa
                def run(self):
                    self.done.emit(self._k.discover())

            w = _Worker(self._kasa)
            w.done.connect(self._on_discovered)
            w.start()
            self._disc_worker = w  # keep ref

        @Slot(dict)
        def _on_discovered(self, devices: dict):
            self._device_list.clear()
            for ip, dev in devices.items():
                alias = getattr(dev, "alias", ip)
                self._device_list.addItem(f"{alias}  ({ip})")
            self._status.setText(f"Found {len(devices)} device(s).")

        def _control(self, action: str):
            result = self._kasa.control(action)
            self._status.setText(result)

    # ── Voice tab  (Copilot-style mic orb) ───────────────────────────────────

    class VoiceTab(QWidget):
        """
        Floating Mico-style voice UI.
        Animated AI orb with breathing, floating, glow,
        reactive states, and minimal floating transcript.
        """

        user_spoke = Signal(str)
        nexus_spoke = Signal(str)
        wake_detected = Signal()

        class MicoOrb(QWidget):
            clicked = Signal()

            def __init__(self):
                super().__init__()

                self.setFixedSize(260, 260)

                self._state = "idle"
                self._time = 0.0
                self._hover = False
                self._scale = 1.0
                self._float_offset = 0

                self._timer = QTimer(self)
                self._timer.timeout.connect(self._animate)
                self._timer.start(16)

                self.setCursor(Qt.PointingHandCursor)

            def set_state(self, state: str):
                self._state = state
                self.update()

            def mousePressEvent(self, event):
                self.clicked.emit()

            def enterEvent(self, event):
                self._hover = True

            def leaveEvent(self, event):
                self._hover = False

            def _animate(self):
                self._time += 0.05

                base = 1.0 + math.sin(self._time * 1.8) * 0.03

                if self._hover:
                    base += 0.03

                if self._state == "listening":
                    base += math.sin(self._time * 4) * 0.05

                elif self._state == "thinking":
                    base += math.sin(self._time * 8) * 0.02

                elif self._state == "speaking":
                    base += math.sin(self._time * 10) * 0.06

                self._scale = base
                self._float_offset = math.sin(self._time) * 8

                self.update()

            def paintEvent(self, event):
                painter = QPainter(self)
                painter.setRenderHint(QPainter.Antialiasing)

                rect = self.rect()

                cx = rect.center().x()
                cy = rect.center().y() + self._float_offset

                size = 120 * self._scale

                if self._state == "idle":
                    c1 = QColor("#2563eb")
                    c2 = QColor("#1e3a8a")

                elif self._state == "listening":
                    c1 = QColor("#22d3ee")
                    c2 = QColor("#0ea5e9")

                elif self._state == "thinking":
                    c1 = QColor("#8b5cf6")
                    c2 = QColor("#4f46e5")

                elif self._state == "speaking":
                    c1 = QColor("#60a5fa")
                    c2 = QColor("#2563eb")

                else:
                    c1 = QColor("#2563eb")
                    c2 = QColor("#1e3a8a")

                # OUTER GLOW
                for i in range(5):
                    glow_size = size + (i * 18)

                    glow = QRadialGradient(
                        QPointF(cx, cy),
                        glow_size
                    )

                    alpha = max(8, 50 - i * 10)

                    glow.setColorAt(0, QColor(c1.red(), c1.green(), c1.blue(), alpha))
                    glow.setColorAt(1, QColor(0, 0, 0, 0))

                    painter.setBrush(QBrush(glow))
                    painter.setPen(Qt.NoPen)

                    painter.drawEllipse(
                        QPointF(cx, cy),
                        glow_size,
                        glow_size
                    )

                # MAIN BLOB
                gradient = QRadialGradient(
                    QPointF(cx - 20, cy - 20),
                    size
                )

                gradient.setColorAt(0, c1)
                gradient.setColorAt(1, c2)

                painter.setBrush(QBrush(gradient))
                painter.setPen(Qt.NoPen)

                wobble_x = math.sin(self._time * 2.2) * 5
                wobble_y = math.cos(self._time * 1.7) * 5

                painter.drawEllipse(
                    QRectF(
                        cx - size / 2 + wobble_x,
                        cy - size / 2 + wobble_y,
                        size,
                        size
                    )
                )

                # THINKING PARTICLES
                if self._state == "thinking":

                    for i in range(6):
                        angle = self._time * 2 + (i * math.pi / 3)

                        px = cx + math.cos(angle) * (size * 0.9)
                        py = cy + math.sin(angle) * (size * 0.9)

                        painter.setBrush(QColor(255, 255, 255, 120))
                        painter.drawEllipse(QPointF(px, py), 4, 4)

                # SPEAKING WAVE
                if self._state == "speaking":

                    pen = QPen(QColor(255, 255, 255, 100))
                    pen.setWidth(3)

                    painter.setPen(pen)

                    radius = size * 0.75 + math.sin(self._time * 12) * 10

                    painter.drawEllipse(
                        QPointF(cx, cy),
                        radius,
                        radius
                    )

        # =========================================================

        def __init__(self, voice_assistant: VoiceAssistant):
            super().__init__()

            self._va = voice_assistant
            self._active = False

            self._build_ui()

            self.user_spoke.connect(self._on_user_spoke)
            self.nexus_spoke.connect(self._on_nexus_spoke)
            self.wake_detected.connect(self._on_wake_detected)

        def _build_ui(self):

            self.setStyleSheet("""
                QWidget {
                    background: #050816;
                    color: white;
                    font-family: 'Segoe UI';
                }
            """)

            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)

            # =====================================================
            # MAIN AREA
            # =====================================================

            center = QWidget()
            layout = QVBoxLayout(center)

            layout.setAlignment(Qt.AlignCenter)
            layout.setSpacing(24)

            # STATUS
            self._status_label = QLabel("Click to activate")
            self._status_label.setAlignment(Qt.AlignCenter)
            self._status_label.setStyleSheet("""
                color: rgba(255,255,255,0.7);
                font-size: 18px;
                font-weight: 500;
            """)

            layout.addWidget(self._status_label)

            # =====================================================
            # MICO ORB
            # =====================================================

            self._orb = self.MicoOrb()
            self._orb.clicked.connect(self._toggle)

            layout.addWidget(
                self._orb,
                alignment=Qt.AlignCenter
            )

            # =====================================================
            # SUBTEXT
            # =====================================================

            self._hint = QLabel(
                f'Say "{WAKE_WORD.capitalize()}" to begin'
            )

            self._hint.setAlignment(Qt.AlignCenter)

            self._hint.setStyleSheet("""
                color: rgba(255,255,255,0.35);
                font-size: 13px;
            """)

            layout.addWidget(self._hint)

            # =====================================================
            # FLOATING TRANSCRIPT
            # =====================================================

            self._transcript = QLabel("")
            self._transcript.setWordWrap(True)
            self._transcript.setAlignment(Qt.AlignCenter)

            self._transcript.setMaximumWidth(600)

            self._transcript.setStyleSheet("""
                QLabel {
                    color: rgba(255,255,255,0.85);
                    font-size: 15px;
                    padding: 18px;
                    background: rgba(255,255,255,0.05);
                    border-radius: 18px;
                }
            """)

            self._transcript.hide()

            layout.addWidget(
                self._transcript,
                alignment=Qt.AlignCenter
            )

            root.addWidget(center)

        # =========================================================
        # STATES
        # =========================================================

        def _toggle(self):

            if self._active:
                self._deactivate()
            else:
                self._activate()

        def _activate(self):

            self._active = True

            self._orb.set_state("listening")

            self._status_label.setText("Listening...")

            self._va._stt._on_wake = (
                lambda: self.wake_detected.emit()
            )

            self._va._stt._on_text = self._on_speech_raw

            self._va._stt.start()

        def _deactivate(self):

            self._active = False

            self._va._stt.stop()

            self._orb.set_state("idle")

            self._status_label.setText("Click to activate")

        # =========================================================
        # SPEECH EVENTS
        # =========================================================

        def _on_speech_raw(self, text: str):

            self.user_spoke.emit(text)

        @Slot()
        def _on_wake_detected(self):

            self._orb.set_state("listening")

            self._status_label.setText(
                f"{WAKE_WORD.capitalize()} detected..."
            )

        @Slot(str)
        def _on_user_spoke(self, text: str):

            self._orb.set_state("thinking")

            self._status_label.setText("Thinking...")

            self._show_transcript(
                f"You\n{text}"
            )

            def _run():

                resp = self._va.process_text(text)

                self.nexus_spoke.emit(resp)

            threading.Thread(
                target=_run,
                daemon=True
            ).start()

        @Slot(str)
        def _on_nexus_spoke(self, response: str):

            self._orb.set_state("speaking")

            self._status_label.setText("Speaking...")

            self._show_transcript(
                f"NEXUS\n{response}"
            )

            def _speak():

                self._va._tts.speak(response)

                self._orb.set_state("listening")

                self._status_label.setText("Listening...")

            threading.Thread(
                target=_speak,
                daemon=True
            ).start()

        # =========================================================
        # TRANSCRIPT
        # =========================================================

        def _show_transcript(self, text: str):

            self._transcript.setText(text)

            self._transcript.show()

            QTimer.singleShot(
                8000,
                self._transcript.hide
            )

        # =========================================================

        def on_tab_shown(self):
            pass

        def on_tab_hidden(self):

            if self._active:
                self._deactivate()
    # ── Settings tab ──────────────────────────────────────────────────────────

    class SettingsTab(QWidget):
        def __init__(self, llm: OllamaLLM):
            super().__init__()
            self._llm = llm
            self._build_ui()

        def _build_ui(self):
            layout = QVBoxLayout(self)
            layout.setSpacing(12)
            layout.setContentsMargins(16, 16, 16, 16)

            title = QLabel("⚙  Settings")
            title.setFont(QFont("Segoe UI", 14, QFont.Bold))
            layout.addWidget(title)

            # Ollama section
            ollama_grp = QGroupBox("🤖  Ollama / LLM")
            ol = QFormLayout(ollama_grp)

            self._model_combo = QComboBox()
            self._model_combo.addItem(self._llm.model)
            ol.addRow("Active model:", self._model_combo)

            refresh_btn = QPushButton("Refresh model list")
            refresh_btn.clicked.connect(self._refresh_models)
            ol.addRow("", refresh_btn)

            self._ollama_status = QLabel("")
            ol.addRow("Status:", self._ollama_status)
            layout.addWidget(ollama_grp)

            # Location
            loc_grp = QGroupBox("📍  Location (for weather)")
            ll = QFormLayout(loc_grp)
            self._lat_input = QLineEdit(str(WEATHER_LATITUDE))
            self._lon_input = QLineEdit(str(WEATHER_LONGITUDE))
            ll.addRow("Latitude:", self._lat_input)
            ll.addRow("Longitude:", self._lon_input)
            save_loc_btn = QPushButton("Save")
            save_loc_btn.clicked.connect(self._save_location)
            ll.addRow("", save_loc_btn)
            layout.addWidget(loc_grp)

            # Voice
            voice_grp = QGroupBox("🎤  Voice")
            vl = QFormLayout(voice_grp)
            self._voice_enabled = QCheckBox("Enable voice assistant")
            self._voice_enabled.setChecked(VOICE_ASSISTANT_ENABLED)
            self._wake_word_input = QLineEdit(WAKE_WORD)
            vl.addRow("", self._voice_enabled)
            vl.addRow("Wake word:", self._wake_word_input)
            layout.addWidget(voice_grp)

            layout.addStretch()

            # Check ollama
            self._check_ollama()

        def _check_ollama(self):
            ok = self._llm.is_available()
            if ok:
                self._ollama_status.setText("✅  Connected")
                self._ollama_status.setStyleSheet("color: #6fcf6f;")
            else:
                self._ollama_status.setText("❌  Not reachable — is Ollama running?")
                self._ollama_status.setStyleSheet("color: #f55;")

        def _refresh_models(self):
            models = self._llm.list_models()
            self._model_combo.clear()
            for m in models:
                self._model_combo.addItem(m)
            if not models:
                self._model_combo.addItem("(none found)")

        def _save_location(self):
            global WEATHER_LATITUDE, WEATHER_LONGITUDE
            try:
                WEATHER_LATITUDE = float(self._lat_input.text())
                WEATHER_LONGITUDE = float(self._lon_input.text())
                QMessageBox.information(self, "Saved", "Location updated.")
            except ValueError:
                QMessageBox.warning(self, "Error", "Invalid coordinates.")

    # ── Main window ───────────────────────────────────────────────────────────

    class AdaMainWindow(QMainWindow):
        def __init__(
            self,
            voice_assistant: VoiceAssistant,
            weather: WeatherService,
            news: NewsService,
            tasks: TaskManager,
            calendar: CalendarManager,
            kasa: KasaController,
            llm: OllamaLLM,
        ):
            super().__init__()
            self._va = voice_assistant
            self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")
            self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)

            # System monitor in title bar (refreshes every 5s)
            self._sys_timer = QTimer(self)
            self._sys_timer.timeout.connect(self._update_title)
            self._sys_timer.start(5000)

            central = QWidget()
            self.setCentralWidget(central)
            main_layout = QVBoxLayout(central)
            main_layout.setContentsMargins(0, 0, 0, 0)

            tabs = QTabWidget()
            main_layout.addWidget(tabs)

            self._chat_tab  = ChatTab(voice_assistant)
            self._voice_tab = VoiceTab(voice_assistant)

            tabs.addTab(DashboardTab(weather, calendar), "🏠  Dashboard")
            tabs.addTab(self._chat_tab,                  "💬  Chat")
            tabs.addTab(PlannerTab(tasks, calendar),     "📅  Planner")
            tabs.addTab(BriefingTab(news),               "📰  Briefing")
            tabs.addTab(HomeAutomationTab(kasa),         "💡  Smart Home")
            tabs.addTab(self._voice_tab,                 "🎙  Voice")
            tabs.addTab(SettingsTab(llm),                "⚙  Settings")

            # Stop voice when navigating away from voice tab
            self._voice_tab_index = 5
            tabs.currentChanged.connect(self._on_tab_changed)

            # Wire voice → chat tab (for background voice while on other tabs)
            voice_assistant._on_user_text = self._on_voice_user
            voice_assistant._on_response  = self._on_voice_response
            self._pending_voice_text = ""

        def _on_tab_changed(self, index: int):
            if index == self._voice_tab_index:
                self._voice_tab.on_tab_shown()
            else:
                self._voice_tab.on_tab_hidden()

        def _on_voice_user(self, text: str):
            self._pending_voice_text = text

        def _on_voice_response(self, response: str):
            self._chat_tab.inject_voice_text(self._pending_voice_text, response)

        def _update_title(self):
            try:
                import psutil
                cpu = psutil.cpu_percent()
                mem = psutil.virtual_memory().percent
                self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}  |  CPU {cpu}%  RAM {mem}%")
            except ImportError:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 15 · TERMINAL REPL FALLBACK  (no GUI)
# ─────────────────────────────────────────────────────────────────────────────

def run_repl(va: VoiceAssistant):
    print(f"\n{'='*60}")
    print(f"  {APP_NAME}  {APP_VERSION}  —  Terminal mode")
    print("  Type your message and press Enter. 'exit' to quit.")
    print(f"{'='*60}\n")

    while True:
        try:
            text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "bye"):
            print("NEXUS > Goodbye!")
            break
        response = va.process_text(text)
        print(f"NEXUS > {response}\n")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 16 · ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Startup banner ────────────────────────────────────────────────────────
    banner = r"""
  _   _  _____  __  __ _   _  _____
 | \ | || ____||  \/  || | | ||  ___|
 |  \| ||  _|  | |\/| || | | || |_
 | |\  || |___ | |  | || |_| ||  _|
 |_| \_||_____||_|  |_| \___/ |_|

  N.E.X.U.S  —  Neural EXtended Unified System
  Version: {}   |   Wake word: "{}"
  Model: {}
""".format(APP_VERSION, WAKE_WORD.upper(), RESPONDER_MODEL)
    print(banner)

    # ── Auto-detect location ──────────────────────────────────────────────────
    print("🌍  Requesting location permission for accurate weather …")
    loc_ok = detect_location()
    if loc_ok:
        print(f"  ✅  Location: lat={WEATHER_LATITUDE:.4f}, lon={WEATHER_LONGITUDE:.4f} ({WEATHER_TIMEZONE})")
    else:
        print(f"  ⚠   Using default location (lat={WEATHER_LATITUDE}, lon={WEATHER_LONGITUDE})")
    print()

    # ── Instantiate all services ──────────────────────────────────────────────
    with _tqdm_bar("🔧 Initialising services", total=8, unit="svc") as bar:
        llm      = OllamaLLM();            bar.update(1)
        history  = ChatHistory();          bar.update(1)
        router   = FunctionRouter();       bar.update(1)  # loads model in BG thread
        weather  = WeatherService();       bar.update(1)
        news     = NewsService(llm);       bar.update(1)
        shopping = ShoppingService(llm);   bar.update(1)
        tasks    = TaskManager();          bar.update(1)
        calendar = CalendarManager();      bar.update(1)

    with _tqdm_bar("🏠 Initialising hardware", total=2, unit="svc") as bar:
        kasa     = KasaController();       bar.update(1)
        tts      = KokoroTTS();             bar.update(1)

    # Load TTS in background
    threading.Thread(target=tts.load, daemon=True).start()

    executor = FunctionExecutor(llm, weather, news, tasks, calendar, kasa, shopping)
    session_id = history.new_session()

    va = VoiceAssistant(
        router=router,
        executor=executor,
        history=history,
        tts=tts,
        session_id=session_id,
    )

    # ── Ollama check ──────────────────────────────────────────────────────────
    with _tqdm_bar("🤖 Checking Ollama connection", total=1, unit="req") as bar:
        ollama_ok = llm.is_available()
        bar.update(1)

    if ollama_ok:
        print(f"\n  ✅  Ollama connected — model: {RESPONDER_MODEL}")
    else:
        print(f"\n  ⚠   Ollama NOT reachable at {OLLAMA_URL}")
        print("      Start Ollama and run:  ollama pull " + RESPONDER_MODEL)

    print(f"\n{'─'*60}")
    print(f"  {APP_NAME} is ready!  Say '{WAKE_WORD.capitalize()}' or type below.")
    print(f"{'─'*60}\n")

    # ── Launch GUI or REPL ────────────────────────────────────────────────────
    if HAS_GUI:
        app = QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        if DARK_MODE:
            _apply_dark_palette(app)

        window = AdaMainWindow(va, weather, news, tasks, calendar, kasa, llm)
        window.show()

        if VOICE_ASSISTANT_ENABLED:
            va.start()

        sys.exit(app.exec())
    else:
        log.warning("PySide6 not installed — running in terminal mode.")
        if VOICE_ASSISTANT_ENABLED:
            va.start()
        run_repl(va)



if __name__ == "__main__":
    main()