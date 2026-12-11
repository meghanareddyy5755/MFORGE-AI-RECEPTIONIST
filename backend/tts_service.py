"""Free neural Text-to-Speech service powered by Microsoft Edge TTS (edge-tts)."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import logging
import re
from typing import Optional

import edge_tts

logger = logging.getLogger("mforge.tts")

VOICE_MAP = {
    "en-in": "en-IN-NeerjaNeural",
    "en-us": "en-US-JennyNeural",
}
DEFAULT_VOICE = "en-IN-NeerjaNeural"


def sanitize_text_for_speech(text: Optional[str]) -> str:
    """Clean Markdown, URLs, emojis, line gaps, and INR currency for smooth TTS."""
    if not text:
        return ""

    cleaned = text

    # Convert Markdown links [label](https://...) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", cleaned)
    # Remove raw URLs (including wa.me links)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\bwa\.me/\S+", "", cleaned)

    # Normalize INR currency formatting (e.g. ₹800 -> 800 rupees, ₹1,500 -> 1500 rupees)
    def _replace_inr(match: re.Match[str]) -> str:
        amount = match.group(1).replace(",", "")
        return f"{amount} rupees"

    cleaned = re.sub(r"₹\s*([\d,]+(?:\.\d+)?)", _replace_inr, cleaned)
    cleaned = re.sub(r"\b(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", _replace_inr, cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("₹", " rupees ")

    # Strip Markdown code blocks, backticks, headings, blockquotes, bullets, and emphasis
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*>\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("•", ", ")
    cleaned = re.sub(r"\*{1,3}|_{1,3}", "", cleaned)

    # Strip emojis, pictographs, variation selectors, and zero-width joiners
    cleaned = re.sub(
        r"[\U0001F1E0-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\u2B55\uFE0F\u200D]+",
        " ",
        cleaned,
    )

    # Replace em-dashes, en-dashes, and double-hyphens with light commas for smooth pacing
    cleaned = re.sub(r"\s*(?:—|–|--)\s*", ", ", cleaned)

    # Join multiple newlines / line breaks into continuous speech with light commas
    lines = [line.strip() for line in re.split(r"[\r\n]+", cleaned) if line.strip()]
    joined_parts: list[str] = []
    for idx, line in enumerate(lines):
        if idx > 0 and joined_parts and not re.search(r"[.,!?;:]$", joined_parts[-1]):
            joined_parts.append(f", {line}")
        elif idx > 0:
            joined_parts.append(f" {line}")
        else:
            joined_parts.append(line)

    cleaned = "".join(joined_parts)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip(" ,")


async def synthesize_speech_bytes(
    text: str,
    language: str = "en-IN",
) -> Optional[bytes]:
    """Synthesize natural neural MP3 audio bytes via edge-tts."""
    clean_text = sanitize_text_for_speech(text)
    if not clean_text:
        return None

    voice = VOICE_MAP.get((language or "en-IN").strip().lower(), DEFAULT_VOICE)
    audio_buffer = io.BytesIO()

    try:
        communicate = edge_tts.Communicate(
            clean_text,
            voice=voice,
            rate="+14%",
            pitch="+2Hz",
        )
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                audio_buffer.write(chunk["data"])
    except Exception as exc:
        logger.warning("edge-tts synthesis failed (%s): %s", voice, exc)
        return None

    raw_bytes = audio_buffer.getvalue()
    return raw_bytes if raw_bytes else None


async def synthesize_speech_base64(
    text: str,
    language: str = "en-IN",
) -> Optional[str]:
    """Synthesize natural neural MP3 audio via edge-tts and return base64 string."""
    raw_bytes = await synthesize_speech_bytes(text, language=language)
    if not raw_bytes:
        return None
    return base64.b64encode(raw_bytes).decode("ascii")


def synthesize_speech_base64_sync(
    text: str,
    language: str = "en-IN",
) -> Optional[str]:
    """Sync helper to execute synthesize_speech_base64 safely from sync FastAPI routes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(synthesize_speech_base64(text, language=language))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, synthesize_speech_base64(text, language=language))
        return future.result(timeout=15)
