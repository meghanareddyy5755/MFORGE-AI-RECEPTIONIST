"""Neural MP3 + browser-native Web Speech API voice controls for M-Forge AI Receptionist."""

from __future__ import annotations

import json
from typing import Optional
from urllib.parse import quote

import streamlit.components.v1 as components

try:
    from backend.tts_service import sanitize_text_for_speech
except ImportError:
    import re

    def sanitize_text_for_speech(text: Optional[str]) -> str:
        """Fallback speech sanitizer when frontend runs standalone without backend on sys.path."""
        if not text:
            return ""
        cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", text)
        cleaned = re.sub(r"https?://\S+|\bwa\.me/\S+", "", cleaned)
        cleaned = re.sub(
            r"(?:₹|\bINR|\bRs\.?)\s*([\d,]+(?:\.\d+)?)",
            lambda m: f"{m.group(1).replace(',', '')} rupees",
            cleaned,
            flags=re.IGNORECASE,
        ).replace("₹", " rupees ")
        cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned).replace("`", "")
        cleaned = re.sub(r"^\s{0,3}#{1,6}\s+|^\s*>\s*|^\s*[-*•+]\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\*{1,3}|_{1,3}", "", cleaned.replace("•", ", "))
        cleaned = re.sub(r"[\U0001F1E0-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\u2B55\uFE0F\u200D]+", " ", cleaned)
        cleaned = re.sub(r"\s*(?:—|–|--)\s*", ", ", cleaned)
        lines = [line.strip() for line in re.split(r"[\r\n]+", cleaned) if line.strip()]
        joined: list[str] = []
        for idx, line in enumerate(lines):
            if idx > 0 and joined and not re.search(r"[.,!?;:]$", joined[-1]):
                joined.append(f", {line}")
            elif idx > 0:
                joined.append(f" {line}")
            else:
                joined.append(line)
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", "".join(joined))
        cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
        return " ".join(cleaned.split()).strip(" ,")


def build_voice_controls_html(
    latest_assistant_reply: Optional[str],
    auto_speak: bool,
    language: str = "en-IN",
    reply_id: str = "",
    audio_base64: Optional[str] = None,
    tts_base_url: Optional[str] = None,
) -> str:
    """Generate HTML/CSS/JS with edge-tts MP3 playback, SpeechSynthesis fallback, and continuous mic."""
    sanitized_reply = sanitize_text_for_speech(latest_assistant_reply)
    active_lang = language or "en-IN"
    tts_stream_url = ""
    if tts_base_url and sanitized_reply:
        tts_stream_url = (
            f"{tts_base_url.rstrip('/')}/tts"
            f"?text={quote(sanitized_reply)}&lang={quote(active_lang)}&stream=true"
        )
    reply_js = json.dumps(sanitized_reply)
    auto_speak_js = json.dumps(bool(auto_speak))
    language_js = json.dumps(active_lang)
    reply_id_js = json.dumps(reply_id or "")
    audio_b64_js = json.dumps(audio_base64 or "")
    tts_stream_url_js = json.dumps(tts_stream_url)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    html, body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
    .voice-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid rgba(128, 128, 128, 0.28);
      background: rgba(128, 128, 128, 0.08);
      height: 84px;
    }}
    .btn-group {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }}
    button {{
      border: 1px solid rgba(128, 128, 128, 0.35);
      border-radius: 8px;
      padding: 7px 11px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      background: rgba(255, 255, 255, 0.9);
      color: #111827;
      transition: all 0.15s ease;
      white-space: nowrap;
    }}
    button:hover {{ filter: brightness(0.96); }}
    button.primary {{
      background: #0f766e;
      color: #ffffff;
      border-color: #0f766e;
    }}
    button.listening {{
      background: #dc2626;
      color: #ffffff;
      border-color: #dc2626;
    }}
    button:disabled {{
      opacity: 0.5;
      cursor: not-allowed;
    }}
    .status-pill {{
      flex: 1;
      min-width: 0;
      font-size: 12.5px;
      color: #374151;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(128, 128, 128, 0.2);
      border-radius: 7px;
      padding: 7px 10px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    @media (prefers-color-scheme: dark) {{
      .status-pill {{
        color: #e5e7eb;
        background: rgba(31, 41, 55, 0.7);
      }}
      button:not(.primary):not(.listening) {{
        background: rgba(31, 41, 55, 0.9);
        color: #f9fafb;
      }}
    }}
  </style>
</head>
<body>
  <div class="voice-bar">
    <div class="btn-group">
      <button id="micBtn" class="primary" type="button">🎙️ Speak to Receptionist</button>
      <button id="replayBtn" type="button">🔊 Replay Last Reply</button>
      <button id="stopVoiceBtn" type="button">🔇 Stop Voice</button>
    </div>
    <div id="statusPill" class="status-pill">Ready</div>
  </div>

  <script>
    (function() {{
      const LATEST_REPLY = {reply_js};
      const AUTO_SPEAK = {auto_speak_js};
      const LANGUAGE = {language_js};
      const REPLY_ID = {reply_id_js};
      const AUDIO_BASE64 = {audio_b64_js};
      const TTS_STREAM_URL = {tts_stream_url_js};

      const micBtn = document.getElementById("micBtn");
      const replayBtn = document.getElementById("replayBtn");
      const stopVoiceBtn = document.getElementById("stopVoiceBtn");
      const statusPill = document.getElementById("statusPill");

      function setStatus(text) {{
        statusPill.textContent = text;
        statusPill.title = text;
      }}

      function getHostWindow() {{
        try {{
          if (window.parent && window.parent.document) {{
            return window.parent;
          }}
        }} catch (e) {{}}
        return window;
      }}

      const hostWin = getHostWindow();
      const synth = hostWin.speechSynthesis || window.speechSynthesis;

      const PREFERRED_FEMALE_NAMES = [
        "microsoft aria",
        "microsoft jenny",
        "microsoft neerja",
        "google uk english female",
        "microsoft zira",
        "microsoft heera",
        "aria",
        "jenny",
        "neerja",
        "zira",
        "heera",
        "samantha",
        "google us english",
      ];

      function pickFemaleVoice(voices, lang) {{
        if (!voices || !voices.length) {{
          return null;
        }}
        const targetLang = (lang || "en-IN").toLowerCase();
        const isEnglish = (v) => (v.lang || "").toLowerCase().startsWith("en");
        const matchesLocale = (v) => (v.lang || "").toLowerCase() === targetLang;
        const isLocal = (v) => v.localService === true;
        const isFemaleName = (v) => {{
          const n = (v.name || "").toLowerCase();
          return (
            PREFERRED_FEMALE_NAMES.some((p) => n.includes(p)) ||
            n.includes("female") ||
            n.includes("woman")
          );
        }};

        for (const preferred of PREFERRED_FEMALE_NAMES) {{
          const localExact = voices.find(
            (v) => isLocal(v) && matchesLocale(v) && (v.name || "").toLowerCase().includes(preferred)
          );
          if (localExact) return localExact;
        }}

        for (const preferred of PREFERRED_FEMALE_NAMES) {{
          const localAnyEn = voices.find(
            (v) => isLocal(v) && isEnglish(v) && (v.name || "").toLowerCase().includes(preferred)
          );
          if (localAnyEn) return localAnyEn;
        }}

        const localLabeledFemale = voices.find(
          (v) => isLocal(v) && isEnglish(v) && isFemaleName(v)
        );
        if (localLabeledFemale) return localLabeledFemale;

        for (const preferred of PREFERRED_FEMALE_NAMES) {{
          const remoteMatch = voices.find(
            (v) => isEnglish(v) && (v.name || "").toLowerCase().includes(preferred)
          );
          if (remoteMatch) return remoteMatch;
        }}

        const remoteLabeledFemale = voices.find((v) => isEnglish(v) && isFemaleName(v));
        if (remoteLabeledFemale) return remoteLabeledFemale;

        return (
          voices.find((v) => isLocal(v) && isEnglish(v)) ||
          voices.find((v) => (v.lang || "").toLowerCase() === "en-in") ||
          voices.find((v) => matchesLocale(v)) ||
          voices.find((v) => isEnglish(v)) ||
          null
        );
      }}

      let selectedFemaleVoice = null;
      let pendingFallbackText = null;
      let pendingTimer = null;
      let currentAudio = null;

      function refreshVoices() {{
        if (!synth || typeof synth.getVoices !== "function") {{
          return null;
        }}
        const voices = synth.getVoices() || [];
        selectedFemaleVoice = pickFemaleVoice(voices, LANGUAGE);
        if (voices.length > 0 && pendingFallbackText) {{
          const toSpeak = pendingFallbackText;
          pendingFallbackText = null;
          if (pendingTimer) {{
            clearTimeout(pendingTimer);
            pendingTimer = null;
          }}
          speakFallbackNow(toSpeak);
        }}
        return selectedFemaleVoice;
      }}

      if (synth) {{
        refreshVoices();
        if ("onvoiceschanged" in synth) {{
          synth.onvoiceschanged = refreshVoices;
        }}
      }}

      function stopSpeech() {{
        pendingFallbackText = null;
        if (pendingTimer) {{
          clearTimeout(pendingTimer);
          pendingTimer = null;
        }}
        if (currentAudio) {{
          try {{
            currentAudio.pause();
            currentAudio.currentTime = 0;
          }} catch (e) {{}}
          currentAudio = null;
        }}
        if (hostWin.__mforgeCurrentAudio) {{
          try {{
            hostWin.__mforgeCurrentAudio.pause();
            hostWin.__mforgeCurrentAudio.currentTime = 0;
          }} catch (e) {{}}
          hostWin.__mforgeCurrentAudio = null;
        }}
        if (window.speechSynthesis) {{
          window.speechSynthesis.cancel();
        }}
        if (synth && synth !== window.speechSynthesis) {{
          synth.cancel();
        }}
      }}

      function speakFallbackNow(text) {{
        if (!text || !synth || typeof SpeechSynthesisUtterance === "undefined") {{
          return;
        }}
        synth.cancel();
        if (!selectedFemaleVoice) {{
          refreshVoices();
        }}
        const utterance = new SpeechSynthesisUtterance(text);
        if (selectedFemaleVoice) {{
          utterance.voice = selectedFemaleVoice;
        }}
        utterance.rate = 1.15;
        utterance.pitch = 1.06;
        utterance.lang = (selectedFemaleVoice && selectedFemaleVoice.lang) || LANGUAGE;
        synth.speak(utterance);
      }}

      function speakFallback(text) {{
        if (!text || !synth || typeof SpeechSynthesisUtterance === "undefined") {{
          return;
        }}
        const voices = (typeof synth.getVoices === "function" ? synth.getVoices() : []) || [];
        if (voices.length === 0) {{
          pendingFallbackText = text;
          if (pendingTimer) clearTimeout(pendingTimer);
          pendingTimer = setTimeout(function() {{
            if (pendingFallbackText) {{
              const fallbackText = pendingFallbackText;
              pendingFallbackText = null;
              speakFallbackNow(fallbackText);
            }}
          }}, 250);
          return;
        }}
        selectedFemaleVoice = pickFemaleVoice(voices, LANGUAGE);
        speakFallbackNow(text);
      }}

      function playReplyAudio() {{
        stopSpeech();
        const audioSrc = AUDIO_BASE64
          ? ("data:audio/mp3;base64," + AUDIO_BASE64)
          : TTS_STREAM_URL;
        if (audioSrc) {{
          const audio = new Audio(audioSrc);
          currentAudio = audio;
          hostWin.__mforgeCurrentAudio = audio;
          let fellBack = false;
          function fallbackToBrowserVoice() {{
            if (fellBack) return;
            fellBack = true;
            if (currentAudio === audio) currentAudio = null;
            if (hostWin.__mforgeCurrentAudio === audio) hostWin.__mforgeCurrentAudio = null;
            if (LATEST_REPLY) {{
              speakFallback(LATEST_REPLY);
            }}
          }}
          audio.onended = function() {{
            if (currentAudio === audio) currentAudio = null;
            if (hostWin.__mforgeCurrentAudio === audio) hostWin.__mforgeCurrentAudio = null;
          }};
          audio.onerror = fallbackToBrowserVoice;
          const playPromise = audio.play();
          if (playPromise && typeof playPromise.catch === "function") {{
            playPromise.catch(fallbackToBrowserVoice);
          }}
          return;
        }}
        if (LATEST_REPLY) {{
          speakFallback(LATEST_REPLY);
        }}
      }}

      if (!AUDIO_BASE64 && !TTS_STREAM_URL && !LATEST_REPLY) {{
        replayBtn.disabled = true;
      }}

      if (AUTO_SPEAK && (AUDIO_BASE64 || TTS_STREAM_URL || LATEST_REPLY) && REPLY_ID) {{
        if (hostWin.__mforgeLastSpokenId !== REPLY_ID) {{
          hostWin.__mforgeLastSpokenId = REPLY_ID;
          playReplyAudio();
        }}
      }}

      replayBtn.addEventListener("click", function() {{
        if (AUDIO_BASE64 || LATEST_REPLY) {{
          playReplyAudio();
          setStatus("Playing reply...");
        }}
      }});

      stopVoiceBtn.addEventListener("click", function() {{
        stopSpeech();
        setStatus("Voice stopped");
      }});

      function submitToStreamlitChat(transcript) {{
        const parentDoc = hostWin.document;
        const textarea = parentDoc.querySelector('textarea[data-testid="stChatInputTextArea"]');
        if (!textarea) {{
          setStatus("Chat input box not found.");
          return;
        }}

        const setter =
          Object.getOwnPropertyDescriptor(hostWin.HTMLTextAreaElement.prototype, "value")?.set ||
          Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value")?.set;

        if (setter) {{
          setter.call(textarea, transcript);
        }} else {{
          textarea.value = transcript;
        }}

        textarea.dispatchEvent(new Event("input", {{ bubbles: true }}));
        textarea.dispatchEvent(new Event("change", {{ bubbles: true }}));

        setTimeout(function() {{
          const submitBtn = parentDoc.querySelector('button[data-testid="stChatInputSubmitButton"]');
          if (submitBtn && !submitBtn.disabled) {{
            submitBtn.click();
          }} else {{
            textarea.dispatchEvent(
              new KeyboardEvent("keydown", {{
                key: "Enter",
                code: "Enter",
                keyCode: 13,
                which: 13,
                bubbles: true,
              }})
            );
          }}
        }}, 40);
      }}

      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRec) {{
        micBtn.disabled = true;
        setStatus("Speech recognition is not supported in this browser (use Chrome/Edge).");
        return;
      }}

      let recognition = null;
      let isListening = false;
      let userStopped = false;
      let submittedThisTurn = false;
      let committedTranscript = "";
      let interimTranscript = "";
      let speechEndTimer = null;

      function clearSpeechTimer() {{
        if (speechEndTimer) {{
          clearTimeout(speechEndTimer);
          speechEndTimer = null;
        }}
      }}

      function setListeningUI(active) {{
        isListening = active;
        if (active) {{
          micBtn.textContent = "✅ Send Now";
          micBtn.classList.remove("primary");
          micBtn.classList.add("listening");
        }} else {{
          micBtn.textContent = "🎙️ Speak to Receptionist";
          micBtn.classList.remove("listening");
          micBtn.classList.add("primary");
        }}
      }}

      function finalizeAndSubmit(rawTranscript) {{
        const cleanTranscript = (rawTranscript || "").trim();
        if (submittedThisTurn || !cleanTranscript) {{
          return;
        }}
        submittedThisTurn = true;
        userStopped = true;
        clearSpeechTimer();
        setListeningUI(false);
        setStatus("Sending: " + cleanTranscript);
        try {{
          if (recognition) {{
            recognition.stop();
          }}
        }} catch (e) {{}}
        submitToStreamlitChat(cleanTranscript);
      }}

      function armSilenceTimer() {{
        clearSpeechTimer();
        const combined = (committedTranscript + " " + interimTranscript).trim();
        const wordCount = combined ? combined.split(/\\s+/).filter(Boolean).length : 0;
        if (wordCount >= 2 && !submittedThisTurn) {{
          speechEndTimer = setTimeout(function() {{
            const toSend = (committedTranscript + " " + interimTranscript).trim();
            if (toSend) {{
              finalizeAndSubmit(toSend);
            }}
          }}, 2200);
        }}
      }}

      function attachRecognitionHandlers(rec) {{
        rec.lang = LANGUAGE;
        rec.continuous = true;
        rec.interimResults = true;

        rec.onstart = function() {{
          setListeningUI(true);
          if (!committedTranscript && !interimTranscript) {{
            setStatus("Listening...");
          }}
        }};

        rec.onspeechstart = function() {{
          if (!committedTranscript && !interimTranscript) {{
            setStatus("Listening: speak now...");
          }}
        }};

        rec.onresult = function(event) {{
          interimTranscript = "";
          for (let i = event.resultIndex; i < event.results.length; i++) {{
            const res = event.results[i];
            if (res && res[0] && res[0].transcript) {{
              if (res.isFinal) {{
                committedTranscript += (committedTranscript ? " " : "") + res[0].transcript.trim();
              }} else {{
                interimTranscript += (interimTranscript ? " " : "") + res[0].transcript.trim();
              }}
            }}
          }}
          const combined = (committedTranscript + " " + interimTranscript).trim();
          if (combined) {{
            setStatus("Listening: " + combined);
          }}
          armSilenceTimer();
        }};

        rec.onerror = function(event) {{
          const errCode = event && event.error ? event.error : "unavailable";
          if (errCode === "no-speech" && !userStopped && !submittedThisTurn) {{
            return;
          }}
          clearSpeechTimer();
          userStopped = true;
          setListeningUI(false);
          recognition = null;
          if (errCode === "not-allowed") {{
            setStatus("Microphone permission denied");
          }} else if (errCode === "aborted") {{
            setStatus("Ready");
          }} else {{
            setStatus("Mic error: " + errCode);
          }}
        }};

        rec.onend = function() {{
          if (!userStopped && !submittedThisTurn && isListening) {{
            try {{
              rec.start();
              return;
            }} catch (e) {{}}
          }}
          clearSpeechTimer();
          setListeningUI(false);
          recognition = null;
          if (!submittedThisTurn && (committedTranscript + " " + interimTranscript).trim()) {{
            finalizeAndSubmit((committedTranscript + " " + interimTranscript).trim());
          }} else if (statusPill.textContent.startsWith("Listening")) {{
            setStatus("Ready");
          }}
        }};
      }}

      micBtn.addEventListener("click", function() {{
        if (isListening && recognition) {{
          userStopped = true;
          clearSpeechTimer();
          const combined = (committedTranscript + " " + interimTranscript).trim();
          if (combined && !submittedThisTurn) {{
            finalizeAndSubmit(combined);
          }} else {{
            try {{
              recognition.stop();
            }} catch (e) {{}}
            setListeningUI(false);
            setStatus("Ready");
          }}
          return;
        }}

        stopSpeech();
        clearSpeechTimer();
        try {{
          if (recognition) {{
            recognition.onstart = null;
            recognition.onspeechstart = null;
            recognition.onresult = null;
            recognition.onerror = null;
            recognition.onend = null;
            recognition.abort();
          }}
        }} catch (e) {{}}

        userStopped = false;
        submittedThisTurn = false;
        committedTranscript = "";
        interimTranscript = "";

        recognition = new SpeechRec();
        attachRecognitionHandlers(recognition);

        try {{
          recognition.start();
        }} catch (err) {{
          clearSpeechTimer();
          userStopped = true;
          setListeningUI(false);
          recognition = null;
          setStatus("Could not start microphone.");
        }}
      }});
    }})();
  </script>
</body>
</html>"""


def render_voice_controls(
    latest_assistant_reply: Optional[str],
    auto_speak: bool,
    language: str = "en-IN",
    reply_id: str = "",
    audio_base64: Optional[str] = None,
    tts_base_url: Optional[str] = None,
) -> str:
    """Render the neural + Web Speech voice bar in Streamlit and return its HTML."""
    html_code = build_voice_controls_html(
        latest_assistant_reply=latest_assistant_reply,
        auto_speak=auto_speak,
        language=language,
        reply_id=reply_id,
        audio_base64=audio_base64,
        tts_base_url=tts_base_url,
    )
    components.html(html_code, height=96)
    return html_code
