"""Server-side speech (optional): streaming VAD + faster-whisper ASR + Piper TTS.

Use this mode for classroom hardware (far-field microphone array, no reliance on
the browser's cloud speech service). The browser streams 16 kHz mono PCM16
frames over the WebSocket as binary messages.

    pip install faster-whisper webrtcvad-wheels piper-tts
    speech.mode: server   (config.yaml)

Barge-in is still decided as early as possible: the moment the VAD sees
sustained voice the server emits a barge_in event, before transcription.
"""
import asyncio
import base64
import io
import re
import wave
from typing import Awaitable, Callable, List, Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2


class StreamingVAD:
    """WebRTC VAD when available, energy threshold otherwise."""

    def __init__(self, aggressiveness: int = 2, start_ms: int = 240, end_ms: int = 700, energy: float = 0.012):
        self.start_frames = start_ms // FRAME_MS
        self.end_frames = end_ms // FRAME_MS
        self.energy = energy
        try:
            import webrtcvad
            self._vad = webrtcvad.Vad(aggressiveness)
        except Exception:
            self._vad = None
        self.reset()

    def reset(self):
        self.voiced_run = 0
        self.silent_run = 0
        self.in_speech = False
        self.buffer = bytearray()

    def _is_voiced(self, frame: bytes) -> bool:
        if self._vad is not None:
            return self._vad.is_speech(frame, SAMPLE_RATE)
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(x * x))) > self.energy

    def feed(self, frame: bytes):
        """Returns 'start', 'end' or None. Keeps audio while in speech."""
        voiced = self._is_voiced(frame)
        if voiced:
            self.voiced_run += 1
            self.silent_run = 0
        else:
            self.silent_run += 1
            self.voiced_run = 0
        if self.in_speech:
            self.buffer.extend(frame)
            if self.silent_run >= self.end_frames:
                self.in_speech = False
                return "end"
        elif self.voiced_run >= self.start_frames:
            self.in_speech = True
            self.buffer = bytearray(frame)
            return "start"
        return None


class WhisperASR:
    def __init__(self, model: str = "small.en", device: str = "auto"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model, device=device, compute_type="int8")

    def transcribe(self, pcm16: bytes) -> str:
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=False, beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()


# Approximate letter-to-viseme map used when the TTS engine gives no phonemes.
VISEME_OF = {**{c: "aa" for c in "ah"}, **{c: "E" for c in "eiy"}, **{c: "O" for c in "ouw"},
             **{c: "PP" for c in "pbm"}, **{c: "FF" for c in "fv"}}


def text_to_visemes(text: str, duration_s: float) -> List[dict]:
    letters = [c for c in text.lower() if c.isalpha() or c == " "]
    if not letters:
        return []
    step = duration_s / len(letters)
    out, t = [], 0.0
    for c in letters:
        out.append({"t": round(t, 3), "v": "sil" if c == " " else VISEME_OF.get(c, "E" if c in "cdgknrstxz" else "aa")})
        t += step
    return out


class PiperTTS:
    def __init__(self, voice_path: str):
        from piper import PiperVoice
        self.voice = PiperVoice.load(voice_path)

    def synth(self, text: str) -> dict:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        data = buf.getvalue()
        with wave.open(io.BytesIO(data)) as wf:
            dur = wf.getnframes() / wf.getframerate()
        return {"audio_b64": base64.b64encode(data).decode(), "mime": "audio/wav",
                "duration": dur, "visemes": text_to_visemes(text, dur)}


class ServerSpeech:
    """Glue between the PCM stream and the session."""

    def __init__(self, on_barge_in: Callable[[], Awaitable[None]], on_utterance: Callable[[str], Awaitable[None]],
                 asr_model: str = "small.en", tts_voice: Optional[str] = None):
        self.vad = StreamingVAD()
        self.asr = WhisperASR(asr_model)
        self.tts = PiperTTS(tts_voice) if tts_voice else None
        self.on_barge_in = on_barge_in
        self.on_utterance = on_utterance
        self._pending = bytearray()

    async def feed(self, chunk: bytes):
        self._pending.extend(chunk)
        while len(self._pending) >= FRAME_BYTES:
            frame = bytes(self._pending[:FRAME_BYTES])
            del self._pending[:FRAME_BYTES]
            ev = self.vad.feed(frame)
            if ev == "start":
                await self.on_barge_in()
            elif ev == "end":
                audio = bytes(self.vad.buffer)
                text = await asyncio.to_thread(self.asr.transcribe, audio)
                if text and not re.fullmatch(r"[\W_]*", text):
                    await self.on_utterance(text)

    def synth(self, text: str) -> Optional[dict]:
        return self.tts.synth(text) if self.tts else None
