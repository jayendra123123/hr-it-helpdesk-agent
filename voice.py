"""Groq transcription and Edge MP3 synthesis."""

import asyncio
import base64
import re
from pathlib import Path

import edge_tts
from groq import AsyncGroq

MAX_AUDIO_BYTES = 8 * 1024 * 1024
VOICE = "en-US-AriaNeural"


def audio_filename(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".webm" and data.startswith(b"\x1a\x45\xdf\xa3"):
        return "recording.webm"
    if suffix == ".wav" and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "recording.wav"
    raise ValueError("Upload a valid WebM or WAV recording.")


async def transcribe(client: AsyncGroq, filename: str, data: bytes) -> str:
    async with asyncio.timeout(25):
        result = await client.audio.transcriptions.create(
            file=(filename, data),
            model="whisper-large-v3-turbo",
            temperature=0,
            response_format="json",
        )
    return result.text.strip()


async def synthesize(answer: str) -> str:
    # Citations stay visible in the chat. Speak only the already-redacted answer.
    spoken_text = re.sub(r"\[Source: [^\]\n]+\]", "", answer).strip()
    audio = bytearray()
    async with asyncio.timeout(15):
        async for chunk in edge_tts.Communicate(spoken_text, VOICE).stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("Speech synthesis returned no audio.")
    return base64.b64encode(audio).decode("ascii")
