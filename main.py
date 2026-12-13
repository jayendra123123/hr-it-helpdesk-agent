"""FastAPI entry point for the helpdesk demo."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from groq import APIStatusError, AsyncGroq, RateLimitError
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile

from agent import MAX_TEXT, AgentResult, HelpdeskAgent, build_agent
from guardrails import normalize_input, redact_pii
from voice import MAX_AUDIO_BYTES, audio_filename, synthesize, transcribe

logger = logging.getLogger(__name__)
INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_VOICE_REQUEST_BYTES = MAX_AUDIO_BYTES + 16 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        raise RuntimeError("Set GROQ_API_KEY in your local .env file before starting the app.")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("Set DATABASE_URL before starting the app.")
    app.state.agent = await build_agent(key, database_url)
    async with AsyncGroq(api_key=key, timeout=20, max_retries=0) as client:
        app.state.speech_client = client
        yield


app = FastAPI(title="HR & IT Helpdesk", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    # Validation errors can otherwise echo the submitted text verbatim.
    return JSONResponse(
        status_code=422,
        content={"detail": f"Send a JSON text field with 1 to {MAX_TEXT} characters."},
    )


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class ChatResponse(BaseModel):
    answer: str
    guardrail_triggered: bool


class VoiceResponse(ChatResponse):
    transcript: str
    audio_base64: str | None


def provider_error(stage: str, error: Exception) -> HTTPException:
    # Provider exceptions may contain request text, tool payloads or credentials.
    logger.warning("%s failed (%s)", stage, type(error).__name__)
    if isinstance(error, RateLimitError):
        return HTTPException(429, "The speech or chat service is rate-limited. Try again shortly.")
    return HTTPException(503, f"{stage} is temporarily unavailable. Please try again.")


async def answer(agent: HelpdeskAgent, text: str) -> AgentResult:
    if not 1 <= len(normalize_input(text)) <= MAX_TEXT:
        raise HTTPException(422, f"Enter a question between 1 and {MAX_TEXT} characters.")
    try:
        return await agent.run_guarded_agent(text)
    except Exception as error:
        raise provider_error("The helpdesk", error) from None


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> AgentResult:
    return await answer(request.app.state.agent, body.text)


@app.post(
    "/api/voice",
    response_model=VoiceResponse,
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {
        "schema": {"type": "object", "required": ["audio"], "properties": {
            "audio": {"type": "string", "format": "binary"}
        }}
    }}}},
)
async def voice(request: Request) -> VoiceResponse:
    content_length = request.headers.get("content-length", "")
    if not content_length.isascii() or not content_length.isdecimal() or len(content_length) > 16:
        raise HTTPException(411, "A Content-Length is required for audio uploads.")
    if int(content_length) > MAX_VOICE_REQUEST_BYTES:
        raise HTTPException(413, "The recording exceeds the 8 MiB upload limit.")
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
        raise HTTPException(415, "Send the recording as a multipart audio file.")

    async with request.form(max_files=1, max_fields=0) as form:
        upload = form.get("audio")
        if not isinstance(upload, UploadFile):
            raise HTTPException(422, "Upload a recording in the audio field.")
        data = await upload.read(MAX_AUDIO_BYTES + 1)
        if len(data) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "The recording exceeds the 8 MiB upload limit.")
        if not data:
            raise HTTPException(422, "The uploaded recording is empty.")
        try:
            filename = audio_filename(upload.filename or "", data)
        except ValueError as error:
            raise HTTPException(415, str(error)) from None

    try:
        transcript = await transcribe(request.app.state.speech_client, filename, data)
    except APIStatusError as error:
        if error.status_code in {400, 415, 422}:
            raise HTTPException(422, "The recording could not be decoded. Please record it again.") from None
        raise provider_error("Speech transcription", error) from None
    except Exception as error:
        raise provider_error("Speech transcription", error) from None
    if not transcript:
        raise HTTPException(422, "No speech was detected. Please try again.")

    result = await answer(request.app.state.agent, transcript)
    displayed_transcript = redact_pii(transcript)
    try:
        audio = await synthesize(result["answer"])
    except Exception as error:
        logger.warning("Speech synthesis failed (%s)", type(error).__name__)
        audio = None
    return VoiceResponse(
        transcript=displayed_transcript,
        answer=result["answer"],
        audio_base64=audio,
        guardrail_triggered=result["guardrail_triggered"] or displayed_transcript != transcript,
    )
