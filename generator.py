"""Answer generation using the official Google GenAI SDK or offline mock mode."""

from __future__ import annotations

import hashlib
import os
import time

from google import genai
from google.genai import errors, types

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION_A = (
    "You are a concise AI assistant. Answer clearly and directly in 1 to 3 short sentences."
)
SYSTEM_INSTRUCTION_B = (
    "You are a detailed AI assistant. Provide a thorough, well-structured explanation "
    "with helpful context and examples."
)


def is_mock_mode() -> bool:
    """Return True when MOCK is enabled or no GEMINI_API_KEY is configured."""
    mock_flag = os.getenv("MOCK", "").strip().lower() in ("1", "true", "yes")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return mock_flag or not api_key


def get_gemini_model() -> str:
    """Read the Gemini model name from GEMINI_MODEL or fall back to the free-tier default."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    return model or DEFAULT_GEMINI_MODEL


def generate_mock_answers(prompt: str) -> tuple[str, str]:
    """Return deterministic offline answers (A: concise, B: detailed) for a prompt."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:6]
    clean_prompt = " ".join(prompt.strip().split())
    answer_a = f"[Mock A #{digest}] Concise answer for '{clean_prompt}': Focus on the core point directly."
    answer_b = (
        f"[Mock B #{digest}] Detailed answer for '{clean_prompt}':\n"
        f"1. Overview: Break down the key concepts behind '{clean_prompt}'.\n"
        f"2. Example: Apply the idea step by step to verify the outcome.\n"
        f"3. Summary: Combine clarity with supporting details."
    )
    return answer_a, answer_b


def _call_gemini_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    system_instruction: str,
    request_delay: float = 0.5,
    retry_delay: float = 2.0,
) -> str:
    """Call Gemini generate_content with a short delay and one retry on HTTP 429."""
    config = types.GenerateContentConfig(system_instruction=system_instruction)

    for attempt in range(2):
        if request_delay > 0:
            time.sleep(request_delay)
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response")
            return text
        except errors.APIError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(retry_delay)
                continue
            raise RuntimeError(f"Gemini API error (code {exc.code}): {exc}") from exc

    raise RuntimeError("Gemini API failed after retrying rate-limit error")


def generate_answer_pair(
    prompt: str,
    request_delay: float = 0.5,
    retry_delay: float = 2.0,
) -> tuple[str, str]:
    """Generate answer A (concise) and answer B (detailed) for a single prompt."""
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")

    if is_mock_mode():
        return generate_mock_answers(prompt)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = get_gemini_model()
    client = genai.Client(api_key=api_key)

    answer_a = _call_gemini_with_retry(
        client=client,
        model=model,
        prompt=prompt,
        system_instruction=SYSTEM_INSTRUCTION_A,
        request_delay=request_delay,
        retry_delay=retry_delay,
    )
    answer_b = _call_gemini_with_retry(
        client=client,
        model=model,
        prompt=prompt,
        system_instruction=SYSTEM_INSTRUCTION_B,
        request_delay=request_delay,
        retry_delay=retry_delay,
    )
    return answer_a, answer_b
