"""
Shared Groq LLM settings and call helper for AlphaSignal
---------------------------------------------------------
Single place for the model name, reasoning settings, JSON mode, and the
JSON parsing fallback, so every agent calls the LLM the same way.

Environment variables:
    GROQ_API_KEY            required for any LLM call
    GROQ_MODEL              default "openai/gpt-oss-20b"
    GROQ_REASONING_EFFORT   default "low" (only sent to reasoning models)

Reasoning models (gpt-oss, qwen3) spend part of the completion budget on
hidden reasoning tokens, so call sites pass generous token limits and this
helper warns whenever a response is cut off by the limit.

groq is imported lazily inside get_client() so modules importing this file
(and their unit tests) do not need groq installed.
"""

import json
import os
import re

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"
GROQ_MODEL = os.getenv("GROQ_MODEL") or DEFAULT_MODEL
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT") or "low"

# Human-readable label for report and PDF footers, e.g. "Groq openai/gpt-oss-20b"
MODEL_LABEL = f"Groq {GROQ_MODEL}"


def is_reasoning_model(model: str = GROQ_MODEL) -> bool:
    """gpt-oss and qwen3 accept reasoning_effort; other Groq models reject it."""
    return "gpt-oss" in model or "qwen3" in model


def get_client():
    """Initialize the Groq client using the API key from .env."""
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found in .env file.\n"
            "Get a free key at console.groq.com"
        )
    return Groq(api_key=api_key)


def chat(
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    label: str = "LLM",
) -> str:
    """
    Run one chat completion and return the message content.

    json_mode=True requests Groq JSON mode (response_format=json_object).
    Groq rejects JSON-mode generations that are not valid JSON with a 400
    `json_validate_failed`; in that case we retry once without JSON mode and
    let the caller parse the text with parse_llm_json().
    """
    from groq import BadRequestError

    client = get_client()
    kwargs = dict(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    if is_reasoning_model():
        kwargs["reasoning_effort"] = REASONING_EFFORT

    if json_mode:
        try:
            response = client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
        except BadRequestError as e:
            if "json_validate_failed" not in str(e):
                raise
            print(f"  [{label}] JSON mode validation failed; retrying without JSON mode")
            response = client.chat.completions.create(**kwargs)
    else:
        response = client.chat.completions.create(**kwargs)

    choice = response.choices[0]
    if choice.finish_reason == "length":
        print(f"  [{label}] WARNING: response hit max_tokens={max_tokens} and may be truncated")
    return (choice.message.content or "").strip()


def parse_llm_json(raw_response: str) -> dict:
    """
    Parse JSON from LLM response robustly.

    LLMs sometimes wrap JSON in markdown code blocks even
    when told not to. This function handles both cases:
        - Raw JSON: { "company": "Apple"... }
        - Wrapped:  ```json\n{ "company": "Apple"... }\n```
    """
    # Strip markdown code fences if present
    text = raw_response.strip()
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*',     '', text)
    text = re.sub(r'\s*```$',     '', text)
    text = text.strip()

    # Find JSON boundaries in case there's surrounding text
    start = text.find('{')
    end   = text.rfind('}') + 1

    if start == -1 or end == 0:
        raise ValueError("No JSON object found in LLM response")

    json_str = text[start:end]
    return json.loads(json_str)
