"""LLM client: LLM Gateway V3 primary, OpenAI direct fallback.

Set in project root `.env`:
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini          # optional
  LLM_GATEWAY_V3_URL=http://localhost:8101   # optional
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

import agent_log

_ROOT = Path(__file__).parent
load_dotenv(_ROOT / ".env")

_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def openai_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def _is_gateway_failure(exc: Exception) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (500, 502, 503, 504)
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "502",
            "504",
            "connection refused",
            "connect error",
            "timed out",
            "unavailable",
            "input exceeds 8000 tokens",
        )
    )


def _normalize_system(system: Any) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block.get("content", ""))))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(system)


def _build_openai_messages(
    *,
    prompt: str | None,
    messages: list | None,
    system: Any,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    sys_text = _normalize_system(system)
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    if messages:
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system" and out and out[0]["role"] == "system":
                out[0]["content"] = f"{out[0]['content']}\n\n{content}"
            else:
                out.append({"role": role, "content": str(content)})
    elif prompt is not None:
        out.append({"role": "user", "content": prompt})
    if not out:
        raise ValueError("OpenAI fallback requires prompt or messages")
    return out


def _parse_json_text(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                return None
    return None


def _openai_chat(
    *,
    prompt: str | None = None,
    messages: list | None = None,
    system: Any = None,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    response_format: Any = None,
    timeout: float = 120,
) -> dict:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set in project root .env — cannot use OpenAI fallback"
        )

    chosen_model = model or os.getenv("OPENAI_MODEL", _DEFAULT_OPENAI_MODEL)
    oai_messages = _build_openai_messages(prompt=prompt, messages=messages, system=system)

    body: dict[str, Any] = {
        "model": chosen_model,
        "messages": oai_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        body["response_format"] = response_format

    with httpx.Client(timeout=timeout) as client:
        r = client.post(
            _OPENAI_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        r.raise_for_status()
        data = r.json()

    text = data["choices"][0]["message"]["content"] or ""
    parsed = None
    if response_format and response_format.get("type") == "json_object":
        parsed = _parse_json_text(text)

    return {
        "text": text,
        "parsed": parsed,
        "provider": "openai-fallback",
        "model": chosen_model,
        "router_decision": {"tier": "OPENAI_FALLBACK"},
    }


class LLM:
    """Gateway-first LLM; falls back to OpenAI when the gateway fails."""

    def __init__(self, base_url: str | None = None, timeout: float = 600):
        from llm_gateway.llm_gatewayV3.client import LLM as GatewayLLM

        self._gateway = GatewayLLM(
            base_url=base_url or os.getenv("LLM_GATEWAY_V3_URL", "http://localhost:8101"),
            timeout=timeout,
        )
        self.timeout = timeout

    def gateway_chat(
        self,
        prompt: str | None = None,
        *,
        messages: Optional[list] = None,
        system: Any = None,
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        tools: Optional[list] = None,
        tool_choice: Any = None,
        cache_system: Optional[bool] = None,
        reasoning: Optional[str] = None,
        response_format: Any = None,
        auto_route: Optional[str] = None,
    ) -> dict:
        """Call LLM Gateway only — no OpenAI fallback."""
        kwargs = {
            "prompt": prompt,
            "messages": messages,
            "system": system,
            "provider": provider,
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "tools": tools,
            "tool_choice": tool_choice,
            "cache_system": cache_system,
            "reasoning": reasoning,
            "response_format": response_format,
            "auto_route": auto_route,
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self._gateway.chat(**kwargs)

    def openai_chat(
        self,
        prompt: str | None = None,
        *,
        messages: Optional[list] = None,
        system: Any = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        response_format: Any = None,
    ) -> dict:
        """Direct OpenAI call — used as explicit fallback after gateway retries."""
        if not openai_configured():
            raise RuntimeError(
                "OPENAI_API_KEY is not set in project root .env — cannot use OpenAI fallback"
            )
        agent_log.bump("llm.openai_fallback")
        return _openai_chat(
            prompt=prompt,
            messages=messages,
            system=system,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
            timeout=min(self.timeout, 120),
        )

    def chat(
        self,
        prompt: str | None = None,
        *,
        messages: Optional[list] = None,
        system: Any = None,
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        tools: Optional[list] = None,
        tool_choice: Any = None,
        cache_system: Optional[bool] = None,
        reasoning: Optional[str] = None,
        response_format: Any = None,
        auto_route: Optional[str] = None,
    ) -> dict:
        kwargs = {
            "prompt": prompt,
            "messages": messages,
            "system": system,
            "provider": provider,
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "tools": tools,
            "tool_choice": tool_choice,
            "cache_system": cache_system,
            "reasoning": reasoning,
            "response_format": response_format,
            "auto_route": auto_route,
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        try:
            return self._gateway.chat(**kwargs)
        except Exception as exc:
            if not openai_configured() or not _is_gateway_failure(exc):
                raise
            agent_log.warn(
                "llm",
                "gateway failed — using OpenAI fallback",
                reason=f"{type(exc).__name__}: {exc}"[:200],
            )
            return self.openai_chat(
                prompt=prompt,
                messages=messages,
                system=system,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                response_format=response_format,
            )
