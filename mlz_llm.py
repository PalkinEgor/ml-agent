"""LLM access through the openai SDK (platform env: OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL).

Two kinds of replies:
  * code  — the first fenced ```python block;
  * JSON  — always validated by a pydantic model, with one retry that shows the model its mistake.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)
MAX_FAILURES_IN_ROW = 4  # then the LLM is treated as down for the rest of the run


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None,
        timeout_sec: float,
        max_tokens: int,
        max_calls: int,
        temperature: float,
        log_dir: Path,
        reasoning_effort: str = "",
        http_client=None,  # tests inject a mock transport
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key, base_url=base_url or None, timeout=timeout_sec, max_retries=2, http_client=http_client
        )
        self.model = model
        self.max_tokens = max_tokens
        self.max_calls = max_calls
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.deadline: float | None = None
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.failures_in_row = 0
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, settings, log_dir: Path) -> "LLM | None":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        model = os.environ.get("OPENAI_MODEL", "").strip()  # if missing, probe() asks the server
        if not key:
            log.warning("OPENAI_API_KEY not set: running without the LLM")
            return None
        return cls(
            api_key=key,
            model=model,
            base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or None,
            timeout_sec=settings.MLZ_LLM_TIMEOUT_SEC,
            max_tokens=settings.MLZ_LLM_MAX_TOKENS,
            max_calls=settings.MLZ_LLM_MAX_CALLS,
            temperature=settings.MLZ_LLM_TEMPERATURE,
            log_dir=log_dir,
            reasoning_effort=settings.MLZ_LLM_REASONING_EFFORT,
        )

    # ------------------------------------------------------------ raw call

    def chat(self, prompt: str, *, agent: str, temperature: float | None = None, timeout_sec: float | None = None) -> str:
        if self.failures_in_row >= MAX_FAILURES_IN_ROW:
            raise LLMError(f"{agent}: LLM switched off after {self.failures_in_row} failed calls in a row")
        try:
            content = self._chat(prompt, agent=agent, temperature=temperature, timeout_sec=timeout_sec)
        except LLMError:
            self.failures_in_row += 1
            raise
        self.failures_in_row = 0
        return content

    def _chat(self, prompt: str, *, agent: str, temperature: float | None, timeout_sec: float | None) -> str:
        with self._lock:
            if self.calls >= self.max_calls:
                raise LLMError(f"LLM call budget exhausted ({self.max_calls})")
            self.calls += 1
            call_id = self.calls
        timeout = timeout_sec or self.client.timeout
        if self.deadline is not None:
            left = self.deadline - time.monotonic()
            if left < 20:
                raise LLMError("no time left for an LLM call")
            timeout = min(timeout, left)
        started = time.monotonic()
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "timeout": timeout,
        }
        response = self._create(request, agent)
        if response and response.choices and response.choices[0].message and not (response.choices[0].message.content or "").strip():
            if response.choices[0].finish_reason == "length":
                # Thinking used up max_tokens: ask again with thinking switched off.
                log.warning("%s: reasoning hit max_tokens; retrying without thinking", agent)
                request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning": {"enabled": False}}
                request.pop("reasoning_effort", None)
                response = self._create(request, agent)
        if not response or not response.choices or response.choices[0].message is None:
            raise LLMError(f"{agent}: response without choices")
        content = strip_thinking(response.choices[0].message.content or "")
        usage = response.usage
        if usage:
            self.prompt_tokens += usage.prompt_tokens or 0
            self.completion_tokens += usage.completion_tokens or 0
        elapsed = time.monotonic() - started
        log.info(
            "LLM #%d %s: %.0fs, prompt %s tok, reply %s tok, finish=%s",
            call_id,
            agent,
            elapsed,
            getattr(usage, "prompt_tokens", "?"),
            getattr(usage, "completion_tokens", "?"),
            response.choices[0].finish_reason,
        )
        (self.log_dir / f"{call_id:03d}_{agent}.txt").write_text(
            f"=== PROMPT ===\n{prompt}\n\n=== REPLY ===\n{content}\n", encoding="utf-8"
        )
        if not content.strip():
            raise LLMError(f"{agent}: empty reply (finish_reason={response.choices[0].finish_reason})")
        return content

    def _create(self, request: dict, agent: str):
        """One API call; adapts to what the server rejects (each fix is kept for later calls)."""
        from openai import APIStatusError

        for _ in range(4):
            request["max_tokens"] = self.max_tokens
            if self.reasoning_effort and "extra_body" not in request:
                request["reasoning_effort"] = self.reasoning_effort
            else:
                request.pop("reasoning_effort", None)
            try:
                return self.client.chat.completions.create(**request)
            except APIStatusError as exc:
                if not self._adapt(exc, request, agent):
                    raise LLMError(f"{agent}: request failed: HTTP {exc.status_code}: {str(exc)[:300]}") from exc
            except Exception as exc:  # noqa: BLE001 - timeouts, connection errors, ...
                raise LLMError(f"{agent}: request failed: {type(exc).__name__}: {str(exc)[:300]}") from exc
        raise LLMError(f"{agent}: request still rejected after adapting the parameters")

    def _adapt(self, exc, request: dict, agent: str) -> bool:
        """Change one setting the server may not accept; False when there is nothing left to try."""
        if exc.status_code not in (400, 413, 422):
            return False
        text = str(exc).lower()
        if any(w in text for w in ("max_tokens", "max_completion_tokens", "context", "too long", "maximum")) and self.max_tokens > 2048:
            self.max_tokens = max(2048, self.max_tokens // 2)
            log.warning("%s: server rejected the length limit; max_tokens -> %d", agent, self.max_tokens)
            return True
        if self.reasoning_effort or "extra_body" in request:
            log.warning("%s: server rejected the reasoning parameters; sending plain requests", agent)
            self.reasoning_effort = ""
            request.pop("extra_body", None)
            return True
        if self.max_tokens > 2048:
            self.max_tokens = max(2048, self.max_tokens // 2)
            log.warning("%s: request rejected (%s); trying max_tokens=%d", agent, exc.status_code, self.max_tokens)
            return True
        return False

    def probe(self) -> str | None:
        """A tiny request before the agents start. Tries the base URL with "/v1" and asks the server
        for a model when the configured one is missing or unknown. None when the LLM works, else why not."""
        base = str(self.client.base_url).rstrip("/")
        bases = [base] + ([base + "/v1"] if not base.endswith("/v1") else [])
        problem = None
        for candidate in bases:
            if candidate != base:
                self.client = self.client.with_options(base_url=candidate)
            for _ in range(2):  # second round after picking a model from /models
                if not self.model and not self._pick_model():
                    problem = "no model name and the server lists none"
                    break
                try:
                    self.failures_in_row = 0
                    self.chat("Reply with the single word OK.", agent="probe", timeout_sec=90)
                    self.failures_in_row = 0
                    log.info("LLM probe ok: base_url=%s model=%s max_tokens=%d reasoning=%r",
                             self.client.base_url, self.model, self.max_tokens, self.reasoning_effort)
                    return None
                except LLMError as exc:
                    problem = str(exc)
                    if "model" in problem.lower() and ("404" in problem or "not found" in problem.lower()) and self._pick_model():
                        continue
                    break
        self.failures_in_row = MAX_FAILURES_IN_ROW  # do not keep calling a dead endpoint
        return problem

    def _pick_model(self) -> bool:
        try:
            ids = [m.id for m in self.client.models.list().data]
        except Exception as exc:  # noqa: BLE001
            log.warning("cannot list models: %s", exc)
            return False
        if not ids or self.model in ids:
            return False
        self.model = next((m for m in ids if "qwen" in m.lower()), ids[0])
        log.warning("using model %r from the server's model list", self.model)
        return True

    # ------------------------------------------------------------ typed replies

    def ask_code(self, prompt: str, *, agent: str) -> str:
        log.info(
            "LLM %s request: model=%s temperature=%s max_tokens=%d reasoning=%r\n"
            "=== PROMPT ===\n%s\n=== END PROMPT ===",
            agent,
            self.model,
            self.temperature,
            self.max_tokens,
            self.reasoning_effort or "off",
            prompt,
        )
        code = extract_code(self.chat(prompt, agent=agent))
        log.info("LLM %s generated code:\n=== CODE ===\n%s=== END CODE ===", agent, code if code.endswith("\n") else code + "\n")
        return code

    def ask_json(self, prompt: str, schema: type[ModelT], *, agent: str) -> ModelT:
        instruction = (
            f"{prompt}\n\nReply with ONE JSON object only, matching this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )
        log.info(
            "LLM %s request: model=%s temperature=0.0 max_tokens=%d reasoning=%r\n"
            "=== PROMPT ===\n%s\n=== END PROMPT ===",
            agent,
            self.model,
            self.max_tokens,
            self.reasoning_effort or "off",
            instruction,
        )
        reply = self.chat(instruction, agent=agent, temperature=0.0)
        try:
            parsed = parse_json(reply, schema)
        except (ValueError, ValidationError) as exc:
            log.warning("%s: invalid JSON reply (%s); retrying once", agent, short_error(exc))
            retry = (
                f"{instruction}\n\nYour previous reply was rejected:\n{short_error(exc)}\n"
                "Reply again with ONE valid JSON object and nothing else."
            )
            reply = self.chat(retry, agent=f"{agent}_retry", temperature=0.0)
            try:
                parsed = parse_json(reply, schema)
            except (ValueError, ValidationError) as exc2:
                raise LLMError(f"{agent}: invalid JSON twice: {short_error(exc2)}") from exc2
        log.info(
            "LLM %s result:\n=== RESULT ===\n%s\n=== END RESULT ===",
            agent,
            json.dumps(parsed.model_dump(), ensure_ascii=False, indent=2),
        )
        return parsed

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_code(text: str, language: str = "python") -> str:
    blocks = re.findall(rf"```(?:{language}|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    if "import " in text:  # bare code without a fence
        return text.strip() + "\n"
    raise LLMError("reply contains no code block")


def parse_json(text: str, schema: type[ModelT]) -> ModelT:
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    body = fence.group(1) if fence else text
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return schema.model_validate(json.loads(body[start : end + 1]))


def short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in exc.errors())
    return str(exc)
