#!/usr/bin/env python3
"""SenseNova 6.8 client for the ReplicateAnyScene VLM pipeline."""
from __future__ import annotations

import base64
from email.utils import parsedate_to_datetime
import random
import io
import json
import logging
import mimetypes
import os
import re
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)
DEFAULT_BASE_URL = "https://token.sensenova.cn/v1"
DEFAULT_MODEL = "sensenova-6.8-flash"
_OPENCODE_CONFIG = os.path.expanduser("~/.config/opencode/opencode.jsonc")
_DEFAULT_CLIENT = None


class SenseNovaAPIError(RuntimeError):
    """A SenseNova request failed; callers must stop rather than switch models."""


def validate_model(model: Optional[str] = None) -> str:
    model = model or DEFAULT_MODEL
    if model != DEFAULT_MODEL:
        raise ValueError(
            f"Local/alternate VLMs are disabled; expected model {DEFAULT_MODEL!r}, got {model!r}"
        )
    return model


def _load_opencode_key() -> Optional[str]:
    if not os.path.isfile(_OPENCODE_CONFIG):
        return None
    try:
        txt = open(_OPENCODE_CONFIG, encoding="utf-8").read()
        txt = re.sub(r"^\s*//.*$", "", txt, flags=re.M)
        cfg = json.loads(txt)
        value = cfg.get("provider", {}).get("sensenova", {}).get("options", {}).get("apiKey")
        return value.strip() if isinstance(value, str) and value.strip() else None
    except Exception as e:
        logger.warning("Could not parse the configured SenseNova credential (%s)", type(e).__name__)
        return None


def _resolve_api_key(explicit: Optional[str]) -> str:
    value = explicit or os.environ.get("SENSENOVA_API_KEY", "").strip() or _load_opencode_key()
    if not value:
        raise RuntimeError(
            "No SenseNova credential found; set SENSENOVA_API_KEY or configure "
            "provider.sensenova.options.apiKey in ~/.config/opencode/opencode.jsonc"
        )
    return value.strip()


def _image_to_data_url(source) -> str:
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as f:
            raw = f.read()
    elif isinstance(source, bytes):
        mime, raw = "image/png", source
    elif hasattr(source, "save"):
        stream = io.BytesIO()
        source.save(stream, format="PNG")
        mime, raw = "image/png", stream.getvalue()
    else:
        raise TypeError(f"Unsupported image source: {type(source).__name__}")
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _format_response(raw: str) -> str:
    """Keep the legacy Stage 6.1 physical-property output format without Qwen imports."""
    category = re.search(r"[Cc]ategory:\s*(\w+)", raw)
    description = re.search(r"[Dd]escription:\s*(.+)", raw)
    height = re.search(r"[Hh]eight:\s*([\d.]+)\s*-\s*([\d.]+)\s*m", raw)
    weight = re.search(r"[Ww]eight:\s*([\d.]+)\s*-\s*([\d.]+)\s*kg", raw)
    mu1 = re.search(r"[Ss]tatic.*?[Cc]oefficient:\s*([\d.]+)", raw)
    mu2 = re.search(r"[Dd]ynamic.*?[Cc]oefficient:\s*([\d.]+)", raw)
    return (
        f"Category: {category.group(1).lower() if category else 'unknown'}\n"
        f"Description: {description.group(1).strip() if description else 'unknown'}\n"
        "Pose: upright\n"
        f"Height: {height.group(1) if height else '0.1'}-{height.group(2) if height else '0.2'} m\n"
        f"Weight: {weight.group(1) if weight else '0.1'}-{weight.group(2) if weight else '0.3'} kg\n"
        f"Static friction coefficient: {mu1.group(1) if mu1 else '0.6'}\n"
        f"Dynamic friction coefficient: {mu2.group(1) if mu2 else '0.5'}"
    )


class SenseNovaClient:
    """OpenAI-compatible SenseNova API client; alternate/local VLM IDs are rejected."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None,
                 base_url: str = DEFAULT_BASE_URL, max_retries: int = 4,
                 timeout: float = 90.0):
        self.model = validate_model(model)
        self.base_url = base_url.rstrip("/")
        self.api_key = _resolve_api_key(api_key)
        self.max_retries = max_retries
        self._next_request = 0.0
        self._interval = 0.0
        self.timeout = timeout
        self.last_response_metadata = {"model": self.model}
        logger.info("SenseNova VLM ready: model=%s endpoint=%s", self.model, self.base_url)

    def _post(self, payload: dict) -> dict:
        last = None
        throttles = 0
        for attempt in range(self.max_retries):
            delay = self._next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            started = time.perf_counter()
            try:
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json=payload, timeout=self.timeout,
                )
                elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
                self.last_response_metadata = {
                    "model": self.model, "http_status": r.status_code,
                    "attempts": attempt + 1, "rate_limit_hits": throttles,
                    "answer_only": payload.get("thinking", {}).get("type") == "disabled",
                    "client_latency_ms": elapsed_ms,
                    "server_elapsed_ms": round(r.elapsed.total_seconds() * 1000, 1) if r.elapsed else None,
                }
                if r.status_code == 200:
                    try:
                        result = r.json()
                        if self._interval:
                            self._next_request = time.monotonic() + self._interval
                            self._interval *= 0.85
                        return result
                    except Exception as e:
                        raise SenseNovaAPIError("SenseNova returned invalid JSON") from e
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    wait = min(2 ** attempt * 2, 30)
                    if r.status_code == 429:
                        throttles += 1
                        self.last_response_metadata["rate_limit_hits"] = throttles
                        # Pace subsequent frames as well as the failed request.
                        self._interval = min(60.0, max(5.0, self._interval * 2))
                        retry = r.headers.get("Retry-After", "").strip()
                        try:
                            seconds = float(retry) if retry.isdigit() else parsedate_to_datetime(retry).timestamp() - time.time()
                        except (TypeError, ValueError, OverflowError):
                            seconds = 61 if "tpm exhausted" in r.text.lower() else wait
                        wait = round(max(wait, seconds) + random.uniform(0, 2), 2)
                        self.last_response_metadata["retry_after_s"] = wait
                        self._next_request = time.monotonic() + wait
                        if wait > 180:
                            raise SenseNovaAPIError(f"HTTP 429: retry after {wait}s exceeds retry window")
                    if attempt + 1 < self.max_retries:
                        logger.warning("SenseNova HTTP %s; retrying in %ss (%s/%s)", r.status_code, wait, attempt + 1, self.max_retries)
                        time.sleep(wait)
                    continue
                raise SenseNovaAPIError(f"SenseNova request failed HTTP {r.status_code}: {r.text[:300]}")
            except SenseNovaAPIError:
                raise
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
                if attempt + 1 < self.max_retries:
                    wait = min(2 ** attempt * 2, 30)
                    logger.warning("SenseNova network error %s; retrying in %ss", type(e).__name__, wait)
                    time.sleep(wait)
        raise SenseNovaAPIError(f"SenseNova retries exhausted: {last}")

    @staticmethod
    def _extract_text(data: dict) -> str:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return ""
        if not isinstance(msg, dict):
            return str(msg)
        for field in ("content", "reasoning_content", "reasoning", "text"):
            value = msg.get(field)
            if isinstance(value, list):
                value = "".join(seg.get("text", "") for seg in value if isinstance(seg, dict))
            if value and str(value).strip():
                return str(value)
        return ""

    def query_raw(self, text_prompt: str, image_paths=None, system_role: Optional[str] = None,
                  params: Optional[dict] = None, images=None) -> str:
        """Return raw model text for existing JSON/text schemas; never changes backends."""
        self.last_response_metadata = {"model": self.model}
        sources = list(image_paths or []) + list(images or [])
        if not sources:
            raise ValueError("SenseNova query requires at least one image")
        content = [{"type": "text", "text": text_prompt}]
        for source in sources:
            content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(source)}})
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": content})
        options = params or {}
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": int(options.get("max_new_tokens", options.get("max_tokens", 4096)))}
        if "temperature" in options:
            payload["temperature"] = float(options["temperature"])
        if options.get("answer_only", True):
            payload["thinking"] = {"type": "disabled"}
        data = self._post(payload)
        self.last_response_metadata.update({"response_model": data.get("model"), "usage": data.get("usage")})
        if options.get("answer_only", True):
            choice = (data.get("choices") or [{}])[0]
            self.last_response_metadata["finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") == "length":
                raise SenseNovaAPIError("SenseNova truncated final answer")
            msg = choice.get("message") or {}
            raw = self._extract_text({"choices": [{"message": {"content": msg.get("content")}}]})
        else:
            raw = self._extract_text(data)
        if not raw.strip():
            raise SenseNovaAPIError("SenseNova returned an empty completion")
        return raw.strip()

    def query(self, text_prompt: str, image_paths: Optional[list] = None,
              system_role: Optional[str] = None, params: Optional[dict] = None) -> str:
        """Legacy property-query interface, formatted like QwenClient.query()."""
        return _format_response(self.query_raw(text_prompt, image_paths=image_paths,
                                               system_role=system_role, params=params))


def get_sensenova_client(model: str = DEFAULT_MODEL, **kwargs) -> SenseNovaClient:
    global _DEFAULT_CLIENT
    model = validate_model(model)
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = SenseNovaClient(model=model, **kwargs)
    elif kwargs and any(getattr(_DEFAULT_CLIENT, k, None) != v for k, v in kwargs.items()):
        raise ValueError("The process-wide SenseNova client is already configured")
    return _DEFAULT_CLIENT


if __name__ == "__main__":
    import argparse
    from glob import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--prompt", default="Describe this object briefly.")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    imgs = []
    for pat in a.images:
        imgs.extend(sorted(glob(pat)) or [pat])
    print(SenseNovaClient(model=a.model).query(a.prompt, imgs))
