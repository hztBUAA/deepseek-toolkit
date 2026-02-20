"""
DeepSeek API Client — Robust client with retry, streaming, and caching.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Optional, Union

try:
    import httpx
except ImportError:
    httpx = None

try:
    import openai
except ImportError:
    openai = None


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    backoff_factor: float = 2.0
    retry_on_status: tuple = (429, 500, 502, 503, 504)


class DeepSeekClient:
    """
    A robust client for the DeepSeek API with retry logic, streaming support,
    and optional response caching.

    Supports both the OpenAI-compatible endpoint and direct HTTP calls.

    Args:
        api_key: DeepSeek API key (or reads from DEEPSEEK_API_KEY env).
        base_url: API base URL.
        model: Default model to use for requests.
        temperature: Default sampling temperature.
        max_tokens: Default maximum generation tokens.
        cache_dir: Optional directory to enable response caching.
        retry: Retry configuration.
        timeout: Request timeout in seconds.

    Example::

        client = DeepSeekClient(api_key="sk-...")

        # Simple string in, string out
        answer = client.chat("Hello, how are you?")

        # Streaming
        for chunk in client.chat("Write a poem", stream=True):
            print(chunk, end="")

        # Full message list
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Explain LoRA"},
        ]
        answer = client.chat(messages)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        cache_dir: Optional[str] = None,
        retry: Optional[RetryConfig] = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retry = retry or RetryConfig()
        self.timeout = timeout

        self.cache_dir: Optional[Path] = None
        if cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Try to use the openai library first, fall back to httpx
        self._use_openai = openai is not None
        if self._use_openai:
            self._openai_client = openai.OpenAI(
                api_key=self.api_key,
                base_url=f"{self.base_url}/v1" if "/v1" not in self.base_url else self.base_url,
                timeout=self.timeout,
                max_retries=self.retry.max_retries,
            )
        elif httpx is not None:
            self._http_client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        else:
            raise ImportError(
                "Either 'openai' or 'httpx' package is required. "
                "Install with: pip install openai  OR  pip install httpx"
            )

    def chat(
        self,
        messages: Union[str, list[dict[str, str]]],
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Send a chat completion request.

        Args:
            messages: A string (converted to a single user message) or a list
                      of message dicts.
            stream: If True, returns a generator yielding text chunks.
            model: Override the default model.
            temperature: Override the default temperature.
            max_tokens: Override the default max_tokens.
            **kwargs: Additional parameters passed to the API.

        Returns:
            The assistant's response as a string, or a generator of string
            chunks if streaming.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        model = model or self.model
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        # Check cache (only for non-streaming requests)
        if not stream and self.cache_dir:
            cache_key = self._cache_key(messages, model, temperature, max_tokens)
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

        if stream:
            return self._chat_stream(messages, model, temperature, max_tokens, **kwargs)
        else:
            response = self._chat_sync(messages, model, temperature, max_tokens, **kwargs)
            if self.cache_dir:
                self._set_cached(cache_key, response)
            return response

    def _chat_sync(self, messages, model, temperature, max_tokens, **kwargs) -> str:
        """Synchronous chat completion with retry."""
        if self._use_openai:
            return self._chat_openai_sync(messages, model, temperature, max_tokens, **kwargs)
        else:
            return self._chat_http_sync(messages, model, temperature, max_tokens, **kwargs)

    def _chat_stream(self, messages, model, temperature, max_tokens, **kwargs):
        """Streaming chat completion."""
        if self._use_openai:
            yield from self._chat_openai_stream(messages, model, temperature, max_tokens, **kwargs)
        else:
            yield from self._chat_http_stream(messages, model, temperature, max_tokens, **kwargs)

    # --- OpenAI SDK backend ---

    def _chat_openai_sync(self, messages, model, temperature, max_tokens, **kwargs) -> str:
        response = self._openai_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    def _chat_openai_stream(self, messages, model, temperature, max_tokens, **kwargs):
        stream = self._openai_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # --- HTTPX backend ---

    def _chat_http_sync(self, messages, model, temperature, max_tokens, **kwargs) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            **kwargs,
        }

        last_error = None
        delay = self.retry.initial_delay

        for attempt in range(self.retry.max_retries + 1):
            try:
                response = self._http_client.post(
                    "/v1/chat/completions",
                    json=payload,
                )
                if response.status_code == 200:
                    data = response.json()
                    return data["choices"][0]["message"]["content"]
                elif response.status_code in self.retry.retry_on_status:
                    last_error = f"HTTP {response.status_code}: {response.text}"
                else:
                    response.raise_for_status()
            except Exception as e:
                last_error = str(e)

            if attempt < self.retry.max_retries:
                time.sleep(delay)
                delay = min(delay * self.retry.backoff_factor, self.retry.max_delay)

        raise RuntimeError(f"Request failed after {self.retry.max_retries + 1} attempts: {last_error}")

    def _chat_http_stream(self, messages, model, temperature, max_tokens, **kwargs):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            **kwargs,
        }

        with self._http_client.stream("POST", "/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        content = data["choices"][0].get("delta", {}).get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue

    # --- Caching ---

    def _cache_key(self, messages, model, temperature, max_tokens) -> str:
        key_data = json.dumps({
            "messages": messages,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }, sort_keys=True)
        return hashlib.sha256(key_data.encode()).hexdigest()

    def _get_cached(self, cache_key: str) -> Optional[str]:
        if self.cache_dir is None:
            return None
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text())
            return data.get("response")
        return None

    def _set_cached(self, cache_key: str, response: str):
        if self.cache_dir is None:
            return
        cache_file = self.cache_dir / f"{cache_key}.json"
        cache_file.write_text(json.dumps({
            "response": response,
            "timestamp": time.time(),
        }))

    # --- Utility ---

    def list_models(self) -> list[dict]:
        """List available models from the API."""
        if self._use_openai:
            models = self._openai_client.models.list()
            return [{"id": m.id, "owned_by": m.owned_by} for m in models.data]
        else:
            response = self._http_client.get("/v1/models")
            response.raise_for_status()
            return response.json().get("data", [])

    def count_tokens(self, text: str) -> int:
        """Rough token count estimation (whitespace-based, ~1.3 tokens per word)."""
        words = len(text.split())
        return int(words * 1.3)

    def __repr__(self):
        return (
            f"DeepSeekClient(base_url={self.base_url!r}, model={self.model!r}, "
            f"cache={'enabled' if self.cache_dir else 'disabled'})"
        )
