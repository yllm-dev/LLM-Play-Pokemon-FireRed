from __future__ import annotations

from dataclasses import dataclass

import httpx
from openai import AsyncOpenAI


async def _strip_authorization_header(request: httpx.Request) -> None:
    """Ensure local zero-auth inference servers never receive an empty or placeholder Authorization header."""
    request.headers.pop("Authorization", None)
    request.headers.pop("authorization", None)


@dataclass(slots=True)
class ManagedOpenAIClient:
    """Wrapper pairing an `AsyncOpenAI` instance with its underlying `httpx.AsyncClient`."""

    client: AsyncOpenAI
    http_client: httpx.AsyncClient
    auth_stripped: bool

    async def aclose(self) -> None:
        await self.client.close()
        await self.http_client.aclose()


def create_openai_client(
    base_url: str,
    api_key: str | None,
    timeout: float = 45.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ManagedOpenAIClient:
    """Create an `AsyncOpenAI` client that seamlessly supports empty/unset API keys for local servers.

    When `api_key` is `None` or blank:
    - Passes placeholder `api_key="none"` so the OpenAI SDK never raises on initialization.
    - Installs an `httpx.AsyncClient` request hook that strips any `Authorization` header
      before the HTTP request leaves the client.
    """
    cleaned_key = (api_key or "").strip()
    is_empty_key = len(cleaned_key) == 0

    event_hooks = {"request": [_strip_authorization_header]} if is_empty_key else {}
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout),
        event_hooks=event_hooks,
        transport=transport,
    )
    client = AsyncOpenAI(
        base_url=base_url.rstrip("/"),
        api_key=cleaned_key if not is_empty_key else "none",
        http_client=http_client,
        max_retries=2,
    )
    return ManagedOpenAIClient(
        client=client,
        http_client=http_client,
        auth_stripped=is_empty_key,
    )
