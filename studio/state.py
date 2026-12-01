from __future__ import annotations

import asyncio
from typing import Any

from fastapi import WebSocket


class StudioStateStore:
    """Thread/async-safe latest-state cache and WebSocket broadcast fan-out hub."""

    def __init__(self) -> None:
        self._latest: dict[str, Any] = {}
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    @property
    def latest(self) -> dict[str, Any]:
        return self._latest

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)
            snapshot = self._latest
        if snapshot:
            try:
                await ws.send_json(snapshot)
            except Exception:
                await self.unregister(ws)

    async def unregister(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def publish(self, payload: dict[str, Any]) -> None:
        self._latest = payload
        async with self._lock:
            targets = list(self._clients)
        if not targets:
            return

        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self._clients)
