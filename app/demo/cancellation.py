"""Cooperative cancellation for requests initiated by the localhost demo."""

from __future__ import annotations

import asyncio
import select
import socket
import time
from collections.abc import Iterator
from concurrent.futures import Future, wait
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event

import httpx

from src.adapters.http_server import PipelineResult, PredictionWait

CANCEL_ON_DISCONNECT_HEADER = "X-PC-TAARAG-Cancel-On-Disconnect"
_POLL_SECONDS = 0.05
_cancelled: ContextVar[Event | None] = ContextVar("demo_request_cancelled", default=None)


def _client_disconnected(connection: socket.socket) -> bool:
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable) and not connection.recv(1, socket.MSG_PEEK)
    except OSError:
        return True


@contextmanager
def cancel_on_disconnect(connection: socket.socket) -> Iterator[PredictionWait]:
    """Tie the prediction worker's cancellation signal to this browser connection."""
    cancelled = Event()
    token = _cancelled.set(cancelled)

    def wait_for_prediction(future: Future[PipelineResult], timeout_s: float) -> PipelineResult:
        deadline = time.monotonic() + timeout_s
        while not future.done():
            if _client_disconnected(connection):
                cancelled.set()
                future.cancel()
                raise asyncio.CancelledError
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                cancelled.set()
                raise TimeoutError
            wait((future,), timeout=min(remaining, _POLL_SECONDS))
        return future.result()

    try:
        yield wait_for_prediction
    finally:
        _cancelled.reset(token)


async def _read_upstream(request: httpx.Request) -> httpx.Response:
    async with httpx.AsyncHTTPTransport(trust_env=False) as upstream:
        response = await upstream.handle_async_request(request)
        try:
            # Preserve wire bytes so the outer sync client handles Content-Encoding once.
            raw = b"".join([chunk async for chunk in response.aiter_raw()])
        finally:
            await response.aclose()
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=httpx.ByteStream(raw),
            extensions=response.extensions,
        )


async def _send_cancellable(request: httpx.Request, cancelled: Event) -> httpx.Response:
    task = asyncio.create_task(_read_upstream(request))
    try:
        while not cancelled.is_set():
            done, _ = await asyncio.wait((task,), timeout=_POLL_SECONDS)
            if done and not cancelled.is_set():
                return task.result()
        raise asyncio.CancelledError
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class CancellableDemoTransport(httpx.BaseTransport):
    """Close the upstream model socket when a browser cancels its own prediction."""

    def __init__(self) -> None:
        self._sync = httpx.HTTPTransport(
            trust_env=False,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        cancelled = _cancelled.get()
        if cancelled is None:
            return self._sync.handle_request(request)
        if cancelled.is_set():
            raise asyncio.CancelledError

        async_request = httpx.Request(
            request.method,
            request.url,
            headers=request.headers,
            content=request.read(),
            extensions=request.extensions,
        )
        return asyncio.run(_send_cancellable(async_request, cancelled))

    def close(self) -> None:
        self._sync.close()
