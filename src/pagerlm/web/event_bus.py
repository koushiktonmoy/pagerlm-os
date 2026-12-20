"""Thread-safe Kernel Event Bus pushing real-time OS events to WebSockets."""

from __future__ import annotations

import asyncio
import collections
import threading
import time
from typing import Any, Deque, Dict, List, Set, Tuple


class KernelEventBus:
    """Pub/Sub ring buffer bridging synchronous OS worker threads and async WebSockets."""

    def __init__(self, max_history: int = 300) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=max_history)
        self._subscribers: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = set()

    def publish(self, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._seq += 1
            msg = {
                "seq": self._seq,
                "ts": round(time.time() * 1000.0, 1),
                "type": event_type,
                "data": payload,
            }
            self._history.append(msg)
            subs = list(self._subscribers)

        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._safe_put, queue, msg)
        return msg

    @staticmethod
    def _safe_put(queue: asyncio.Queue[Dict[str, Any]], msg: Dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass

    def subscribe(
        self, loop: asyncio.AbstractEventLoop, max_queue: int = 512
    ) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=max_queue)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(
        self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[Dict[str, Any]]
    ) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def recent_events(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        return items[-limit:]
