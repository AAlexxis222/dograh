"""How long the event loop was held while a test awaited something."""

import asyncio
import contextlib
import time


class LoopWatch:
    """The longest time, in seconds, the event loop went without running a ticker task of the test."""

    def __init__(self):
        self.longest = 0.0
        self._last = time.monotonic()
        self._ticker = None

    async def _tick(self):
        while True:
            await asyncio.sleep(0.01)
            self._note()

    def _note(self):
        now = time.monotonic()
        self.longest = max(self.longest, now - self._last)
        self._last = now

    async def __aenter__(self):
        self._ticker = asyncio.create_task(self._tick())
        await asyncio.sleep(0.02)
        self.longest, self._last = 0.0, time.monotonic()
        return self

    async def __aexit__(self, *exc):
        self._note()  # a block that ended the body is counted although the ticker did not run after it
        self._ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._ticker
