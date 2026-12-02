"""Share a batch's live inference permits across independent processes."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path

from filelock import FileLock, Timeout


class SharedLLMSlots:
    def __init__(self, directory, limit):
        self.limit = limit
        directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        self.paths = tuple(directory / f'{index}.lock' for index in range(limit))

    @classmethod
    def from_environment(cls):
        directory = os.environ.get('DUALSYS_BATCH_SLOT_DIR')
        if directory is None:
            return None
        limit = int(os.environ['DUALSYS_BATCH_API_BUDGET'])
        if not 1 <= limit <= 256:
            raise ValueError('Shared API budget must be 1..256')
        return cls(directory, limit)

    @asynccontextmanager
    async def acquire(self):
        while True:
            for path in self.paths:
                # Each attempt needs its own lock object because FileLock is reentrant.
                lock = FileLock(path, timeout=0)
                try:
                    lock.acquire()
                except Timeout:
                    continue
                try:
                    yield
                finally:
                    lock.release()
                return
            await asyncio.sleep(0.02)
