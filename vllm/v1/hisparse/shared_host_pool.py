# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-local ownership of HiSparse host block IDs; block zero is reserved."""

import fcntl
import mmap
import os
import struct
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator

_HEADER = struct.Struct("=8sQQ")
_MAGIC = b"HiSpDP02"
_WORD_SIZE = struct.calcsize("=Q")


class SharedHostBlockAllocator:
    """Lease batches of block IDs to DP schedulers in one private session.

    Only explicit release returns IDs. A scheduler must drain its device work
    before returning a lease. The launcher owns the lifetime of the directory.
    """

    poll_interval = 0.1

    def __init__(
        self,
        directory: str | os.PathLike[str],
        rank: int,
        world_size: int,
        num_blocks: int,
    ) -> None:
        rank, world_size, num_blocks = index(rank), index(world_size), index(num_blocks)
        if not 0 <= rank < world_size or num_blocks < 2:
            raise ValueError("Invalid DP rank, world size, or host block count")
        self.rank = rank
        self.num_blocks = num_blocks
        self._pid = os.getpid()
        self._mutex = threading.RLock()
        self._fd = os.open(
            Path(directory) / "host-blocks", os.O_RDWR | os.O_CREAT, 0o600
        )
        try:
            with self._locked():
                self._attach(world_size)
        except BaseException:
            os.close(self._fd)
            raise

    def _attach(self, world_size: int) -> None:
        """Initialize or validate the launch geometry under the file lock."""
        header = _HEADER.pack(_MAGIC, world_size, self.num_blocks)
        # Three global counters, five per-rank arrays, owners and a free stack.
        size = len(header) + _WORD_SIZE * (3 + 5 * world_size + 2 * self.num_blocks)
        actual_size = os.fstat(self._fd).st_size
        if actual_size == 0:
            os.ftruncate(self._fd, size)
            os.pwrite(self._fd, header, 0)
        elif actual_size != size or os.pread(self._fd, len(header), 0) != header:
            raise ValueError("Incompatible HiSparse host pool dimensions")

        self._mapping = mmap.mmap(self._fd, size)
        words = memoryview(self._mapping)[len(header) :].cast("Q")
        active = 3
        held = active + world_size
        if words[active + self.rank] or words[held + self.rank]:
            words.release()
            self._mapping.close()
            raise RuntimeError(f"DP rank {self.rank} is attached or still owns blocks")

        demands = held + world_size
        tickets = demands + world_size
        claims = tickets + world_size
        owners = claims + world_size
        # Fresh IDs issued, free-stack length and last issued wait ticket.
        self._counters = words[:active]
        self._attached = words[active:held]
        self._held = words[held:demands]
        self._demand = words[demands:tickets]
        self._tickets = words[tickets:claims]
        self._claims = words[claims:owners]
        self._owner = words[owners : owners + self.num_blocks]
        self._returned = words[owners + self.num_blocks :]
        self._attached[self.rank] = 1

    @contextmanager
    def _open_handle(self) -> Iterator[None]:
        if os.getpid() != self._pid:
            raise RuntimeError("Open a new HiSparse allocator handle after fork")
        with self._mutex:
            if self._fd < 0:
                raise RuntimeError("HiSparse host block allocator is closed")
            yield

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._open_handle():
            fcntl.flock(self._fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self._fd, fcntl.LOCK_UN)

    def _free_count(self) -> int:
        return self.num_blocks - 1 - self._counters[0] + self._counters[1]

    def _set_demand(self, required: int) -> None:
        if required and not self._tickets[self.rank]:
            self._counters[2] += 1
            self._tickets[self.rank] = self._counters[2]
        elif not required:
            self._tickets[self.rank] = 0
        self._demand[self.rank] = required

    def acquire(self, required: int, preferred: int) -> list[int]:
        """Reserve earlier waiters' deficits before granting a later request."""
        required, preferred = index(required), index(preferred)
        if required < 0 or preferred < required:
            raise ValueError("Expected 0 <= required <= preferred")
        with self._locked():
            if not required or required >= self.num_blocks:
                self._set_demand(0)
                return []
            free = self._free_count()
            ticket = self._tickets[self.rank] or self._counters[2] + 1
            reserved = sum(
                self._demand[rank]
                for rank, other in enumerate(self._tickets)
                if 0 < other < ticket
            )
            if free - reserved < required:
                self._set_demand(required)
                return []
            self._set_demand(0)
            count = max(required, min(preferred, free - sum(self._demand)))
            return self._take_blocks(count)

    def _take_blocks(self, count: int) -> list[int]:
        returned = self._counters[1]
        recycled = min(count, returned)
        ids = list(self._returned[returned - recycled : returned])
        issued = self._counters[0]
        fresh = count - recycled
        ids.extend(range(issued + 1, issued + fresh + 1))
        for block_id in ids:
            self._owner[block_id] = self.rank + 1
        self._counters[0] = issued + fresh
        self._counters[1] = returned - recycled
        self._held[self.rank] += count
        return ids

    def release(self, ids: Iterable[int], *, reclaimed: bool = False) -> None:
        """Atomically return a batch of drained blocks owned by this rank."""
        ids = list(ids)
        if len(set(ids)) != len(ids) or any(
            not isinstance(i, int) or not 0 < i < self.num_blocks for i in ids
        ):
            raise ValueError("Invalid or duplicate HiSparse host block ID")
        with self._locked():
            if any(self._owner[i] != self.rank + 1 for i in ids):
                raise ValueError(
                    "Cannot release a HiSparse host block not owned by rank"
                )
            if reclaimed:
                if len(ids) != self._claims[self.rank]:
                    raise ValueError("Reclaimed blocks must match the claim")
                self._claims[self.rank] = 0
            end = self._counters[1]
            for i in ids:
                self._owner[i] = 0
                self._returned[end] = i
                end += 1
            self._counters[1] = end
            self._held[self.rank] -= len(ids)

    def _shortfall(self) -> int:
        # Only the oldest waiter needs to make progress. Its own free pages
        # were already deducted from its demand and must stay local.
        waiting = (rank for rank, ticket in enumerate(self._tickets) if ticket)
        owner = min(waiting, key=self._tickets.__getitem__, default=None)
        if owner is None or owner == self.rank:
            return 0
        missing = self._demand[owner] - self._free_count() - sum(self._claims)
        return min(self._held[self.rank], max(0, missing))

    def reclamation_target(self) -> int:
        """Return a snapshot for diagnostics without reserving any work."""
        with self._locked():
            return self._shortfall()

    def claim_reclamation(self, available: int) -> int:
        """Claim a share of the deficit before draining asynchronous readers."""
        if available <= 0:
            return 0
        with self._locked():
            if self._claims[self.rank]:
                raise RuntimeError("A previous host recall is still in flight")
            count = min(self._shortfall(), available)
            self._claims[self.rank] = count
            return count

    def recall_in_progress(self) -> bool:
        with self._locked():
            return any(self._claims)

    def clear_demand(self) -> None:
        with self._open_handle():
            if self._demand[self.rank]:
                with self._locked():
                    self._set_demand(0)

    def close(self) -> None:
        """Detach this scheduler without reclaiming potentially in-flight IDs."""
        same_process = os.getpid() == self._pid
        if not same_process:
            # Never acquire a Python lock inherited from another thread at fork.
            self._mutex = threading.RLock()
        with self._mutex:
            if self._fd < 0:
                return
            if same_process:
                with self._locked():
                    self._set_demand(0)
                    self._claims[self.rank] = 0
                    self._attached[self.rank] = 0
            for view in (
                self._counters,
                self._demand,
                self._tickets,
                self._claims,
                self._attached,
                self._held,
                self._owner,
                self._returned,
            ):
                view.release()
            self._mapping.close()
            os.close(self._fd)
            self._fd = -1


class HostPoolPressure:
    """Return idle host pages to waiting DP peers at a local execution fence."""

    poll_interval = SharedHostBlockAllocator.poll_interval

    def __init__(self, coordinator: "HiSparseCoordinator") -> None:
        from vllm.v1.hisparse.block_pool import LeasedHostBlockPool

        self.coordinator = coordinator
        pool = coordinator.get_host_block_pool()
        assert isinstance(pool, LeasedHostBlockPool)
        self.pool = pool
        self.retired: list[int] = []
        self.next_poll = 0.0

    def needs_drain(
        self,
        has_requests: Callable[[], bool],
        in_flight: bool,
        device_fence: Callable[[], None],
    ) -> bool:
        if not self.retired:
            now = time.monotonic()
            if now < self.next_poll:
                return False
            self.next_poll = now + self.poll_interval
            if not has_requests():
                self.pool.clear_demand()
            self.retired = self.pool.retire_free_blocks(
                self.pool.get_num_free_blocks(),
                keep_free=self.coordinator.reserved_import_pages,
            )

        if not self.retired:
            return False
        if in_flight:
            return True

        # On failure the IDs stay isolated and the claim remains outstanding.
        device_fence()
        self.pool.release_retired_blocks(self.retired)
        self.retired = []
        return False
