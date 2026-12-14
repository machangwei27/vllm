# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from vllm.distributed.kv_events import KVCacheEvent
from vllm.v1.core.block_pool import BlockPool

if TYPE_CHECKING:
    from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator
    from vllm.v1.request import Request


class SharedEventQueueBlockPool(BlockPool):
    """A pool that publishes into another pool's live KV event queue.

    The owner rebinds its queue on every drain, so this reads it through the
    owner rather than holding a reference.
    """

    def __init__(self, *args, event_owner: BlockPool, **kwargs) -> None:
        self._event_owner = event_owner
        super().__init__(*args, **kwargs)

    @property
    def kv_event_queue(self) -> list[KVCacheEvent]:
        return self._event_owner.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        # ``BlockPool.__init__`` seeds an empty queue and ``take_events``
        # swaps in a fresh one; both belong to the owner, which drains it.
        assert not events


class HostReservation(NamedTuple):
    """Only newly leased IDs need to be rolled back on device failure."""

    grant: list[int] | None
    wait_for_reclaim: bool = False


class LeasedHostBlockPool(SharedEventQueueBlockPool):
    """Keep local APC entries only for IDs leased from the node allocator."""

    # Amortize file locking over successive decode steps.
    _LEASE_BATCH_SIZE = 16

    def __init__(self, *args, allocator: "SharedHostBlockAllocator", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.allocator = allocator
        # The dense descriptor table spans the node. Only leased pages enter
        # the free queue or count towards this replica's usage.
        self.free_block_queue.popleft_n(self.get_num_free_blocks())
        self.num_gpu_blocks = 1  # null page
        self._retired: set[int] = set()
        self._waiter: Request | None = None
        self._waiter_running = False
        self._seen_waiter = False
        self._prioritize = False
        self._wait_since = 0.0

    def begin_scheduling(self, *, prioritize: bool) -> None:
        # Withdraw demand if another admission gate skipped a whole pass.
        if self._waiter is not None and not self._seen_waiter:
            self.clear_demand()
        self._prioritize = prioritize
        self._seen_waiter = False

    def _can_replace_waiter(self, request: "Request", running: bool) -> bool:
        if self._waiter is None or self._waiter is request:
            return True
        if running != self._waiter_running:
            return running
        return self._prioritize and request < self._waiter

    def reserve_for_step(
        self, request: "Request", required: int, *, running: bool
    ) -> HostReservation:
        """Lease a deficit once, after both admission probes have completed."""
        missing = required - self.get_num_free_blocks()
        if missing <= 0:
            self.clear_demand(request.request_id)
            return HostReservation([])
        if required >= len(self.blocks):
            self.clear_demand(request.request_id)
            return HostReservation(None)
        if not self._can_replace_waiter(request, running):
            return HostReservation(None, wait_for_reclaim=True)

        grant = self.allocator.acquire(missing, max(missing, self._LEASE_BATCH_SIZE))
        if grant:
            self._waiter = None
            self.free_block_queue.prepend_n([self.blocks[i] for i in grant])
            self.num_gpu_blocks += len(grant)
            return HostReservation(grant)

        now = monotonic()
        if self._waiter is not request:
            self._wait_since = now
        self._waiter = request
        self._waiter_running = running
        self._seen_waiter = True
        # Allow a peer to poll, then fall back to local preemption when
        # every page is pinned. An outstanding fence can still make progress.
        waiting = now - self._wait_since < 2 * self.allocator.poll_interval
        return HostReservation(None, waiting or self.allocator.recall_in_progress())

    def cancel_unused_grant(self, grant: list[int]) -> None:
        """Roll back fresh pages when the device admission gate refuses the step."""
        for i in grant:
            self.free_block_queue.remove(self.blocks[i])
        self.allocator.release(grant)
        self.num_gpu_blocks -= len(grant)

    def reclamation_target(self) -> int:
        return self.allocator.reclamation_target()

    def retire_free_blocks(self, count: int, *, keep_free: int = 0) -> list[int]:
        """Claim a deficit and detach local APC entries before the worker fence."""
        if count < 0 or keep_free < 0:
            raise ValueError("Host page counts must be non-negative")
        available = max(0, self.get_num_free_blocks() - keep_free)
        count = self.allocator.claim_reclamation(min(count, available))
        if not count:
            return []
        blocks = self.free_block_queue.popleft_n(count)
        if self._reuse_watchers:
            self._notify_reuse(blocks)
        for block in blocks:
            assert block.ref_cnt == 0 and not block.is_null
            if self.metrics_collector is not None or block.block_hash is not None:
                self._maybe_evict_cached_block(block)
        ids = [block.block_id for block in blocks]
        self._retired.update(ids)
        return ids

    def release_retired_blocks(self, block_ids: Sequence[int]) -> None:
        """Return retired IDs only after this replica's device work has drained."""
        if not self._retired.issuperset(block_ids):
            raise ValueError("Host page must be retired before its lease is released")
        self.allocator.release(block_ids, reclaimed=True)
        self._retired.difference_update(block_ids)
        self.num_gpu_blocks -= len(block_ids)

    def clear_demand(self, request_id: str | None = None) -> None:
        if self._waiter is None:
            return
        if request_id is None or self._waiter.request_id == request_id:
            self.allocator.clear_demand()
            self._waiter = None

    def close(self) -> None:
        self.allocator.close()
        self._waiter = None
