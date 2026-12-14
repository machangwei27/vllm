# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
from pathlib import Path

import pytest

from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator

pytestmark = pytest.mark.cpu_test


def _borrow_from_peer(directory, pipe):
    pool = SharedHostBlockAllocator(directory, 1, 2, 5)
    try:
        pipe.send(pool.acquire(2, 4))
        assert pipe.recv() == "retry"
        ids = pool.acquire(2, 4)
        pipe.send(ids)
        pool.release(ids)
    finally:
        pool.close()
        pipe.close()


def test_idle_rank_returns_noncontiguous_ids_to_waiting_rank(tmp_path):
    owner = SharedHostBlockAllocator(tmp_path, 0, 2, 5)
    a, b, c, d = owner.acquire(1, 4)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_borrow_from_peer, args=(tmp_path, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(30) and parent.recv() == []
        assert owner.reclamation_target() == 2
        owner.release([a])
        assert owner.reclamation_target() == 1
        owner.release([c])
        parent.send("retry")
        assert parent.poll(30) and set(parent.recv()) == {a, c}
        worker.join(timeout=30)
        assert worker.exitcode == 0
        assert owner.reclamation_target() == 0
        assert set(owner.acquire(2, 2)) == {a, c}
        owner.release([a, b, c, d])
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join()
        owner.close()


def _race_for_blocks(directory, rank, barrier, result):
    barrier.wait(timeout=30)
    pool = SharedHostBlockAllocator(directory, rank, 2, 7)
    try:
        result.put(pool.acquire(3, 3))
    finally:
        pool.close()


def test_first_open_and_acquire_are_process_safe(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    barrier = ctx.Barrier(2)
    workers = [
        ctx.Process(target=_race_for_blocks, args=(tmp_path, rank, barrier, result))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        first = result.get(timeout=30)
        second = result.get(timeout=30)
        assert len(first) == len(second) == 3
        assert set(first + second) == set(range(1, 7))
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        result.close()


def test_pressure_persists_until_grant_or_withdrawal(tmp_path):
    ranks = [SharedHostBlockAllocator(tmp_path, rank, 3, 6) for rank in range(3)]
    owner, waiting, third = ranks
    try:
        occupied = owner.acquire(4, 4)
        assert waiting.acquire(2, 5) == []
        owner.release(occupied[:1])
        # A newer request must leave the older waiter's grant intact.
        assert third.acquire(1, 5) == []
        assert waiting.acquire(2, 5) == [occupied[0], 5]
        assert owner.reclamation_target() == 1
        assert waiting.reclamation_target() == 1
        third.clear_demand()
        assert owner.reclamation_target() == waiting.reclamation_target() == 0
        assert waiting.acquire(6, 8) == []  # exceeds usable capacity
        assert owner.reclamation_target() == 0
    finally:
        for pool in ranks:
            pool.close()


def test_later_waiter_can_only_borrow_surplus(tmp_path):
    ranks = [SharedHostBlockAllocator(tmp_path, rank, 3, 7) for rank in range(3)]
    donor, first, later = ranks
    try:
        ids = donor.acquire(6, 6)
        assert first.acquire(3, 6) == []
        donor.release(ids[:5])
        assert later.acquire(1, 6) == ids[3:5]
        assert first.acquire(3, 6) == ids[:3]
    finally:
        for pool in ranks:
            pool.close()


def test_reclaim_claims_cover_the_shortfall_once(tmp_path):
    ranks = [SharedHostBlockAllocator(tmp_path, rank, 3, 9) for rank in range(3)]
    first, second, waiting = ranks
    try:
        ids = first.acquire(4, 4)
        other = second.acquire(4, 4)
        assert waiting.acquire(3, 3) == []
        assert first.claim_reclamation(2) == 2
        assert second.claim_reclamation(4) == 1
        assert first.reclamation_target() == 0
        first.release(ids[:2], reclaimed=True)
        assert first.acquire(1, 1) == []
        second.release(other[:1], reclaimed=True)
        assert set(waiting.acquire(3, 3)) == {*ids[:2], other[0]}
        assert first.reclamation_target() == 0
    finally:
        for rank in ranks:
            rank.close()


def test_release_validates_all_ids_and_close_preserves_ownership(tmp_path):
    a = SharedHostBlockAllocator(tmp_path, 0, 2, 4)
    b = SharedHostBlockAllocator(tmp_path, 1, 2, 4)
    try:
        first, second = a.acquire(2, 2)
        (third,) = b.acquire(1, 1)
        for invalid in ([first, third], [first, first], [first, 0], [first, 4]):
            with pytest.raises(ValueError):
                a.release(invalid)
        assert b.acquire(1, 1) == []
        a.release([first, second])
        with pytest.raises(ValueError):
            a.release([first])
        a.close()
        a.close()
        assert set(b.acquire(2, 5)) == {first, second}
        b.close()
        new_handle = SharedHostBlockAllocator(tmp_path, 0, 2, 4)
        try:
            assert new_handle.acquire(1, 1) == []
        finally:
            new_handle.close()
    finally:
        a.close()
        b.close()


def test_pool_dimensions_and_session_scope(tmp_path: Path):
    first = SharedHostBlockAllocator(tmp_path, 0, 2, 5)
    isolated = tmp_path / "another-session"
    isolated.mkdir()
    second = SharedHostBlockAllocator(isolated, 1, 2, 5)
    try:
        assert first.acquire(4, 50) == second.acquire(4, 50) == [1, 2, 3, 4]
        for rank, world, blocks in [(-1, 2, 5), (2, 2, 5), (0, 0, 5), (0, 2, 1)]:
            with pytest.raises(ValueError):
                SharedHostBlockAllocator(tmp_path, rank, world, blocks)
        for world, blocks in [(3, 5), (2, 6), (4, 2)]:
            with pytest.raises(ValueError, match="dimensions"):
                SharedHostBlockAllocator(tmp_path, 0, world, blocks)
        for required, preferred in [(-1, 4), (3, 2)]:
            with pytest.raises(ValueError):
                first.acquire(required, preferred)
    finally:
        first.close()
        second.close()


def test_rank_can_rejoin_only_after_draining_and_closing(tmp_path):
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    with pytest.raises(RuntimeError, match="attached"):
        SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    pool.release(pool.acquire(1, 1))
    pool.close()
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    pool.acquire(1, 1)
    pool.close()
    with pytest.raises(RuntimeError, match="still owns blocks"):
        SharedHostBlockAllocator(tmp_path, 0, 2, 3)


def _use_inherited_handle(pool, directory, result):
    with pytest.raises(RuntimeError, match="after fork"):
        pool.acquire(1, 1)
    pool.close()
    peer = SharedHostBlockAllocator(directory, 1, 2, 3)
    result.put(peer.acquire(2, 2))
    peer.close()


def test_forked_process_must_open_its_own_handle(tmp_path):
    pool = SharedHostBlockAllocator(tmp_path, 0, 2, 3)
    ids = pool.acquire(1, 1)
    ctx = multiprocessing.get_context("fork")
    result = ctx.Queue()
    worker = ctx.Process(target=_use_inherited_handle, args=(pool, tmp_path, result))
    worker.start()
    try:
        assert result.get(timeout=30) == []
        worker.join(timeout=30)
        assert worker.exitcode == 0
        pool.release(ids)
        assert len(pool.acquire(2, 2)) == 2
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        result.close()
        pool.close()
