"""Reusable streaming Dynamic Sampling worker pool for synchronous RL training.

Continuously keeps ``pool_size`` task groups rolling out concurrently via
``asyncio.wait(FIRST_COMPLETED)`` until ``target_groups`` mixed-reward groups
are collected, cancelling remaining slow stragglers cleanly and re-enqueuing
them behind fresh tasks with a bounded retry limit so chronically slow tasks
cannot cause head-of-line semaphore starvation.

Persists both ``ds_batch_cursor`` and queued builder references
``(batch_idx, offset_in_batch, cancel_count)`` via :meth:`state_dict` /
:meth:`load_state_dict` for lossless checkpoint/resume without ``id()``
address-reuse bugs or memory leaks.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import chz
from tqdm import tqdm

from tinker_cookbook.rl.data_processing import group_has_non_constant_rewards
from tinker_cookbook.rl.rollouts import RolloutErrorCounter
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, TrajectoryGroup

logger = logging.getLogger(__name__)


@chz.chz
class DynamicSamplingConfig:
    """Configuration for synchronous streaming dynamic sampling refill."""

    enabled: bool = False
    max_groups_multiplier: int = 6
    max_inflight_groups: int = 0
    max_straggler_rewinds: int = 1
    drop_failed_trajectories: bool = False

    def validate(self) -> None:
        if self.max_groups_multiplier < 1:
            raise ValueError(
                f"max_groups_multiplier must be >= 1, got {self.max_groups_multiplier!r}"
            )
        if self.max_inflight_groups < 0:
            raise ValueError(
                f"max_inflight_groups must be >= 0, got {self.max_inflight_groups!r}"
            )
        if self.max_straggler_rewinds < 0:
            raise ValueError(
                f"max_straggler_rewinds must be >= 0, got {self.max_straggler_rewinds!r}"
            )


@dataclass
class _QueuedBuilder:
    """Queue entry carrying dataset coordinates and cancel count without relying on ``id()``."""

    builder: EnvGroupBuilder
    batch_idx: int
    offset_in_batch: int
    cancel_count: int = 0


@dataclass
class DynamicSamplingStepResult:
    """Output of one synchronous dynamic sampling step."""

    successful: list[tuple[EnvGroupBuilder, TrajectoryGroup]] = field(default_factory=list)
    sampling_times: list[float] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    exhausted: bool = False


RolloutCallable = Callable[
    [EnvGroupBuilder, int], Awaitable[tuple[TrajectoryGroup | None, float]]
]


class DynamicSamplingPool:
    """Stateful, resumable streaming refill pool over an :class:`RLDataset`."""

    def __init__(
        self,
        dataset: RLDataset,
        cfg: DynamicSamplingConfig,
        *,
        initial_batch_cursor: int = 0,
        buffered_refs: list[tuple[int, int, int]] | None = None,
    ) -> None:
        cfg.validate()
        self.dataset = dataset
        self.cfg = cfg
        self.ds_batch_cursor = max(0, int(initial_batch_cursor))
        self._buffer: list[_QueuedBuilder] = []
        self.base_groups_per_batch = len(dataset.get_batch(0)) if len(dataset) > 0 else 0
        if buffered_refs:
            self._restore_buffered_refs(buffered_refs)

    def _restore_buffered_refs(self, refs: list[tuple[int, int, int]]) -> None:
        total_batches = len(self.dataset)
        batch_cache: dict[int, list[EnvGroupBuilder]] = {}
        for batch_idx, offset, cancel_count in refs:
            if not (0 <= batch_idx < total_batches):
                continue
            if batch_idx not in batch_cache:
                batch_cache[batch_idx] = list(self.dataset.get_batch(batch_idx))
            batch = batch_cache[batch_idx]
            if 0 <= offset < len(batch):
                self._buffer.append(
                    _QueuedBuilder(
                        builder=batch[offset],
                        batch_idx=batch_idx,
                        offset_in_batch=offset,
                        cancel_count=int(cancel_count),
                    )
                )

    @property
    def is_exhausted(self) -> bool:
        return not self._buffer and self.ds_batch_cursor >= len(self.dataset)

    def state_dict(self) -> dict[str, Any]:
        """Serialize cursor and pending queued refs for lossless checkpoint resume."""
        return {
            "ds_batch_cursor": self.ds_batch_cursor,
            "ds_buffered_refs": [
                [entry.batch_idx, entry.offset_in_batch, entry.cancel_count]
                for entry in self._buffer
            ],
        }

    @classmethod
    def from_checkpoint_state(
        cls,
        dataset: RLDataset,
        cfg: DynamicSamplingConfig,
        *,
        start_batch: int,
        resume_state: dict[str, Any] | None = None,
    ) -> "DynamicSamplingPool":
        if not resume_state:
            return cls(dataset, cfg, initial_batch_cursor=start_batch)
        cursor = int(resume_state.get("ds_batch_cursor", start_batch))
        raw_refs = resume_state.get("ds_buffered_refs")
        refs: list[tuple[int, int, int]] | None = None
        if isinstance(raw_refs, list):
            refs = [
                (int(item[0]), int(item[1]), int(item[2]))
                for item in raw_refs
                if isinstance(item, (list, tuple)) and len(item) == 3
            ]
        return cls(dataset, cfg, initial_batch_cursor=cursor, buffered_refs=refs)

    def _refill_buffer_to(self, min_size: int) -> None:
        total_ds_batches = len(self.dataset)
        while len(self._buffer) < min_size and self.ds_batch_cursor < total_ds_batches:
            b_idx = self.ds_batch_cursor
            for offset, builder in enumerate(self.dataset.get_batch(b_idx)):
                self._buffer.append(
                    _QueuedBuilder(
                        builder=builder,
                        batch_idx=b_idx,
                        offset_in_batch=offset,
                        cancel_count=0,
                    )
                )
            self.ds_batch_cursor += 1

    def _pull_one(self, step_idx: int) -> _QueuedBuilder | None:
        self._refill_buffer_to(1)
        if not self._buffer:
            return None
        entry = self._buffer.pop(0)
        entry.builder = entry.builder.with_step(step_idx)
        return entry

    async def sample_step(
        self,
        step_idx: int,
        rollout_fn: RolloutCallable,
        *,
        error_counter: RolloutErrorCounter | None = None,
    ) -> DynamicSamplingStepResult:
        """Collect up to ``base_groups_per_batch`` mixed-reward groups via streaming pool.

        Caller should wrap this inside any tracing/logtree scopes so leaked-task
        cancellation on exception runs strictly inside those scopes.
        """
        if self.is_exhausted or self.base_groups_per_batch <= 0:
            return DynamicSamplingStepResult(exhausted=True)

        target_groups = self.base_groups_per_batch
        max_total_groups = target_groups * self.cfg.max_groups_multiplier
        pool_size = (
            self.cfg.max_inflight_groups
            if self.cfg.max_inflight_groups > 0
            else target_groups
        )
        pool_size = max(1, min(pool_size, max_total_groups))

        all_completed: list[tuple[int, EnvGroupBuilder, TrajectoryGroup, float]] = []
        accepted_count = 0
        in_flight: dict[
            asyncio.Task[tuple[TrajectoryGroup | None, float]],
            tuple[int, _QueuedBuilder],
        ] = {}
        total_launched = 0
        cancelled_count = 0
        dropped_stragglers = 0
        excess_mixed_rewinds: list[tuple[int, _QueuedBuilder]] = []
        straggler_rewinds: list[tuple[int, _QueuedBuilder]] = []

        def _launch_next() -> bool:
            nonlocal total_launched
            if total_launched >= max_total_groups:
                return False
            entry = self._pull_one(step_idx)
            if entry is None:
                return False
            seq_idx = total_launched
            total_launched += 1
            task = asyncio.create_task(
                rollout_fn(entry.builder, seq_idx),
                name=f"refill_step{step_idx}_grp{seq_idx}",
            )
            in_flight[task] = (seq_idx, entry)
            return True

        pbar = tqdm(
            total=target_groups,
            desc=f"Sampling batch {step_idx} (pool={pool_size})",
        )
        try:
            while len(in_flight) < pool_size and _launch_next():
                pass

            while in_flight and accepted_count < target_groups:
                done_tasks, _ = await asyncio.wait(
                    in_flight.keys(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                finished = sorted(
                    ((in_flight.pop(t), t) for t in done_tasks),
                    key=lambda item: item[0][0],
                )
                for idx_fin, ((seq_idx, entry), task) in enumerate(finished):
                    try:
                        tg, elapsed = task.result()
                    except BaseException:
                        for _, sibling in finished[idx_fin + 1 :]:
                            if not sibling.cancelled():
                                sibling.exception()
                        raise
                    if accepted_count >= target_groups:
                        if tg is not None and group_has_non_constant_rewards(
                            tg,
                            drop_failed_trajectories=self.cfg.drop_failed_trajectories,
                        ):
                            excess_mixed_rewinds.append((seq_idx, entry))
                        continue
                    if error_counter is not None:
                        error_counter.ingest(tg)
                    if tg is None:
                        continue
                    is_mixed = group_has_non_constant_rewards(
                        tg,
                        drop_failed_trajectories=self.cfg.drop_failed_trajectories,
                    )
                    all_completed.append((seq_idx, entry.builder, tg, elapsed))
                    if is_mixed:
                        accepted_count += 1
                        pbar.update(1)
                pbar.set_postfix(
                    done=len(all_completed),
                    inflight=len(in_flight),
                    launched=total_launched,
                )
                while (
                    accepted_count < target_groups
                    and len(in_flight) < pool_size
                    and _launch_next()
                ):
                    pass

            if in_flight:
                remaining_items = sorted(
                    ((meta[0], meta[1], t) for t, meta in in_flight.items()),
                    key=lambda item: item[0],
                )
                cancelled_count = len(remaining_items)
                for _, _, t in remaining_items:
                    t.cancel()
                await asyncio.gather(
                    *(t for _, _, t in remaining_items),
                    return_exceptions=True,
                )
                for seq_idx, entry, _ in remaining_items:
                    entry.cancel_count += 1
                    if entry.cancel_count <= self.cfg.max_straggler_rewinds:
                        straggler_rewinds.append((seq_idx, entry))
                    else:
                        dropped_stragglers += 1
                        logger.warning(
                            "Batch %d: dropping chronically slow straggler after %d cancellations (%s)",
                            step_idx,
                            entry.cancel_count,
                            entry.builder.logging_tags(),
                        )
                in_flight.clear()
        finally:
            if in_flight:
                leaked = list(in_flight.keys())
                for t in leaked:
                    t.cancel()
                await asyncio.gather(*leaked, return_exceptions=True)
                in_flight.clear()
            pbar.close()

        # Anti-poison-pill ordering: insert cancelled stragglers BEHIND at least
        # `pool_size` fresh tasks; place fast excess mixed completions at the front.
        if straggler_rewinds:
            straggler_rewinds.sort(key=lambda item: item[0])
            self._refill_buffer_to(pool_size)
            insert_pos = min(pool_size, len(self._buffer))
            self._buffer[insert_pos:insert_pos] = [entry for _, entry in straggler_rewinds]
        if excess_mixed_rewinds:
            excess_mixed_rewinds.sort(key=lambda item: item[0])
            self._buffer[:0] = [entry for _, entry in excess_mixed_rewinds]

        all_completed.sort(key=lambda item: item[0])
        return DynamicSamplingStepResult(
            successful=[(builder, tg) for _, builder, tg, _ in all_completed],
            sampling_times=[elapsed for _, _, _, elapsed in all_completed],
            metrics={
                "env/all/raw_groups_launched": float(total_launched),
                "env/all/raw_cancelled_groups": float(cancelled_count),
                "env/all/raw_dropped_stragglers": float(dropped_stragglers),
                "env/all/raw_rewound_excess_groups": float(len(excess_mixed_rewinds)),
                "env/all/raw_pool_size": float(pool_size),
            },
            exhausted=False,
        )
