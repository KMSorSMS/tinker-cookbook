"""Prime-RL-compatible trace arrival stamping and batch annotation writer.

Writes post-hoc batch annotations using the standard append-only file monitor
layout read natively by ``prime-rl dashboard``::

    <run_dir>/monitors/file/traces/annotations/<producer>/00000.jsonl
    <run_dir>/monitors/file/traces/annotations/<producer>.index.jsonl

No runtime dependency on ``prime_rl`` is required.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf
from verifiers.v1.episode import GroupInfo

if TYPE_CHECKING:
    from tinker_cookbook.rl.types import TrajectoryGroup

logger = logging.getLogger(__name__)

UPDATE_VERSION = 2
DEFAULT_PRODUCER = "cookbook"


def _annotations_dir(run_dir: Path) -> Path:
    return run_dir / "monitors" / "file" / "traces" / "annotations"


def _producer_paths(run_dir: Path, producer: str = DEFAULT_PRODUCER) -> tuple[Path, Path]:
    """Return ``(stream_dir, index_path)`` matching ``prime_rl.monitors.file.traces``."""
    base = _annotations_dir(run_dir)
    stream_dir = base / producer
    index_path = base / f"{producer}.index.jsonl"
    return stream_dir, index_path


def _active_chunk(stream_dir: Path) -> tuple[int, Path]:
    """Pick the live plain ``NNNNN.jsonl`` chunk to append to (never touches sealed ``.zst``)."""
    stream_dir.mkdir(parents=True, exist_ok=True)
    numbers: dict[int, bool] = {}
    for path in stream_dir.glob("*.jsonl*"):
        stem = path.name.split(".", 1)[0]
        if not stem.isdigit():
            continue
        num = int(stem)
        numbers[num] = numbers.get(num, False) or path.suffix == ".jsonl"
    last = max(numbers, default=-1)
    chunk = last if numbers.get(last) else last + 1
    return chunk, stream_dir / f"{chunk:05d}.jsonl"


def _existing_annotated_trace_ids(index_path: Path) -> set[str]:
    if not index_path.is_file():
        return set()
    seen: set[str] = set()
    with index_path.open("rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            tid = row.get("trace_id")
            if isinstance(tid, str):
                seen.add(tid)
    return seen


def stamp_episode_arrival(
    episode: vf.Episode,
    *,
    step: int | None,
    kind: str = "train",
    group_id: str | None = None,
    arrival_time: float | None = None,
) -> None:
    """Stamp arrival metadata on an episode before it is serialized to ``traces.jsonl``.

    Populates ``trace.info`` with ``kind``, ``dispatch`` and ``arrival`` (matching
    ``prime_rl.orchestrator.annotations.stamp_arrival``) and sets ``episode.group``
    when absent so the dashboard's ``KIND``, ``GROUP`` and ``DISPATCHED -> ARRIVED``
    columns populate natively.
    """
    now = time.time() if arrival_time is None else arrival_time
    if episode.group is None and group_id:
        episode.group = GroupInfo(id=group_id)
    for trace in episode.traces:
        trace.info["kind"] = kind
        start_time = getattr(getattr(trace, "timing", None), "start", None)
        dispatch: dict[str, Any] = {"time": start_time if isinstance(start_time, (int, float)) else now}
        arrival: dict[str, Any] = {"time": now}
        if step is not None:
            dispatch["step"] = step
            arrival["step"] = step
        trace.info["dispatch"] = dispatch
        trace.info["arrival"] = arrival


def append_step_annotations(
    run_dir: Path,
    *,
    step: int,
    entries: Sequence[tuple[str, float]],
    producer: str = DEFAULT_PRODUCER,
    ship_time: float | None = None,
    skip_existing: bool = False,
) -> int:
    """Append shipped-batch annotation records for ``step`` to ``run_dir``.

    Each entry is ``(trace_id, advantage)``. Writes the data line to the active
    chunk before writing its byte offset to the sibling ``.index.jsonl`` so a
    concurrent dashboard reader never observes a dangling offset.
    """
    if not entries:
        return 0
    stream_dir, index_path = _producer_paths(run_dir, producer)
    existing = _existing_annotated_trace_ids(index_path) if skip_existing else set()
    ts = time.time() if ship_time is None else ship_time
    chunk_num, chunk_file = _active_chunk(stream_dir)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with chunk_file.open("ab") as data_f, index_path.open("ab") as idx_f:
        for trace_id, advantage in entries:
            if not trace_id or trace_id in existing:
                continue
            info: dict[str, Any] = {
                "effective": True,
                "ship": {"step": int(step), "time": float(ts)},
                "advantage": float(advantage),
            }
            record = {
                "version": UPDATE_VERSION,
                "trace_id": trace_id,
                "info": info,
                "branches": [],
            }
            data_line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
            offset = data_f.tell()
            data_f.write(data_line)
            data_f.flush()

            idx_row = {
                "trace_id": trace_id,
                "chunk": chunk_num,
                "offset": offset,
                "info": info,
            }
            idx_f.write((json.dumps(idx_row, separators=(",", ":")) + "\n").encode("utf-8"))
            existing.add(trace_id)
            written += 1
        idx_f.flush()
    return written


def _group_advantages(
    rewards: Sequence[float],
    metrics_G: Sequence[dict[str, Any]] | None = None,
    *,
    drop_failed_trajectories: bool = False,
) -> list[float]:
    if not rewards:
        return []
    if drop_failed_trajectories and metrics_G is not None:
        valid_mask = [not (bool(m) and float(m.get("rollout_failed", 0.0)) > 0.0) for m in metrics_G]
        valid_rewards = [float(r) for r, ok in zip(rewards, valid_mask) if ok]
        if len(valid_rewards) < 2:
            return [0.0] * len(rewards)
        mean = sum(valid_rewards) / len(valid_rewards)
        return [float(r) - mean if ok else 0.0 for r, ok in zip(rewards, valid_mask)]
    mean = sum(rewards) / len(rewards)
    return [float(r) - mean for r in rewards]


class BatchAnnotationTracker:
    """Buffers per-group surviving episodes and flushes them only when a batch ships.

    Holding writes until :meth:`commit_batch` preserves Prime-RL's exact
    ``shipped batch`` semantics: groups dropped by infra failures and partial
    batches interrupted by Ctrl-C never pollute the dashboard's ``STEP`` view.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        producer: str = DEFAULT_PRODUCER,
        drop_failed_trajectories: bool = False,
        advantage_config: Any | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.producer = producer
        self.drop_failed_trajectories = drop_failed_trajectories
        self.advantage_config = advantage_config
        self._lock = threading.Lock()
        # step -> {id(traj_group): list[surviving_episodes]}
        self._pending: dict[int, dict[int, list[vf.Episode]]] = {}

    def record_group(
        self,
        step: int,
        traj_group: TrajectoryGroup,
        surviving_episodes: Sequence[vf.Episode],
    ) -> None:
        with self._lock:
            self._pending.setdefault(step, {})[id(traj_group)] = list(surviving_episodes)

    def commit_batch(
        self,
        step: int,
        trajectory_groups: Sequence[TrajectoryGroup],
        *,
        ship_time: float | None = None,
    ) -> int:
        with self._lock:
            step_groups = self._pending.pop(step, {})
            # Drop any stale buffered state from earlier steps (e.g. skipped batches).
            for stale_step in [s for s in self._pending if s < step]:
                self._pending.pop(stale_step, None)

        entries: list[tuple[str, float]] = []
        for tg in trajectory_groups:
            episodes = step_groups.get(id(tg))
            if not episodes:
                continue
            if self.advantage_config is not None:
                from tinker_cookbook.rl.advantages import compute_scalar_advantages_for_display

                advantages = compute_scalar_advantages_for_display(tg, self.advantage_config)
            else:
                rewards = tg.get_total_rewards()
                advantages = _group_advantages(
                    rewards,
                    tg.metrics_G,
                    drop_failed_trajectories=self.drop_failed_trajectories,
                )
            for ep, adv, m in zip(episodes, advantages, tg.metrics_G):
                if self.drop_failed_trajectories and bool(m) and float(m.get("rollout_failed", 0.0)) > 0.0:
                    continue
                for trace in ep.traces:
                    if trace.id:
                        entries.append((trace.id, adv))
        if not entries:
            return 0
        written = append_step_annotations(
            self.run_dir,
            step=step,
            entries=entries,
            producer=self.producer,
            ship_time=ship_time,
        )
        logger.debug("Wrote %d trace annotations for step %d", written, step)
        return written

