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
import os
import threading
import time
import weakref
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

    pending: list[tuple[str, dict[str, Any], bytes]] = []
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
        pending.append((trace_id, info, data_line))
        existing.add(trace_id)
    if not pending:
        return 0

    with chunk_file.open("ab") as data_f, index_path.open("ab") as idx_f:
        offset = data_f.tell()
        data_buf = bytearray()
        idx_buf = bytearray()
        for trace_id, info, data_line in pending:
            data_buf.extend(data_line)
            idx_row = {
                "trace_id": trace_id,
                "chunk": chunk_num,
                "offset": offset,
                "info": info,
            }
            idx_buf.extend((json.dumps(idx_row, separators=(",", ":")) + "\n").encode("utf-8"))
            offset += len(data_line)
        # Flush the full data payload before writing index offsets so concurrent
        # dashboard readers never observe an index entry pointing past EOF.
        data_f.write(data_buf)
        data_f.flush()
        idx_f.write(idx_buf)
        idx_f.flush()
    return len(pending)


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
        max_pending_step_lag: int = 16,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.producer = producer
        self.drop_failed_trajectories = drop_failed_trajectories
        self.advantage_config = advantage_config
        self.max_pending_step_lag = max(0, int(max_pending_step_lag))
        self._lock = threading.Lock()
        # id(traj_group) -> (recorded_step, list[list[trace_id]], weakref.ref[TrajectoryGroup])
        self._pending: dict[
            int, tuple[int, list[list[str]], weakref.ref[TrajectoryGroup]]
        ] = {}

    def record_group(
        self,
        step: int,
        traj_group: TrajectoryGroup,
        surviving_episodes: Sequence[vf.Episode],
    ) -> None:
        key = id(traj_group)
        ref = weakref.ref(traj_group)
        episode_trace_ids = [
            [trace.id for trace in ep.traces if trace.id]
            for ep in surviving_episodes
        ]
        with self._lock:
            dead_keys = [k for k, (_, _, r) in self._pending.items() if r() is None]
            for k in dead_keys:
                self._pending.pop(k, None)
            self._pending[key] = (int(step), episode_trace_ids, ref)

    def commit_batch(
        self,
        step: int,
        trajectory_groups: Sequence[TrajectoryGroup],
        *,
        ship_time: float | None = None,
    ) -> int:
        matched: list[tuple[TrajectoryGroup, list[list[str]]]] = []
        with self._lock:
            for tg in trajectory_groups:
                rec = self._pending.pop(id(tg), None)
                if rec is not None and rec[2]() is tg:
                    matched.append((tg, rec[1]))
            # Prune GC'd (dropped/constant-reward/stale) or aged-out pending records
            # while retaining live in-flight cross-step groups for async training.
            prune_before = step - self.max_pending_step_lag
            dead_keys = [
                k
                for k, (rec_step, _, ref) in self._pending.items()
                if ref() is None or rec_step < prune_before
            ]
            for k in dead_keys:
                self._pending.pop(k, None)

        entries: list[tuple[str, float]] = []
        for tg, episode_trace_ids in matched:
            if not episode_trace_ids:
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
            for trace_ids, adv, m in zip(episode_trace_ids, advantages, tg.metrics_G):
                if self.drop_failed_trajectories and bool(m) and float(m.get("rollout_failed", 0.0)) > 0.0:
                    continue
                for trace_id in trace_ids:
                    entries.append((trace_id, adv))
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



_STEP_GROUP_PREFIX = "step"


def _extract_episode_step(line: bytes) -> int | None:
    """Return the integer step associated with one ``traces.jsonl`` line, or None."""
    try:
        rec = json.loads(line)
    except Exception:
        return None
    if not isinstance(rec, dict):
        return None
    group = rec.get("group")
    if isinstance(group, dict):
        gid = group.get("id")
        if isinstance(gid, str) and gid.startswith(_STEP_GROUP_PREFIX):
            colon = gid.find(":")
            if colon > len(_STEP_GROUP_PREFIX):
                num = gid[len(_STEP_GROUP_PREFIX):colon]
                if num.isdigit():
                    return int(num)
    traces = rec.get("traces")
    if isinstance(traces, list):
        for tr in traces:
            if not isinstance(tr, dict):
                continue
            info = tr.get("info")
            if not isinstance(info, dict):
                continue
            for key in ("dispatch", "arrival"):
                meta = info.get(key)
                if isinstance(meta, dict) and isinstance(meta.get("step"), int):
                    return int(meta["step"])
    return None


def prune_stale_traces_on_resume(run_dir: Path, start_step: int) -> tuple[int, int]:
    """Atomically drop ``traces.jsonl`` entries with ``step >= start_step`` on resume.

    When a training run resumes from checkpoint ``batch == start_step`` (meaning
    steps ``0 .. start_step - 1`` committed), any episodes written by an aborted
    attempt at ``step >= start_step`` are stale and pollute the dashboard's
    Traces view. Streaming line-by-line avoids loading multi-GB trace logs into
    RAM, and the file is only rewritten if at least one stale or truncated
    trailing line is found.

    Returns ``(pruned_count, kept_count)``.
    """
    traces_path = run_dir / "traces.jsonl"
    if not traces_path.is_file() or traces_path.stat().st_size == 0:
        return 0, 0

    tmp_path = run_dir / f".traces.jsonl.prune.{os.getpid()}.tmp"
    pruned = 0
    kept = 0
    try:
        with traces_path.open("rb") as src, tmp_path.open("wb") as dst:
            for raw in src:
                stripped = raw.strip()
                if not stripped:
                    pruned += 1
                    continue
                step = _extract_episode_step(stripped)
                if step is None:
                    # Drop truncated/corrupt JSON lines from a hard crash, but keep
                    # valid non-stepped records (e.g. standalone eval episodes).
                    try:
                        json.loads(stripped)
                    except Exception:
                        pruned += 1
                        continue
                    dst.write(raw if raw.endswith(b"\n") else raw + b"\n")
                    kept += 1
                elif step >= start_step:
                    pruned += 1
                else:
                    dst.write(raw if raw.endswith(b"\n") else raw + b"\n")
                    kept += 1
        if pruned > 0:
            os.replace(tmp_path, traces_path)
            # Also remove any dashboard sidecar summary cache if present.
            for sidecar in run_dir.glob("traces.jsonl.*"):
                if sidecar.name.endswith((".summaries", ".offsets", ".cache", ".idx")):
                    try:
                        sidecar.unlink()
                    except OSError:
                        pass
        else:
            tmp_path.unlink(missing_ok=True)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return pruned, kept
