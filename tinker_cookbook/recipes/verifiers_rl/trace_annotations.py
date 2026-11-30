"""Prime-RL-compatible trace arrival stamping and batch annotation writer.

Writes post-hoc batch annotations using the standard append-only file monitor
layout read natively by ``prime-rl dashboard``::

    <run_dir>/monitors/file/traces/annotations/<producer>/00000.jsonl
    <run_dir>/monitors/file/traces/annotations/<producer>.index.jsonl

No runtime dependency on ``prime_rl`` is required. Both live RL training and the
historical backfill CLI share :func:`append_step_annotations`, guaranteeing one
identical on-disk schema.
"""

from __future__ import annotations

import argparse
import collections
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


def _group_advantages(rewards: Sequence[float]) -> list[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [float(r) - mean for r in rewards]


class BatchAnnotationTracker:
    """Buffers per-group surviving episodes and flushes them only when a batch ships.

    Holding writes until :meth:`commit_batch` preserves Prime-RL's exact
    ``shipped batch`` semantics: groups dropped by infra failures and partial
    batches interrupted by Ctrl-C never pollute the dashboard's ``STEP`` view.
    """

    def __init__(self, run_dir: Path, *, producer: str = DEFAULT_PRODUCER) -> None:
        self.run_dir = Path(run_dir)
        self.producer = producer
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
            rewards = tg.get_total_rewards()
            advantages = _group_advantages(rewards)
            for ep, adv in zip(episodes, advantages):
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


def _trace_end_time(trace: dict[str, Any]) -> float:
    timing = trace.get("timing")
    if not isinstance(timing, dict):
        return 0.0
    end = timing.get("start") if isinstance(timing.get("start"), (int, float)) else 0.0
    for value in timing.values():
        if isinstance(value, dict) and isinstance(value.get("end"), (int, float)):
            end = max(end, float(value["end"]))
    return float(end)


def _trace_is_infra_error(rec: dict[str, Any], infra_error_types: frozenset[str]) -> bool:
    for err in rec.get("errors") or []:
        if isinstance(err, dict) and err.get("type") in infra_error_types:
            return True
    for trace in rec.get("traces") or []:
        for err in trace.get("errors") or []:
            if isinstance(err, dict) and err.get("type") in infra_error_types:
                return True
    return False


def backfill_run_annotations(
    run_dir: Path,
    *,
    producer: str = DEFAULT_PRODUCER,
    dry_run: bool = False,
) -> dict[int, dict[str, int]]:
    """Backfill standard batch annotations for completed historical steps of a cookbook run.

    Aligns each ``iteration_XXXXXX/train_rollout_summaries.jsonl`` against the run's
    root ``traces.jsonl`` within each step's completion window using
    ``(task, reward, turns, output_tokens)`` fingerprints and excluding infra-errored
    episodes. Idempotent and safe to run while a live training process appends to
    ``traces.jsonl``.
    """
    from tinker_cookbook.recipes.verifiers_rl.verifiers_env import _INFRA_ERROR_TYPES

    run_dir = Path(run_dir)
    traces_path = run_dir / "traces.jsonl"
    metrics_path = run_dir / "metrics.jsonl"
    if not traces_path.is_file():
        raise FileNotFoundError(f"traces.jsonl not found under {run_dir}")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.jsonl not found under {run_dir}")

    completed_steps: list[int] = []
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = row.get("step")
        if isinstance(step, int) and (run_dir / f"iteration_{step:06d}" / "train_rollout_summaries.jsonl").is_file():
            completed_steps.append(step)
    completed_steps = sorted(set(completed_steps))

    # Single sequential pass over traces.jsonl (safe while a writer appends at EOF:
    # ignore a partial trailing line without a newline).
    trace_records: list[dict[str, Any]] = []
    with traces_path.open("rb") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.endswith(b"\n"):
                break
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            traces = rec.get("traces") or []
            if not traces:
                continue
            t0 = traces[0]
            trace_id = t0.get("id")
            if not trace_id:
                continue
            is_infra = _trace_is_infra_error(rec, _INFRA_ERROR_TYPES)
            task_name = ((rec.get("task") or {}).get("data") or {}).get("name")
            trace_records.append(
                {
                    "line": line_no,
                    "trace_id": trace_id,
                    "task": task_name,
                    "reward": round(float(t0.get("reward") or 0.0), 6),
                    "turns": int(rec.get("num_turns") or 0),
                    "output_tokens": int(rec.get("num_output_tokens") or 0),
                    "end": _trace_end_time(t0),
                    "is_infra": is_infra,
                }
            )

    used_lines: set[int] = set()
    prev_end_t = 0.0
    report: dict[int, dict[str, int]] = {}

    for step in completed_steps:
        summary_path = run_dir / f"iteration_{step:06d}" / "train_rollout_summaries.jsonl"
        summary_rows = [json.loads(l) for l in summary_path.read_text().splitlines() if l.strip()]
        ship_time = summary_path.stat().st_mtime
        window_end = ship_time + 2.0

        cands = [
            t
            for t in trace_records
            if t["line"] not in used_lines and prev_end_t < t["end"] <= window_end
        ]

        # Sort non-infra candidates ahead of infra-errored ones so surviving
        # rollouts always win over resampled/dropped infra failures, while
        # historical runs predating an infra-error rule (e.g. BuildError) still
        # match their recorded 0-turn summary rows cleanly.
        cands.sort(key=lambda t: (t["is_infra"], t["line"]))

        # Multi-tier matching from strictest fingerprint to looser tie-breakers.
        by_strict: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        by_turns: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        by_task_rew: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        for t in cands:
            by_strict[(t["task"], t["reward"], t["turns"], t["output_tokens"])].append(t)
            by_turns[(t["task"], t["reward"], t["turns"])].append(t)
            by_task_rew[(t["task"], t["reward"])].append(t)

        def _claim(t: dict[str, Any]) -> None:
            used_lines.add(t["line"])
            by_strict[(t["task"], t["reward"], t["turns"], t["output_tokens"])].remove(t)
            by_turns[(t["task"], t["reward"], t["turns"])].remove(t)
            by_task_rew[(t["task"], t["reward"])].remove(t)

        # Group summary rows by group_idx to compute exact GRPO advantages.
        groups_by_idx: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in summary_rows:
            groups_by_idx[int(r["group_idx"])].append(r)

        entries: list[tuple[str, float]] = []
        exact_turns = 0
        fallback = 0
        unmatched = 0

        for g_idx in sorted(groups_by_idx):
            g_rows = groups_by_idx[g_idx]
            rewards = [float(r["final_reward"]) for r in g_rows]
            advantages = _group_advantages(rewards)
            for r, adv in zip(g_rows, advantages):
                task = r["tags"][0] if r.get("tags") else None
                rew = round(float(r["final_reward"]), 6)
                turns = len(r.get("steps") or [])
                ac_sum = sum(int(s.get("ac_len") or 0) for s in (r.get("steps") or []))

                picked: dict[str, Any] | None = None
                if by_strict[(task, rew, turns, ac_sum)]:
                    picked = by_strict[(task, rew, turns, ac_sum)][0]
                    exact_turns += 1
                elif by_turns[(task, rew, turns)]:
                    picked = by_turns[(task, rew, turns)][0]
                    exact_turns += 1
                elif by_task_rew[(task, rew)]:
                    picked = by_task_rew[(task, rew)][0]
                    fallback += 1

                if picked is None:
                    unmatched += 1
                    continue
                _claim(picked)
                entries.append((picked["trace_id"], adv))

        written = (
            len(entries)
            if dry_run
            else append_step_annotations(
                run_dir,
                step=step,
                entries=entries,
                producer=producer,
                ship_time=ship_time,
                skip_existing=True,
            )
        )
        report[step] = {
            "expected": len(summary_rows),
            "matched": len(entries),
            "exact_turns": exact_turns,
            "fallback": fallback,
            "unmatched": unmatched,
            "written": written,
        }
        prev_end_t = window_end

    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Prime-RL trace annotations for a cookbook run.")
    parser.add_argument("run_dir", type=Path, help="Path to the tinker-cookbook run directory")
    parser.add_argument("--producer", default=DEFAULT_PRODUCER, help="Annotation producer name")
    parser.add_argument("--dry-run", action="store_true", help="Report matches without writing files")
    args = parser.parse_args()

    report = backfill_run_annotations(args.run_dir, producer=args.producer, dry_run=args.dry_run)
    for step, stats in sorted(report.items()):
        print(
            f"step={step:2d} matched={stats['matched']:3d}/{stats['expected']:3d} "
            f"(exact_turns={stats['exact_turns']}, fallback={stats['fallback']}, "
            f"unmatched={stats['unmatched']}, written={stats['written']})"
        )


if __name__ == "__main__":
    _main()
