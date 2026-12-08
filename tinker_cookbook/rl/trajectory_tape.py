"""Replayable Trajectory Dataflow (RTD) — immutable trajectory tape recorder & replayer.

Persists the exact, non-reconstructible rollout and external-environment facts for
every RL step (raw observation token chunks, sampled action token IDs, exact
sampling logprobs, per-turn & group rewards, stop reasons, metrics, logs, and
group tags) as immutable, gzip-compressed, SHA-256-verified per-step artifacts.

This isolates training, loss/MIS ablations, and reward-bug fixes from external
sandbox and inference nondeterminism:

1. **Record** (``record_trajectory_tape=True``): writes ``step_NNNNNN.json.gz``
   atomically under ``<log_path>/trajectory_tape/`` right after rollouts finish
   (before constant-reward filtering so offline rescoring never loses groups).
2. **Replay** (``replay_trajectory_tape_path=...``): skips live sampling and
   external sandboxes completely, feeding the recorded ``TrajectoryGroup``s back
   into the standard advantage/assembly/training pipeline.
3. **Offline Rescore** (``replay_rescore_fn="pkg.mod:fn"`` or callable): recomputes
   rewards (or filters bad groups) on recorded trajectories without re-running
   sandboxes or inference.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import logging
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tinker

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.utils.misc_utils import safezip

logger = logging.getLogger(__name__)

TAPE_SCHEMA_VERSION = 1
TAPE_DIRNAME = "trajectory_tape"
TAPE_MANIFEST_FILENAME = "manifest.json"

RescoreFn = Callable[[int, int, list[str], TrajectoryGroup], TrajectoryGroup | None]


def _step_filename(step: int) -> str:
    return f"step_{step:06d}.json.gz"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_json_safe(v) for v in value]
        try:
            return sorted(items)
        except TypeError:
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False))
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _serialize_model_input(model_input: tinker.ModelInput) -> dict[str, Any]:
    """Serialize a ``tinker.ModelInput`` losslessly (fast-path for text chunks)."""
    chunks_out: list[dict[str, Any]] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, tinker.EncodedTextChunk) or (
            hasattr(chunk, "tokens") and not hasattr(chunk, "data")
        ):
            chunks_out.append({"type": "encoded_text", "tokens": [int(t) for t in chunk.tokens]})
        elif hasattr(chunk, "model_dump"):
            chunks_out.append(chunk.model_dump(mode="json"))
        else:
            raise TypeError(f"Unsupported ModelInput chunk type for trajectory tape: {type(chunk)!r}")
    return {"chunks": chunks_out}


def _deserialize_model_input(payload: dict[str, Any]) -> tinker.ModelInput:
    raw_chunks = payload.get("chunks", [])
    chunks = []
    for chunk in raw_chunks:
        if chunk.get("type") == "encoded_text":
            chunks.append(tinker.EncodedTextChunk(tokens=[int(t) for t in chunk["tokens"]]))
        else:
            # Fallback to tinker.ModelInput Pydantic validation for non-text chunks (e.g., images)
            return tinker.ModelInput.model_validate(payload)
    return tinker.ModelInput(chunks=chunks)


def _serialize_transition(transition: Transition) -> dict[str, Any]:
    return {
        "ob": _serialize_model_input(transition.ob),
        "ac_tokens": [int(t) for t in transition.ac.tokens],
        "ac_logprobs": (
            [float(lp) for lp in transition.ac.maybe_logprobs]
            if transition.ac.maybe_logprobs is not None
            else None
        ),
        "reward": float(transition.reward),
        "episode_done": bool(transition.episode_done),
        "metrics": _json_safe(transition.metrics),
        "logs": _json_safe(transition.logs),
    }


def _deserialize_transition(payload: dict[str, Any]) -> Transition:
    return Transition(
        ob=_deserialize_model_input(payload["ob"]),
        ac=TokensWithLogprobs(
            tokens=[int(t) for t in payload["ac_tokens"]],
            maybe_logprobs=(
                [float(lp) for lp in payload["ac_logprobs"]]
                if payload.get("ac_logprobs") is not None
                else None
            ),
        ),
        reward=float(payload["reward"]),
        episode_done=bool(payload["episode_done"]),
        metrics=dict(payload.get("metrics") or {}),
        logs=dict(payload.get("logs") or {}),
    )


def serialize_trajectory_group(
    trajectory_group: TrajectoryGroup,
    *,
    tags: Sequence[str] = (),
    sampling_client_step: int | None = None,
) -> dict[str, Any]:
    """Convert a ``TrajectoryGroup`` into a JSON-serializable immutable dict."""
    trajs = [
        {
            "transitions": [_serialize_transition(tr) for tr in traj.transitions],
            "final_ob": _serialize_model_input(traj.final_ob),
            "stop_reason": traj.stop_reason,
        }
        for traj in trajectory_group.trajectories_G
    ]
    return {
        "tags": [str(t) for t in tags],
        "sampling_client_step": sampling_client_step,
        "trajectories": trajs,
        "final_rewards": [float(r) for r in trajectory_group.final_rewards_G],
        "metrics": [_json_safe(m) for m in trajectory_group.metrics_G],
    }


def deserialize_trajectory_group(payload: dict[str, Any]) -> tuple[TrajectoryGroup, list[str], int | None]:
    """Reconstruct ``(TrajectoryGroup, tags, sampling_client_step)`` from tape dict."""
    trajs = [
        Trajectory(
            transitions=[_deserialize_transition(tr) for tr in t["transitions"]],
            final_ob=_deserialize_model_input(t["final_ob"]),
            stop_reason=t.get("stop_reason"),
        )
        for t in payload["trajectories"]
    ]
    tg = TrajectoryGroup(
        trajectories_G=trajs,
        final_rewards_G=[float(r) for r in payload["final_rewards"]],
        metrics_G=[dict(m or {}) for m in payload["metrics"]],
    )
    tags = [str(t) for t in payload.get("tags") or ()]
    sampling_step = payload.get("sampling_client_step")
    return tg, tags, (int(sampling_step) if sampling_step is not None else None)


class ReplayEnvGroupBuilder(EnvGroupBuilder):
    """Lightweight tag-preserving ``EnvGroupBuilder`` used during offline tape replay."""

    def __init__(self, tags: Sequence[str]):
        self._tags = [str(t) for t in tags]

    async def make_envs(self) -> Sequence[Env]:
        return []

    def logging_tags(self) -> list[str]:
        return list(self._tags)


@dataclass(frozen=True)
class TapeStepRecord:
    """One immutable recorded RL training step loaded from a trajectory tape."""

    step: int
    skipped: bool
    trajectory_groups: list[TrajectoryGroup]
    tags_per_group: list[list[str]]
    sampling_client_steps: list[int | None]
    metadata: dict[str, Any]

    def make_builders(self) -> list[ReplayEnvGroupBuilder]:
        return [ReplayEnvGroupBuilder(tags) for tags in self.tags_per_group]


def _canonical_body_sha256(body: dict[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


class TrajectoryTapeWriter:
    """Writes immutable per-step ``step_NNNNNN.json.gz`` files + ``manifest.json``."""

    def __init__(self, tape_dir: str | Path, *, metadata: dict[str, Any] | None = None):
        self.tape_dir = Path(tape_dir)
        self.tape_dir.mkdir(parents=True, exist_ok=True)
        self._metadata = _json_safe(metadata or {})
        self._manifest_path = self.tape_dir / TAPE_MANIFEST_FILENAME
        self._recorded_steps: dict[int, str] = {}
        if self._manifest_path.is_file():
            try:
                existing = json.loads(self._manifest_path.read_text(encoding="utf-8"))
                for k, v in (existing.get("steps") or {}).items():
                    self._recorded_steps[int(k)] = str(v)
            except Exception:
                logger.warning("Failed to read existing trajectory tape manifest; rebuilding", exc_info=True)
        self._write_manifest()

    def write_step(
        self,
        *,
        step: int,
        trajectory_groups: Sequence[TrajectoryGroup],
        tags_per_group: Sequence[Sequence[str]],
        sampling_client_steps: Sequence[int | None] | None = None,
        skipped: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist one step's trajectory groups with SHA-256 integrity digest."""
        if sampling_client_steps is None:
            sampling_client_steps = [step] * len(trajectory_groups)
        groups_payload = [
            serialize_trajectory_group(tg, tags=tags, sampling_client_step=samp_step)
            for tg, tags, samp_step in safezip(trajectory_groups, tags_per_group, sampling_client_steps)
        ]
        body = {
            "schema_version": TAPE_SCHEMA_VERSION,
            "step": int(step),
            "skipped": bool(skipped),
            "groups": groups_payload,
            "metadata": _json_safe(metadata or {}),
        }
        digest = _canonical_body_sha256(body)
        envelope = {
            "schema_version": TAPE_SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "payload_sha256": digest,
            "body": body,
        }
        out_path = self.tape_dir / _step_filename(step)
        compressed = gzip.compress(
            json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode("utf-8"),
            compresslevel=3,
        )
        _atomic_write_bytes(out_path, compressed)
        self._recorded_steps[int(step)] = digest
        self._write_manifest()
        return out_path

    def _write_manifest(self) -> None:
        manifest = {
            "schema_version": TAPE_SCHEMA_VERSION,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": self._metadata,
            "steps": {str(k): self._recorded_steps[k] for k in sorted(self._recorded_steps)},
        }
        _atomic_write_bytes(
            self._manifest_path,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )


class TrajectoryTapeReader:
    """Reads and SHA-256-verifies immutable steps from a recorded trajectory tape."""

    def __init__(self, tape_dir: str | Path, *, verify_checksums: bool = True):
        raw_path = Path(tape_dir).expanduser()
        # Convenience: accept either <log_path>/trajectory_tape or <log_path> directly
        if not raw_path.is_dir():
            raise FileNotFoundError(f"Trajectory tape directory not found: {raw_path}")
        if (raw_path / TAPE_DIRNAME).is_dir() and not (raw_path / TAPE_MANIFEST_FILENAME).is_file():
            raw_path = raw_path / TAPE_DIRNAME
        self.tape_dir = raw_path
        self.verify_checksums = verify_checksums
        self.manifest: dict[str, Any] = {}
        manifest_path = self.tape_dir / TAPE_MANIFEST_FILENAME
        if manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def available_steps(self) -> list[int]:
        steps: set[int] = set()
        for path in self.tape_dir.glob("step_*.json.gz"):
            stem = path.name.removeprefix("step_").removesuffix(".json.gz")
            if stem.isdigit():
                steps.add(int(stem))
        return sorted(steps)

    def num_steps(self) -> int:
        steps = self.available_steps()
        return (steps[-1] + 1) if steps else 0

    def load_step(self, step: int) -> TapeStepRecord:
        path = self.tape_dir / _step_filename(step)
        if not path.is_file():
            raise FileNotFoundError(f"Trajectory tape missing step {step}: {path}")
        envelope = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
        version = envelope.get("schema_version")
        if version != TAPE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported trajectory tape schema_version={version!r} in {path}")
        body = envelope["body"]
        if self.verify_checksums:
            expected = envelope.get("payload_sha256")
            actual = _canonical_body_sha256(body)
            if expected != actual:
                raise ValueError(
                    f"Trajectory tape checksum mismatch for step {step} ({path}): "
                    f"expected {expected}, got {actual}"
                )
        tgs: list[TrajectoryGroup] = []
        tags_list: list[list[str]] = []
        samp_steps: list[int | None] = []
        for g in body["groups"]:
            tg, tags, samp_step = deserialize_trajectory_group(g)
            tgs.append(tg)
            tags_list.append(tags)
            samp_steps.append(samp_step)
        return TapeStepRecord(
            step=int(body["step"]),
            skipped=bool(body.get("skipped", False)),
            trajectory_groups=tgs,
            tags_per_group=tags_list,
            sampling_client_steps=samp_steps,
            metadata=dict(body.get("metadata") or {}),
        )

    def iter_steps(self, start_step: int = 0, end_step: int | None = None) -> Iterator[TapeStepRecord]:
        for step in self.available_steps():
            if step < start_step:
                continue
            if end_step is not None and step >= end_step:
                break
            yield self.load_step(step)


def load_rescore_fn(spec: str | RescoreFn | None) -> RescoreFn | None:
    """Resolve a ``'package.module:function'`` spec or callable for offline tape rescoring."""
    if spec is None or callable(spec):
        return spec
    if ":" not in spec:
        raise ValueError(f"replay_rescore_fn must be 'module.path:func_name', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    if not callable(fn):
        raise TypeError(f"replay_rescore_fn {spec!r} resolved to non-callable {type(fn).__name__}")
    return fn


def apply_rescore_to_step(record: TapeStepRecord, rescore_fn: RescoreFn) -> TapeStepRecord:
    """Apply an offline ``rescore_fn`` to every group in ``record``, dropping ``None`` groups."""
    new_tgs: list[TrajectoryGroup] = []
    new_tags: list[list[str]] = []
    new_samp: list[int | None] = []
    for group_idx, (tg, tags, samp_step) in enumerate(
        safezip(record.trajectory_groups, record.tags_per_group, record.sampling_client_steps)
    ):
        updated = rescore_fn(record.step, group_idx, list(tags), tg)
        if updated is not None:
            new_tgs.append(updated)
            new_tags.append(list(tags))
            new_samp.append(samp_step)
    return TapeStepRecord(
        step=record.step,
        skipped=record.skipped or not new_tgs,
        trajectory_groups=new_tgs,
        tags_per_group=new_tags,
        sampling_client_steps=new_samp,
        metadata=dict(record.metadata),
    )


def rescore_trajectory_tape(
    src_tape_dir: str | Path,
    dst_tape_dir: str | Path,
    rescore_fn: str | RescoreFn,
) -> dict[str, Any]:
    """Offline utility: rescore an entire recorded tape into a new immutable tape directory.

    Returns summary statistics comparing original vs rescored mean rewards and
    dropped groups, without running any model inference or external sandboxes.
    """
    fn = load_rescore_fn(rescore_fn)
    assert fn is not None
    reader = TrajectoryTapeReader(src_tape_dir)
    writer = TrajectoryTapeWriter(
        dst_tape_dir,
        metadata={
            "rescored_from": str(reader.tape_dir),
            "source_manifest": reader.manifest,
        },
    )
    orig_rewards: list[float] = []
    new_rewards: list[float] = []
    groups_in = 0
    groups_out = 0
    steps_processed = 0
    for rec in reader.iter_steps():
        steps_processed += 1
        groups_in += len(rec.trajectory_groups)
        for tg in rec.trajectory_groups:
            orig_rewards.extend(tg.get_total_rewards())
        updated = apply_rescore_to_step(rec, fn)
        groups_out += len(updated.trajectory_groups)
        for tg in updated.trajectory_groups:
            new_rewards.extend(tg.get_total_rewards())
        writer.write_step(
            step=updated.step,
            trajectory_groups=updated.trajectory_groups,
            tags_per_group=updated.tags_per_group,
            sampling_client_steps=updated.sampling_client_steps,
            skipped=updated.skipped,
            metadata=updated.metadata,
        )
    return {
        "steps_processed": steps_processed,
        "groups_in": groups_in,
        "groups_out": groups_out,
        "groups_dropped": groups_in - groups_out,
        "orig_mean_reward": (sum(orig_rewards) / len(orig_rewards)) if orig_rewards else 0.0,
        "new_mean_reward": (sum(new_rewards) / len(new_rewards)) if new_rewards else 0.0,
    }
