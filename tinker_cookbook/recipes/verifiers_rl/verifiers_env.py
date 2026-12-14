"""Bridge between the verifiers v1 stack and the tinker RL data model.

An environment is a ``vf.Env`` (taskset + agents + episode shape). One tinker
group = one ``vf.Task`` rolled out ``group_size`` times, each rollout a
``vf.Episode`` whose single agent trace carries the sampled token IDs and
logprobs on its message graph. ``convert_episodes_to_trajectory_group`` turns
those into a ``TrajectoryGroup``.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from contextvars import ContextVar

import chz
import tinker
import verifiers.v1 as vf

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.utils.determinism import derive_seed
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    Trajectory,
    TrajectoryGroup,
    Transition,
)

logger = logging.getLogger(__name__)

_vf_env_ctx: ContextVar[vf.Env | None] = ContextVar("vf_env", default=None)


def set_vf_env(env: vf.Env) -> None:
    """Set the verifiers environment for the current context."""
    _vf_env_ctx.set(env)


def get_vf_env() -> vf.Env | None:
    """Get the verifiers environment from the current context."""
    return _vf_env_ctx.get()


_batch_annotation_tracker_ctx: ContextVar[object | None] = ContextVar(
    "_batch_annotation_tracker_ctx", default=None
)


def set_batch_annotation_tracker(tracker: object | None) -> None:
    """Register the active batch annotation tracker in the current context."""
    _batch_annotation_tracker_ctx.set(tracker)


def get_batch_annotation_tracker() -> object | None:
    """Get the active batch annotation tracker from the current context."""
    return _batch_annotation_tracker_ctx.get()


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_vf_env(vf_env_id: str, vf_env_args: dict | None = None) -> vf.Env:
    """Load a verifiers environment for the installed taskset ``vf_env_id``.

    ``vf_env_args`` is raw ``vf.EnvConfig`` data merged over the taskset id —
    e.g. ``{"agent": {"harness": {"id": "null"}}}`` to run a plain chat agent,
    or ``{"taskset": {"task": {...}}}`` for per-task config.
    """
    raw = _deep_merge({"taskset": {"id": vf_env_id}}, vf_env_args or {})
    return vf.load_environment(vf.resolve_env_config(raw))


_VF_STOP_CONDITION_MAP: dict[str, str] = {
    "max_output_tokens": "length",
    "max_total_tokens": "max_tokens",
    "max_tokens_exceeded": "max_tokens",
    "max_turn_tokens": "length",
    "max_input_tokens": "context_overflow",
    "prompt_too_long": "context_overflow",
    "context_length_exceeded": "context_overflow",
    "compaction_failed": "context_overflow",
    "max_turns": "max_turns",
    "agent_timeout": "timeout",
    "agent_completed": "completed",
}

_POLICY_OVERFLOW_STOP_CONDITIONS = frozenset(
    {"prompt_too_long", "max_input_tokens", "context_length_exceeded", "compaction_failed"}
)
_INFRA_TIMEOUT_STOP_CONDITIONS = frozenset(
    {"setup_timeout", "finalize_timeout", "scoring_timeout"}
)


def _has_non_provider_error(trace: vf.Trace) -> bool:
    """Return True if ``trace.errors`` records any non-provider failure (sandbox/task/harness/etc.)."""
    return any(
        getattr(err, "type", None) != "ProviderError"
        for err in (getattr(trace, "errors", None) or ())
    )


def _finish_reason_to_stop_reason(finish_reason: str | None) -> tinker.StopReason | None:
    if finish_reason == "length":
        return "length"
    if isinstance(finish_reason, str) and finish_reason:
        return "stop"
    return None


def _resolve_trace_stop_reason(
    trace: vf.Trace,
    turn_stop_reasons: Sequence[tinker.StopReason | None],
) -> str | None:
    sc = getattr(trace, "stop_condition", None)
    if isinstance(sc, str) and sc:
        return _VF_STOP_CONDITION_MAP.get(sc, sc)
    if any(sr == "length" for sr in turn_stop_reasons) or bool(
        getattr(trace, "is_truncated", False)
    ):
        return "length"
    return None


def _trace_metrics(trace: vf.Trace, failed: bool = False) -> Metrics:
    metrics: Metrics = {
        name: float(value) for name, value in trace.metrics.items() if value is not None
    }
    if failed:
        metrics["rollout_failed"] = 1.0
    return metrics


def _episode_to_trajectory(episode: vf.Episode) -> tuple[Trajectory, float, Metrics]:
    """One episode -> (trajectory, final reward, metrics).

    Verifiers intends every trainable branch of a trace to be trained: context
    summarization hands the task to a fresh agent instance ("Briefly continue
    this task"), so a long rollout legitimately carries several root-to-leaf
    paths, all of them the policy's own actions. They are folded into ONE
    trajectory (the group therefore keeps exactly ``group_size`` trajectories,
    so reward centering stays correct) and ``trajectory_to_data`` splits it into
    one datum per non-prefix segment, every datum sharing this episode's
    advantage. Nodes shared by two branches (a forked turn) are emitted once, so
    each sampled token is trained exactly once, with its true context.

    A failed episode (not ``ok``, no trace, a trace that is not ``ok``, or a
    trace with no sampled tokens) becomes an empty trajectory with a one-hot
    ``rollout_failed`` metric: it contributes no training tokens but stays in
    the group, so reward centering sees the failure instead of the group
    silently shrinking. Something this recipe cannot train (a non-trainable
    agent, or a trace whose only branches are non-trainable) is rejected rather
    than skipped, for the same reason; a non-trainable branch beside the real
    path is excluded, as verifiers intends.
    """
    failed = Trajectory(
        transitions=[
            Transition(
                ob=tinker.ModelInput.empty(),
                ac=TokensWithLogprobs(tokens=[], maybe_logprobs=[]),
                reward=0.0,
                episode_done=True,
            )
        ],
        final_ob=tinker.ModelInput.empty(),
    )
    if not episode.traces:
        return failed, 0.0, {"rollout_failed": 1.0}
    if len(episode.traces) > 1:
        raise ValueError(
            f"episode carries {len(episode.traces)} agent traces; this recipe trains "
            "single-agent verifiers environments (one trace per episode)"
        )
    trace = episode.traces[0]
    if not trace.agent.trainable:
        raise ValueError(
            f"trace from agent {trace.agent.name!r} is not trainable; this recipe trains "
            "single-agent verifiers environments whose one agent is the policy"
        )
    sc = getattr(trace, "stop_condition", None)
    if sc in _INFRA_TIMEOUT_STOP_CONDITIONS:
        # Verifier/infra timed out before grading completed; treat as rollout_failed
        # rather than a spurious 0.0 policy failure.
        return failed, trace.reward, _trace_metrics(trace, failed=True)
    is_policy_overflow = sc in _POLICY_OVERFLOW_STOP_CONDITIONS
    if not episode.ok or not trace.ok:
        if not is_policy_overflow or _has_non_provider_error(trace):
            return failed, trace.reward, _trace_metrics(trace, failed=True)
        # Endogenous policy context overflow: keep sampled turns in training with
        # reward=0.0 (rollout_failed=0.0) so repetition/bloat receives negative
        # advantage instead of survivorship-bias exclusion. If no trainable turns
        # were sampled (e.g. initial prompt already exceeded limit), mark failed.
        failed = Trajectory(
            transitions=failed.transitions,
            final_ob=failed.final_ob,
            stop_reason="context_overflow",
        )
    # verifiers marks a rejected compaction attempt (a leaf the harness never
    # resumed from) as a non-trainable branch; those are not training data.
    branches = [b for b in trace.branches if b.trainable]
    if not branches:
        if trace.branches:
            logger.warning(
                "trace's only branches (%d) are non-trainable compaction attempts; "
                "marking episode as rollout_failed instead of aborting group",
                len(trace.branches),
            )
        return failed, trace.reward, _trace_metrics(trace, failed=True)

    # Map each sampled MessageNode identity -> ModelCall.finish_reason when recorded.
    call_finish_by_node_id: dict[int, str | None] = {}
    trace_nodes = getattr(trace, "nodes", None) or ()
    for call in getattr(trace, "calls", None) or ():
        if getattr(call, "error", None) is not None:
            continue
        node_idx = getattr(call, "node", None)
        if node_idx is not None and 0 <= node_idx < len(trace_nodes):
            call_finish_by_node_id[id(trace_nodes[node_idx])] = getattr(
                call, "finish_reason", None
            )

    # Walk every branch. Each branch has its own context (a handoff branch starts
    # from the summary prompt), and a node shared with an earlier branch is only
    # emitted the first time it is seen.
    spans: list[tuple[list[int], list[int], list[float], tinker.StopReason | None]] = []
    emitted: set[int] = set()
    for branch in branches:
        context: list[int] = []
        for node in branch.nodes:
            # verifiers stores per-token streams as numpy arrays; tinker takes lists.
            token_ids, mask, node_logprobs = (
                node.token_ids.tolist(),
                node.mask.tolist(),
                node.logprobs.tolist(),
            )
            num_sampled = sum(mask)
            if not node.sampled or num_sampled == 0:
                context.extend(token_ids)
                continue
            if not all(mask[len(mask) - num_sampled :]):
                raise ValueError(
                    "sampled tokens are not a suffix of the assistant node; cannot map "
                    "this trace onto (observation, action) transitions"
                )
            if len(node_logprobs) != num_sampled:
                raise ValueError(
                    f"assistant node carries {len(node_logprobs)} logprobs for {num_sampled} "
                    "sampled tokens; the generate endpoint must return one logprob per token"
                )
            if id(node) not in emitted:
                emitted.add(id(node))
                scaffold = token_ids[: len(token_ids) - num_sampled]
                sampled = token_ids[len(token_ids) - num_sampled :]
                turn_stop_reason = _finish_reason_to_stop_reason(
                    call_finish_by_node_id.get(id(node))
                )
                spans.append((context + scaffold, sampled, node_logprobs, turn_stop_reason))
            context.extend(token_ids)

    if not spans:
        return failed, trace.reward, _trace_metrics(trace, failed=True)
    if len(branches) > 1:
        logger.info(
            "trace carries %d trainable branches; folding %d sampled spans into one "
            "trajectory (one datum per segment)",
            len(branches),
            len(spans),
        )
    transitions = [
        Transition(
            ob=tinker.ModelInput.from_ints(observation),
            ac=TokensWithLogprobs(
                tokens=action,
                maybe_logprobs=logprobs,
                stop_reason=turn_stop_reason,
            ),
            reward=0.0,
            episode_done=index == len(spans) - 1,
        )
        for index, (observation, action, logprobs, turn_stop_reason) in enumerate(spans)
    ]
    traj_stop_reason = _resolve_trace_stop_reason(
        trace, [turn_stop_reason for _, _, _, turn_stop_reason in spans]
    )
    trajectory = Trajectory(
        transitions=transitions,
        final_ob=tinker.ModelInput.from_ints(context),
        stop_reason="context_overflow" if is_policy_overflow else traj_stop_reason,
    )
    return trajectory, trace.reward, _trace_metrics(trace, failed=False)


def convert_episodes_to_trajectory_group(episodes: Sequence[vf.Episode]) -> TrajectoryGroup:
    """Convert one group's episodes into a tinker TrajectoryGroup."""
    trajectories_G: list[Trajectory] = []
    final_rewards_G: list[float] = []
    metrics_G: list[Metrics] = []
    for episode in episodes:
        trajectory, reward, metrics = _episode_to_trajectory(episode)
        trajectories_G.append(trajectory)
        final_rewards_G.append(reward)
        metrics_G.append(metrics)
    return TrajectoryGroup(
        trajectories_G=trajectories_G,
        final_rewards_G=final_rewards_G,
        metrics_G=metrics_G,
    )

class VerifiersRLDataset(RLDataset):
    def __init__(
        self,
        tasks: list[vf.Task],
        vf_env: vf.Env,
        groups_per_batch: int,
        *,
        tag_by_task_name: bool = False,
    ):
        self.tasks = tasks
        self.vf_env = vf_env
        self.groups_per_batch = groups_per_batch
        self.tag_by_task_name = tag_by_task_name

    def __len__(self) -> int:
        return (len(self.tasks) + self.groups_per_batch - 1) // self.groups_per_batch

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.groups_per_batch
        end = min(len(self.tasks), start + self.groups_per_batch)
        return [
            VerifiersEnvGroupBuilder(
                vf_env=self.vf_env,
                task=self.tasks[j],
                step=index,
                tag_by_task_name=self.tag_by_task_name,
            )
            for j in range(start, end)
        ]

    def on_batch_complete(
        self,
        batch_idx: int,
        builders: Sequence[EnvGroupBuilder],
        trajectory_groups: Sequence[TrajectoryGroup],
    ) -> None:
        del builders
        tracker = get_batch_annotation_tracker()
        if tracker is not None:
            tracker.commit_batch(batch_idx, trajectory_groups)  # type: ignore[attr-defined]


@chz.chz
class VerifiersRLDatasetBuilder(RLDatasetBuilder):
    vf_env_id: str
    vf_env_args: dict = chz.field(default_factory=dict)
    groups_per_batch: int = 32
    dataset_n: int = -1
    dataset_seed: int | None = None
    num_epochs: int = 1
    tag_by_task_name: bool = False

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        vf_env = get_vf_env()
        if vf_env is None:
            vf_env = load_vf_env(self.vf_env_id, self.vf_env_args)
            set_vf_env(vf_env)
        taskset = vf_env.taskset
        if self.dataset_n >= 0:
            taskset = taskset.take(self.dataset_n)
        elif taskset.INFINITE:
            raise ValueError(f"taskset {self.vf_env_id!r} is infinite; bound it with dataset_n")
        if self.num_epochs < 1:
            raise ValueError(f"num_epochs must be >= 1, got {self.num_epochs}")
        # Materialize the base taskset once so single-pass / I/O-backed tasksets
        # are not re-read or mutated across epochs.
        base_tasks = list(taskset)
        tasks: list[vf.Task] = []
        for epoch in range(self.num_epochs):
            epoch_tasks = list(base_tasks)
            if self.dataset_seed is not None:
                random.Random(derive_seed(self.dataset_seed, "verifiers_epoch", epoch)).shuffle(
                    epoch_tasks
                )
            tasks.extend(epoch_tasks)
        return (
            VerifiersRLDataset(
                tasks,
                vf_env,
                self.groups_per_batch,
                tag_by_task_name=self.tag_by_task_name,
            ),
            None,
        )


class VerifiersEnvGroupBuilder(EnvGroupBuilder):
    """EnvGroupBuilder for the verifiers integration: one task, rolled out
    ``group_size`` times by ``train.py``'s group rollout override.

    Pickle support: ``vf.Env`` holds live serving resources and is not
    pickleable. On deserialization it is recovered from the ``_vf_env_ctx``
    context variable (set via ``set_vf_env()``). Raises ``RuntimeError`` if the
    context variable is not set — expected in cross-process scenarios, since
    this integration requires single-process execution (the group rollout
    override in train.py is a closure over shared state).
    """

    def __init__(
        self,
        vf_env: vf.Env,
        task: vf.Task,
        *,
        step: int | None = None,
        tag_by_task_name: bool = False,
    ):
        self.vf_env = vf_env
        self.task = task
        self.step = step
        self.tag_by_task_name = tag_by_task_name

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["vf_env"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        vf_env = state.pop("vf_env", None) or get_vf_env()
        if vf_env is None:
            raise RuntimeError(
                "VerifiersEnvGroupBuilder unpickled without a vf.Env. In cross-process "
                "scenarios (ProcessPoolExecutor, Ray), the worker process must call "
                "set_vf_env(load_vf_env(...)) before unpickling builders. See "
                "verifiers_rl/train.py for reference."
            )
        self.vf_env = vf_env
        self.task = state["task"]
        self.step = state.get("step")
        self.tag_by_task_name = state.get("tag_by_task_name", False)

    async def make_envs(self):
        return []  # unused: train.py overrides the group rollout wholesale

    def with_step(self, step: int) -> "VerifiersEnvGroupBuilder":
        self.step = step
        return self

    def logging_tags(self) -> list[str]:
        if not self.tag_by_task_name:
            return []
        name = self.task.data.name
        return [name] if name else []
