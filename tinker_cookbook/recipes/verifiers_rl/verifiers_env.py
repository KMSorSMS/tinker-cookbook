"""Bridge between the verifiers v1 stack and the tinker RL data model.

An environment is a ``vf.Env`` (taskset + agents + episode shape). One tinker
group = one ``vf.Task`` rolled out ``group_size`` times, each rollout a
``vf.Episode`` whose single agent trace carries the sampled token IDs and
logprobs on its message graph. ``convert_episodes_to_trajectory_group`` turns
those into a ``TrajectoryGroup``.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from contextvars import ContextVar

import chz
import tinker
import verifiers.v1 as vf

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    RolloutError,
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


def _trace_metrics(trace: vf.Trace, failed: bool = False) -> Metrics:
    metrics: Metrics = {
        name: float(value) for name, value in trace.metrics.items() if value is not None
    }
    if failed:
        metrics["rollout_failed"] = 1.0
    return metrics


_INFRA_ERROR_TYPES = frozenset(
    {
        # verifiers' own boundary types: each is raised by infrastructure (the
        # sandbox backend, the model provider, harness installation, task and
        # environment hooks, the interception server), never by the policy.
        "SandboxError",
        "ProviderError",
        "HarnessError",
        "ToolsetError",
        "EnvError",
        "TaskError",
        "InterceptionError",
        "TunnelError",
        # Raw transport errors that escape before a boundary type is attached —
        # what a dead sandbox service or a reset tunnel actually surfaces as.
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "ConnectionRefusedError",
        "BrokenPipeError",
        "RemoteDisconnected",
        "RemoteProtocolError",
        "ReadError",
        "IncompleteRead",
        "ProtocolError",
        "ConnectError",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "TimeoutError",
        "TimeoutException",
    }
)
"""The error types that mark an episode as an infrastructure casualty rather than
a policy failure. Anything else (a bad submission, a failed test, a turn limit)
is a legitimate reward-0 sample the policy owns."""


def _find_infra_error(episode: vf.Episode) -> vf.Error | None:
    if episode.is_timeout or any(trace.is_timeout for trace in episode.traces):
        # It hit its own deadline (or an agent stage deadline), not the
        # infrastructure. That is a rollout the policy owns: dropping it would
        # launder the 0 it earned.
        return None
    if episode.ok and all(trace.ok for trace in episode.traces):
        return None
    errors = list(episode.errors)
    for trace in episode.traces:
        errors.extend(trace.errors)
    for error in errors:
        if (
            error.type == "ProviderError"
            and error.status_code is not None
            and 400 <= error.status_code < 500
            and error.status_code not in (408, 429)
        ):
            # Deterministic 4xx (e.g. prompt exceeded context length) belongs to the policy.
            continue
        if error.type in _INFRA_ERROR_TYPES:
            return error
    return None


def episode_infra_error(episode: vf.Episode) -> str | None:
    """The infrastructure error type that killed this episode, if any.

    Only an episode that is not ``ok`` can be a casualty: verifiers keeps a
    successful episode's earlier-attempt errors in ``errors``, so those are
    ignored. Returns ``None`` when the episode is fine, or when it failed for a
    reason the policy owns — those still train, as reward 0.
    """
    error = _find_infra_error(episode)
    return error.type if error is not None else None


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

    A failed episode the policy owns (not ``ok``, no trace, a trace that is not
    ``ok``, or a trace with no sampled tokens) becomes an empty trajectory with
    a one-hot ``rollout_failed`` metric: it contributes no training tokens but
    stays in the group, so reward centering sees the failure instead of the
    group silently shrinking. Infrastructure failures never reach here —
    :func:`convert_episodes_to_trajectory_group` drops those episodes before
    conversion (see :func:`episode_infra_error`). Standing this recipe cannot
    train (a non-trainable agent, or a trace whose only branches are
    non-trainable) is rejected rather than skipped, for the same reason.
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
    if not episode.ok or not trace.ok:
        return failed, trace.reward, _trace_metrics(trace, failed=True)
    # verifiers marks a rejected compaction attempt (a leaf the harness never
    # resumed from) as a non-trainable branch; those are not training data.
    branches = [b for b in trace.branches if b.trainable]
    if not branches:
        if trace.branches:
            raise ValueError(
                "trace's only branches are compaction attempts the harness never resumed "
                "from; verifiers marks them non-trainable and this recipe cannot train them"
            )
        return failed, trace.reward, _trace_metrics(trace, failed=True)

    # Walk every branch. Each branch has its own context (a handoff branch starts
    # from the summary prompt), and a node shared with an earlier branch is only
    # emitted the first time it is seen.
    spans: list[tuple[list[int], list[int], list[float]]] = []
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
                spans.append((context + scaffold, sampled, node_logprobs))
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
            ac=TokensWithLogprobs(tokens=action, maybe_logprobs=logprobs),
            reward=0.0,
            episode_done=index == len(spans) - 1,
        )
        for index, (observation, action, logprobs) in enumerate(spans)
    ]
    trajectory = Trajectory(
        transitions=transitions, final_ob=tinker.ModelInput.from_ints(context)
    )
    return trajectory, trace.reward, _trace_metrics(trace)


def convert_episodes_to_trajectory_group(
    episodes: Sequence[vf.Episode], min_successful: int | None = None
) -> TrajectoryGroup | None:
    """Convert one group's episodes into a tinker TrajectoryGroup.

    Episodes that died of an infrastructure failure (see
    :func:`episode_infra_error`) are dropped instead of being trained on as
    reward-0 samples: a dead sandbox says nothing about the policy, and counting
    it as 0 would drag the group mean down and hand every sibling a wrong
    advantage. The survivors keep their true rewards, so the group mean is still
    the mean of the policy's own attempts.

    Dropping shrinks the group, which makes the group-relative baseline noisier —
    the same trade-off ``tinker_cookbook.rl.rollout_strategy.MinViableGroup``
    makes, with the same floor: ``ceil(0.75 * group_size)`` survivors, else the
    whole group is dropped (``None``) rather than trained against a noisy
    baseline.

    Args:
        episodes (Sequence[vf.Episode]): One group's episodes.
        min_successful (int | None): Survivor floor. ``None`` uses
            ``ceil(0.75 * len(episodes))``.

    Returns:
        TrajectoryGroup | None: The group of survivors, or ``None`` when too few
        episodes survived for its baseline to be worth training against.
    """
    floor = min_successful if min_successful is not None else math.ceil(0.75 * len(episodes))
    trajectories_G: list[Trajectory] = []
    final_rewards_G: list[float] = []
    metrics_G: list[Metrics] = []
    rollout_errors: list[RolloutError] = []
    for episode in episodes:
        infra_error = _find_infra_error(episode)
        if infra_error is not None:
            rollout_errors.append(
                RolloutError(
                    error_type=infra_error.type,
                    error_message=infra_error.message,
                )
            )
            continue
        trajectory, reward, metrics = _episode_to_trajectory(episode)
        trajectories_G.append(trajectory)
        final_rewards_G.append(reward)
        metrics_G.append(metrics)
    if len(trajectories_G) < floor:
        logger.warning(
            "dropping rollout group: %d of %d episodes survived, below the floor of %d "
            "(infrastructure failures: %s)",
            len(trajectories_G),
            len(episodes),
            floor,
            dict(Counter(error.error_type for error in rollout_errors)) or "none",
        )
        return None
    if rollout_errors:
        logger.warning(
            "rollout group lost %d of %d episodes to infrastructure failures (%s); "
            "training on the surviving %d",
            len(rollout_errors),
            len(episodes),
            dict(Counter(error.error_type for error in rollout_errors)),
            len(trajectories_G),
        )
    return TrajectoryGroup(
        trajectories_G=trajectories_G,
        final_rewards_G=final_rewards_G,
        metrics_G=metrics_G,
        rollout_errors=rollout_errors,
    )


class VerifiersRLDataset(RLDataset):
    def __init__(self, tasks: list[vf.Task], vf_env: vf.Env, groups_per_batch: int):
        self.tasks = tasks
        self.vf_env = vf_env
        self.groups_per_batch = groups_per_batch

    def __len__(self) -> int:
        return (len(self.tasks) + self.groups_per_batch - 1) // self.groups_per_batch

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.groups_per_batch
        end = min(len(self.tasks), start + self.groups_per_batch)
        return [
            VerifiersEnvGroupBuilder(vf_env=self.vf_env, task=self.tasks[j], step=index)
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
        if self.dataset_seed is not None:
            taskset = taskset.shuffle(self.dataset_seed)
        tasks = list(taskset)
        return VerifiersRLDataset(tasks, vf_env, self.groups_per_batch), None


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

    def __init__(self, vf_env: vf.Env, task: vf.Task, *, step: int | None = None):
        self.vf_env = vf_env
        self.task = task
        self.step = step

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

    async def make_envs(self):
        return []  # unused: train.py overrides the group rollout wholesale

    def logging_tags(self) -> list[str]:
        name = self.task.data.name
        return [name] if name else []
