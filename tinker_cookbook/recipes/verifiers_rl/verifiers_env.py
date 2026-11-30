"""Bridge between the verifiers v1 stack and the tinker RL data model.

An environment is a ``vf.Env`` (taskset + agents + episode shape). One tinker
group = one ``vf.Task`` rolled out ``group_size`` times, each rollout a
``vf.Episode`` whose single agent trace carries the sampled token IDs and
logprobs on its message graph. ``convert_episodes_to_trajectory_group`` turns
those into a ``TrajectoryGroup``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from functools import partial
from typing import cast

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
        # AgentENV template build failures inherit RuntimeError directly rather than SandboxError.
        "BuildError",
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


def episode_infra_error(episode: vf.Episode) -> str | None:
    """The infrastructure error type that killed this episode, if any.

    Only an episode that is not ``ok`` can be a casualty: verifiers keeps a
    successful episode's earlier-attempt errors in ``errors``, so those are
    ignored. Returns ``None`` when the episode is fine, or when it failed for a
    reason the policy owns — those still train, as reward 0.
    """
    if episode.is_timeout or any(trace.is_timeout for trace in episode.traces):
        # It hit its own deadline (or an agent stage deadline), not the
        # infrastructure. That is a rollout the policy owns: re-running it would
        # both burn a whole attempt and launder the 0 it earned.
        return None
    if episode.ok and all(trace.ok for trace in episode.traces):
        return None
    errors = list(episode.errors)
    for trace in episode.traces:
        errors.extend(trace.errors)
    for error in errors:
        if error.type in _INFRA_ERROR_TYPES:
            return error.type
    return None


def _task_label(task: vf.Task) -> str:
    """The task's human name, for logs — ``data.id`` is usually unset."""
    data = task.data
    return str(data.name or data.id or data.idx)


def check_single_retry_layer(env_args: dict, infra_resamples: int) -> None:
    """Refuse to run with verifiers' episode retries AND slot re-sampling both on.

    They are the same mechanism at two layers — re-run the rollout that failed — so
    configuring both silently multiplies the retry budget, and verifiers' inner retry
    fires *before* :func:`episode_infra_error` has classified the failure. The env
    config stays the single source of truth (what it says is what runs), so this is a
    startup error rather than an override behind the operator's back.
    """
    retries = env_args.get("retries") or {}
    budget = int(retries.get("max_retries") or 0) + sum(
        int(rule.get("max_retries") or 0) for rule in retries.get("rules") or []
    )
    if budget and infra_resamples:
        raise ValueError(
            f"env config allows {budget} episode retr(ies) and the recipe re-samples "
            f"infrastructure failures {infra_resamples} time(s): that is the same retry at "
            "two layers, and they multiply. Remove `retries` from the env JSON (training "
            "re-samples behind episode_infra_error), or pass --infra_resamples=0."
        )


class _PermitClock:
    """The shared semaphore, plus when THIS rollout got its permit.

    ``run_slot`` stamps the start of its execution on a local, not on
    ``RunSlot.started`` (that field is for runners that cannot watch live traces),
    so the permit is the one place a caller can observe where queueing ended and
    the rollout's own execution began. One clock per rollout call keeps the two
    apart even though every rollout shares the batch-wide semaphore.
    """

    def __init__(self, semaphore: asyncio.Semaphore) -> None:
        self._semaphore = semaphore
        self.acquired_at: float | None = None

    async def __aenter__(self) -> "_PermitClock":
        await self._semaphore.acquire()
        self.acquired_at = time.perf_counter()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._semaphore.release()


async def run_group_episodes(
    vf_env: vf.Env,
    task: vf.Task,
    ctx: vf.ModelContext,
    *,
    group_size: int,
    semaphore: asyncio.Semaphore,
    on_complete: Callable[[vf.Episode], Awaitable[None]] | None = None,
    infra_resamples: int = 3,
    max_infra_failure_duration_s: float = 120.0,
) -> list[vf.Episode]:
    """Run one group's episodes, re-sampling only the slots an outage killed.

    An episode that died of an infrastructure failure (see
    :func:`episode_infra_error`) says nothing about the policy, so it is re-sampled
    rather than trained as a reward-0 sample. Two details keep that bounded:

    * **Only cheap failures are re-sampled.** The verdict is the rollout's own
      execution time: from the moment it acquired its semaphore permit (stamped by
      a per-call :class:`_PermitClock`) to the moment its episode completed.
      Queueing behind the batch's other rollouts therefore never counts. A sandbox
      that died in 50 ms — the backend is down — is worth another go even if the
      batch queued for half an hour; an image that OOMs after 20 minutes is not, and
      its episode is left for :func:`convert_episodes_to_trajectory_group` to drop.
    * **A fresh ``RunSlot`` per round.** ``RunSlot.id`` is the episode id and is
      stable across the retries *within* one slot (verifiers' design), so reusing
      it for a different rollout would serialize two episodes under one id.

    Args:
        vf_env (vf.Env): The environment that plans slots and runs them.
        task (vf.Task): The task this group rolls out.
        ctx (vf.ModelContext): Client and sampling config for the rollouts.
        group_size (int): Episodes per group.
        semaphore (asyncio.Semaphore): Bounds concurrent episodes batch-wide.
        on_complete (Callable | None): Persistence hook, once per finished episode.
        infra_resamples (int): Extra rounds for slots that died cheaply.
        max_infra_failure_duration_s (float): Execution time under which a failure
            counts as cheap enough to re-sample.

    Returns:
        list[vf.Episode]: One episode per slot, in slot order. Slots that were
        never rescued keep their failing episode.
    """
    slots = vf_env.slots(task, group_size)
    episodes: list[vf.Episode | None] = [None] * group_size
    pending = list(range(group_size))
    for i_round in range(infra_resamples + 1):
        finished_at: dict[int, float] = {}

        async def record_finish(index: int, episode: vf.Episode) -> None:
            # The episode is final here (run_slot calls this after releasing its
            # permit), so this stamps the end of the slot's own execution window.
            finished_at[index] = time.perf_counter()
            if on_complete is not None:
                await on_complete(episode)

        clocks = {index: _PermitClock(semaphore) for index in pending}
        finished = await asyncio.gather(
            *(
                vf_env.run_slot(
                    slots[index], ctx, clocks[index], on_complete=partial(record_finish, index)
                )
                for index in pending
            )
        )
        for index, episode in zip(pending, finished):
            episodes[index] = episode
        ran = cast(list[vf.Episode], episodes)
        infra = {index: cast(str, episode_infra_error(ran[index])) for index in pending}
        failed = [index for index in pending if infra[index] is not None]
        if not failed:
            break

        now = time.perf_counter()
        exec_s: dict[int, float] = {}
        for index in failed:
            end = finished_at.get(index, now)
            start = clocks[index].acquired_at
            # A rollout that never got a permit never ran: treat it as free to retry.
            exec_s[index] = end - start if start is not None else 0.0
        retryable = [index for index in failed if exec_s[index] < max_infra_failure_duration_s]
        counts = dict(Counter(infra[index] for index in failed))
        span = f"{min(exec_s.values()):.2f}s..{max(exec_s.values()):.2f}s"
        if i_round == infra_resamples or not retryable:
            logger.warning(
                "task %s: %d of %d episodes died on infrastructure (round %d/%d, exec %s, "
                "%s); not re-sampling %s, training on the survivors",
                _task_label(task),
                len(failed),
                group_size,
                i_round + 1,
                infra_resamples + 1,
                span,
                counts,
                "any further (round budget spent)"
                if i_round == infra_resamples
                else "them (every failure was slow)",
            )
            break
        delay = min(2.0 * 2**i_round, 60.0)
        logger.warning(
            "task %s: %d of %d episodes died on infrastructure (round %d/%d, exec %s, %s); "
            "re-sampling %d slot(s) in %.0fs",
            _task_label(task),
            len(failed),
            group_size,
            i_round + 1,
            infra_resamples + 1,
            span,
            counts,
            len(retryable),
            delay,
        )
        for index, slot in zip(retryable, vf_env.slots(task, len(retryable))):
            slots[index] = slot
        pending = retryable
        await asyncio.sleep(delay)
    return cast(list[vf.Episode], episodes)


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
        infra_error = episode_infra_error(episode)
        if infra_error is not None:
            last = episode.last_error
            rollout_errors.append(
                RolloutError(
                    error_type=infra_error,
                    error_message=last.message if last is not None else "",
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
