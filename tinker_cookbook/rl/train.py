"""
Implements RL on general MDPs
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import re
import time
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from concurrent.futures import Executor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from tinker_cookbook.stores.training_store import TrainingRunStore

import chz
import numpy as np
import tinker
import torch
from tinker.types import LossFnType
from tqdm import tqdm

from tinker_cookbook import checkpoint_utils, model_info
from tinker_cookbook.display import colorize_example
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator, SamplingClientEvaluatorBuilder
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl.advantages import (
    AdvBaselineMode,
    AdvantageConfig,
    AdvNormMode,
    AdvStdNormMode,
    build_training_datums,
    resolve_advantage_config,
)
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
    compute_raw_rollout_metrics,
    filter_non_constant_reward_groups_with_builders,
    group_has_non_constant_rewards,  # noqa: F401
    has_nonzero_advantage,
    normalize_datum_advantages,  # noqa: F401
    remove_constant_reward_groups,  # noqa: F401
    remove_constant_reward_groups_with_builders,  # noqa: F401
    scale_datum_advantages,
)
from tinker_cookbook.rl.dynamic_sampling import (
    DynamicSamplingConfig,
    DynamicSamplingPool,
    _InfraFailureTracker,
    _is_infra_failed_group,
    _QueuedBuilder,
)
from tinker_cookbook.rl.metric_util import (
    RLTestSetEvaluator,
    compute_group_unique_response_frac,
    compute_trajectory_metrics,
)
from tinker_cookbook.rl.metrics import (
    aggregate_fwd_bwd_metrics,
    aggregate_optim_metrics,
    compute_batch_prompt_hash,
    compute_batch_token_metrics,
    compute_kl_sample_train,
    compute_perf_metrics,
    compute_post_kl,
    compute_sampling_client_metrics,
    incorporate_kl_penalty,
)
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_logging import (
    RolloutSummaryExportConfig,
    RolloutSummaryGroup,
)
from tinker_cookbook.rl.rollout_presets import (
    default_rollout_config_for_model,
    default_rollout_strategy_for_model,
)
from tinker_cookbook.rl.rollout_strategy import (
    RolloutStrategy,
    rollout_strategy_from_config,
)
from tinker_cookbook.rl.rollouts import (
    RolloutErrorCounter,
    do_group_rollout,  # noqa: F401 — re-exported for backwards compatibility; to
    # override rollout behavior, rebind tinker_cookbook.rl.rollouts.do_group_rollout
    # (rebinding this re-exported name does not affect the rollout pipeline)
    do_group_rollout_and_filter_constant_reward,
    set_rollout_executor,
)
from tinker_cookbook.rl.trajectory_tape import (
    TAPE_DIRNAME,
    TrajectoryTapeReader,
    TrajectoryTapeWriter,
    apply_rescore_to_step,
    load_rescore_fn,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    RLDatasetBuilder,
    TrajectoryGroup,
)
from tinker_cookbook.tokenizer_utils import Tokenizer, get_tokenizer
from tinker_cookbook.utils import logtree, ml_log, trace
from tinker_cookbook.utils.determinism import derive_seed, seed_everything, write_run_fingerprint
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.misc_utils import iteration_dir, safezip, split_list

logger = logging.getLogger(__name__)

T = TypeVar("T")


@chz.chz
class KLReferenceConfig:
    """Configuration for the KL penalty reference model.

    If not specified in Config, the training model's base model is used.

    Attributes:
        base_model (str): Name of the base model to use as the KL reference.
        load_checkpoint_path (str | None): Optional checkpoint path to load
            reference model weights from. If None, the base model weights
            are used directly.
    """

    base_model: str
    load_checkpoint_path: str | None = None


async def gather_with_progress(
    coroutines: Iterable[Coroutine[Any, Any, T]],
    desc: str,
) -> list[T]:
    """Run coroutines concurrently with a progress bar that updates as each completes.

    This preserves the order of results (like asyncio.gather) while providing
    real-time progress feedback as individual coroutines complete.

    Args:
        coroutines (Iterable[Coroutine[Any, Any, T]]): Coroutines to run concurrently.
        desc (str): Description label for the tqdm progress bar.

    Returns:
        list[T]: Results from each coroutine, in the same order as the input.
    """
    coroutine_list = list(coroutines)
    pbar = tqdm(total=len(coroutine_list), desc=desc)

    async def track(coro: Coroutine[Any, Any, T]) -> T:
        result = await coro
        pbar.update(1)
        return result

    try:
        results = await asyncio.gather(*[track(coro) for coro in coroutine_list])
    finally:
        pbar.close()

    return results


def _get_evaluator_name(evaluator: SamplingClientEvaluator) -> str:
    return (
        evaluator.name
        if isinstance(evaluator, RLTestSetEvaluator) and evaluator.name is not None
        else ""
    )


def _sanitize_filename_component(text: str) -> str:
    """Make a safe filename component."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return sanitized.strip("._") or "unnamed"


def _maybe_export_rollout_summary_jsonl(
    *,
    config: Config,
    base_name: str,
    split: str,
    iteration: int,
    groups_P: Sequence[RolloutSummaryGroup],
    store: TrainingRunStore | None,
) -> None:
    """Write per-trajectory rollout summaries via the store when enabled."""
    if not config.rollout_json_export or store is None:
        return
    from tinker_cookbook.rl.rollout_logging import serialize_rollout_summaries_from_groups

    records = serialize_rollout_summaries_from_groups(
        split=split, iteration=iteration, groups_P=groups_P
    )
    store.write_rollouts(iteration, records, base_name=base_name)


_LOGTREE_EXPLANATION = (
    "This HTML log was generated by logtree during RL training. "
    "It shows rollouts and rewards for a subset of trajectory groups in this iteration. "
    "To customize what gets logged, modify the logtree calls in your Env implementation "
    "(see examples in tinker_cookbook/recipes/)."
)


def _persist_logtree_outputs(
    logtree_trace: logtree.Trace,
    html_path: Path,
    iteration: int,
    f_name: str,
    store: TrainingRunStore | None,
) -> None:
    logtree_trace.path = html_path
    logtree._write_trace(logtree_trace)
    if store is not None:
        store.write_logtree(iteration, logtree_trace.to_dict(), base_name=f_name)


@contextmanager
def _get_logtree_scope(
    output_dir: Path | None,
    num_groups_to_log: int,
    f_name: str,
    scope_name: str,
    iteration: int,
    store: TrainingRunStore | None,
) -> Iterator[None]:
    """Context manager that logs rollout data to HTML and JSON via logtree.

    Creates ``output_dir/f_name.html`` (direct I/O — visualization artifact)
    and writes the logtree JSON via ``store.write_logtree()`` when store is available.
    """
    if output_dir is None or num_groups_to_log <= 0:
        yield
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    logtree_path = str(output_dir / f"{f_name}.html")
    logtree_trace = None
    try:
        with logtree.init_trace(scope_name, path=logtree_path) as logtree_trace:
            logtree.log_text(_LOGTREE_EXPLANATION)
            yield
    finally:
        if logtree_trace is not None and store is not None:
            store.write_logtree(iteration, logtree_trace.to_dict(), base_name=f_name)


@asynccontextmanager
async def _aget_logtree_scope(
    output_dir: Path | None,
    num_groups_to_log: int,
    f_name: str,
    scope_name: str,
    iteration: int,
    store: TrainingRunStore | None,
) -> AsyncIterator[None]:
    """Async logtree scope that offloads HTML and JSON persistence off the event loop."""
    if output_dir is None or num_groups_to_log <= 0:
        yield
        return

    html_path = output_dir / f"{f_name}.html"
    logtree_trace: logtree.Trace | None = None
    try:
        with logtree.init_trace(scope_name, path=None) as logtree_trace:
            logtree.log_text(_LOGTREE_EXPLANATION)
            yield
    finally:
        if logtree_trace is not None:
            await asyncio.to_thread(
                _persist_logtree_outputs, logtree_trace, html_path, iteration, f_name, store
            )


def _select_representative_inds(scores: list[float], num_inds: int) -> list[int]:
    assert num_inds <= len(scores)
    sorted_inds = np.argsort(scores)
    uniform_inds = np.linspace(0, len(sorted_inds) - 1, num_inds).astype(int)
    return [int(sorted_inds[i]) for i in uniform_inds]


def print_group(
    traj_group: TrajectoryGroup,
    tokenizer: Tokenizer,
    *,
    advantage_config: AdvantageConfig | None = None,
):
    """Print a subset of the trajectory group to the console.

    Selects a representative sample of up to 4 trajectories (spanning the
    reward distribution) and logs their tokens, rewards, advantages, and
    per-step metrics via the module logger.

    Args:
        traj_group (TrajectoryGroup): The trajectory group to display.
        tokenizer (Tokenizer): Tokenizer used to decode tokens for display.
    """
    # Cut down the number of trajectories to print
    max_trajs_to_print = 4
    if len(traj_group.trajectories_G) > max_trajs_to_print:
        inds = _select_representative_inds(traj_group.get_total_rewards(), max_trajs_to_print)
        traj_group = TrajectoryGroup(
            trajectories_G=[traj_group.trajectories_G[i] for i in inds],
            final_rewards_G=[traj_group.final_rewards_G[i] for i in inds],
            metrics_G=[traj_group.metrics_G[i] for i in inds],
        )

    rewards = traj_group.get_total_rewards()
    if advantage_config is not None:
        data_D, metadata_D = build_training_datums([traj_group], advantage_config)
    else:
        advantages_G = compute_advantages([traj_group])
        data_D, metadata_D = assemble_training_data([traj_group], advantages_G)

    buf = io.StringIO()

    def bprint(s: str):
        print(s, file=buf)

    bprint("\n====== Trajectory Group ======")
    last_metadata = None
    for datum, metadata in safezip(data_D, metadata_D):
        idx = metadata["traj_idx"]
        if metadata != last_metadata:
            bprint(f"****** trajectory idx={idx}, reward={rewards[idx]:.3g} ******")
            # Print trajectory-level metrics
            if traj_group.metrics_G[idx]:
                bprint("Trajectory metrics:")
                for key, value in traj_group.metrics_G[idx].items():
                    bprint(f"  {key}: {value}")
            # Print per-transition metrics
            transition_metrics = [
                transition.metrics
                for transition in traj_group.trajectories_G[idx].transitions
                if transition.metrics
            ]
            if transition_metrics:
                bprint("Per-step metrics:")
                for i, metrics in enumerate(transition_metrics):
                    bprint(f"  Step {i}:")
                    for key, value in metrics.items():
                        bprint(f"    {key}: {value}")
        bprint("---- datum ----")
        bprint(colorize_example(datum, tokenizer, key="advantages"))
        last_metadata = metadata
    bprint("====== End Trajectory Group ======")
    logger.info(buf.getvalue().rstrip())


def _remove_mask(datum: tinker.Datum) -> tinker.Datum:
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"},
    )


def _training_logprobs_from_fwd_bwd(
    fwd_bwd_result: tinker.ForwardBackwardOutput,
) -> list[torch.Tensor]:
    return [output["logprobs"].to_torch() for output in fwd_bwd_result.loss_fn_outputs]


def _training_entropies_from_fwd_bwd(
    fwd_bwd_result: tinker.ForwardBackwardOutput,
) -> list[torch.Tensor] | None:
    outputs = fwd_bwd_result.loss_fn_outputs
    if not outputs or not all("entropy" in output for output in outputs):
        return None
    return [output["entropy"].to_torch() for output in outputs]


def _count_action_tokens(data_D: Sequence[tinker.Datum]) -> int:
    return sum(int((datum.loss_fn_inputs["mask"].to_torch() > 0).sum().item()) for datum in data_D)


def _count_total_tokens(data_D: Sequence[tinker.Datum]) -> int:
    return sum(datum.model_input.length for datum in data_D)


def _aggregate_streaming_kl_base_metrics(
    entries: Sequence[tuple[dict[str, float], int]],
) -> dict[str, float]:
    """Aggregate minibatch ``kl_policy_base*`` metrics weighted by action token counts."""
    if not entries:
        return {}
    out: dict[str, float] = {}
    for key in ("kl_policy_base", "kl_policy_base_k2", "kl_policy_base_k3"):
        present = [(d[key], w) for d, w in entries if key in d]
        if not present:
            continue
        total_w = sum(w for _, w in present)
        if total_w > 0:
            out[key] = sum(v * w for v, w in present) / total_w
        else:
            out[key] = sum(v for v, _ in present) / len(present)
    if "kl_policy_base_k3" in out and "kl_policy_base_k2" in out:
        out["kl_policy_base_k3_over_k2"] = (out["kl_policy_base_k3"] + 1e-8) / (
            out["kl_policy_base_k2"] + 1e-8
        )
    return out


@trace.scope
def _compute_substep0_tim_metrics(
    substep0_data: list[tinker.Datum],
    substep0_logprobs: list[torch.Tensor],
) -> dict[str, float]:
    """Compute pure Train-Inference Mismatch (TIM) on substep 0 before any optimizer step.

    When ``num_substeps > 1``, substeps ``1..K-1`` run on post-update weights, so
    full-batch ``mismatch_kl/all/mean`` blends numerical TIM with PPO policy shift.
    Substep 0 always evaluates on the exact rollout weights.
    """
    if not substep0_data or len(substep0_data) != len(substep0_logprobs):
        return {}
    s0 = compute_kl_sample_train(substep0_data, substep0_logprobs)
    out: dict[str, float] = {}
    if "mismatch_kl/all/mean" in s0:
        out["mismatch_kl/tim_substep0"] = s0["mismatch_kl/all/mean"]
    if "is/ess_ratio" in s0:
        out["is/tim_substep0_ess_ratio"] = s0["is/ess_ratio"]
    if "is/ratio_max" in s0:
        out["is/tim_substep0_ratio_max"] = s0["is/ratio_max"]
    if "repro/logprob_exact_match_frac" in s0:
        out["repro/tim_substep0_exact_match_frac"] = s0["repro/logprob_exact_match_frac"]
    return out


def effective_learning_rate(base_lr: float, step: int, warmup_steps: int = 0) -> float:
    """Compute step learning rate with optional linear warmup.

    When ``warmup_steps <= 0``, returns ``base_lr`` unchanged.
    When ``warmup_steps > 0``, ramps linearly across ``step = 0 .. warmup_steps - 1``
    as ``base_lr * min(1.0, (step + 1) / warmup_steps)`` so step 0 starts at
    ``base_lr / warmup_steps`` rather than wasting a full rollout batch at LR=0.
    """
    if warmup_steps <= 0:
        return base_lr
    return base_lr * min(1.0, float(step + 1) / float(warmup_steps))


async def train_step(
    data_D: list[tinker.Datum],
    training_client: tinker.TrainingClient,
    learning_rate: float,
    num_substeps: int,
    loss_fn: LossFnType,
    loss_fn_config: dict[str, Any] | None = None,
    grad_clip_norm: float = 0.0,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.95,
    adam_eps: float = 1e-8,
    weight_decay: float = 0.0,
    metrics: dict[str, Any] | None = None,
    *,
    normalize_loss_by_active_tokens: bool = False,
    training_entropies_out: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Train the model on collected trajectories.

    Pipelines ``forward_backward`` and ``optim_step`` so they land on the same
    clock cycle, maximizing GPU utilization. The data is split into
    ``num_substeps`` batches; each batch is enqueued before consuming the
    previous result to keep the pipeline full.

    Args:
        data_D (list[tinker.Datum]): Training data assembled from trajectory
            rollouts, including advantages and log-probabilities.
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        learning_rate (float): Learning rate for the Adam optimizer.
        num_substeps (int): Number of sub-batches to split data_D into.
            Each sub-batch triggers one forward_backward + optim_step pair.
        loss_fn (LossFnType): Loss function identifier (e.g.
            ``"importance_sampling"``, ``"ppo"``).
        loss_fn_config (dict[str, Any] | None): Extra configuration passed
            to the loss function. Defaults to None.
        metrics (dict[str, Any] | None): If provided, aggregated forward-backward
            and optimizer metrics across all substeps are merged into this dict
            in-place.
        training_entropies_out (list[torch.Tensor] | None): Optional output list
            populated with per-datum training entropies when every substep
            returns ``"entropy"`` in ``loss_fn_outputs``.

    Returns:
        list[torch.Tensor]: Per-datum training log-probabilities returned by
        the forward pass, one tensor per datum in data_D.
    """
    if not data_D:
        # Every rollout in this step produced zero sampled tokens, e.g. the whole
        # batch hit an infrastructure failure. There is nothing to learn from, so
        # skip the update instead of crashing in split_list(0).
        logger.warning(
            "train_step: no datums to train on; skipping this optimizer update "
            "(the step is counted, the policy is unchanged)"
        )
        if metrics is not None:
            metrics["optim/skipped_zero_adv"] = 1.0
        return []
    if not has_nonzero_advantage(data_D):
        # Calling optim_step with all-zero gradients is NOT a no-op under AdamW:
        # first-moment momentum m_t = beta1 * m_{t-1} and weight decay still move
        # parameters along stale prior-step noise. Skip both fwd_bwd and optim_step.
        logger.warning(
            "train_step: all active advantages are zero; skipping forward_backward and "
            "optim_step to prevent Adam momentum coasting (policy & optimizer unchanged)"
        )
        if metrics is not None:
            metrics["optim/skipped_zero_adv"] = 1.0
        return []
    batches = split_list(data_D, min(num_substeps, len(data_D)))

    active_substeps = [has_nonzero_advantage(b) for b in batches]
    if not any(active_substeps):
        logger.warning(
            "train_step: all substeps have zero active advantages; skipping forward_backward and "
            "optim_step to prevent Adam momentum coasting (policy & optimizer unchanged)"
        )
        if metrics is not None:
            metrics["optim/skipped_zero_adv"] = 1.0
        return []

    adam_params = tinker.AdamParams(
        learning_rate=learning_rate,
        beta1=adam_beta1,
        beta2=adam_beta2,
        eps=adam_eps,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
    )
    training_logprobs_D: list[torch.Tensor] = []
    collected_entropies: list[torch.Tensor] = []
    all_have_entropies = True
    fwd_bwd_results: list[tinker.ForwardBackwardOutput] = []
    fwd_bwd_action_tokens: list[int] = []
    fwd_bwd_total_tokens: list[int] = []
    action_tokens_per_batch: list[int] = [_count_action_tokens(b) for b in batches]
    total_tokens_per_batch: list[int] = [_count_total_tokens(b) for b in batches]
    optim_metrics_list: list[dict[str, float] | None] = []

    def _prepare_send_batch(batch_idx: int) -> list[tinker.Datum]:
        batch = batches[batch_idx]
        if normalize_loss_by_active_tokens and action_tokens_per_batch[batch_idx] > 0:
            batch = scale_datum_advantages(batch, 1.0 / action_tokens_per_batch[batch_idx])
        return [_remove_mask(d) for d in batch]

    async def _enqueue_substep(batch_idx: int):
        send = _prepare_send_batch(batch_idx)
        if active_substeps[batch_idx]:
            fb = await training_client.forward_backward_async(
                send, loss_fn=loss_fn, loss_fn_config=loss_fn_config
            )
            opt = await training_client.optim_step_async(adam_params)
            return fb, opt
        logger.warning(
            "train_step: substep %d/%d has all-zero advantages; running forward-only and skipping optim_step",
            batch_idx,
            len(batches),
        )
        fb = await training_client.forward_async(
            send, loss_fn=loss_fn, loss_fn_config=loss_fn_config
        )
        return fb, None

    # Enqueue first batch
    fwd_bwd_future, optim_future = await _enqueue_substep(0)

    for i in range(len(batches)):
        # Enqueue next batch before consuming current results (to stay on same clock cycle)
        if i + 1 < len(batches):
            next_fwd_bwd_future, next_optim_future = await _enqueue_substep(i + 1)
        else:
            next_fwd_bwd_future = None
            next_optim_future = None
        # Consume current results
        fwd_bwd_result = await fwd_bwd_future.result_async()
        if active_substeps[i]:
            fwd_bwd_results.append(fwd_bwd_result)
            fwd_bwd_action_tokens.append(action_tokens_per_batch[i])
            fwd_bwd_total_tokens.append(total_tokens_per_batch[i])
        training_logprobs_D.extend(_training_logprobs_from_fwd_bwd(fwd_bwd_result))
        batch_entropies = _training_entropies_from_fwd_bwd(fwd_bwd_result)
        if batch_entropies is None:
            all_have_entropies = False
        elif all_have_entropies:
            collected_entropies.extend(batch_entropies)
        if optim_future is not None:
            optim_result = await optim_future.result_async()
            optim_metrics_list.append(optim_result.metrics)
        # Move to next iteration
        if next_fwd_bwd_future is not None:
            fwd_bwd_future = next_fwd_bwd_future
            optim_future = next_optim_future

    if training_entropies_out is not None and all_have_entropies and collected_entropies:
        training_entropies_out.extend(collected_entropies)

    if metrics is not None:
        loss_scales = [
            (1.0 / tok) if (normalize_loss_by_active_tokens and tok > 0) else 1.0
            for tok in fwd_bwd_action_tokens
        ]
        metrics.update(
            aggregate_fwd_bwd_metrics(
                fwd_bwd_results,
                action_tokens_per_call=fwd_bwd_action_tokens,
                total_tokens_per_call=fwd_bwd_total_tokens,
                loss_scale_per_call=loss_scales,
            )
        )
        metrics.update(aggregate_optim_metrics(optim_metrics_list))
        if len(batches) > 1:
            n0 = len(batches[0])
            metrics.update(
                _compute_substep0_tim_metrics(batches[0], training_logprobs_D[:n0])
            )

    return training_logprobs_D


@chz.chz
class StreamMinibatchConfig:
    """Configuration for training with minibatch streaming.

    Once enough trajectories for a minibatch have been accumulated, training
    begins immediately rather than waiting for the full batch. This overlaps
    sampling and training within a single iteration.

    Attributes:
        groups_per_batch (int): Total number of trajectory groups across all
            minibatches and substeps in one training iteration.
        num_minibatches (int): Number of minibatches per optimizer substep.
            Each minibatch triggers one ``forward_backward()`` call, and one
            ``optim_step()`` is issued per substep.
    """

    # Total number of trajectory groups across all minibatches and substeps
    groups_per_batch: int
    # For each substep, we will divide up the number of trajectory groups
    # into this many minibatches.
    # We will do num_minibatches forward_backward() passes and one optim_step()
    # per substep.
    num_minibatches: int


@chz.chz
class AsyncConfig:
    """Configuration for async RL training.

    In async mode, sampling and training run concurrently. Trajectory groups
    generated from a sampler that is too many steps behind the current
    training step are discarded (or requeued) to limit off-policy staleness.

    Attributes:
        max_steps_off_policy (int): Maximum number of training steps a sample
            can lag behind the current step before being considered stale.
        groups_per_batch (int): Minimum number of trajectory groups required
            to form a training batch, even after discarding stale samples.
        max_inflight_groups (int): Number of concurrent rollout workers kept
            in flight (``0`` defaults to ``groups_per_batch``).
    """

    # If samples are generated from a sample more than this many steps ago,
    # we will skip training on them.
    max_steps_off_policy: int
    # We will ensure all batches have at least this many groups, even
    # as we discard stale samples
    groups_per_batch: int
    # Number of concurrent rollout worker loops (0 = default to groups_per_batch).
    max_inflight_groups: int = 0


@chz.chz
class Config:
    """Configuration for RL training.

    This is the main configuration object for :func:`main`. It controls the
    model, dataset, optimizer, loss function, KL penalty, evaluation cadence,
    checkpointing, logging, and execution mode (sync, async, or streaming
    minibatch).

    All fields use ``chz`` dataclass semantics and can be overridden via CLI
    or YAML configuration files.
    """

    # -------------------------------------------------------------------------
    # Core parameters (recommended to set for nearly all runs)
    # -------------------------------------------------------------------------
    # Base learning rate used by Adam.
    learning_rate: float
    # Builds the RL dataset; also determines number of groups per batch.
    dataset_builder: RLDatasetBuilder
    # Model name (base weights) to train.
    model_name: str
    # Optional local tokenizer directory for decoding training trajectories.
    tokenizer_path: str | None = None
    # Slug identifying the recipe driving this run (e.g. "recipe_math_rl").
    # Attached as user_metadata on the ServiceClient so all downstream
    # training/sampling calls inherit it.
    recipe_name: str
    # Maximum number of generated tokens per rollout trajectory.
    max_tokens: int
    # Directory for checkpoints, logs, and traces.
    log_path: str = chz.field(munger=lambda _, s: str(Path(s).expanduser()))
    # Evaluation cadence in training iterations (0 = disabled).
    eval_every: int = 20
    # Checkpoint cadence in training iterations (0 = disabled).
    save_every: int = 20
    # Optional evaluators run during training.
    evaluator_builders: list[SamplingClientEvaluatorBuilder] = chz.field(default_factory=list)
    # Start training from weights at this checkpoint (fresh optimizer state).
    load_checkpoint_path: str | None = None
    # Renderer used by the training dataset/environment.
    renderer_name: str | None = None
    # Optional chat-template kwargs and renderer thinking-retention metadata
    # recorded in config.json and run_fingerprint.json for run provenance.
    chat_template_kwargs: dict[str, Any] | None = None
    renderer_thinking_retention: str | None = None
    # Optional W&B project and run name.
    wandb_project: str | None = None
    wandb_name: str | None = None

    # -------------------------------------------------------------------------
    # KL penalty configuration (advanced)
    # -------------------------------------------------------------------------
    # KL penalty coefficient against reference policy (0 = disabled).
    kl_penalty_coef: float = 0.0
    # Optional position discount for KL penalty terms.
    kl_discount_factor: float = 0.0
    # Required when kl_penalty_coef > 0.
    kl_reference_config: KLReferenceConfig | None = None

    # -------------------------------------------------------------------------
    # Loss and optimizer behavior (advanced)
    # -------------------------------------------------------------------------
    # Loss function and configuration.
    # See https://tinker-docs.thinkingmachines.ai/losses
    loss_fn: LossFnType = "importance_sampling"
    loss_fn_config: dict[str, Any] | None = None
    # Independently opt-in train-inference mismatch (TIM) guardrails (merged into loss_fn_config).
    # Geo-Sequence MIS (DeepSeek-V3.2 / ByteDance 2025.12): zero gradient for sequences whose
    # geometric mean IS ratio falls outside [mis_seq_low, mis_seq_high] or any token exceeds mis_veto_ratio.
    mis_seq_low: float | None = None
    mis_seq_high: float | None = None
    mis_veto_ratio: float | None = None
    # Token-level ICEPOP / Token MIS: zero gradient for tokens outside [mis_token_low, mis_token_high].
    mis_token_low: float | None = None
    mis_token_high: float | None = None
    # Token-level TIS (Yao 2025, importance_sampling only): clamp IS ratio to [tis_clip_low, tis_clip_high].
    tis_clip_low: float | None = None
    tis_clip_high: float | None = None

    # Number of optimizer steps per training iteration.
    # Useful for very large batch sizes.
    num_substeps: int = 1
    # Global L2 gradient clip norm forwarded to AdamParams (0.0 = unclipped).
    grad_clip_norm: float = 0.0
    # AdamW hyperparameters forwarded to AdamParams on every optim_step.
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    # Optional linear LR warmup steps (0 = constant learning_rate from step 0).
    lr_warmup_steps: int = 0
    # Advantage & loss-scale controls (opt-in; defaults preserve legacy behavior).
    # Prefer the orthogonal controls `adv_baseline` and `adv_std_norm` for new runs:
    # - adv_baseline: "group_mean" | "group_loo" | "batch_token_mean" | "none"
    # - adv_std_norm: "none" | "group" | "batch"
    # - adv_norm (legacy shorthand when adv_baseline/adv_std_norm are None):
    #     "none"  -> group_mean + none
    #     "group" -> group_mean + group
    #     "batch" -> batch_token_mean + batch (CAMEL-AI SETA / AReaL)
    # - drop_failed_trajectories: exclude rollout_failed > 0 trajectories.
    # - turn_discount: causal per-turn discount gamma in (0, 1] (G_t = r_t + gamma * G_{t+1}).
    # - normalize_loss_by_active_tokens: scale advantages by 1 / active_tokens for
    #   1-homogeneous losses (importance_sampling, ppo, cispo) to get exact token-mean loss.
    drop_failed_trajectories: bool = False
    turn_discount: float = 1.0
    adv_norm: AdvNormMode = "none"
    adv_baseline: AdvBaselineMode | None = None
    adv_std_norm: AdvStdNormMode | None = None
    normalize_loss_by_active_tokens: bool = False
    # LoRA rank for the training adapter.
    lora_rank: int = 32

    # -------------------------------------------------------------------------
    # Sampling and diagnostics (advanced)
    # -------------------------------------------------------------------------
    # Changing sampling temperature is not generally recommended; T=1 is near-optimal
    # for most post-trained models, and non-1 temperatures currently do not play
    # well with KL penalty.
    temperature: float = 1.0
    # Compute extra post-update KL metrics (adds overhead).
    compute_post_kl: bool = False
    # Periodic post-update KL cadence (0 = disabled unless compute_post_kl=True).
    compute_post_kl_every: int = 0
    # Periodic monitor-only KL against base model without altering advantages
    # (0 = disabled; requires kl_reference_config or base_model on LoRA/ref server).
    kl_base_monitor_every: int = 0
    # Remove groups where all trajectories have identical reward.
    remove_constant_reward_groups: bool = False
    # Dynamic Sampling refill (sync training): when True alongside
    # ``remove_constant_reward_groups=True``, continuously refill a concurrent
    # worker pool of group rollouts from the dataset until ``groups_per_batch``
    # genuinely mixed-reward groups are collected (matching SETA / AReaL
    # should_accept_fn without wave-barrier straggler stalls).
    dynamic_sampling_refill: bool = False
    # Safety cap on total groups rolled out per training step during dynamic
    # refill, as a multiple of the base batch size (e.g. 6 * 8 = 48 max groups).
    dynamic_sampling_max_groups_multiplier: int = 6
    # Maximum number of task groups kept in flight concurrently during dynamic
    # refill (0 = default to base batch size, e.g. 8 groups in flight).
    dynamic_sampling_max_inflight_groups: int = 0
    # Maximum number of times a cancelled straggler task is re-enqueued (behind
    # fresh tasks) before being dropped so chronically slow tasks cannot cause
    # head-of-line semaphore starvation (0 = never rewind cancelled stragglers).
    dynamic_sampling_max_straggler_rewinds: int = 1
    # Maximum number of times an infra-failed task group is re-enqueued across
    # steps before being dropped so permanently broken tasks (e.g. failing image
    # builds) do not loop indefinitely (0 = never rewind infra-failed groups).
    dynamic_sampling_max_infra_rewinds: int = 2
    # Tolerance for errors during rollouts (container crashes, sandbox flakes, etc.).
    # None (default): the model's default strategy (MinViableGroup for
    # thinkingmachines/Inkling models, FailFast for everything else; see
    # rollout_presets.default_rollout_strategy_for_model).
    # False: crash on any error (FailFast).
    # True: retry failed trajectories with default budget (RetryOnFailure(max_retries=3)).
    # RolloutStrategy instance: custom strategy (e.g. RetryOnFailure(max_retries=5)).
    rollout_error_tolerance: bool | RolloutStrategy | None = None
    # Stop-reason-keyed reward semantics applied after group grading (e.g.
    # agentic().termination for grade-then-clamp: limit-stopped trajectories get
    # min(reward, 0)). None (default) resolves to the model's default
    # (agentic().termination for thinkingmachines/Inkling models, no policy for
    # everything else; see rollout_presets.default_rollout_config_for_model).
    # To force no reward adjustment on a model whose default has one, pass
    # TerminationRewardPolicy(zero_reward_on_limit=False). This is the
    # trainer-side half of a RolloutConfig; the env-side half is applied where
    # envs are built (e.g. build_agent_tool_env(rollout_config=...)).
    termination: TerminationRewardPolicy | None = None
    # Emit async trace events for debugging/profiling.
    enable_trace: bool = False
    # Save a Gantt chart HTML every N iterations (0 = disabled). Requires plotly.
    span_chart_every: int = 0

    # -------------------------------------------------------------------------
    # Execution mode knobs (advanced)
    # -------------------------------------------------------------------------
    # Enable async/off-policy training mode when set.
    async_config: AsyncConfig | None = None
    # Enable sync training with streaming minibatches when set.
    stream_minibatch_config: StreamMinibatchConfig | None = None
    # Optional service base URL override (primarily internal/dev use).
    base_url: str | None = None

    # -------------------------------------------------------------------------
    # Checkpoint retention and logging detail (advanced)
    # -------------------------------------------------------------------------
    # Periodic checkpoints use this TTL; the final checkpoint is kept indefinitely.
    # None disables expiry entirely.
    ttl_seconds: int | None = 604800  # 7 days
    # Rolling checkpoint cadence (0 = disabled). Saves training state for resume
    # but skips the sampler-weight export, making it cheaper than periodic checkpoints.
    rolling_save_every: int = 0
    # TTL for rolling checkpoints; short to auto-clean if explicit deletion fails.
    rolling_ttl_seconds: int = 7200  # 2 hours
    num_groups_to_log: int = 4  # Number of groups to log per iteration (0 = disable logging)
    rollout_json_export: bool = True

    # Maximum number of training iterations. If None, train on the full dataset.
    max_steps: int | None = None

    # Determinism / reproducibility
    seed: int | None = None
    deterministic: bool = False
    save_run_fingerprint: bool = True
    # Replayable Trajectory Dataflow (RTD) — independently opt-in trajectory tape:
    # - record_trajectory_tape=True writes immutable per-step TrajectoryGroups under
    #   <log_path>/trajectory_tape/ (before constant-reward filtering).
    # - replay_trajectory_tape_path replays a recorded tape directly into training,
    #   skipping live sampling and external sandboxes.
    # - replay_rescore_fn ("pkg.mod:fn") optionally rescores/filters each replayed group.
    record_trajectory_tape: bool = False
    replay_trajectory_tape_path: str | None = None
    replay_rescore_fn: str | None = None

    def effective_loss_fn_config(self) -> dict[str, Any] | None:
        """Merge optional top-level MIS/TIS guardrails into ``loss_fn_config`` and validate bounds."""
        merged: dict[str, Any] = dict(self.loss_fn_config) if self.loss_fn_config else {}
        mis_tis_fields = {
            "mis_seq_low": self.mis_seq_low,
            "mis_seq_high": self.mis_seq_high,
            "mis_veto_ratio": self.mis_veto_ratio,
            "mis_token_low": self.mis_token_low,
            "mis_token_high": self.mis_token_high,
            "tis_clip_low": self.tis_clip_low,
            "tis_clip_high": self.tis_clip_high,
        }
        for key, value in mis_tis_fields.items():
            if value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ConfigurationError(f"{key} must be a finite number, got {value!r}")
            if key in merged and merged[key] != value:
                raise ConfigurationError(
                    f"Conflicting values for {key}: loss_fn_config[{key!r}]={merged[key]!r} vs {key}={value!r}"
                )
            merged[key] = float(value)

        if not merged:
            return None

        for key in mis_tis_fields:
            if key in merged and (type(merged[key]) not in (int, float) or not math.isfinite(merged[key])):
                raise ConfigurationError(f"loss_fn_config[{key!r}] must be a finite number, got {merged[key]!r}")

        tis_keys = ("tis_clip_low", "tis_clip_high")
        if self.loss_fn != "importance_sampling":
            bad_tis = [k for k in tis_keys if k in merged]
            if bad_tis:
                raise ConfigurationError(
                    f"loss_fn={self.loss_fn!r} does not support {bad_tis}; use importance_sampling"
                )
        for key in ("mis_seq_low", "mis_seq_high", "mis_token_high", "tis_clip_high"):
            if key in merged and merged[key] <= 0:
                raise ConfigurationError(f"{key} must be > 0, got {merged[key]!r}")
        for key in ("mis_token_low", "tis_clip_low"):
            if key in merged and merged[key] < 0:
                raise ConfigurationError(f"{key} must be >= 0, got {merged[key]!r}")
        if "mis_veto_ratio" in merged and merged["mis_veto_ratio"] <= 1.0:
            raise ConfigurationError(f"mis_veto_ratio must be > 1.0, got {merged['mis_veto_ratio']!r}")
        for low_key, high_key in (
            ("mis_seq_low", "mis_seq_high"),
            ("mis_token_low", "mis_token_high"),
            ("tis_clip_low", "tis_clip_high"),
        ):
            if low_key in merged and high_key in merged and merged[low_key] > merged[high_key]:
                raise ConfigurationError(
                    f"{low_key} ({merged[low_key]}) must be <= {high_key} ({merged[high_key]})"
                )
        return merged

    def effective_advantage_config(self) -> AdvantageConfig:
        """Resolve orthogonal advantage settings (or legacy ``adv_norm`` shorthand)."""
        try:
            return resolve_advantage_config(
                adv_baseline=self.adv_baseline,
                adv_std_norm=self.adv_std_norm,
                adv_norm=self.adv_norm,
                turn_discount=self.turn_discount,
                drop_failed_trajectories=self.drop_failed_trajectories,
            )
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    def effective_dynamic_sampling_config(self) -> DynamicSamplingConfig:
        """Build and validate dynamic sampling refill configuration."""
        cfg = DynamicSamplingConfig(
            enabled=self.dynamic_sampling_refill and self.remove_constant_reward_groups,
            max_groups_multiplier=self.dynamic_sampling_max_groups_multiplier,
            max_inflight_groups=self.dynamic_sampling_max_inflight_groups,
            max_straggler_rewinds=self.dynamic_sampling_max_straggler_rewinds,
            max_infra_rewinds=self.dynamic_sampling_max_infra_rewinds,
            drop_failed_trajectories=self.drop_failed_trajectories,
        )
        try:
            cfg.validate()
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        return cfg

    def validate(self, *, rollout_executor: Executor | None = None) -> None:
        """Fail-fast validation of cross-field execution, advantage, and loss constraints."""
        self.effective_loss_fn_config()
        self.effective_dynamic_sampling_config()
        self.effective_advantage_config()
        if self.async_config is not None:
            if self.async_config.max_steps_off_policy < 0:
                raise ConfigurationError(
                    "async_config.max_steps_off_policy must be >= 0, "
                    f"got {self.async_config.max_steps_off_policy!r}"
                )
            if self.async_config.groups_per_batch < 1:
                raise ConfigurationError(
                    "async_config.groups_per_batch must be >= 1, "
                    f"got {self.async_config.groups_per_batch!r}"
                )
            if self.async_config.max_inflight_groups < 0:
                raise ConfigurationError(
                    "async_config.max_inflight_groups must be >= 0, "
                    f"got {self.async_config.max_inflight_groups!r}"
                )
        if self.dynamic_sampling_refill:
            if not self.remove_constant_reward_groups:
                raise ConfigurationError(
                    "dynamic_sampling_refill=True requires remove_constant_reward_groups=True"
                )
            if self.stream_minibatch_config is not None:
                raise ConfigurationError(
                    "dynamic_sampling_refill=True is incompatible with stream_minibatch_config"
                )
            if self.async_config is not None:
                raise ConfigurationError(
                    "dynamic_sampling_refill=True is incompatible with async_config"
                )
            if rollout_executor is not None:
                raise ConfigurationError(
                    "dynamic_sampling_refill=True is incompatible with external rollout_executor "
                    "(worker processes cannot be cleanly cancelled on straggler cutoff)"
                )
        if self.normalize_loss_by_active_tokens and self.loss_fn not in (
            "importance_sampling",
            "ppo",
            "cispo",
        ):
            raise ConfigurationError(
                f"normalize_loss_by_active_tokens=True requires a 1-homogeneous advantage loss "
                f"('importance_sampling', 'ppo', or 'cispo'), got loss_fn={self.loss_fn!r} "
                "(client-side advantage scaling distorts non-homogeneous terms such as DRO beta)"
            )
        if self.lr_warmup_steps < 0:
            raise ConfigurationError(f"lr_warmup_steps must be >= 0, got {self.lr_warmup_steps!r}")
        if self.record_trajectory_tape:
            if self.stream_minibatch_config is not None:
                raise ConfigurationError(
                    "record_trajectory_tape is incompatible with stream_minibatch_config"
                )
            if self.async_config is not None:
                raise ConfigurationError("record_trajectory_tape is incompatible with async_config")
        if self.replay_rescore_fn is not None and self.replay_trajectory_tape_path is None:
            raise ConfigurationError("replay_rescore_fn requires replay_trajectory_tape_path")
        if self.replay_trajectory_tape_path is not None:
            if self.stream_minibatch_config is not None:
                raise ConfigurationError(
                    "replay_trajectory_tape_path is incompatible with stream_minibatch_config"
                )
            if self.async_config is not None:
                raise ConfigurationError(
                    "replay_trajectory_tape_path is incompatible with async_config"
                )
            load_rescore_fn(self.replay_rescore_fn)
        if self.deterministic:
            if self.seed is None:
                raise ConfigurationError("deterministic=True requires an explicit seed")
            if self.stream_minibatch_config is not None:
                raise ConfigurationError(
                    "deterministic=True is incompatible with stream_minibatch_config"
                )
            if self.async_config is not None:
                raise ConfigurationError("deterministic=True is incompatible with async_config")
            if self.dynamic_sampling_refill:
                raise ConfigurationError(
                    "deterministic=True is incompatible with dynamic_sampling_refill "
                    "(wall-clock FIRST_COMPLETED pool completion order is non-deterministic)"
                )

    def effective_termination(self) -> TerminationRewardPolicy | None:
        """The termination policy this run trains with.

        ``termination=None`` (the default) resolves via
        :func:`~tinker_cookbook.rl.rollout_presets.default_rollout_config_for_model`,
        so ``thinkingmachines/Inkling`` models get the agentic grade-then-clamp
        policy and other models get no reward adjustment.  An explicit
        policy wins.
        """
        if self.termination is not None:
            return self.termination
        return default_rollout_config_for_model(self.model_name).termination

    def effective_rollout_strategy(self) -> RolloutStrategy:
        """The group rollout strategy this run trains with.

        ``rollout_error_tolerance=None`` (the default) resolves via
        :func:`~tinker_cookbook.rl.rollout_presets.default_rollout_strategy_for_model`
        (``MinViableGroup`` for ``thinkingmachines/Inkling`` models, ``FailFast``
        otherwise).  Explicit values — ``False``, ``True``, or a strategy
        instance — win over the model default.
        """
        if self.rollout_error_tolerance is None:
            return default_rollout_strategy_for_model(self.model_name)
        return rollout_strategy_from_config(self.rollout_error_tolerance)


@trace.scope
async def run_single_evaluation(
    evaluator: SamplingClientEvaluator,
    config: Config,
    i_batch: int,
    sampling_client: tinker.SamplingClient,
    evaluator_label: str,
    store: TrainingRunStore | None = None,
) -> dict[str, Any]:
    """Run a single evaluator and return its metrics.

    Sets up a logtree scope for the evaluation, exports rollout summary JSONL
    when applicable (for ``RLTestSetEvaluator``), and delegates to the
    evaluator callable.

    Args:
        evaluator (SamplingClientEvaluator): The evaluator to run.
        config (Config): RL training configuration (used for logging settings).
        i_batch (int): Current training iteration index.
        sampling_client (tinker.SamplingClient): Sampling client with the
            current model weights.
        evaluator_label (str): Filesystem-safe label used for log file naming.

    Returns:
        dict[str, Any]: Evaluation metrics produced by the evaluator.
    """
    ev_name = _get_evaluator_name(evaluator)
    eval_base_name = f"eval_{evaluator_label}"
    iter_dir = iteration_dir(config.log_path, i_batch)
    async with _aget_logtree_scope(
        output_dir=iter_dir,
        num_groups_to_log=config.num_groups_to_log,
        f_name=eval_base_name,
        scope_name=f"Running evaluation {ev_name} {i_batch}",
        iteration=i_batch,
        store=store,
    ):
        if isinstance(evaluator, RLTestSetEvaluator):
            rollout_summary_export = (
                RolloutSummaryExportConfig(
                    split=f"eval/{evaluator_label}",
                    iteration=i_batch,
                    base_name=eval_base_name,
                    sampling_client_step=i_batch,
                )
                if config.rollout_json_export and iter_dir is not None
                else None
            )
            eval_metrics = await evaluator(
                sampling_client,
                rollout_summary_export=rollout_summary_export,
                store=store,
            )
        else:
            eval_metrics = await evaluator(sampling_client)
        return eval_metrics


@trace.scope
async def run_evaluations_parallel(
    evaluators: list[SamplingClientEvaluator],
    sampling_client: tinker.SamplingClient,
    config: Config,
    i_batch: int,
    store: TrainingRunStore | None = None,
) -> dict[str, Any]:
    """Run all evaluators in parallel and return aggregated metrics.

    Each evaluator is launched as an independent ``asyncio.Task``. Results
    are gathered and merged into a single metrics dictionary.

    Args:
        evaluators (list[SamplingClientEvaluator]): Evaluators to execute.
        sampling_client (tinker.SamplingClient): Sampling client with the
            current model weights.
        config (Config): RL training configuration.
        i_batch (int): Current training iteration index.

    Returns:
        dict[str, Any]: Merged metrics from all evaluators.
    """

    # Create tasks for all evaluators with names for better traceability
    tasks = []
    for i, evaluator in enumerate(evaluators):
        ev_name = _get_evaluator_name(evaluator)
        evaluator_label = _sanitize_filename_component(ev_name or str(i))
        task = asyncio.create_task(
            run_single_evaluation(
                evaluator, config, i_batch, sampling_client, evaluator_label, store=store
            ),
            name=f"eval_{evaluator_label}_iteration_{i_batch:06d}",
        )
        tasks.append(task)

    # Wait for all to complete
    results = await asyncio.gather(*tasks)

    # Merge all metrics
    metrics = {}
    for result in results:
        metrics.update(result)

    return metrics


def _finalize_iteration_logging(
    *,
    config: Config,
    i_batch: int,
    metrics: dict[str, Any],
    window: Any,
    ml_logger: ml_log.Logger,
    error_counter: RolloutErrorCounter | None = None,
    sampling_action_tokens: int | None = None,
    step_wall_s: float | None = None,
) -> None:
    """Attach timing, perf, and error metrics, export optional span Gantt chart, and log."""
    if error_counter is not None:
        metrics.update(error_counter.get_metrics())
    metrics.update(window.get_timing_metrics())
    if step_wall_s is not None:
        metrics["time/step"] = step_wall_s
        metrics["time/total"] = step_wall_s
        metrics["time/sampling"] = step_wall_s
    metrics.update(
        compute_perf_metrics(metrics, sampling_action_tokens=sampling_action_tokens)
    )
    window.save_timing(i_batch, store=ml_logger.store)
    if config.span_chart_every > 0 and i_batch % config.span_chart_every == 0:
        iter_dir = iteration_dir(config.log_path, i_batch)
        if iter_dir is not None:
            iter_dir.mkdir(parents=True, exist_ok=True)
            trace.save_gantt_chart_html(window, i_batch, iter_dir / "timing_gantt.html")
    ml_logger.log_metrics(metrics, step=i_batch)


@trace.scope
async def do_sync_training_with_stream_minibatch(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config: Config,
    training_client: tinker.TrainingClient,
    kl_reference_client: tinker.SamplingClient | None,
    evaluators: list[SamplingClientEvaluator],
    dataset: RLDataset,
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
    error_counter: RolloutErrorCounter | None = None,
    strategy: RolloutStrategy | None = None,
    checkpoint_mgr: checkpoint_utils.CheckpointManager | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
):
    """Implement fully synchronous on-policy training with minibatch streaming.

    Once enough trajectories for a minibatch have been accumulated, training
    begins immediately rather than waiting for the full batch. This overlaps
    sampling and training within a single iteration, reducing wall-clock time.

    Args:
        start_batch (int): First training iteration index (inclusive).
        end_batch (int): Last training iteration index (exclusive).
        num_batches (int): Total number of batches in the dataset, used for
            progress fraction calculation.
        config (Config): RL training configuration. Must have
            ``stream_minibatch_config`` set.
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        kl_reference_client (tinker.SamplingClient | None): Sampling client
            for the KL reference model, or None if KL penalty is disabled.
        evaluators (list[SamplingClientEvaluator]): Evaluators to run
            periodically during training.
        dataset (RLDataset): The RL dataset providing batches of
            ``EnvGroupBuilder`` instances.
        ml_logger (ml_log.Logger): Logger for metrics and W&B integration.
        tokenizer (Tokenizer): Tokenizer for decoding rollout tokens.
        error_counter (RolloutErrorCounter | None): Optional counter for
            tracking rollout errors. Defaults to None.
        strategy (RolloutStrategy | None): Rollout error handling strategy.
            Defaults to None.
    """
    # Initial sampling client
    assert checkpoint_mgr is not None
    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, checkpoint_mgr, start_batch, start_batch
    )
    if on_sampling_client_update is not None:
        on_sampling_client_update(sampling_client, start_batch)

    for i_batch in range(start_batch, end_batch):
        step_lr = effective_learning_rate(config.learning_rate, i_batch, config.lr_warmup_steps)
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": step_lr,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        with trace.trace_iteration(step=i_batch) as window:
            # Run evaluations
            if (
                config.eval_every > 0 and i_batch % config.eval_every == 0
            ) or i_batch == end_batch - 1:
                async with trace.scope_span("run_evals"):
                    eval_metrics = await run_evaluations_parallel(
                        evaluators, sampling_client, config, i_batch, store=ml_logger.store
                    )
                    metrics.update(eval_metrics)

            iter_dir = iteration_dir(config.log_path, i_batch)
            with _get_logtree_scope(
                iter_dir,
                config.num_groups_to_log,
                "train",
                f"RL Iteration {i_batch}",
                iteration=i_batch,
                store=ml_logger.store,
            ):
                # Samplers will produce trajectory groups asynchronously,
                # and the trainer will consume them as soon as they are ready
                trajectory_groups_queue: asyncio.Queue[
                    WrappedTrajectoryGroup | _Shutdown | None
                ] = asyncio.Queue()
                env_group_builders_P = dataset.get_batch(i_batch)

                @trace.scope
                async def trajectory_group_worker_task(
                    builder: EnvGroupBuilder, enable_logging: bool
                ) -> None:
                    worker_metrics: dict[str, Any] = {}
                    t_start = time.time()
                    async with trace.scope_span("trajectory_group_worker"):
                        trajectory_group = await do_group_rollout_and_filter_constant_reward(
                            sampling_client,
                            builder,
                            max_tokens=config.max_tokens,
                            temperature=config.temperature,
                            do_remove_constant_reward_groups=config.remove_constant_reward_groups,
                            enable_logging=enable_logging,
                            strategy=strategy,
                            termination=config.effective_termination(),
                            drop_failed_trajectories=config.drop_failed_trajectories,
                        )
                    worker_metrics["time/trajectory_group_worker_loop/total"] = (
                        time.time() - t_start
                    )
                    # Ingest error info (safe: same event loop thread)
                    if error_counter is not None:
                        error_counter.ingest(trajectory_group)
                    if trajectory_group is not None:
                        trajectory_groups_queue.put_nowait(
                            WrappedTrajectoryGroup(
                                trajectory_group=trajectory_group,
                                env_group_builder=builder,
                                sampling_client_step=i_batch,
                                metrics=worker_metrics,
                            )
                        )
                    else:
                        trajectory_groups_queue.put_nowait(None)

                # Sample all trajectories asynchronously. If we have multiple minibatches,
                # then sampling can overlap with training.
                for i, builder in enumerate(env_group_builders_P):
                    asyncio.create_task(
                        trajectory_group_worker_task(
                            builder, enable_logging=i < config.num_groups_to_log
                        ),
                        name=f"trajectory_group_worker_task_{i}",
                    )

                # Run multiple optimizer substeps per training iteration
                streaming_result = await do_train_step_streaming_and_get_sampling_client(
                    config,
                    i_batch,
                    trajectory_groups_queue,
                    training_client,
                    checkpoint_mgr,
                    kl_reference_client,
                    tokenizer,
                    current_sampling_client=sampling_client,
                    start_batch=start_batch,
                    on_sampling_client_update=on_sampling_client_update,
                )
                # _Shutdown cannot appear in the sync path's local queue
                assert streaming_result is not None, "Unexpected shutdown in sync streaming path"
                (
                    sampling_client,
                    full_batch_metrics,
                    full_batch_wrapped_trajectory_groups,
                ) = streaming_result

            _maybe_export_rollout_summary_jsonl(
                config=config,
                base_name="train",
                split="train",
                iteration=i_batch,
                groups_P=[
                    RolloutSummaryGroup(
                        trajectory_group=group.trajectory_group,
                        tags=group.env_group_builder.logging_tags(),
                        sampling_client_step=group.sampling_client_step,
                    )
                    for group in full_batch_wrapped_trajectory_groups
                ],
                store=ml_logger.store,
            )
            dataset.on_batch_complete(
                i_batch,
                [group.env_group_builder for group in full_batch_wrapped_trajectory_groups],
                [group.trajectory_group for group in full_batch_wrapped_trajectory_groups],
            )

        # Rolling checkpoint (fire-and-forget, overlaps with next iteration)
        if checkpoint_mgr is not None:
            await checkpoint_mgr.maybe_save_rolling_async(
                step=i_batch + 1, loop_state={"batch": i_batch + 1}
            )

        metrics.update(full_batch_metrics)
        _finalize_iteration_logging(
            config=config,
            i_batch=i_batch,
            metrics=metrics,
            window=window,
            ml_logger=ml_logger,
            error_counter=error_counter,
        )


@chz.chz
class WrappedTrajectoryGroup:
    """A wrapper around a trajectory group that includes generation metadata.

    Used when sampling and training are overlapped (streaming minibatch or
    async modes) so that staleness can be checked and stale groups requeued.

    Attributes:
        trajectory_group (TrajectoryGroup): The collected trajectory group.
        env_group_builder (EnvGroupBuilder): The builder that produced this
            group. Retained so that stale groups can be requeued.
        sampling_client_step (int): The training step at which the sampling
            client was created for this rollout.
        metrics (dict[str, Any]): Timing and worker-level metrics collected
            during rollout generation.
    """

    trajectory_group: TrajectoryGroup
    # The env group builder that produced the trajectory group.
    # Pass this along in case the sampler is too stale, and we need to
    # requeue this group.
    env_group_builder: EnvGroupBuilder
    # The step that produced this trajectory group.
    sampling_client_step: int
    metrics: dict[str, Any] = chz.field(default_factory=dict)
    queue_meta: tuple[int, _QueuedBuilder] | None = None


@dataclass
class _Shutdown:
    """Sentinel value to signal graceful shutdown through async queues.

    Used in the cascading shutdown protocol for async RL training:
    dataloader -> workers -> training loop -> evaluation loop.
    """

    pass


class _AsyncCounter:
    """Async-safe counter for tracking the number of alive worker tasks."""

    def __init__(self, start: int):
        self._value = start
        self._lock = asyncio.Lock()

    async def decrement_and_get(self) -> int:
        async with self._lock:
            self._value -= 1
            return self._value


@dataclass
class _AsyncFailedRollout:
    """Carries a failed rollout entry into the async training queue for infra accounting."""

    seq: int
    entry: _QueuedBuilder


@trace.scope
async def do_async_training(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config: Config,
    training_client: tinker.TrainingClient,
    kl_reference_client: tinker.SamplingClient | None,
    evaluators: list[SamplingClientEvaluator],
    dataset: RLDataset,
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
    error_counter: RolloutErrorCounter | None = None,
    strategy: RolloutStrategy | None = None,
    checkpoint_mgr: checkpoint_utils.CheckpointManager | None = None,
    initial_ds_batch_cursor: int | None = None,
    resume_state: dict[str, Any] | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
) -> dict[str, Any]:
    """Implement async off-policy training, capped at K steps off policy.

    Runs four concurrent coroutine groups:
    1. **Dataloader loop** -- pulls builders up to ``len(dataset)`` via
       :class:`DynamicSamplingPool` with staleness backpressure
       (``pending_limit``), anti-poison-pill demotion for rewinds, and
       exponential infra backoff.
    2. **Trajectory worker loops** (``max_inflight_groups or groups_per_batch``)
       -- run raw (pre-filter) group rollouts and enqueue outcomes.
    3. **Training loop** -- enforces infra circuit breaking and bounded rewinds
       via shared :class:`_InfraFailureTracker`, caps stale retries via
       ``max_straggler_rewinds``, logs pre-filter ``compute_raw_rollout_metrics``
       and inter-step throughput, publishes updated samplers immediately upon
       weight sync, calls ``dataset.on_batch_complete``, and checkpoints cursor
       state across periodic, rolling, and final saves.
    4. **Evaluation loop** -- drains due evaluations via a mailbox, including
       the final ``end_batch`` checkpoint before shutdown.
    """
    assert config.async_config is not None
    assert checkpoint_mgr is not None

    ds_cfg = config.effective_dynamic_sampling_config()
    pool_resume = dict(resume_state) if resume_state else {}
    if initial_ds_batch_cursor is not None and "ds_batch_cursor" not in pool_resume:
        pool_resume["ds_batch_cursor"] = initial_ds_batch_cursor
    cursor_pool = DynamicSamplingPool.from_checkpoint_state(
        dataset,
        ds_cfg,
        start_batch=start_batch,
        resume_state=pool_resume or None,
    )

    if start_batch >= end_batch:
        return {"batch": start_batch, **cursor_pool.state_dict()}

    num_workers = (
        config.async_config.max_inflight_groups
        if config.async_config.max_inflight_groups > 0
        else config.async_config.groups_per_batch
    )
    # Staleness backpressure bound (AReaL StalenessManager): caps total
    # in-flight + queued groups so workers cannot flood stale rollouts during
    # forward_backward / checkpointing.
    pending_limit = max(
        num_workers,
        (config.async_config.max_steps_off_policy + 1) * config.async_config.groups_per_batch,
    )

    env_group_builders_queue: asyncio.Queue[tuple[int, _QueuedBuilder] | _Shutdown] = asyncio.Queue(
        maxsize=1
    )
    trajectory_groups_queue: asyncio.Queue[
        WrappedTrajectoryGroup | _AsyncFailedRollout | _Shutdown | None
    ] = asyncio.Queue()

    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, checkpoint_mgr, start_batch, start_batch
    )
    sampling_client_step = start_batch
    if on_sampling_client_update is not None:
        on_sampling_client_update(sampling_client, sampling_client_step)

    work_event = asyncio.Event()
    # Live entries pulled from cursor_pool that are currently in
    # env_group_builders_queue, workers, or trajectory_groups_queue.
    pending_entries: dict[int, _QueuedBuilder] = {}
    partial_batch_entries: list[_QueuedBuilder] = []
    next_dispatch_seq = 0
    infra_backoff_until = 0.0
    alive_workers = num_workers
    last_completed_batch = start_batch

    eval_enabled = bool(evaluators) and config.eval_every > 0
    latest_eval_target: tuple[int, tinker.SamplingClient] | None = (
        (sampling_client_step, sampling_client)
        if eval_enabled and sampling_client_step % config.eval_every == 0
        else None
    )
    eval_wakeup_event = asyncio.Event()
    if latest_eval_target is not None:
        eval_wakeup_event.set()
    eval_shutdown = False

    def _current_extra_loop_state() -> dict[str, Any]:
        return cursor_pool.state_dict(extra_front=list(pending_entries.values()))

    def _publish_sampling_client(new_client: tinker.SamplingClient, new_step: int) -> None:
        """Install updated sampler immediately upon weight sync (before post-KL / I/O)."""
        nonlocal sampling_client, sampling_client_step, latest_eval_target
        sampling_client = new_client
        sampling_client_step = new_step
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_client, new_step)
        if eval_enabled and new_step % config.eval_every == 0:
            latest_eval_target = (new_step, new_client)
            eval_wakeup_event.set()

    @trace.scope
    async def dataloader_loop():
        """Feeds dataset builders up to len(dataset) with staleness backpressure."""
        nonlocal next_dispatch_seq
        try:
            while True:
                if cursor_pool.is_exhausted:
                    if not pending_entries:
                        break
                    work_event.clear()
                    await work_event.wait()
                    continue

                if len(pending_entries) >= pending_limit:
                    work_event.clear()
                    await work_event.wait()
                    continue

                remaining_backoff = infra_backoff_until - time.monotonic()
                if remaining_backoff > 0:
                    work_event.clear()
                    try:
                        await asyncio.wait_for(work_event.wait(), timeout=remaining_backoff)
                    except asyncio.TimeoutError:
                        pass
                    continue

                entry = cursor_pool.pull_one()
                if entry is None:
                    continue
                seq = next_dispatch_seq
                next_dispatch_seq += 1
                pending_entries[seq] = entry
                await env_group_builders_queue.put((seq, entry))

            logger.info("[dataloader_loop] No more data, shutting down trajectory group workers")
            for _ in range(num_workers):
                await env_group_builders_queue.put(_Shutdown())
            logger.info("[dataloader_loop] Terminated")
        except asyncio.CancelledError:
            logger.info("[dataloader_loop] Cancelled")
            raise

    @trace.scope
    async def trajectory_group_worker_loop(worker_id: int):
        """Generates raw (pre-filter) trajectory groups for one builder at a time."""
        nonlocal alive_workers
        try:
            while True:
                item = await env_group_builders_queue.get()
                if isinstance(item, _Shutdown):
                    logger.info(
                        "[trajectory_group_worker_loop_%d] Received shutdown signal", worker_id
                    )
                    break

                seq, entry = item
                sampling_client_copy = sampling_client
                sampling_client_step_copy = sampling_client_step
                builder = entry.builder.with_step(sampling_client_step_copy)
                rollout_seed = (
                    derive_seed(config.seed, sampling_client_step_copy, seq)
                    if config.seed is not None
                    else None
                )
                t_start = time.time()
                async with trace.scope_span("trajectory_group_worker"):
                    trajectory_group = await do_group_rollout_and_filter_constant_reward(
                        sampling_client_copy,
                        builder,
                        max_tokens=config.max_tokens,
                        temperature=config.temperature,
                        do_remove_constant_reward_groups=False,
                        strategy=strategy,
                        termination=config.effective_termination(),
                        rollout_seed=rollout_seed,
                        drop_failed_trajectories=config.drop_failed_trajectories,
                    )
                worker_metrics = {"time/trajectory_group_worker_loop/total": time.time() - t_start}
                if error_counter is not None:
                    error_counter.ingest(trajectory_group)
                if trajectory_group is None:
                    trajectory_groups_queue.put_nowait(_AsyncFailedRollout(seq=seq, entry=entry))
                else:
                    trajectory_groups_queue.put_nowait(
                        WrappedTrajectoryGroup(
                            trajectory_group=trajectory_group,
                            env_group_builder=builder,
                            sampling_client_step=sampling_client_step_copy,
                            metrics=worker_metrics,
                            queue_meta=(seq, entry),
                        )
                    )
        except asyncio.CancelledError:
            logger.info("[trajectory_group_worker_loop_%d] Cancelled", worker_id)
            raise

        alive_workers -= 1
        if alive_workers == 0:
            logger.info(
                "[trajectory_group_worker_loop] Last worker exited, shutting down training loop"
            )
            trajectory_groups_queue.put_nowait(_Shutdown())
        logger.info("[trajectory_group_worker_loop_%d] Terminated", worker_id)

    @trace.scope
    async def training_loop():
        """Accumulates raw groups, filters infra/stale/constant groups, and trains."""
        assert config.async_config is not None

        nonlocal sampling_client, sampling_client_step
        nonlocal last_completed_batch, infra_backoff_until, eval_shutdown

        i_batch = start_batch
        wrapped_trajectory_groups: list[WrappedTrajectoryGroup] = []
        raw_groups_since_step: list[TrajectoryGroup] = []
        stale_dropped_step = 0
        stale_dropped_permanent_step = 0
        raw_groups_finished_step = 0
        infra_tracker = _InfraFailureTracker(ds_cfg)
        prev_step_ts = time.monotonic()

        def _release_seq(seq: int) -> None:
            pending_entries.pop(seq, None)
            work_event.set()

        def _handle_infra_failure(seq: int, entry: _QueuedBuilder) -> bool:
            nonlocal raw_groups_finished_step, infra_backoff_until
            raw_groups_finished_step += 1
            step_label = f"Async step {i_batch}"
            backoff = infra_tracker.record_failure(
                step_label=step_label,
                tags=entry.builder.logging_tags(),
            )
            if infra_tracker.try_rewind(entry, step_label=step_label):
                cursor_pool.requeue_behind_fresh([entry], fresh_ahead=num_workers)
            _release_seq(seq)
            if backoff > 0 and not (cursor_pool.is_exhausted and not pending_entries):
                infra_backoff_until = max(infra_backoff_until, time.monotonic() + backoff)
            return False

        def filter_trajectory_group(
            item: WrappedTrajectoryGroup | _AsyncFailedRollout | None,
        ) -> bool:
            """Classify a raw worker outcome: infra -> stale -> raw metrics -> constant filter."""
            nonlocal infra_backoff_until
            nonlocal stale_dropped_step, stale_dropped_permanent_step, raw_groups_finished_step

            assert config.async_config is not None
            if item is None:
                return False
            if isinstance(item, _AsyncFailedRollout):
                return _handle_infra_failure(item.seq, item.entry)

            assert item.queue_meta is not None
            seq, entry = item.queue_meta
            if config.drop_failed_trajectories and _is_infra_failed_group(
                item.trajectory_group, ds_cfg.infra_failure_group_frac
            ):
                return _handle_infra_failure(seq, entry)

            infra_tracker.record_success()
            if infra_backoff_until > 0.0:
                infra_backoff_until = 0.0
                work_event.set()
            raw_groups_finished_step += 1

            if i_batch - item.sampling_client_step > config.async_config.max_steps_off_policy:
                stale_dropped_step += 1
                entry.cancel_count += 1
                if entry.cancel_count <= ds_cfg.max_straggler_rewinds:
                    logger.info(
                        "[training_loop] Step %d: Samples are too stale "
                        "(sample_step=%d, max_off_policy=%d, retry=%d/%d), demoting behind fresh work",
                        i_batch,
                        item.sampling_client_step,
                        config.async_config.max_steps_off_policy,
                        entry.cancel_count,
                        ds_cfg.max_straggler_rewinds,
                    )
                    cursor_pool.requeue_behind_fresh([entry], fresh_ahead=num_workers)
                else:
                    stale_dropped_permanent_step += 1
                    logger.warning(
                        "[training_loop] Step %d: Dropping chronically stale task "
                        "after %d stale discards (%s)",
                        i_batch,
                        entry.cancel_count,
                        entry.builder.logging_tags(),
                    )
                _release_seq(seq)
                return False

            raw_groups_since_step.append(item.trajectory_group)
            if config.remove_constant_reward_groups and not group_has_non_constant_rewards(
                item.trajectory_group,
                drop_failed_trajectories=config.drop_failed_trajectories,
            ):
                _release_seq(seq)
                return False

            _release_seq(seq)
            partial_batch_entries.append(entry)
            return True

        while i_batch < end_batch:
            if config.stream_minibatch_config is not None:
                with trace.trace_iteration(step=i_batch) as window:
                    streaming_result = await do_train_step_streaming_and_get_sampling_client(
                        config,
                        i_batch,
                        trajectory_groups_queue,  # type: ignore[arg-type]
                        training_client,
                        checkpoint_mgr,
                        kl_reference_client,
                        tokenizer,
                        filter_trajectory_group,  # type: ignore[arg-type]
                        current_sampling_client=sampling_client,
                        start_batch=start_batch,
                        extra_loop_state_fn=_current_extra_loop_state,
                        on_sampling_client_update=_publish_sampling_client,
                    )
                if streaming_result is None:
                    logger.info("[training_loop] Received shutdown signal from streaming")
                    break
                sampling_client, train_step_metrics, selected_wrapped = streaming_result
                step_metrics: dict[str, Any] = {}
            else:
                item = await trajectory_groups_queue.get()
                if isinstance(item, _Shutdown):
                    logger.info("[training_loop] Received shutdown signal")
                    break
                if not filter_trajectory_group(item):
                    continue
                assert isinstance(item, WrappedTrajectoryGroup)
                wrapped_trajectory_groups.append(item)
                if len(wrapped_trajectory_groups) < config.async_config.groups_per_batch:
                    continue

                logger.info(
                    "[training_loop] Step %d: Will train on batch, num groups: %d",
                    i_batch,
                    len(wrapped_trajectory_groups),
                )
                selected_wrapped = wrapped_trajectory_groups
                step_metrics = compute_sampling_client_metrics(selected_wrapped)
                extra_loop_state = _current_extra_loop_state()
                with trace.trace_iteration(step=i_batch) as window:
                    sampling_client, train_step_metrics = await do_train_step_and_get_sampling_client(
                        config,
                        i_batch,
                        training_client,
                        checkpoint_mgr,
                        kl_reference_client,
                        tokenizer,
                        [g.env_group_builder for g in selected_wrapped],
                        [g.trajectory_group for g in selected_wrapped],
                        start_batch=start_batch,
                        current_sampling_client=sampling_client,
                        extra_loop_state=extra_loop_state,
                        on_sampling_client_update=_publish_sampling_client,
                    )

            # Always advance sampling_client_step alongside i_batch so unchanged
            # weights on zero-advantage skipped steps never trigger off-policy
            # staleness livelock. (On normal steps, _publish_sampling_client
            # already published sampling_client and advanced sampling_client_step
            # before compute_post_kl.)
            skipped_zero_adv = bool(train_step_metrics.get("optim/skipped_zero_adv"))
            sampling_client_step = i_batch + 1
            partial_batch_entries.clear()
            last_completed_batch = i_batch + 1

            step_lr = effective_learning_rate(config.learning_rate, i_batch, config.lr_warmup_steps)
            metrics: dict[str, Any] = {
                "training_client/step": i_batch,
                "optim/lr": step_lr,
                "progress/done_frac": (i_batch + 1) / num_batches,
                "async/stale_dropped": float(stale_dropped_step),
                "async/stale_dropped_permanent": float(stale_dropped_permanent_step),
                "async/queue_depth": float(trajectory_groups_queue.qsize()),
                "async/raw_groups_finished": float(raw_groups_finished_step),
                "env/all/raw_infra_failed_groups": float(infra_tracker.total),
                "env/all/raw_dropped_infra_groups": float(infra_tracker.dropped),
            }
            if raw_groups_since_step:
                metrics.update(
                    compute_raw_rollout_metrics(
                        raw_groups_since_step,
                        drop_failed_trajectories=config.drop_failed_trajectories,
                    )
                )
            metrics.update(step_metrics)
            metrics.update(train_step_metrics)

            sampling_action_tokens = (
                sum(
                    len(transition.ac.tokens)
                    for tg in raw_groups_since_step
                    for traj in tg.trajectories_G
                    for transition in traj.transitions
                )
                if raw_groups_since_step
                else None
            )

            await asyncio.to_thread(
                _maybe_export_rollout_summary_jsonl,
                config=config,
                base_name="train",
                split="train",
                iteration=i_batch,
                groups_P=[
                    RolloutSummaryGroup(
                        trajectory_group=group.trajectory_group,
                        tags=group.env_group_builder.logging_tags(),
                        sampling_client_step=group.sampling_client_step,
                    )
                    for group in selected_wrapped
                ],
                store=ml_logger.store,
            )

            if skipped_zero_adv:
                await asyncio.to_thread(dataset.on_batch_complete, i_batch, [], [])
            else:
                await asyncio.to_thread(
                    dataset.on_batch_complete,
                    i_batch,
                    [g.env_group_builder for g in selected_wrapped],
                    [g.trajectory_group for g in selected_wrapped],
                )

            # Skip rolling save on final batch since main() immediately saves final checkpoint.
            if (i_batch + 1) < end_batch:
                rolling_loop_state = {"batch": i_batch + 1, **_current_extra_loop_state()}
                await checkpoint_mgr.maybe_save_rolling_async(
                    step=i_batch + 1, loop_state=rolling_loop_state
                )

            # Snapshot RolloutErrorCounter on the event loop (its documented
            # single-thread invariant) before offloading disk I/O to a worker thread.
            if error_counter is not None:
                metrics.update(error_counter.get_metrics())
            now_ts = time.monotonic()
            step_wall_s = max(now_ts - prev_step_ts, 1e-9)
            prev_step_ts = now_ts
            await asyncio.to_thread(
                _finalize_iteration_logging,
                config=config,
                i_batch=i_batch,
                metrics=metrics,
                window=window,
                ml_logger=ml_logger,
                error_counter=None,
                sampling_action_tokens=sampling_action_tokens,
                step_wall_s=step_wall_s,
            )

            i_batch += 1
            wrapped_trajectory_groups = []
            raw_groups_since_step = []
            stale_dropped_step = 0
            stale_dropped_permanent_step = 0
            raw_groups_finished_step = 0
            infra_tracker.reset_step_counts()

        eval_shutdown = True
        eval_wakeup_event.set()
        logger.info("[training_loop] Terminated")

    @trace.scope
    async def evaluation_loop():
        """Drains pending evaluations from the mailbox, including any final end_batch eval."""
        nonlocal latest_eval_target
        if not eval_enabled:
            return

        while True:
            if latest_eval_target is None:
                if eval_shutdown:
                    break
                eval_wakeup_event.clear()
                await eval_wakeup_event.wait()
                continue

            eval_step, eval_client = latest_eval_target
            latest_eval_target = None
            metrics: dict[str, Any] = {}
            with trace.trace_iteration(step=eval_step) as window:
                eval_metrics = await run_evaluations_parallel(
                    evaluators,
                    eval_client,
                    config,
                    eval_step,
                    store=ml_logger.store,
                )
                metrics.update(eval_metrics)
            metrics.update(window.get_timing_metrics())
            await asyncio.to_thread(ml_logger.log_metrics, metrics, step=eval_step)
        logger.info("[evaluation_loop] Terminated")

    dataloader_task = asyncio.create_task(dataloader_loop(), name="dataloader_loop")
    worker_tasks = [
        asyncio.create_task(
            trajectory_group_worker_loop(i), name=f"trajectory_group_worker_loop_{i}"
        )
        for i in range(num_workers)
    ]
    training_task = asyncio.create_task(training_loop(), name="training_loop")
    eval_task = asyncio.create_task(evaluation_loop(), name="evaluation_loop")

    bg_tasks = [dataloader_task, *worker_tasks]
    all_monitored = [training_task, dataloader_task, *worker_tasks, eval_task]
    completed_cleanly = False
    try:
        while not training_task.done():
            pending_monitored = [t for t in all_monitored if not t.done()]
            done, _ = await asyncio.wait(
                pending_monitored, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                if task is training_task:
                    continue
                exc = task.exception()
                if exc is not None:
                    raise exc
        training_task.result()
        completed_cleanly = True
    finally:
        eval_shutdown = True
        eval_wakeup_event.set()
        to_cancel = [t for t in [training_task, *bg_tasks] if not t.done()]
        for t in to_cancel:
            t.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)
        if not eval_task.done():
            if not completed_cleanly:
                eval_task.cancel()
            await asyncio.gather(eval_task, return_exceptions=True)

    return {
        "batch": last_completed_batch,
        **cursor_pool.state_dict(
            extra_front=[*partial_batch_entries, *pending_entries.values()]
        ),
    }

@trace.scope
async def save_checkpoint_and_get_sampling_client(
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    i_batch: int,
    start_batch: int = 0,
    *,
    extra_loop_state: dict[str, Any] | None = None,
) -> tuple[tinker.SamplingClient, dict[str, Any]]:
    """Save a checkpoint (if due) and return a fresh sampling client.

    When ``i_batch`` falls on the periodic checkpoint cadence, a full
    checkpoint (weights + optimizer state) is persisted via
    *checkpoint_mgr*. Otherwise a lightweight sampler-only snapshot is
    created so that subsequent rollouts use the latest weights.

    Args:
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        checkpoint_mgr (checkpoint_utils.CheckpointManager): Manager that
            handles periodic checkpoint saves.
        i_batch (int): Current training iteration index.
        start_batch (int): First iteration index of this run, used to avoid
            checkpointing on the very first step. Defaults to 0.
        extra_loop_state (dict[str, Any] | None): Optional extra keys merged
            into ``loop_state`` when saving a periodic checkpoint (e.g.
            ``ds_batch_cursor`` for dynamic sampling refill).

    Returns:
        tuple[tinker.SamplingClient, dict[str, Any]]: A sampling client
        loaded with the latest weights, and a (possibly empty) metrics dict.
    """
    metrics: dict[str, Any] = {}
    if i_batch > start_batch and checkpoint_mgr.should_save_periodic(i_batch):
        loop_state = {"batch": i_batch, **(extra_loop_state or {})}
        path_dict = await checkpoint_mgr.save_periodic_async(
            step=i_batch, loop_state=loop_state
        )
        return training_client.create_sampling_client(path_dict["sampler_path"]), metrics
    else:
        async with trace.scope_span("save_checkpoint"):
            return await training_client.save_weights_and_get_sampling_client_async(), metrics


@trace.scope
async def prepare_minibatch(
    env_group_builders_P: Sequence[EnvGroupBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    tokenizer: Tokenizer,
    kl_reference_client: tinker.SamplingClient | None,
    kl_penalty_coef: float,
    kl_discount_factor: float,
    monitor_kl_base: bool = False,
    *,
    advantage_config: AdvantageConfig | None = None,
    drop_failed_trajectories: bool = False,
    turn_discount: float = 1.0,
    adv_norm: AdvNormMode = "none",
) -> tuple[list[tinker.Datum], dict[str, Any]]:
    """Convert trajectory groups into training data with computed advantages.

    Computes per-trajectory metrics, prints sample groups, assembles
    ``tinker.Datum`` objects with advantages, and optionally incorporates a
    KL penalty against a reference policy.

    Args:
        env_group_builders_P (Sequence[EnvGroupBuilder]): Builders that
            produced each trajectory group (used for logging tags).
        trajectory_groups_P (list[TrajectoryGroup]): Collected trajectory
            groups to convert.
        tokenizer (Tokenizer): Tokenizer for decoding tokens during logging.
        kl_reference_client (tinker.SamplingClient | None): Sampling client
            for the KL reference model, or None if KL penalty is disabled.
        kl_penalty_coef (float): Coefficient for the KL penalty term. Set
            to 0 to disable.
        kl_discount_factor (float): Position-based discount factor for KL
            penalty terms.

    Returns:
        tuple[list[tinker.Datum], dict[str, Any]]: A list of training datums
        and a dict of trajectory and KL penalty metrics.
    """
    adv_cfg = (
        advantage_config
        if advantage_config is not None
        else resolve_advantage_config(
            adv_norm=adv_norm,
            turn_discount=turn_discount,
            drop_failed_trajectories=drop_failed_trajectories,
        )
    )

    # Compute trajectory metrics
    metrics = {}
    taglist_P = [env_group_builder.logging_tags() for env_group_builder in env_group_builders_P]
    metrics.update(compute_trajectory_metrics(trajectory_groups_P, taglist_P))

    # Print up to two trajectory groups
    for traj_group in trajectory_groups_P[:2]:
        print_group(traj_group, tokenizer, advantage_config=adv_cfg)

    # Assemble training data via orthogonal AdvantageConfig pipeline
    async with trace.scope_span("assemble_training_data"):
        data_D, _metadata_D = build_training_datums(trajectory_groups_P, adv_cfg)

    # Incorporate KL penalty (or monitor-only KL vs base when kl_penalty_coef == 0)
    if (kl_penalty_coef > 0 or monitor_kl_base) and kl_reference_client is not None:
        async with trace.scope_span("kl_vs_base"):
            try:
                kl_penalty_metrics = await incorporate_kl_penalty(
                    data_D,
                    kl_reference_client,
                    kl_penalty_coef,
                    kl_discount_factor,
                )
                metrics.update(kl_penalty_metrics)
            except Exception as exc:
                if kl_penalty_coef > 0:
                    raise
                logger.warning("Monitor-only kl_vs_base skipped (backend unsupported): %s", exc)

    return data_D, metrics


@trace.scope
async def compute_full_batch_metrics_and_get_sampling_client(
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    i_batch: int,
    data_D: list[tinker.Datum],
    training_logprobs_D: list[torch.Tensor],
    do_compute_post_kl: bool,
    *,
    training_entropies_D: list[torch.Tensor] | None = None,
    loss_fn: LossFnType | None = None,
    loss_fn_config: dict[str, Any] | None = None,
    need_sampling_client: bool = True,
    start_batch: int = 0,
    extra_loop_state: dict[str, Any] | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
) -> tuple[tinker.SamplingClient | None, dict[str, Any]]:
    """Compute end-of-iteration metrics and return a fresh sampling client.

    Calculates KL divergence between the sampling and training log-probs,
    saves a checkpoint (if due), and optionally computes post-update KL
    metrics using the newly checkpointed weights. When ``need_sampling_client``
    is ``False`` (e.g. offline trajectory tape replay with no evaluators and
    ``compute_post_kl=False``), periodic checkpoints are still persisted on
    schedule while skipping unnecessary sampler weight exports.
    """
    metrics = {}

    # Compute KL and policy-dynamics diagnostics (skipped if train_step skipped zero-adv batch)
    if training_logprobs_D:
        async with trace.scope_span("compute_kl_sample_train"):
            kl_sample_train_metrics = compute_kl_sample_train(
                data_D,
                training_logprobs_D,
                training_entropies_D=training_entropies_D,
                loss_fn=loss_fn,
                loss_fn_config=loss_fn_config,
            )
            metrics.update(kl_sample_train_metrics)

    if not need_sampling_client and not do_compute_post_kl:
        if i_batch > start_batch and checkpoint_mgr.should_save_periodic(i_batch):
            loop_state = {"batch": i_batch, **(extra_loop_state or {})}
            await checkpoint_mgr.save_periodic_async(
                step=i_batch, loop_state=loop_state
            )
        return None, metrics

    # Get a sampling client using the new weights and notify listeners immediately
    # BEFORE compute_post_kl / disk I/O so concurrent async turns waiting on a
    # Full-FT weight transition unblock right after broadcast finishes.
    sampling_client, checkpoint_metrics = await save_checkpoint_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        i_batch,
        start_batch,
        extra_loop_state=extra_loop_state,
    )
    if on_sampling_client_update is not None:
        on_sampling_client_update(sampling_client, i_batch)
    metrics.update(checkpoint_metrics)

    # Compute post-KL metrics if configured
    if do_compute_post_kl:
        async with trace.scope_span("compute_post_kl"):
            post_kl_metrics = await compute_post_kl(data_D, sampling_client)
            metrics.update(post_kl_metrics)

    return sampling_client, metrics


@trace.scope
async def do_train_step_streaming_and_get_sampling_client(
    config: Config,
    i_batch: int,
    trajectory_groups_queue: asyncio.Queue[WrappedTrajectoryGroup | _Shutdown | None],
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    kl_reference_client: tinker.SamplingClient | None,
    tokenizer: Tokenizer,
    trajectory_group_filter: Callable[[WrappedTrajectoryGroup | None], bool] = lambda _: True,
    *,
    current_sampling_client: tinker.SamplingClient | None = None,
    start_batch: int = 0,
    extra_loop_state_fn: Callable[[], dict[str, Any]] | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
) -> tuple[tinker.SamplingClient, dict[str, Any], list[WrappedTrajectoryGroup]] | None:
    """Consume trajectory groups from a queue and train as minibatches become ready.

    As soon as enough trajectories for a minibatch have accumulated, a
    ``forward_backward`` call is enqueued. After all minibatches in a substep
    are submitted, one ``optim_step`` is issued. This overlaps sampling I/O
    with GPU training.

    Args:
        config (Config): RL training configuration. Must have
            ``stream_minibatch_config`` set.
        i_batch (int): Current training iteration index.
        trajectory_groups_queue (asyncio.Queue): Queue yielding
            ``WrappedTrajectoryGroup``, ``None`` (filtered/failed group), or
            ``_Shutdown`` sentinel.
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        kl_reference_client (tinker.SamplingClient | None): Sampling client
            for the KL reference model, or None if KL penalty is disabled.
        tokenizer (Tokenizer): Tokenizer for decoding tokens during logging.
        trajectory_group_filter (Callable): Predicate applied to each
            dequeued group. Groups for which the filter returns False are
            skipped. Defaults to accepting all groups.

    Returns:
        tuple[tinker.SamplingClient, dict[str, Any], list[WrappedTrajectoryGroup]] | None:
        A 3-tuple of (sampling client with updated weights, aggregated
        metrics, list of all trajectory groups used for training), or None
        if a ``_Shutdown`` sentinel was received.
    """
    assert config.stream_minibatch_config is not None
    assert config.stream_minibatch_config.groups_per_batch % config.num_substeps == 0, (
        f"{config.stream_minibatch_config.groups_per_batch=} must be divisible by {config.num_substeps=}"
    )
    # Number of groups across all minibatches in each optimizer substep
    groups_per_substep = config.stream_minibatch_config.groups_per_batch // config.num_substeps
    assert groups_per_substep % config.stream_minibatch_config.num_minibatches == 0, (
        f"{groups_per_substep} must be divisible by {config.stream_minibatch_config.num_minibatches=}"
    )
    # Number of groups per minibatch in each optimizer substep
    groups_per_minibatch = groups_per_substep // config.stream_minibatch_config.num_minibatches

    trace.update_scope_context({"step": i_batch})

    metrics = {}

    # Run multiple optimizer substeps per training iteration
    all_data_D: list[tinker.Datum] = []
    all_training_logprobs_D: list[torch.Tensor] = []
    all_training_entropies_D: list[torch.Tensor] = []
    all_have_entropies = True
    all_fwd_bwd_results: list[tinker.ForwardBackwardOutput] = []
    all_fwd_bwd_action_tokens: list[int] = []
    all_fwd_bwd_total_tokens: list[int] = []
    all_optim_metrics: list[dict[str, float] | None] = []
    kl_base_weighted_entries: list[tuple[dict[str, float], int]] = []
    all_wrapped_trajectory_groups: list[WrappedTrajectoryGroup] = []
    substep0_datum_count: int | None = None
    for i_substep in range(config.num_substeps):
        # Run multiple minibatches per substep
        # Once we have enough trajectories for a minibatch, train on them
        wrapped_trajectory_groups = []
        forward_backward_futures: list[tinker.APIFuture[tinker.ForwardBackwardOutput]] = []
        substep_mb_action_tokens: list[int] = []
        substep_mb_total_tokens: list[int] = []
        i_minibatch = 0
        while i_minibatch < config.stream_minibatch_config.num_minibatches:
            wrapped_trajectory_group = await trajectory_groups_queue.get()
            if isinstance(wrapped_trajectory_group, _Shutdown):
                logger.info("[do_train_step_streaming] Received shutdown signal")
                return None
            if not trajectory_group_filter(wrapped_trajectory_group):
                continue
            wrapped_trajectory_groups.append(wrapped_trajectory_group)

            if len(wrapped_trajectory_groups) < groups_per_minibatch:
                continue
            logger.info(
                f"[stream_minibatch] Step {i_batch}, Substep {i_substep}/{config.num_substeps}, Minibatch {i_minibatch}/{config.stream_minibatch_config.num_minibatches}: Will train on minibatch, num groups: {len(wrapped_trajectory_groups)}"
            )

            # Note: we may have removed trajectory groups that have the same reward.
            # To have the same results as the sync implementation, we will
            # remove these and train on a smaller batch.
            wrapped_trajectory_groups = [g for g in wrapped_trajectory_groups if g is not None]
            if len(wrapped_trajectory_groups) == 0:
                i_minibatch += 1
                continue

            data_D, prepare_minibatch_metrics = await prepare_minibatch(
                [g.env_group_builder for g in wrapped_trajectory_groups],
                [g.trajectory_group for g in wrapped_trajectory_groups],
                tokenizer,
                kl_reference_client,
                kl_penalty_coef=config.kl_penalty_coef,
                kl_discount_factor=config.kl_discount_factor,
                monitor_kl_base=(
                    config.kl_base_monitor_every > 0 and i_batch % config.kl_base_monitor_every == 0
                ),
                advantage_config=config.effective_advantage_config(),
            )
            mb_action_tokens = _count_action_tokens(data_D)
            mb_total_tokens = _count_total_tokens(data_D)
            kl_base_mb = {
                k: float(v)
                for k, v in prepare_minibatch_metrics.items()
                if k.startswith("kl_policy_base")
            }
            if kl_base_mb:
                kl_base_weighted_entries.append((kl_base_mb, mb_action_tokens))

            if not data_D or not has_nonzero_advantage(data_D):
                logger.warning(
                    "[stream_minibatch] Step %d Substep %d Minibatch %d: zero active advantages; skipping fwd_bwd",
                    i_batch,
                    i_substep,
                    i_minibatch,
                )
                i_minibatch += 1
                wrapped_trajectory_groups = []
                continue

            # Enqueue forward-backward (we'll await results after all minibatches are enqueued)
            mb_scale = (
                1.0 / (mb_action_tokens * config.stream_minibatch_config.num_minibatches)
                if config.normalize_loss_by_active_tokens and mb_action_tokens > 0
                else 1.0
            )
            send_data = scale_datum_advantages(data_D, mb_scale) if mb_scale != 1.0 else data_D
            async with trace.scope_span(
                f"train/fwd_bwd_substep_{i_substep}_mb_{i_minibatch}_enqueue"
            ):
                forward_backward_futures.append(
                    await training_client.forward_backward_async(
                        [_remove_mask(d) for d in send_data],
                        loss_fn=config.loss_fn,
                        loss_fn_config=config.effective_loss_fn_config(),
                    )
                )
            substep_mb_action_tokens.append(mb_action_tokens)
            substep_mb_total_tokens.append(mb_total_tokens)
            all_data_D.extend(data_D)
            all_wrapped_trajectory_groups.extend(wrapped_trajectory_groups)
            i_minibatch += 1
            wrapped_trajectory_groups = []

        if not forward_backward_futures:
            logger.warning(
                "[stream_minibatch] Step %d Substep %d: 0 valid minibatches; skipping optim_step",
                i_batch,
                i_substep,
            )
            metrics["optim/skipped_zero_adv"] = 1.0
            continue

        # Enqueue optim_step before awaiting results (so they land on same clock cycle)
        step_lr = effective_learning_rate(config.learning_rate, i_batch, config.lr_warmup_steps)
        adam_params = tinker.AdamParams(
            learning_rate=step_lr,
            beta1=config.adam_beta1,
            beta2=config.adam_beta2,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
            grad_clip_norm=config.grad_clip_norm,
        )
        async with trace.scope_span(f"train/optim_substep_{i_substep}_enqueue"):
            optim_future = await training_client.optim_step_async(adam_params)

        # Now consume all forward-backward results
        for i_mb, (fwd_bwd_future, mb_ac_toks, mb_tot_toks) in enumerate(
            safezip(forward_backward_futures, substep_mb_action_tokens, substep_mb_total_tokens)
        ):
            async with trace.scope_span(f"train/fwd_bwd_substep_{i_substep}_mb_{i_mb}_consume"):
                fwd_bwd_result = await fwd_bwd_future.result_async()
                all_fwd_bwd_results.append(fwd_bwd_result)
                all_fwd_bwd_action_tokens.append(mb_ac_toks)
                all_fwd_bwd_total_tokens.append(mb_tot_toks)
                all_training_logprobs_D.extend(_training_logprobs_from_fwd_bwd(fwd_bwd_result))
                mb_entropies = _training_entropies_from_fwd_bwd(fwd_bwd_result)
                if mb_entropies is None:
                    all_have_entropies = False
                elif all_have_entropies:
                    all_training_entropies_D.extend(mb_entropies)

        async with trace.scope_span(f"train/optim_substep_{i_substep}_consume"):
            optim_result = await optim_future.result_async()
        all_optim_metrics.append(optim_result.metrics)
        if i_substep == 0:
            substep0_datum_count = len(all_data_D)

    if not all_data_D:
        metrics["optim/skipped_zero_adv"] = 1.0
        extra_ls = extra_loop_state_fn() if extra_loop_state_fn is not None else None
        if (i_batch + 1) > start_batch and checkpoint_mgr.should_save_periodic(i_batch + 1):
            await checkpoint_mgr.save_periodic_async(
                step=i_batch + 1, loop_state={"batch": i_batch + 1, **(extra_ls or {})}
            )
        if current_sampling_client is not None:
            return current_sampling_client, metrics, all_wrapped_trajectory_groups
        sampling_client, ckpt_metrics = await save_checkpoint_and_get_sampling_client(
            training_client,
            checkpoint_mgr,
            i_batch + 1,
            start_batch=start_batch,
            extra_loop_state=extra_ls,
        )
        if on_sampling_client_update is not None:
            on_sampling_client_update(sampling_client, i_batch + 1)
        metrics.update(ckpt_metrics)
        return sampling_client, metrics, all_wrapped_trajectory_groups

    # Aggregate metrics across the entire batch
    metrics.update(_aggregate_streaming_kl_base_metrics(kl_base_weighted_entries))
    if (
        config.num_substeps > 1
        and substep0_datum_count is not None
        and 0 < substep0_datum_count < len(all_data_D)
    ):
        metrics.update(
            _compute_substep0_tim_metrics(
                all_data_D[:substep0_datum_count],
                all_training_logprobs_D[:substep0_datum_count],
            )
        )
    stream_loss_scales = [
        (1.0 / (tok * config.stream_minibatch_config.num_minibatches))
        if (config.normalize_loss_by_active_tokens and tok > 0)
        else 1.0
        for tok in all_fwd_bwd_action_tokens
    ]
    metrics.update(
        aggregate_fwd_bwd_metrics(
            all_fwd_bwd_results,
            action_tokens_per_call=all_fwd_bwd_action_tokens,
            total_tokens_per_call=all_fwd_bwd_total_tokens,
            loss_scale_per_call=stream_loss_scales,
        )
    )
    metrics.update(aggregate_optim_metrics(all_optim_metrics))
    metrics.update(compute_batch_token_metrics(all_data_D))
    all_trajectory_groups = [g.trajectory_group for g in all_wrapped_trajectory_groups]
    metrics["repro/batch_prompt_hash"] = compute_batch_prompt_hash(all_trajectory_groups)
    metrics.update(compute_sampling_client_metrics(all_wrapped_trajectory_groups))
    metrics.update(
        compute_trajectory_metrics(
            all_trajectory_groups,
            [g.env_group_builder.logging_tags() for g in all_wrapped_trajectory_groups],
        )
    )
    if "env/all/by_group/unique_response_frac" in metrics:
        metrics["repro/group_unique_response_frac"] = metrics[
            "env/all/by_group/unique_response_frac"
        ]
    (
        sampling_client,
        full_batch_metrics,
    ) = await compute_full_batch_metrics_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        # NOTE: saving the checkpoint as the i + 1 step
        i_batch + 1,
        all_data_D,
        all_training_logprobs_D,
        config.compute_post_kl
        or (config.compute_post_kl_every > 0 and i_batch % config.compute_post_kl_every == 0),
        training_entropies_D=(
            all_training_entropies_D if all_have_entropies and all_training_entropies_D else None
        ),
        loss_fn=config.loss_fn,
        loss_fn_config=config.effective_loss_fn_config(),
        start_batch=start_batch,
        extra_loop_state=(extra_loop_state_fn() if extra_loop_state_fn is not None else None),
        on_sampling_client_update=on_sampling_client_update,
    )
    metrics.update(full_batch_metrics)
    return sampling_client, metrics, all_wrapped_trajectory_groups


@trace.scope
async def do_train_step_and_get_sampling_client(
    config: Config,
    i_batch: int,
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    kl_reference_client: tinker.SamplingClient | None,
    tokenizer: Tokenizer,
    env_group_builders_P: Sequence[EnvGroupBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    *,
    need_sampling_client: bool = True,
    start_batch: int = 0,
    current_sampling_client: tinker.SamplingClient | None = None,
    extra_loop_state: dict[str, Any] | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
) -> tuple[tinker.SamplingClient | None, dict[str, Any]]:
    """Prepare a minibatch, run one training step, and return updated weights.

    This is the standard (non-streaming) single-iteration training step. It
    prepares data from trajectory groups, calls :func:`train_step`, computes
    full-batch metrics, and checkpoints.

    Args:
        config (Config): RL training configuration.
        i_batch (int): Current training iteration index.
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        kl_reference_client (tinker.SamplingClient | None): Sampling client
            for the KL reference model, or None if KL penalty is disabled.
        tokenizer (Tokenizer): Tokenizer for decoding tokens during logging.
        env_group_builders_P (Sequence[EnvGroupBuilder]): Builders that
            produced each trajectory group.
        trajectory_groups_P (list[TrajectoryGroup]): Collected trajectory
            groups for this iteration.

    Returns:
        tuple[tinker.SamplingClient, dict[str, Any]]: A sampling client
        loaded with post-update weights, and a dict of all metrics from
        minibatch preparation, training, and checkpointing.
    """
    trace.update_scope_context({"step": i_batch})

    metrics: dict[str, Any] = {}
    data_D, prepare_minibatch_metrics = await prepare_minibatch(
        env_group_builders_P,
        trajectory_groups_P,
        tokenizer,
        kl_reference_client,
        kl_penalty_coef=config.kl_penalty_coef,
        kl_discount_factor=config.kl_discount_factor,
        monitor_kl_base=(
            config.kl_base_monitor_every > 0 and i_batch % config.kl_base_monitor_every == 0
        ),
        advantage_config=config.effective_advantage_config(),
    )
    metrics.update(prepare_minibatch_metrics)
    metrics.update(compute_batch_token_metrics(data_D))
    metrics["repro/batch_prompt_hash"] = compute_batch_prompt_hash(trajectory_groups_P)
    if "env/all/by_group/unique_response_frac" in metrics:
        metrics["repro/group_unique_response_frac"] = metrics[
            "env/all/by_group/unique_response_frac"
        ]

    step_lr = effective_learning_rate(config.learning_rate, i_batch, config.lr_warmup_steps)
    training_entropies_D: list[torch.Tensor] = []
    training_logprobs_D = await train_step(
        data_D=data_D,
        training_client=training_client,
        learning_rate=step_lr,
        num_substeps=config.num_substeps,
        loss_fn=config.loss_fn,
        loss_fn_config=config.effective_loss_fn_config(),
        grad_clip_norm=config.grad_clip_norm,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_eps=config.adam_eps,
        weight_decay=config.weight_decay,
        metrics=metrics,
        normalize_loss_by_active_tokens=config.normalize_loss_by_active_tokens,
        training_entropies_out=training_entropies_D,
    )

    if not training_logprobs_D:
        # train_step skipped (empty datums or all-zero advantages): weights did not
        # change, so keep the current sampling client and avoid safezip mismatch,
        # while still honoring periodic checkpoint boundaries (e.g. save_every=10).
        if (i_batch + 1) > start_batch and checkpoint_mgr.should_save_periodic(i_batch + 1):
            loop_state = {"batch": i_batch + 1, **(extra_loop_state or {})}
            await checkpoint_mgr.save_periodic_async(step=i_batch + 1, loop_state=loop_state)
        return current_sampling_client, metrics

    sampling_client, full_batch_metrics = await compute_full_batch_metrics_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        # NOTE: saving the checkpoint as the i + 1 step
        i_batch + 1,
        data_D,
        training_logprobs_D,
        config.compute_post_kl
        or (config.compute_post_kl_every > 0 and i_batch % config.compute_post_kl_every == 0),
        training_entropies_D=(training_entropies_D or None),
        loss_fn=config.loss_fn,
        loss_fn_config=config.effective_loss_fn_config(),
        need_sampling_client=need_sampling_client,
        start_batch=start_batch,
        extra_loop_state=extra_loop_state,
        on_sampling_client_update=on_sampling_client_update,
    )
    metrics.update(full_batch_metrics)

    return sampling_client, metrics


@trace.scope
async def do_sync_training(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config: Config,
    training_client: tinker.TrainingClient,
    kl_reference_client: tinker.SamplingClient | None,
    evaluators: list[SamplingClientEvaluator],
    dataset: RLDataset | None,
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
    error_counter: RolloutErrorCounter | None = None,
    strategy: RolloutStrategy | None = None,
    checkpoint_mgr: checkpoint_utils.CheckpointManager | None = None,
    initial_ds_batch_cursor: int | None = None,
    resume_state: dict[str, Any] | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
) -> dict[str, Any]:
    """Implement fully synchronous on-policy training.

    Each iteration samples all trajectory groups in parallel (via
    :func:`gather_with_progress`), trains on the full batch, checkpoints,
    and then runs evaluations. This is the simplest execution mode and
    guarantees that all training data is fully on-policy.

    Args:
        start_batch (int): First training iteration index (inclusive).
        end_batch (int): Last training iteration index (exclusive).
        num_batches (int): Total number of batches in the dataset, used for
            progress fraction calculation.
        config (Config): RL training configuration.
        training_client (tinker.TrainingClient): Client connected to the
            Tinker training service.
        kl_reference_client (tinker.SamplingClient | None): Sampling client
            for the KL reference model, or None if KL penalty is disabled.
        evaluators (list[SamplingClientEvaluator]): Evaluators to run
            periodically during training.
        dataset (RLDataset): The RL dataset providing batches of
            ``EnvGroupBuilder`` instances.
        ml_logger (ml_log.Logger): Logger for metrics and W&B integration.
        tokenizer (Tokenizer): Tokenizer for decoding rollout tokens.
        error_counter (RolloutErrorCounter | None): Optional counter for
            tracking rollout errors. Defaults to None.
        strategy (RolloutStrategy | None): Rollout error handling strategy.
            Defaults to None.
    """
    assert checkpoint_mgr is not None
    tape_writer = (
        TrajectoryTapeWriter(
            Path(config.log_path) / TAPE_DIRNAME,
            metadata={
                "model_name": config.model_name,
                "recipe_name": config.recipe_name,
                "seed": config.seed,
                "deterministic": config.deterministic,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
            },
        )
        if config.record_trajectory_tape
        else None
    )
    tape_reader = (
        TrajectoryTapeReader(config.replay_trajectory_tape_path)
        if config.replay_trajectory_tape_path is not None
        else None
    )
    rescore_fn = load_rescore_fn(config.replay_rescore_fn) if tape_reader is not None else None

    needs_sampling_client = (
        tape_reader is None
        or (bool(evaluators) and config.eval_every > 0)
        or config.compute_post_kl
        or config.compute_post_kl_every > 0
    )
    sampling_client: tinker.SamplingClient | None = None
    if needs_sampling_client:
        sampling_client, _ = await save_checkpoint_and_get_sampling_client(
            training_client, checkpoint_mgr, start_batch, start_batch
        )
        if on_sampling_client_update is not None:
            on_sampling_client_update(sampling_client, start_batch)

    # Stateful, resumable streaming dynamic sampling pool (when enabled).
    ds_cfg = config.effective_dynamic_sampling_config()
    refill_pool: DynamicSamplingPool | None = None
    if ds_cfg.enabled and tape_reader is None and dataset is not None:
        pool_resume = dict(resume_state) if resume_state else {}
        if initial_ds_batch_cursor is not None and "ds_batch_cursor" not in pool_resume:
            pool_resume["ds_batch_cursor"] = initial_ds_batch_cursor
        refill_pool = DynamicSamplingPool.from_checkpoint_state(
            dataset,
            ds_cfg,
            start_batch=start_batch,
            resume_state=pool_resume or None,
        )

    async def _checkpoint_step_boundary(step_next: int, loop_state: dict[str, Any]) -> None:
        if step_next > start_batch and checkpoint_mgr.should_save_periodic(step_next):
            await checkpoint_mgr.save_periodic_async(step=step_next, loop_state=loop_state)
        await checkpoint_mgr.maybe_save_rolling_async(step=step_next, loop_state=loop_state)

    last_completed_batch = start_batch

    for i_batch in range(start_batch, end_batch):
        if refill_pool is not None and refill_pool.is_exhausted:
            logger.info(
                "Batch %d: dataset exhausted under dynamic_sampling_refill (cursor=%d/%d); stopping cleanly",
                i_batch,
                refill_pool.ds_batch_cursor,
                len(dataset) if dataset is not None else 0,
            )
            break

        step_lr = effective_learning_rate(config.learning_rate, i_batch, config.lr_warmup_steps)
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": step_lr,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        sampling_action_tokens: int | None = None
        with trace.trace_iteration(step=i_batch) as window:
            # Run evaluations
            if config.eval_every > 0 and i_batch % config.eval_every == 0 and evaluators:
                assert sampling_client is not None
                async with trace.scope_span("run_evals"):
                    eval_metrics = await run_evaluations_parallel(
                        evaluators, sampling_client, config, i_batch, store=ml_logger.store
                    )
                    metrics.update(eval_metrics)

            # Initialize logtree trace for this iteration if logging is enabled
            iter_dir = iteration_dir(config.log_path, i_batch)

            if tape_reader is not None:
                # Offline Replayable Trajectory Dataflow: skip live sampling & sandboxes
                tape_record = tape_reader.load_step(i_batch)
                if rescore_fn is not None:
                    tape_record = apply_rescore_to_step(tape_record, rescore_fn)
                metrics["repro/replay_from_tape"] = 1.0
                batch_skipped = tape_record.skipped or not tape_record.trajectory_groups
                if batch_skipped:
                    logger.warning(f"Batch {i_batch}: replayed tape step is empty/skipped, skipping batch")
                else:
                    env_group_builders_P = tape_record.make_builders()
                    trajectory_groups_P = tape_record.trajectory_groups
            else:
                assert dataset is not None
                group_sampling_times: list[float] = []

                async def _timed_group_rollout(
                    builder: EnvGroupBuilder, group_idx: int, *, record_time: bool = True
                ) -> tuple[TrajectoryGroup | None, float]:
                    t0 = time.perf_counter()
                    res = await do_group_rollout_and_filter_constant_reward(
                        sampling_client,
                        builder,
                        max_tokens=config.max_tokens,
                        temperature=config.temperature,
                        do_remove_constant_reward_groups=False,
                        enable_logging=group_idx < config.num_groups_to_log,
                        strategy=strategy,
                        termination=config.effective_termination(),
                        rollout_seed=(
                            derive_seed(config.seed, i_batch, group_idx)
                            if config.seed is not None
                            else None
                        ),
                    )
                    elapsed = time.perf_counter() - t0
                    if record_time:
                        group_sampling_times.append(elapsed)
                    return res, elapsed

                if refill_pool is not None:
                    async with trace.scope_span("sampling"):
                        with _get_logtree_scope(
                            output_dir=iter_dir,
                            num_groups_to_log=config.num_groups_to_log,
                            f_name="train",
                            scope_name=f"RL Iteration {i_batch}",
                            iteration=i_batch,
                            store=ml_logger.store,
                        ):
                            pool_result = await refill_pool.sample_step(
                                i_batch,
                                lambda b, seq: _timed_group_rollout(b, seq, record_time=False),
                                error_counter=error_counter,
                            )
                    if pool_result.exhausted:
                        break
                    metrics.update(pool_result.metrics)
                    group_sampling_times.extend(pool_result.sampling_times)
                    successful = pool_result.successful
                else:
                    # Standard fixed-size sync batch sampling
                    env_group_builders_P = dataset.get_batch(i_batch)
                    async with trace.scope_span("sampling"):
                        with _get_logtree_scope(
                            output_dir=iter_dir,
                            num_groups_to_log=config.num_groups_to_log,
                            f_name="train",
                            scope_name=f"RL Iteration {i_batch}",
                            iteration=i_batch,
                            store=ml_logger.store,
                        ):
                            # Note: do_remove_constant_reward_groups=False here because we remove
                            # constant reward groups after all rollouts are collected (below)
                            timed_results_P = await gather_with_progress(
                                (
                                    _timed_group_rollout(builder, i, record_time=True)
                                    for i, builder in enumerate(env_group_builders_P)
                                ),
                                desc=f"Sampling batch {i_batch}",
                            )
                            results_P = [res for res, _ in timed_results_P]
                    # Ingest error info from results
                    if error_counter is not None:
                        for result in results_P:
                            error_counter.ingest(result)
                    # Filter out None results (from errored or fully-failed groups)
                    successful = [
                        (builder, tg)
                        for builder, tg in safezip(env_group_builders_P, results_P)
                        if tg is not None
                    ]

                if group_sampling_times:
                    t_max = max(group_sampling_times)
                    t_min = min(group_sampling_times)
                    t_mean = sum(group_sampling_times) / len(group_sampling_times)
                    metrics["time/sampling_time_max"] = t_max
                    metrics["time/sampling_time_min"] = t_min
                    metrics["time/sampling_time_mean"] = t_mean
                    if t_mean > 0.0:
                        metrics["time/sampling_straggler_ratio"] = t_max / t_mean

                batch_skipped = not successful
                if batch_skipped:
                    logger.warning(f"Batch {i_batch}: all groups failed or filtered, skipping batch")
                    if tape_writer is not None:
                        tape_writer.write_step(
                            step=i_batch,
                            trajectory_groups=[],
                            tags_per_group=[],
                            skipped=True,
                        )
                else:
                    env_group_builders_P = [s[0] for s in successful]
                    trajectory_groups_P = [s[1] for s in successful]
                    if tape_writer is not None:
                        tape_writer.write_step(
                            step=i_batch,
                            trajectory_groups=trajectory_groups_P,
                            tags_per_group=[b.logging_tags() for b in env_group_builders_P],
                            sampling_client_steps=[i_batch] * len(trajectory_groups_P),
                            skipped=False,
                            metadata={
                                "batch_prompt_hash": compute_batch_prompt_hash(trajectory_groups_P),
                            },
                        )

            extra_loop_state = refill_pool.state_dict() if refill_pool is not None else None
            step_loop_state = {"batch": i_batch + 1, **(extra_loop_state or {})}
            if batch_skipped:
                if dataset is not None:
                    dataset.on_batch_complete(i_batch, [], [])
                if checkpoint_mgr is not None and checkpoint_mgr.should_save_periodic(i_batch + 1):
                    await _checkpoint_step_boundary(i_batch + 1, step_loop_state)
            else:
                # Always log true unfiltered rollout metrics & reproducibility metrics
                # BEFORE constant-reward filtering so filtering never hides seed collapse,
                # diverges from the trajectory tape's batch_prompt_hash, or undercounts
                # generated tokens in perf/sample_tokens_per_sec.
                metrics.update(
                    compute_raw_rollout_metrics(
                        trajectory_groups_P,
                        drop_failed_trajectories=config.drop_failed_trajectories,
                    )
                )
                pre_filter_repro_metrics: dict[str, Any] = {
                    "repro/batch_prompt_hash": compute_batch_prompt_hash(trajectory_groups_P),
                    "repro/group_unique_response_frac": compute_group_unique_response_frac(
                        trajectory_groups_P
                    ),
                }
                sampling_action_tokens = sum(
                    len(transition.ac.tokens)
                    for tg in trajectory_groups_P
                    for traj in tg.trajectories_G
                    for transition in traj.transitions
                )
                _maybe_export_rollout_summary_jsonl(
                    config=config,
                    base_name="train",
                    split="train",
                    iteration=i_batch,
                    groups_P=[
                        RolloutSummaryGroup(
                            trajectory_group=trajectory_group,
                            tags=env_group_builder.logging_tags(),
                            sampling_client_step=i_batch,
                        )
                        for env_group_builder, trajectory_group in safezip(
                            env_group_builders_P, trajectory_groups_P
                        )
                    ],
                    store=ml_logger.store,
                )

                if config.remove_constant_reward_groups:
                    env_group_builders_P, trajectory_groups_P = (
                        filter_non_constant_reward_groups_with_builders(
                            env_group_builders_P,
                            trajectory_groups_P,
                            drop_failed_trajectories=config.drop_failed_trajectories,
                        )
                    )

                if not trajectory_groups_P:
                    # Strictly skip training & optim_step when 0 mixed-reward groups survived
                    # so AdamW never coasts on stale prior-step momentum with zero gradient.
                    logger.warning(
                        f"Batch {i_batch}: 0 non-constant-reward groups survived filtering; "
                        "skipping train_step and optim_step (weights & Adam state preserved)"
                    )
                    metrics.update(pre_filter_repro_metrics)
                    metrics["optim/skipped_zero_adv"] = 1.0
                    if dataset is not None:
                        dataset.on_batch_complete(i_batch, [], [])
                    if checkpoint_mgr is not None and checkpoint_mgr.should_save_periodic(i_batch + 1):
                        await _checkpoint_step_boundary(i_batch + 1, step_loop_state)
                else:
                    # Train step
                    sampling_client, train_step_metrics = await do_train_step_and_get_sampling_client(
                        config,
                        i_batch,
                        training_client,
                        checkpoint_mgr,
                        kl_reference_client,
                        tokenizer,
                        env_group_builders_P,
                        trajectory_groups_P,
                        need_sampling_client=needs_sampling_client,
                        start_batch=start_batch,
                        current_sampling_client=sampling_client,
                        extra_loop_state=extra_loop_state,
                        on_sampling_client_update=on_sampling_client_update,
                    )

                    metrics.update(train_step_metrics)
                    metrics.update(pre_filter_repro_metrics)
                    if dataset is not None and not train_step_metrics.get("optim/skipped_zero_adv"):
                        dataset.on_batch_complete(i_batch, env_group_builders_P, trajectory_groups_P)

                    # Rolling checkpoint (submitted synchronously for seq_id ordering;
                    # completion & prev-delete overlap with next iteration).
                    # Skip on final batch since main() immediately saves the final checkpoint.
                    if checkpoint_mgr is not None and (i_batch + 1) < end_batch:
                        await checkpoint_mgr.maybe_save_rolling_async(
                            step=i_batch + 1, loop_state=step_loop_state
                        )

        last_completed_batch = i_batch + 1
        _finalize_iteration_logging(
            config=config,
            i_batch=i_batch,
            metrics=metrics,
            window=window,
            ml_logger=ml_logger,
            error_counter=error_counter,
            sampling_action_tokens=sampling_action_tokens,
        )

    return {
        "batch": last_completed_batch,
        **(refill_pool.state_dict() if refill_pool is not None else {}),
    }


@trace.scope
async def main(
    config: Config,
    rollout_executor: Executor | None = None,
    on_sampling_client_update: Callable[[tinker.SamplingClient, int], None] | None = None,
):
    """Main training loop for MDP RL.

    Orchestrates the full RL training lifecycle: initializes the Tinker
    service and training clients, resumes from checkpoints if available,
    builds the dataset and evaluators, dispatches to the appropriate
    execution mode (sync, async, or streaming minibatch), and saves a
    final checkpoint upon completion.

    Args:
        config (Config): Training configuration.
        rollout_executor (Executor | None): Optional ``concurrent.futures.Executor``
            for offloading group rollouts to separate processes or remote
            workers. Pass ``ProcessPoolExecutor(max_workers=N,
            mp_context=multiprocessing.get_context("spawn"))`` for
            multi-process execution, or any custom ``Executor`` (Ray,
            cluster dispatchers, etc.). Process pools must use the
            ``"spawn"`` (or ``"forkserver"``) start method: the Tinker
            client's background event-loop thread does not survive
            ``fork()``, so fork-started workers (the Linux default) hang
            silently. Default ``None`` runs rollouts as asyncio
            coroutines in-process.

    Raises:
        ConfigurationError: If ``kl_penalty_coef > 0`` but
            ``kl_reference_config`` is not set.

    Example::

        import asyncio
        from tinker_cookbook.rl.train import Config, main

        config = Config(
            learning_rate=1e-5,
            dataset_builder=my_dataset_builder,
            model_name="Qwen/Qwen3.5-9B",
            renderer_name="qwen3_5_disable_thinking",
            max_tokens=2048,
            log_path="./logs/my_rl_run",
        )
        asyncio.run(main(config=config))
    """

    # Validate dynamic sampling, advantage, loss-scaling, and execution constraints
    config.validate(rollout_executor=rollout_executor)
    effective_adv_cfg = config.effective_advantage_config()
    if config.seed is not None:
        seed_everything(config.seed)

    if rollout_executor is not None:
        set_rollout_executor(rollout_executor)
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        config=config,
        wandb_name=config.wandb_name,
    )
    effective_loss_fn_config = config.effective_loss_fn_config()
    if config.save_run_fingerprint:
        write_run_fingerprint(
            config.log_path,
            base_url=config.base_url or os.environ.get("TINKER_BASE_URL"),
            extra_metadata={
                "model_name": config.model_name,
                "tokenizer_path": config.tokenizer_path,
                "renderer_name": config.renderer_name,
                "chat_template_kwargs": config.chat_template_kwargs,
                "renderer_thinking_retention": config.renderer_thinking_retention,
                "recipe_name": config.recipe_name,
                "learning_rate": config.learning_rate,
                "lr_warmup_steps": config.lr_warmup_steps,
                "adam_beta1": config.adam_beta1,
                "adam_beta2": config.adam_beta2,
                "adam_eps": config.adam_eps,
                "weight_decay": config.weight_decay,
                "grad_clip_norm": config.grad_clip_norm,
                "loss_fn": config.loss_fn,
                "loss_fn_config": effective_loss_fn_config,
                "lora_rank": config.lora_rank,
                "num_substeps": config.num_substeps,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
                "kl_penalty_coef": config.kl_penalty_coef,
                "kl_discount_factor": config.kl_discount_factor,
                "remove_constant_reward_groups": config.remove_constant_reward_groups,
                "dynamic_sampling_refill": config.dynamic_sampling_refill,
                "dynamic_sampling_max_groups_multiplier": config.dynamic_sampling_max_groups_multiplier,
                "dynamic_sampling_max_inflight_groups": config.dynamic_sampling_max_inflight_groups,
                "dynamic_sampling_max_straggler_rewinds": config.dynamic_sampling_max_straggler_rewinds,
                "dynamic_sampling_max_infra_rewinds": config.dynamic_sampling_max_infra_rewinds,
                "drop_failed_trajectories": config.drop_failed_trajectories,
                "turn_discount": config.turn_discount,
                "adv_norm": config.adv_norm,
                "adv_baseline": effective_adv_cfg.baseline,
                "adv_std_norm": effective_adv_cfg.std_norm,
                "normalize_loss_by_active_tokens": config.normalize_loss_by_active_tokens,
                "max_steps": config.max_steps,
                "seed": config.seed,
                "deterministic": config.deterministic,
                "record_trajectory_tape": config.record_trajectory_tape,
                "replay_trajectory_tape_path": config.replay_trajectory_tape_path,
                "replay_rescore_fn": config.replay_rescore_fn,
                "load_checkpoint_path": config.load_checkpoint_path,
                "async_config": (
                    {
                        "max_steps_off_policy": config.async_config.max_steps_off_policy,
                        "groups_per_batch": config.async_config.groups_per_batch,
                        "max_inflight_groups": config.async_config.max_inflight_groups,
                    }
                    if config.async_config is not None
                    else None
                ),
                "execution_mode": (
                    "async"
                    if config.async_config is not None
                    else (
                        "stream_minibatch"
                        if config.stream_minibatch_config is not None
                        else "sync"
                    )
                ),
            },
        )
    store = ml_logger.store
    if config.enable_trace:
        # Get and rename the current (main) task
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = str(Path(config.log_path) / "trace_events.jsonl")
        logger.info(f"Tracing is enabled. Trace events will be saved to {trace_events_path}")
        logger.info(
            f"Run `python tinker_cookbook/utils/trace.py {trace_events_path} trace.json` and visualize in chrome://tracing or https://ui.perfetto.dev/"
        )
        trace.trace_init(output_file=trace_events_path)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata(config.recipe_name),
    )
    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link
    checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, config.renderer_name)
    model_info.warn_if_renderer_not_recommended(config.model_name, config.renderer_name)

    # Walk checkpoints.jsonl newest -> oldest so an expired rolling checkpoint
    # automatically falls back to the newest surviving periodic/rolling checkpoint.
    all_ckpts = [
        r for r in checkpoint_utils.load_checkpoints_file(config.log_path) if r.state_path
    ]
    resume_info: checkpoint_utils.CheckpointRecord | None = None
    training_client = None
    for cand in reversed(all_ckpts):
        try:
            await checkpoint_utils.check_renderer_name_for_checkpoint_async(
                service_client, cand.state_path, config.renderer_name
            )
            training_client = (
                await service_client.create_training_client_from_state_with_optimizer_async(
                    cand.state_path, user_metadata=user_metadata
                )
            )
            resume_info = cand
            if cand is not all_ckpts[-1]:
                logger.warning(
                    "Fell back from expired/missing checkpoint %s to surviving checkpoint %s (batch=%s)",
                    all_ckpts[-1].state_path,
                    cand.state_path,
                    cand.batch,
                )
            logger.info(f"Resumed training from {resume_info.state_path}")
            break
        except Exception as exc:
            msg = str(exc).lower()
            is_missing = any(
                tok in msg for tok in ("unknown checkpoint", "does not exist", "not found", "404")
            )
            if is_missing and cand.get("rolling"):
                logger.warning(
                    "Rolling checkpoint %s is no longer available on server (%s); trying earlier checkpoint",
                    cand.state_path,
                    exc,
                )
                continue
            raise

    if resume_info:
        start_batch = resume_info.batch
        resume_state = dict(resume_info.extra)
        initial_ds_batch_cursor = resume_info.get("ds_batch_cursor", start_batch)
    else:
        start_batch = 0
        resume_state = None
        initial_ds_batch_cursor = 0

    if training_client is not None:
        pass
    elif config.load_checkpoint_path:
        # Starting fresh from a checkpoint - load weights only (fresh optimizer)
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(
            service_client, config.load_checkpoint_path, config.renderer_name
        )
        training_client = await service_client.create_training_client_from_state_async(
            config.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {config.load_checkpoint_path}")
    else:
        lora_kwargs: dict[str, Any] = {}
        if config.seed is not None and config.lora_rank > 0:
            lora_kwargs["seed"] = config.seed
        training_client = await service_client.create_lora_training_client_async(
            config.model_name, rank=config.lora_rank, user_metadata=user_metadata, **lora_kwargs
        )

    # Get tokenizer.
    tokenizer = get_tokenizer(config.tokenizer_path or config.model_name)

    # Create dataset from thunk (skipped during offline tape replay so external sandboxes
    # and datasets never need to be initialized).
    if config.replay_trajectory_tape_path is not None:
        tape_reader_for_len = TrajectoryTapeReader(config.replay_trajectory_tape_path)
        available = tape_reader_for_len.available_steps()
        if not available:
            raise ConfigurationError(
                f"Trajectory tape has no recorded steps: {tape_reader_for_len.tape_dir}"
            )
        dataset = None
        maybe_test_dataset = None
        num_batches = tape_reader_for_len.num_steps()
        if start_batch < num_batches and start_batch not in available:
            raise ConfigurationError(
                f"Trajectory tape {tape_reader_for_len.tape_dir} is missing start_batch={start_batch} "
                f"(available steps: {available[0]}..{available[-1]})"
            )
    else:
        dataset, maybe_test_dataset = await config.dataset_builder()
        num_batches = len(dataset)
    # Build rollout strategy and error counter from config
    strategy = config.effective_rollout_strategy()
    error_counter = RolloutErrorCounter() if strategy.catches_group_errors else None

    evaluators = [evaluator() for evaluator in config.evaluator_builders]
    if maybe_test_dataset is not None:
        evaluators.append(
            RLTestSetEvaluator(
                maybe_test_dataset,
                max_tokens=config.max_tokens,
                strategy=strategy,
            )
        )

    end_batch = min(config.max_steps, num_batches) if config.max_steps is not None else num_batches
    logger.info(f"Will train on {end_batch} batches")

    # Create KL reference client once if KL penalty or monitor-only base KL is enabled
    if config.kl_penalty_coef > 0:
        if config.kl_reference_config is None:
            raise ConfigurationError(
                "kl_reference_config must be specified when kl_penalty_coef > 0"
            )
        kl_reference_client = service_client.create_sampling_client(
            base_model=config.kl_reference_config.base_model,
            model_path=config.kl_reference_config.load_checkpoint_path,
        )
    elif config.kl_base_monitor_every > 0:
        try:
            if config.kl_reference_config is not None:
                kl_reference_client = service_client.create_sampling_client(
                    base_model=config.kl_reference_config.base_model,
                    model_path=config.kl_reference_config.load_checkpoint_path,
                )
            else:
                kl_reference_client = service_client.create_sampling_client(
                    base_model=config.model_name
                )
        except Exception as exc:
            logger.warning("Could not initialize monitor-only kl_reference_client: %s", exc)
            kl_reference_client = None
    else:
        kl_reference_client = None

    checkpoint_mgr = checkpoint_utils.CheckpointManager(
        training_client=training_client,
        service_client=service_client,
        log_path=config.log_path,
        save_every=config.save_every,
        ttl_seconds=config.ttl_seconds,
        rolling_save_every=config.rolling_save_every,
        rolling_ttl_seconds=config.rolling_ttl_seconds,
        store=store,
        initial_prev_rolling_path=(
            resume_info.state_path
            if (resume_info is not None and resume_info.get("rolling"))
            else None
        ),
    )

    # Training loop
    if config.async_config is not None:
        training_func = do_async_training
    elif config.stream_minibatch_config is not None:
        training_func = do_sync_training_with_stream_minibatch
    else:
        training_func = do_sync_training
    extra_train_kwargs: dict[str, Any] = {
        "on_sampling_client_update": on_sampling_client_update,
    }
    if training_func in (do_sync_training, do_async_training):
        extra_train_kwargs["initial_ds_batch_cursor"] = initial_ds_batch_cursor
        extra_train_kwargs["resume_state"] = resume_state
    try:
        final_loop_state = await training_func(
            start_batch=start_batch,
            end_batch=end_batch,
            num_batches=end_batch,
            config=config,
            training_client=training_client,
            kl_reference_client=kl_reference_client,
            evaluators=evaluators,
            dataset=dataset,
            ml_logger=ml_logger,
            tokenizer=tokenizer,
            error_counter=error_counter,
            strategy=strategy,
            checkpoint_mgr=checkpoint_mgr,
            **extra_train_kwargs,
        )
    except BaseException:
        await checkpoint_mgr._resolve_pending_periodic_async()
        await checkpoint_mgr._resolve_pending_rolling_async()
        raise

    # Save final checkpoint (preserving exact completed step & dynamic refill state)
    if start_batch < end_batch:
        loop_state = final_loop_state if isinstance(final_loop_state, dict) else {"batch": end_batch}
        await checkpoint_mgr.save_final_async(loop_state=loop_state)
    else:
        logger.info("Training was already complete; nothing to do")
        await checkpoint_mgr.finalize_async()

    # Cleanup
    if rollout_executor is not None:
        rollout_executor.shutdown(wait=True)
        set_rollout_executor(None)
    ml_logger.close()
    logger.info("Training completed successfully")
