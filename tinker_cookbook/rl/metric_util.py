import asyncio
import itertools
import logging
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tinker_cookbook.stores.training_store import TrainingRunStore

import numpy as np
import tinker

from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.eval.benchmarks._types import BenchmarkResult
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.data_processing import (
    FlatOb,
    _flat_ob_token_len,
    _flatten_chunks,
    _is_prefix,
)
from tinker_cookbook.rl.rollout_logging import (
    RolloutSummaryExportConfig,
    serialize_rollout_summaries,
)
from tinker_cookbook.rl.rollout_strategy import RolloutStrategy
from tinker_cookbook.rl.rollouts import (
    RolloutErrorCounter,
    do_group_rollout,
    do_group_rollout_and_filter_constant_reward,
    get_rollout_executor,
)
from tinker_cookbook.rl.types import (
    PARSE_ERROR_MASKED_METRIC_KEY,
    STOP_METRIC_PREFIX,
    EnvGroupBuilder,
    RLDataset,
    Trajectory,
    TrajectoryGroup,
)
from tinker_cookbook.utils import logtree
from tinker_cookbook.utils.misc_utils import all_same, dict_mean

logger = logging.getLogger(__name__)

_EPISODE_RATE_KEYS: frozenset[str] = frozenset(
    {
        "rollout_failed",
        "zero_reward_on_limit",
        "num_truncations_max_turn_tokens",
        "context_overflow",
    }
)
_TURN_RATE_KEYS: frozenset[str] = frozenset({PARSE_ERROR_MASKED_METRIC_KEY})
_TRUNCATION_STOP_REASONS: frozenset[str] = frozenset(
    {
        "length",
        "max_tokens",
        "max_sampled_tokens",
        "context_overflow",
    }
)
_TRUNCATION_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "stop/length",
        "stop/max_tokens",
        "stop/max_sampled_tokens",
        "stop/context_overflow",
        "context_overflow",
        "num_truncations_max_turn_tokens",
    }
)


def _has_repeated_ngram(tokens: list[int], n: int = 8, min_repeats: int = 4) -> bool:
    """Return True if any contiguous ``n``-gram occurs at least ``min_repeats`` times."""
    if len(tokens) < n:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        c = counts.get(gram, 0) + 1
        if c >= min_repeats:
            return True
        counts[gram] = c
    return False


def _episode_seq_rep_n(turns: Sequence[Sequence[int]], n: int = 20) -> float:
    """Welleck et al. (ICLR 2020) ``seq-rep-n`` / Open-R1 per-turn gram-weighted repetition.

    Each turn with ``len(toks) >= n`` contributes ``len(grams)`` total n-grams and
    ``len(grams) - len(set(grams))`` repeated n-grams.
    """
    total_grams = 0
    rep_grams = 0
    for toks in turns:
        m = len(toks)
        if m < n:
            continue
        num_grams = m - n + 1
        t_tup = tuple(toks)
        unique_grams = len({t_tup[i : i + n] for i in range(num_grams)})
        total_grams += num_grams
        rep_grams += num_grams - unique_grams
    return (rep_grams / total_grams) if total_grams > 0 else 0.0


def _turn_repeated_ngram_covered_tokens(tokens: Sequence[int], n: int = 40) -> int:
    """Yeo et al. (2025, arXiv:2502.03373 App. C.2 Alg. 1) repeated n-gram token count.

    Marks ``[i, i + n)`` on every second+ occurrence of an ``n``-gram within a turn
    using a difference array so interval coverage runs in O(L).
    """
    m = len(tokens)
    if m < n:
        return 0
    t_tup = tuple(tokens)
    seen: set[tuple[int, ...]] = set()
    diff = [0] * (m + 1)
    has_repeat = False
    for i in range(m - n + 1):
        gram = t_tup[i : i + n]
        if gram in seen:
            diff[i] += 1
            diff[i + n] -= 1
            has_repeat = True
        else:
            seen.add(gram)
    if not has_repeat:
        return 0
    covered = 0
    running = 0
    for idx in range(m):
        running += diff[idx]
        if running > 0:
            covered += 1
    return covered


def _episode_repeat_ngram_token_frac(turns: Sequence[Sequence[int]], n: int = 40) -> float:
    """Fraction of episode action tokens covered by any repeated within-turn ``n``-gram."""
    total_ac = 0
    covered_ac = 0
    for toks in turns:
        total_ac += len(toks)
        covered_ac += _turn_repeated_ngram_covered_tokens(toks, n=n)
    return (covered_ac / total_ac) if total_ac > 0 else 0.0


def _trajectory_unique_token_counts(traj: Trajectory) -> tuple[int, int]:
    """Return ``(unique_ob_tokens, trained_ac_tokens)`` matching ``trajectory_to_data``.

    Prefix-extending turns only contribute incremental observation delta tokens
    (avoiding quadratic multi-turn history overcounting), and transitions with
    ``parse_error_masked >= 1.0`` are excluded from ``trained_ac_tokens``.
    """
    full_seq: FlatOb = []
    unique_ob_tokens = 0
    trained_ac_tokens = 0
    for transition in traj.transitions:
        ob_flat = _flatten_chunks(transition.ob.chunks)
        if not full_seq:
            delta_ob_flat = ob_flat
        elif _is_prefix(full_seq, ob_flat):
            delta_ob_flat = ob_flat[len(full_seq) :]
        else:
            full_seq = []
            delta_ob_flat = ob_flat
        unique_ob_tokens += _flat_ob_token_len(delta_ob_flat)
        full_seq.extend(delta_ob_flat)
        ac_tokens = transition.ac.tokens
        full_seq.extend(ac_tokens)
        masked = float(transition.metrics.get(PARSE_ERROR_MASKED_METRIC_KEY, 0.0)) >= 1.0
        if not masked:
            trained_ac_tokens += len(ac_tokens)
    return unique_ob_tokens, trained_ac_tokens


def _episode_is_good(
    traj: Trajectory,
    ep_metrics: dict[str, float | int],
    total_reward: float,
    good_thresh: float = 0.5,
) -> bool:
    """Prefer explicit per-episode ``correct`` metric (>= 0.5); fall back to reward threshold."""
    if "correct" in ep_metrics and ep_metrics["correct"] is not None:
        return float(ep_metrics["correct"]) >= 0.5
    for transition in reversed(traj.transitions):
        if "correct" in transition.metrics and transition.metrics["correct"] is not None:
            return float(transition.metrics["correct"]) >= 0.5
    return total_reward >= good_thresh


def compute_group_unique_response_frac(trajectory_groups_P: Sequence[TrajectoryGroup]) -> float:
    """Compute mean within-group unique response fraction across non-empty groups."""
    group_unique_fracs: list[float] = []
    for tg in trajectory_groups_P:
        if tg.trajectories_G:
            unique_responses = {
                tuple(tuple(transition.ac.tokens) for transition in traj.transitions)
                for traj in tg.trajectories_G
            }
            group_unique_fracs.append(len(unique_responses) / len(tg.trajectories_G))
    return float(np.mean(group_unique_fracs)) if group_unique_fracs else 0.0


def _compute_by_group_metrics(trajectory_groups_P: list[TrajectoryGroup], good_thresh: float = 0.5):
    n_nonempty = 0
    n_mixed = n_good = n_bad = 0
    group_reward_stds: list[float] = []
    group_unique_fracs: list[float] = []
    for tg in trajectory_groups_P:
        grp_rewards = tg.get_total_rewards()
        if not grp_rewards:
            continue
        n_nonempty += 1
        group_reward_stds.append(float(np.std(grp_rewards)))
        if all_same(grp_rewards):
            ep_goods = [
                _episode_is_good(
                    traj,
                    tg.metrics_G[i] if i < len(tg.metrics_G) else {},
                    rew,
                    good_thresh=good_thresh,
                )
                for i, (traj, rew) in enumerate(zip(tg.trajectories_G, grp_rewards))
            ]
            if all(ep_goods):
                n_good += 1
            else:
                n_bad += 1
        else:
            n_mixed += 1

        if tg.trajectories_G:
            unique_responses = {
                tuple(tuple(transition.ac.tokens) for transition in traj.transitions)
                for traj in tg.trajectories_G
            }
            group_unique_fracs.append(len(unique_responses) / len(tg.trajectories_G))

    if n_nonempty == 0:
        return {
            "by_group/frac_mixed": 0.0,
            "by_group/frac_all_good": 0.0,
            "by_group/frac_all_bad": 0.0,
            "by_group/reward_std_mean": 0.0,
            "by_group/unique_response_frac": 0.0,
        }

    return {
        "by_group/frac_mixed": n_mixed / n_nonempty,
        "by_group/frac_all_good": n_good / n_nonempty,
        "by_group/frac_all_bad": n_bad / n_nonempty,
        "by_group/reward_std_mean": float(np.mean(group_reward_stds)) if group_reward_stds else 0.0,
        "by_group/unique_response_frac": (
            float(np.mean(group_unique_fracs)) if group_unique_fracs else 0.0
        ),
    }


def compute_trajectory_metrics(
    trajectory_groups_P: list[TrajectoryGroup], taglist_P: list[list[str]]
) -> dict[str, float]:
    """Compute per-tag and aggregate trajectory metrics for a batch of rollouts.

    Metrics are computed globally (under the ``env/all/`` prefix) and, when
    non-trivial tags exist, per-tag (under ``env/<tag>/`` prefixes).  A tag is
    considered "non-trivial" if it selects a strict subset of all groups.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): One trajectory group per
            problem in the batch.
        taglist_P (list[list[str]]): Tags for each trajectory group, aligned
            with *trajectory_groups_P*.

    Returns:
        dict[str, float]: Flat dictionary of prefixed metric names to values.
    """
    tag2trajgroups = defaultdict(list)
    for taglist, trajectory_group in zip(taglist_P, trajectory_groups_P):
        for tag in taglist:
            tag2trajgroups[tag].append(trajectory_group)
    out = {}
    have_nontrivial_tags = any(
        len(trajgroups) < len(trajectory_groups_P) for trajgroups in tag2trajgroups.values()
    )  # check if any tag gives us a strict subset of the full trajectory groups
    if have_nontrivial_tags:
        for tag, trajectory_groups in tag2trajgroups.items():
            prefixed_metrics = {
                f"env/{tag}/{k}": v
                for k, v in _compute_trajectory_metrics(trajectory_groups).items()
            }
            out.update(prefixed_metrics)
    out.update(
        {f"env/all/{k}": v for k, v in _compute_trajectory_metrics(trajectory_groups_P).items()}
    )
    return out


def _compute_trajectory_metrics(trajectory_groups_P: list[TrajectoryGroup]) -> dict[str, float]:
    """Compute metrics for the trajectory groups."""
    flat_trajs_PG = [traj for tg in trajectory_groups_P for traj in tg.trajectories_G]
    ac_tokens_by_turn = [
        len(transition.ac.tokens) for traj in flat_trajs_PG for transition in traj.transitions
    ]
    ob_tokens_by_turn = [
        transition.ob.length for traj in flat_trajs_PG for transition in traj.transitions
    ]
    ac_tokens_by_episode = [
        sum(len(transition.ac.tokens) for transition in traj.transitions) for traj in flat_trajs_PG
    ]
    turns_by_trajectory = [len(traj.transitions) for traj in flat_trajs_PG]
    total_turns = sum(turns_by_trajectory)
    total_episodes = len(flat_trajs_PG)
    total_ac_tokens = sum(ac_tokens_by_turn)
    total_ob_tokens = sum(ob_tokens_by_turn)
    unique_ob_tokens = 0
    trained_ac_tokens = 0
    for traj in flat_trajs_PG:
        ep_unique_ob, ep_trained_ac = _trajectory_unique_token_counts(traj)
        unique_ob_tokens += ep_unique_ob
        trained_ac_tokens += ep_trained_ac
    # Compute base counts and averages
    metrics: dict[str, float] = {
        "ac_tokens_per_turn": total_ac_tokens / total_turns if total_turns > 0 else 0.0,
        "ob_tokens_per_turn": total_ob_tokens / total_turns if total_turns > 0 else 0.0,
        "turns_per_episode": total_turns / total_episodes if total_episodes > 0 else 0.0,
        "total_episodes": total_episodes,
        "total_turns": total_turns,
        "total_ac_tokens": total_ac_tokens,
        "total_ob_tokens": total_ob_tokens,
        "loss_mask_ratio": trained_ac_tokens / max(total_ac_tokens + unique_ob_tokens, 1),
    }

    # Episode action length quantiles
    if ac_tokens_by_episode:
        ac_arr = np.asarray(ac_tokens_by_episode, dtype=np.float64)
        metrics["ac_tokens/mean"] = float(np.mean(ac_arr))
        metrics["ac_tokens/p50"] = float(np.percentile(ac_arr, 50))
        metrics["ac_tokens/p90"] = float(np.percentile(ac_arr, 90))
        metrics["ac_tokens/p99"] = float(np.percentile(ac_arr, 99))
        metrics["ac_tokens/max"] = float(np.max(ac_arr))
        metrics["ac_tokens/min"] = float(np.min(ac_arr))
    else:
        metrics["ac_tokens/mean"] = 0.0
        metrics["ac_tokens/p50"] = 0.0
        metrics["ac_tokens/p90"] = 0.0
        metrics["ac_tokens/p99"] = 0.0
        metrics["ac_tokens/max"] = 0.0
        metrics["ac_tokens/min"] = 0.0

    # Turn quantiles
    if turns_by_trajectory:
        turns_arr = np.asarray(turns_by_trajectory, dtype=np.float64)
        metrics["turns/p90"] = float(np.percentile(turns_arr, 90))
        metrics["turns/max"] = float(np.max(turns_arr))
    else:
        metrics["turns/p90"] = 0.0
        metrics["turns/max"] = 0.0

    # Reward distribution stats + Dr. GRPO correct vs wrong length split
    all_rewards = [reward for tg in trajectory_groups_P for reward in tg.get_total_rewards()]
    if all_rewards:
        rew_arr = np.asarray(all_rewards, dtype=np.float64)
        metrics["reward/total"] = float(np.mean(rew_arr))
        metrics["reward/std"] = float(np.std(rew_arr))
        metrics["reward/min"] = float(np.min(rew_arr))
        metrics["reward/p50"] = float(np.median(rew_arr))
        metrics["reward/max"] = float(np.max(rew_arr))
    else:
        metrics["reward/total"] = 0.0
        metrics["reward/std"] = 0.0
        metrics["reward/min"] = 0.0
        metrics["reward/p50"] = 0.0
        metrics["reward/max"] = 0.0

    good_thresh = 0.5
    traj_metrics = [m for tg in trajectory_groups_P for m in tg.metrics_G]
    correct_lens: list[int] = []
    wrong_lens: list[int] = []
    for idx, (traj, ac_len, rew) in enumerate(zip(flat_trajs_PG, ac_tokens_by_episode, all_rewards)):
        ep_m = traj_metrics[idx] if idx < len(traj_metrics) else {}
        if _episode_is_good(traj, ep_m, rew, good_thresh=good_thresh):
            correct_lens.append(ac_len)
        else:
            wrong_lens.append(ac_len)
    if correct_lens:
        metrics["ac_tokens_correct_mean"] = float(np.mean(correct_lens))
    if wrong_lens:
        metrics["ac_tokens_wrong_mean"] = float(np.mean(wrong_lens))
    if correct_lens and wrong_lens and metrics["ac_tokens_correct_mean"] > 0.0:
        metrics["len_wrong_over_correct"] = (
            metrics["ac_tokens_wrong_mean"] / metrics["ac_tokens_correct_mean"]
        )

    # Multi-turn / Agent health: canonical repetition metrics (Welleck seq-rep-20,
    # Yeo 40-gram token coverage), legacy 8-gram indicator, and consecutive idle turns.
    n_repeat_8gram = 0
    seq_rep_20_sum = 0.0
    repeat_40gram_token_frac_sum = 0.0
    total_consec_pairs = 0
    idle_pairs = 0
    for traj in flat_trajs_PG:
        turn_tokens = [transition.ac.tokens for transition in traj.transitions]
        seq_rep_20_sum += _episode_seq_rep_n(turn_tokens, n=20)
        repeat_40gram_token_frac_sum += _episode_repeat_ngram_token_frac(turn_tokens, n=40)
        ep_action_tokens = [tok for toks in turn_tokens for tok in toks]
        if _has_repeated_ngram(ep_action_tokens, n=8, min_repeats=4):
            n_repeat_8gram += 1
        for j in range(len(traj.transitions) - 1):
            total_consec_pairs += 1
            if traj.transitions[j].ac.tokens == traj.transitions[j + 1].ac.tokens:
                idle_pairs += 1
    metrics["seq_rep_20"] = seq_rep_20_sum / total_episodes if total_episodes > 0 else 0.0
    metrics["repeat_40gram_token_frac"] = (
        repeat_40gram_token_frac_sum / total_episodes if total_episodes > 0 else 0.0
    )
    metrics["repeat_8gram_frac"] = n_repeat_8gram / total_episodes if total_episodes > 0 else 0.0
    metrics["idle_turn_frac"] = idle_pairs / total_consec_pairs if total_consec_pairs > 0 else 0.0

    # Per-transition and per-trajectory metrics.
    # Sparse one-hot event keys (stop/*, rollout_failed, zero_reward_on_limit,
    # num_truncations_max_turn_tokens, context_overflow, parse_error_masked) are divided
    # by the true total_episodes / total_turns denominator rather than dict_mean's present-only count.
    transition_metrics = [
        transition.metrics
        for tg in trajectory_groups_P
        for traj in tg.trajectories_G
        for transition in traj.transitions
    ]

    sparse_episode_sums: dict[str, float] = {}
    sparse_turn_sums: dict[str, float] = {}
    continuous_dicts: list[dict[str, float | int]] = []
    for d in transition_metrics + traj_metrics:
        if not d:
            continue
        cont_d: dict[str, float | int] = {}
        for k, v in d.items():
            if k.startswith(STOP_METRIC_PREFIX) or k in _EPISODE_RATE_KEYS:
                sparse_episode_sums[k] = sparse_episode_sums.get(k, 0.0) + float(v)
            elif k in _TURN_RATE_KEYS:
                sparse_turn_sums[k] = sparse_turn_sums.get(k, 0.0) + float(v)
            else:
                cont_d[k] = v
        if cont_d:
            continuous_dicts.append(cont_d)

    metrics.update(dict_mean(continuous_dicts))
    for k, total_val in sparse_episode_sums.items():
        metrics[k] = total_val / total_episodes if total_episodes > 0 else 0.0
    for k, total_val in sparse_turn_sums.items():
        metrics[k] = total_val / total_turns if total_turns > 0 else 0.0

    # Emit frac_truncated cleanly when stop/truncation signals are present
    # (including per-turn TokensWithLogprobs.stop_reason for single-turn envs).
    has_stop_or_trunc_signal = False
    n_truncated = 0
    for idx, traj in enumerate(flat_trajs_PG):
        ep_m = traj_metrics[idx] if idx < len(traj_metrics) else {}
        ep_dicts = [t.metrics for t in traj.transitions] + ([ep_m] if ep_m else [])
        turn_stop_reasons = [t.ac.stop_reason for t in traj.transitions if t.ac.stop_reason is not None]
        if (
            traj.stop_reason is not None
            or turn_stop_reasons
            or any(
                k.startswith(STOP_METRIC_PREFIX) or k in _TRUNCATION_METRIC_KEYS
                for d in ep_dicts
                for k in d
            )
        ):
            has_stop_or_trunc_signal = True
        is_trunc = (
            traj.stop_reason in _TRUNCATION_STOP_REASONS
            or any(sr in _TRUNCATION_STOP_REASONS for sr in turn_stop_reasons)
            or any(
                float(d[k]) > 0.0 for d in ep_dicts for k in _TRUNCATION_METRIC_KEYS if k in d
            )
        )
        if is_trunc:
            n_truncated += 1
    if has_stop_or_trunc_signal:
        metrics["frac_truncated"] = n_truncated / total_episodes if total_episodes > 0 else 0.0

    # Group-level metrics
    metrics.update(_compute_by_group_metrics(trajectory_groups_P))
    return metrics


def dataset_to_env_group_builders(dataset: RLDataset) -> list[EnvGroupBuilder]:
    """Flatten an entire RL dataset into a single list of env group builders.

    Iterates over every batch in *dataset* and concatenates the resulting
    :class:`EnvGroupBuilder` lists.

    Args:
        dataset (RLDataset): The RL dataset to flatten.

    Returns:
        list[EnvGroupBuilder]: All env group builders across every batch.
    """
    return list(itertools.chain(*[dataset.get_batch(i) for i in range(len(dataset))]))


class RLTestSetEvaluator(SamplingClientEvaluator):
    """Evaluator that runs RL rollouts on a held-out test dataset.

    Rolls out every environment group in the dataset, collects trajectory
    metrics, and optionally writes per-rollout JSONL summaries.  Supports
    both direct ``TokenCompleter`` evaluation and executor-dispatched
    evaluation via a ``SamplingClient``.

    Example::

        eval_dataset = my_dataset_builder.build_test()
        evaluator = RLTestSetEvaluator(eval_dataset, max_tokens=1024, name="val")
        metrics = await evaluator(sampling_client)

    Args:
        dataset (RLDataset): The test/validation RL dataset.
        max_tokens (int): Maximum number of tokens per completion.
        name (str): Prefix added to all returned metric keys (default
            ``"test"``).
        num_groups_to_log (int): Number of leading groups for which full
            logtree logging is enabled (default ``4``).
        strategy (RolloutStrategy | None): Optional rollout error-handling
            strategy (e.g. ``FailFast``, ``RetryOnFailure``).
    """

    def __init__(
        self,
        dataset: RLDataset,
        max_tokens: int,
        name: str = "test",
        num_groups_to_log: int = 4,
        strategy: RolloutStrategy | None = None,
    ):
        self.env_group_builders_P = dataset_to_env_group_builders(dataset)
        self.max_tokens = max_tokens
        self.name = name
        self.num_groups_to_log = num_groups_to_log
        self.strategy = strategy
        self.last_result: BenchmarkResult | None = None
        """Most recent :class:`BenchmarkResult`, populated after each evaluation."""

    async def eval_token_completer(
        self,
        policy: TokenCompleter,
        *,
        rollout_summary_export: RolloutSummaryExportConfig | None = None,
        store: "TrainingRunStore | None" = None,
    ) -> dict[str, float]:
        """Run evaluation rollouts using a :class:`TokenCompleter` policy.

        Args:
            policy (TokenCompleter): The token completer to use for generating
                actions during rollouts.
            rollout_summary_export (RolloutSummaryExportConfig | None): If
                provided, per-trajectory JSONL summaries are written to the
                configured path.

        Returns:
            dict[str, float]: Metric dictionary with keys prefixed by
                ``self.name``.
        """

        async def run_group_rollout(
            builder: EnvGroupBuilder, group_idx: int
        ) -> TrajectoryGroup | None:
            enable_logging = group_idx < self.num_groups_to_log
            try:
                with logtree.optional_enable_logging(enable=enable_logging):
                    result = await do_group_rollout(
                        builder,
                        policy,
                        strategy=self.strategy,
                    )
            except AllTrajectoriesFailedError as e:
                logger.warning(f"Eval: {e}")
                result = None
            except Exception as e:
                if self.strategy is None or not self.strategy.catches_group_errors:
                    raise
                logger.warning(f"Eval rollout error ({type(e).__name__}): {e}")
                result = None
            return result

        results = await asyncio.gather(
            *[
                run_group_rollout(builder, group_idx)
                for group_idx, builder in enumerate(self.env_group_builders_P)
            ]
        )
        return await asyncio.to_thread(self._collect_eval_metrics, results, rollout_summary_export, store=store)

    async def __call__(
        self,
        sampling_client: tinker.SamplingClient,
        *,
        rollout_summary_export: RolloutSummaryExportConfig | None = None,
        store: "TrainingRunStore | None" = None,
    ) -> dict[str, float]:
        """Evaluate the current policy checkpoint via a sampling client.

        Automatically chooses between direct rollout and executor-dispatched
        rollout depending on whether a rollout executor is registered.

        Args:
            sampling_client (tinker.SamplingClient): Sampling client pointing
                at the checkpoint to evaluate.
            rollout_summary_export (RolloutSummaryExportConfig | None): If
                provided, per-trajectory JSONL summaries are written to the
                configured path.

        Returns:
            dict[str, float]: Metric dictionary with keys prefixed by
                ``self.name``.
        """
        if get_rollout_executor() is not None:
            # Use the executor-aware dispatch path so rollouts are offloaded
            return await self._eval_with_executor(
                sampling_client, rollout_summary_export=rollout_summary_export, store=store
            )

        policy = TinkerTokenCompleter(sampling_client, max_tokens=self.max_tokens)
        return await self.eval_token_completer(
            policy,
            rollout_summary_export=rollout_summary_export,
            store=store,
        )

    async def _eval_with_executor(
        self,
        sampling_client: tinker.SamplingClient,
        *,
        rollout_summary_export: RolloutSummaryExportConfig | None = None,
        store: "TrainingRunStore | None" = None,
    ) -> dict[str, float]:
        """Run evaluation with rollouts dispatched via the rollout executor."""
        results = await asyncio.gather(
            *[
                do_group_rollout_and_filter_constant_reward(
                    sampling_client,
                    builder,
                    max_tokens=self.max_tokens,
                    temperature=1.0,
                    do_remove_constant_reward_groups=False,
                    enable_logging=i < self.num_groups_to_log,
                    strategy=self.strategy,
                )
                for i, builder in enumerate(self.env_group_builders_P)
            ]
        )
        return await asyncio.to_thread(self._collect_eval_metrics, results, rollout_summary_export, store=store)

    def _collect_eval_metrics(
        self,
        results: list[TrajectoryGroup | None],
        rollout_summary_export: RolloutSummaryExportConfig | None,
        *,
        store: "TrainingRunStore | None" = None,
    ) -> dict[str, float]:
        """Shared logic for collecting metrics from eval rollout results.

        Also builds a :class:`BenchmarkResult` stored in :attr:`last_result`
        for callers that want typed, structured access to the evaluation outcome.
        """
        error_counter = RolloutErrorCounter()
        for result in results:
            error_counter.ingest(result)

        trajectory_groups_P = [r for r in results if r is not None]
        taglist_P = [
            builder.logging_tags()
            for builder, r in zip(self.env_group_builders_P, results)
            if r is not None
        ]
        if rollout_summary_export is not None and store is not None:
            sampling_client_steps_P = (
                [rollout_summary_export.sampling_client_step] * len(trajectory_groups_P)
                if rollout_summary_export.sampling_client_step is not None
                else None
            )
            records = serialize_rollout_summaries(
                split=rollout_summary_export.split,
                iteration=rollout_summary_export.iteration,
                trajectory_groups_P=trajectory_groups_P,
                taglist_P=taglist_P,
                sampling_client_steps_P=sampling_client_steps_P,
            )
            store.write_rollouts(
                rollout_summary_export.iteration,
                records,
                base_name=rollout_summary_export.base_name,
            )
        num_errors = sum(1 for r in results if r is None)
        if trajectory_groups_P:
            metrics = compute_trajectory_metrics(trajectory_groups_P, taglist_P)
        else:
            metrics = {}
        metrics.update(error_counter.get_metrics())

        # Build typed BenchmarkResult from the same data.
        # Count at the group level (one group = one test problem) so that
        # num_examples matches len(env_group_builders_P) regardless of
        # group_size.  Errors count in the denominator (scored as 0).
        num_groups_correct = sum(
            1 for tg in trajectory_groups_P if any(r > 0 for r in tg.get_total_rewards())
        )
        total_groups = len(results)
        self.last_result = BenchmarkResult(
            name=self.name,
            score=num_groups_correct / total_groups if total_groups > 0 else 0.0,
            num_examples=total_groups,
            num_correct=num_groups_correct,
            num_errors=num_errors,
            metrics=dict(metrics),
        )

        metrics = {f"{self.name}/{k}": v for k, v in metrics.items()}
        return metrics
