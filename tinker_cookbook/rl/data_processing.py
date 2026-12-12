"""
Data processing functions for RL training.

Contains functions for computing advantages, converting trajectories to training data,
and assembling training batches.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeVar

import tinker
import torch
from tinker import TensorData

from tinker_cookbook.rl.types import PARSE_ERROR_MASKED_METRIC_KEY, Trajectory, TrajectoryGroup
from tinker_cookbook.supervised.common import (
    create_rightshifted_model_input_and_leftshifted_targets,
)
from tinker_cookbook.utils.misc_utils import all_same, safezip

logger = logging.getLogger(__name__)
_TBuilder = TypeVar("_TBuilder")

ROLLOUT_FAILED_METRIC_KEY = "rollout_failed"
AdvNormMode = Literal["none", "group", "batch"]


def is_failed_trajectory(metrics: Mapping[str, Any] | None) -> bool:
    """Return True if trajectory metrics flag an infrastructure/rollout failure."""
    return bool(metrics) and float(metrics.get(ROLLOUT_FAILED_METRIC_KEY, 0.0)) > 0.0


def group_has_non_constant_rewards(
    group: TrajectoryGroup, *, drop_failed_trajectories: bool = False
) -> bool:
    """Return True if a group contains at least two distinct (valid) rewards."""
    rewards = group.get_total_rewards()
    if drop_failed_trajectories:
        valid_rewards = [
            r
            for r, m in safezip(rewards, group.metrics_G)
            if not is_failed_trajectory(m)
        ]
        return len(valid_rewards) >= 2 and not all_same(valid_rewards)
    return not all_same(rewards)


def has_nonzero_advantage(data_D: Sequence[tinker.Datum]) -> bool:
    """Return True if at least one active token (``mask > 0``) has a non-zero advantage."""
    for datum in data_D:
        mask = datum.loss_fn_inputs["mask"].to_torch() > 0
        if not bool(mask.any().item()):
            continue
        adv = datum.loss_fn_inputs["advantages"].to_torch()
        if bool((adv[mask] != 0).any().item()):
            return True
    return False


def compute_raw_rollout_metrics(
    trajectory_groups_P: Sequence[TrajectoryGroup],
    *,
    drop_failed_trajectories: bool = False,
) -> dict[str, float]:
    """Compute true unfiltered rollout metrics across all groups sampled in a step.

    Logged before ``remove_constant_reward_groups`` so dashboards show the real
    unbiased task pass rate and effective mixed-group retention rate alongside
    the filtered training-batch metrics.
    """
    n_groups = len(trajectory_groups_P)
    if n_groups == 0:
        return {}
    all_rewards: list[float] = []
    valid_rewards: list[float] = []
    n_failed = 0
    n_mixed = 0
    n_all_good = 0
    n_all_bad = 0
    n_insufficient_valid = 0

    for group in trajectory_groups_P:
        rewards = group.get_total_rewards()
        all_rewards.extend(float(r) for r in rewards)
        group_valid: list[float] = []
        for r, m in safezip(rewards, group.metrics_G):
            if is_failed_trajectory(m):
                n_failed += 1
            else:
                group_valid.append(float(r))
        valid_rewards.extend(group_valid)

        if group_has_non_constant_rewards(
            group, drop_failed_trajectories=drop_failed_trajectories
        ):
            n_mixed += 1
        elif drop_failed_trajectories and len(group_valid) < 2:
            # Too few valid trajectories to form a contrast (0 or 1 surviving);
            # track separately rather than conflating infra outages with all_good/all_bad.
            n_insufficient_valid += 1
        else:
            check_r = group_valid if drop_failed_trajectories else [float(r) for r in rewards]
            if check_r and all(r > 0.0 for r in check_r):
                n_all_good += 1
            else:
                n_all_bad += 1

    n_total = len(all_rewards)
    n_valid = len(valid_rewards)
    if drop_failed_trajectories:
        raw_reward_mean = (sum(valid_rewards) / n_valid) if n_valid > 0 else 0.0
    else:
        raw_reward_mean = (sum(all_rewards) / n_total) if n_total > 0 else 0.0
    return {
        "env/all/raw_groups_sampled": float(n_groups),
        "env/all/raw_effective_groups": float(n_mixed),
        "env/all/raw_effective_group_frac": n_mixed / n_groups,
        "env/all/raw_frac_mixed": n_mixed / n_groups,
        "env/all/raw_frac_all_good": n_all_good / n_groups,
        "env/all/raw_frac_all_bad": n_all_bad / n_groups,
        "env/all/raw_frac_insufficient_valid": n_insufficient_valid / n_groups,
        "env/all/raw_reward_all_mean": (sum(all_rewards) / n_total) if n_total > 0 else 0.0,
        "env/all/raw_reward_mean": raw_reward_mean,
        "env/all/raw_rollout_failed": (n_failed / n_total) if n_total > 0 else 0.0,
    }


def compute_advantages(
    trajectory_groups_P: list[TrajectoryGroup],
    *,
    drop_failed_trajectories: bool = False,
    adv_norm: AdvNormMode = "none",
    eps: float = 1e-8,
) -> list[torch.Tensor]:
    """Compute advantages for each trajectory, centered within groups.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories,
            where each group's rewards are centered independently.
        drop_failed_trajectories (bool): If True, exclude trajectories flagged
            with ``metrics["rollout_failed"] > 0`` from group mean/std
            computation and assign them 0 advantage. Groups with fewer than 2
            valid trajectories receive all-zero advantages.
        adv_norm (AdvNormMode): Advantage normalization mode:
            - ``"none"``: per-group mean-only centering (GRPO default).
            - ``"group"``: per-group mean centering + std division (``unbiased=False``).
            - ``"batch"``: matches CAMEL-AI SETA / AReaL (``actor.group_size=1``,
              ``adv_norm={mean_level: batch, std_level: batch}``): skips per-group
              centering here and returns raw trajectory rewards so ``turn_discount``
              discounts non-negative raw returns before global token-level batch
              standardization in :func:`normalize_datum_advantages` (preventing
              double-centering sign-flips on early turns of long failed trajectories).
        eps (float): Small constant added to std denominator for numerical safety.

    Returns:
        list[torch.Tensor]: Per-group advantage tensors of shape ``(G,)``,
            where ``G`` is the number of trajectories in each group.
    """
    advantages_P: list[torch.Tensor] = []

    for traj_group in trajectory_groups_P:
        rewards_G = torch.tensor(traj_group.get_total_rewards(), dtype=torch.float32)
        if drop_failed_trajectories:
            valid_mask = torch.tensor(
                [not is_failed_trajectory(m) for m in traj_group.metrics_G],
                dtype=torch.bool,
            )
            advantages_G = torch.zeros_like(rewards_G)
            if int(valid_mask.sum().item()) >= 2:
                valid_rewards = rewards_G[valid_mask]
                if adv_norm == "batch":
                    # Raw non-centered rewards for SETA/AReaL batch standardization after turn_discount.
                    advantages_G[valid_mask] = valid_rewards
                else:
                    centered = valid_rewards - valid_rewards.mean()
                    if adv_norm == "group":
                        centered = centered / (valid_rewards.std(unbiased=False) + eps)
                    advantages_G[valid_mask] = centered
        else:
            if adv_norm == "batch":
                advantages_G = rewards_G.clone()
            else:
                advantages_G = rewards_G - rewards_G.mean()
                if adv_norm == "group":
                    advantages_G = advantages_G / (rewards_G.std(unbiased=False) + eps)
        advantages_P.append(advantages_G)

    return advantages_P


FlatObElem = int | tinker.ModelInputChunk
FlatOb = list[FlatObElem]


def _is_prefix(seq1: FlatOb, seq2: FlatOb) -> bool:
    """
    Check if seq1 is a prefix of seq2.
    """
    return len(seq1) <= len(seq2) and seq2[: len(seq1)] == seq1


def _flat_ob_token_len(flat_ob: FlatOb) -> int:
    out = 0
    for elem in flat_ob:
        if isinstance(elem, int):
            out += 1
        else:
            out += elem.length
    return out


def _flat_ob_to_model_input(flat_ob: FlatOb) -> tinker.ModelInput:
    out: list[tinker.ModelInputChunk] = []
    current_text_chunk: list[int] = []

    def flush_text_chunk():
        if current_text_chunk:
            out.append(tinker.EncodedTextChunk(tokens=current_text_chunk))
            current_text_chunk.clear()

    for elem in flat_ob:
        if isinstance(elem, int):
            current_text_chunk.append(elem)
        else:
            flush_text_chunk()
            out.append(elem)
    flush_text_chunk()
    return tinker.ModelInput(chunks=out)


def _flatten_chunks(chunks: list[tinker.ModelInputChunk]) -> FlatOb:
    out: FlatOb = []
    for chunk in chunks:
        if isinstance(chunk, tinker.EncodedTextChunk):
            out.extend(chunk.tokens)
        else:
            out.append(chunk)
    return out


def trajectory_to_data(
    traj: Trajectory,
    traj_advantage: float,
    *,
    turn_discount: float = 1.0,
) -> list[tinker.Datum]:
    """Return one or more Datum objects corresponding to the trajectory.

    If the sequence grows by appending, i.e., each successive observation contains
    the previous observation+action as a prefix, then we can return a single Datum.
    However, if we get a sequence that's not an extension of the previous sequence,
    then that results in a new Datum.

    For example, let O1 denote a chunk of observation tokens, and let A1 denote an action.

    Then let's say ob_ac_pairs is as follows.

    (O1, A1)
    (O1+A1+O2, A2)
    (O3, A3)

    Then we will merge the first two observation-action pairs into a single Datum,
    and the last observation-action pair into a separate Datum.

    Args:
        traj (Trajectory): A single trajectory containing transitions
            (observation-action pairs).
        traj_advantage (float): The scalar advantage to assign to all action
            tokens in this trajectory.
        turn_discount (float): Per-turn geometric discount factor applied
            backwards from the final transition (``turn_discount ** (T - 1 - i)``).
            Default ``1.0`` assigns identical advantage to all turns.

    Returns:
        list[tinker.Datum]: One or more training datums, each containing
            model input, targets, sampled log-probs, advantages, and masks.
    """
    if not math.isfinite(turn_discount) or turn_discount <= 0.0 or turn_discount > 1.0:
        raise ValueError(f"turn_discount must be finite and in (0, 1], got {turn_discount!r}")

    class SequenceAccumulator:
        full_sequence: list[FlatObElem] = []
        sampled_logprobs: list[float] = []
        advantages: list[float] = []
        mask: list[float] = []

        @classmethod
        def clear(cls):
            cls.full_sequence = []
            cls.sampled_logprobs = []
            cls.advantages = []
            cls.mask = []

    def make_datum_from_state():
        all_tokens_T = _flat_ob_to_model_input(SequenceAccumulator.full_sequence)
        input_tokens_T, target_tokens_T = create_rightshifted_model_input_and_leftshifted_targets(
            list(all_tokens_T.chunks)
        )
        sampled_logprobs_T = SequenceAccumulator.sampled_logprobs[1:]
        advantages_T = SequenceAccumulator.advantages[1:]
        mask_T = SequenceAccumulator.mask[1:]
        assert (
            input_tokens_T.length
            == len(target_tokens_T)
            == len(sampled_logprobs_T)
            == len(advantages_T)
            == len(mask_T)
        )
        return tinker.Datum(
            model_input=input_tokens_T,
            loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor(target_tokens_T)),
                "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs_T)),
                "advantages": TensorData.from_torch(torch.tensor(advantages_T)),
                "mask": TensorData.from_torch(torch.tensor(mask_T)),
            },
        )

    data: list[tinker.Datum] = []
    num_transitions = len(traj.transitions)
    for t_idx, transition in enumerate(traj.transitions):
        ob = transition.ob
        ob_flat = _flatten_chunks(ob.chunks)
        ac_with_logprobs = transition.ac
        if len(SequenceAccumulator.full_sequence) == 0:
            delta_ob_flat = ob_flat
        elif _is_prefix(SequenceAccumulator.full_sequence, ob_flat):
            delta_ob_flat = ob_flat[len(SequenceAccumulator.full_sequence) :]
        else:
            data.append(make_datum_from_state())
            SequenceAccumulator.clear()
            delta_ob_flat = ob_flat
        delta_ob_len = _flat_ob_token_len(delta_ob_flat)
        # Parse-error turns flagged for masking (ParseErrorPolicy.mask_error_turns)
        # contribute no training signal: their action tokens get mask=0 and
        # advantage=0, while surrounding turns train normally.
        masked = float(transition.metrics.get(PARSE_ERROR_MASKED_METRIC_KEY, 0.0)) >= 1.0
        action_mask = 0.0 if masked else 1.0
        discount = turn_discount ** (num_transitions - 1 - t_idx) if turn_discount != 1.0 else 1.0
        action_advantage = 0.0 if masked else float(traj_advantage) * discount
        SequenceAccumulator.full_sequence.extend(delta_ob_flat)
        SequenceAccumulator.full_sequence.extend(ac_with_logprobs.tokens)
        SequenceAccumulator.sampled_logprobs.extend(
            [0.0] * delta_ob_len + ac_with_logprobs.logprobs
        )
        SequenceAccumulator.advantages.extend(
            [0] * delta_ob_len + [action_advantage] * len(ac_with_logprobs.tokens)
        )
        SequenceAccumulator.mask.extend(
            [0.0] * delta_ob_len + [action_mask] * len(ac_with_logprobs.tokens)
        )

    if SequenceAccumulator.full_sequence:
        data.append(make_datum_from_state())

    return data


def assemble_training_data(
    trajectory_groups_P: list[TrajectoryGroup],
    advantages_P: list[torch.Tensor],
    *,
    drop_failed_trajectories: bool = False,
    turn_discount: float = 1.0,
) -> tuple[list[tinker.Datum], list[dict[str, int]]]:
    """Convert trajectories to training data format.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories
            to convert into training datums.
        advantages_P (list[torch.Tensor]): Per-group advantage tensors,
            one per trajectory group, as returned by :func:`compute_advantages`.
        drop_failed_trajectories (bool): If True, omit trajectories flagged
            with ``metrics["rollout_failed"] > 0`` instead of emitting empty
            placeholder datums.
        turn_discount (float): Per-turn geometric discount factor forwarded to
            :func:`trajectory_to_data`.

    Returns:
        tuple[list[tinker.Datum], list[dict[str, int]]]: A flat list of
            training datums and a parallel list of metadata dicts mapping
            each datum back to its ``group_idx`` and ``traj_idx``.
    """
    data_D: list[tinker.Datum] = []
    metadata_D: list[dict[str, int]] = []

    for i_group, (traj_group, advantages_G) in enumerate(
        safezip(trajectory_groups_P, advantages_P)
    ):
        for i_traj, (traj, traj_advantage, traj_metrics) in enumerate(
            safezip(traj_group.trajectories_G, advantages_G, traj_group.metrics_G)
        ):
            if drop_failed_trajectories and is_failed_trajectory(traj_metrics):
                continue
            # Build the full sequence from the trajectory
            new_data = trajectory_to_data(
                traj, float(traj_advantage), turn_discount=turn_discount
            )
            data_D.extend(new_data)
            metadata_D.extend([{"group_idx": i_group, "traj_idx": i_traj} for _ in new_data])

    return data_D, metadata_D


def normalize_datum_advantages(
    data_D: list[tinker.Datum],
    *,
    mode: AdvNormMode = "none",
    eps: float = 1e-8,
) -> list[tinker.Datum]:
    """Optionally standardize active-token advantages across the full batch.

    When ``mode == "batch"``, computes the global mean and std (``unbiased=False``)
    over all active action tokens (``mask > 0``) across ``data_D`` and replaces
    active advantages with ``(adv - mean) / (std + eps)`` (leaving masked tokens
    strictly ``0.0``). If all active advantages are identical (``std == 0``),
    active advantages are zeroed to preserve zero gradient on uniform batches.
    Returns ``data_D`` unchanged for ``mode != "batch"``.
    """
    if mode != "batch" or not data_D:
        return data_D

    active_chunks: list[torch.Tensor] = []
    for datum in data_D:
        mask = datum.loss_fn_inputs["mask"].to_torch() > 0
        if bool(mask.any().item()):
            adv = datum.loss_fn_inputs["advantages"].to_torch().to(torch.float64)
            active_chunks.append(adv[mask])

    if not active_chunks:
        return data_D

    flat = torch.cat(active_chunks)
    mean = flat.mean()
    std = flat.std(unbiased=False)
    is_degenerate = float(std.item()) == 0.0

    normalized: list[tinker.Datum] = []
    for datum in data_D:
        mask_bool = datum.loss_fn_inputs["mask"].to_torch() > 0
        adv_orig = datum.loss_fn_inputs["advantages"].to_torch()
        if is_degenerate:
            new_adv = torch.zeros_like(adv_orig)
        else:
            adv_f64 = adv_orig.to(torch.float64)
            norm_f64 = (adv_f64 - mean) / (std + eps)
            new_adv = torch.where(mask_bool, norm_f64.to(adv_orig.dtype), torch.zeros_like(adv_orig))
        new_inputs = dict(datum.loss_fn_inputs)
        new_inputs["advantages"] = TensorData.from_torch(new_adv)
        normalized.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=new_inputs))
    return normalized


def scale_datum_advantages(
    data_D: list[tinker.Datum],
    scale: float,
) -> list[tinker.Datum]:
    """Return shallow-cloned datums with ``advantages`` multiplied by ``scale``.

    Leaves original ``data_D`` untouched so diagnostic metrics can inspect
    unscaled advantages while ``forward_backward`` receives token-mean-scaled
    advantages.
    """
    scaled: list[tinker.Datum] = []
    for datum in data_D:
        new_inputs = dict(datum.loss_fn_inputs)
        adv = datum.loss_fn_inputs["advantages"].to_torch()
        new_inputs["advantages"] = TensorData.from_torch(adv * scale)
        scaled.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=new_inputs))
    return scaled


def remove_constant_reward_groups(
    trajectory_groups_P: list[TrajectoryGroup],
    *,
    drop_failed_trajectories: bool = False,
) -> list[TrajectoryGroup]:
    """Filter out trajectory groups where all trajectories received the same reward.

    Groups with uniform rewards produce zero advantage for every trajectory,
    contributing no gradient signal.  Removing them avoids wasted compute.
    If *all* groups are uniform, a single group is returned so downstream code
    that expects a non-empty list does not break.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories
            to filter.
        drop_failed_trajectories (bool): If True, evaluate uniformity only
            over valid (non-failed) trajectories and drop groups with fewer
            than 2 valid trajectories.

    Returns:
        list[TrajectoryGroup]: The subset of groups that contain at least two
            distinct reward values, or a singleton list if every group was
            uniform.
    """
    new_groups: list[TrajectoryGroup] = []
    for group in trajectory_groups_P:
        if group_has_non_constant_rewards(
            group, drop_failed_trajectories=drop_failed_trajectories
        ):
            new_groups.append(group)
    if not new_groups:
        logger.warning("All rewards are uniform. There will be no gradient")
        return trajectory_groups_P[0:1]  # return singleton list in case empty
        # list will cause problems
    return new_groups


def filter_non_constant_reward_groups_with_builders(
    env_group_builders_P: Sequence[_TBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    *,
    drop_failed_trajectories: bool = False,
) -> tuple[list[_TBuilder], list[TrajectoryGroup]]:
    """Strictly keep only non-constant-reward ``(builder, group)`` pairs.

    Unlike :func:`remove_constant_reward_groups_with_builders`, this returns
    ``([], [])`` when every group is uniform so callers can cleanly skip
    ``forward_backward`` and ``optim_step`` instead of issuing a zero-gradient
    AdamW update that coasts on prior-step momentum.
    """
    filtered_pairs = [
        (builder, group)
        for builder, group in safezip(env_group_builders_P, trajectory_groups_P)
        if group_has_non_constant_rewards(
            group, drop_failed_trajectories=drop_failed_trajectories
        )
    ]
    return [b for b, _ in filtered_pairs], [g for _, g in filtered_pairs]


def remove_constant_reward_groups_with_builders(
    env_group_builders_P: Sequence[_TBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    *,
    drop_failed_trajectories: bool = False,
) -> tuple[list[_TBuilder], list[TrajectoryGroup]]:
    """Filter out constant-reward trajectory groups in lockstep with their builders.

    Preserves tag-to-group alignment when ``remove_constant_reward_groups=True``.
    If all groups have uniform rewards, returns the first ``(builder, group)`` pair
    to match :func:`remove_constant_reward_groups`.
    """
    builders, groups = filter_non_constant_reward_groups_with_builders(
        env_group_builders_P,
        trajectory_groups_P,
        drop_failed_trajectories=drop_failed_trajectories,
    )
    if not groups:
        logger.warning("All rewards are uniform. There will be no gradient")
        return list(env_group_builders_P[:1]), trajectory_groups_P[:1]
    return builders, groups
