"""Orthogonal advantage estimation, causal return-to-go discounting, and normalization.

Separates baseline subtraction from variance scaling so any RL algorithm can be
expressed cleanly without semantic conflation:

- Dr. GRPO / legacy default: ``baseline="group_mean", std_norm="none"``
- GRPO:                      ``baseline="group_mean", std_norm="group"``
- DAPO / REINFORCE++-base:   ``baseline="group_mean", std_norm="batch"``
- RLOO:                      ``baseline="group_loo",  std_norm="none"``
- CAMEL-AI SETA / AReaL:     ``baseline="batch_token_mean", std_norm="batch", turn_discount=0.9``
- Raw discounted REINFORCE:  ``baseline="none", std_norm="none", turn_discount=0.99``

For multi-turn trajectories with per-turn rewards ``r_t`` and terminal reward
``R_final``, computes standard causal discounted return-to-go:

    G_{T-1} = r_{T-1} + R_final
    G_t     = r_t + turn_discount * G_{t+1}

which reduces identically to ``turn_discount ** (T - 1 - t) * R_final`` when all
intermediate ``r_t == 0`` (terminal-only rewards), while preserving causality on
dense-reward multi-turn MDPs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import chz
import tinker
import torch
from tinker import TensorData

from tinker_cookbook.rl.data_processing import (
    is_failed_trajectory,
    trajectory_to_datums_with_turn_advantages,
)
from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup
from tinker_cookbook.utils.misc_utils import safezip

AdvBaselineMode = Literal["group_mean", "group_loo", "batch_token_mean", "none"]
AdvStdNormMode = Literal["none", "group", "batch"]
AdvNormMode = Literal["none", "group", "batch"]

_DEGENERATE_STD_EPS = 1e-12


@chz.chz
class AdvantageConfig:
    """Composable configuration for RL credit assignment and advantage normalization."""

    baseline: AdvBaselineMode = "group_mean"
    std_norm: AdvStdNormMode = "none"
    turn_discount: float = 1.0
    causal_returns: bool = False
    drop_failed_trajectories: bool = False
    eps: float = 1e-8

    def validate(self) -> None:
        if self.baseline not in ("group_mean", "group_loo", "batch_token_mean", "none"):
            raise ValueError(
                f"baseline must be one of 'group_mean', 'group_loo', 'batch_token_mean', 'none', "
                f"got {self.baseline!r}"
            )
        if self.std_norm not in ("none", "group", "batch"):
            raise ValueError(
                f"std_norm must be one of 'none', 'group', 'batch', got {self.std_norm!r}"
            )
        if (
            not math.isfinite(self.turn_discount)
            or self.turn_discount <= 0.0
            or self.turn_discount > 1.0
        ):
            raise ValueError(
                f"turn_discount must be finite and in (0, 1], got {self.turn_discount!r}"
            )
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {self.eps!r}")

    @property
    def uses_group_statistics(self) -> bool:
        return self.baseline in ("group_mean", "group_loo") or self.std_norm == "group"


def resolve_advantage_config(
    *,
    adv_baseline: AdvBaselineMode | None = None,
    adv_std_norm: AdvStdNormMode | None = None,
    adv_norm: AdvNormMode = "none",
    turn_discount: float = 1.0,
    drop_failed_trajectories: bool = False,
    eps: float = 1e-8,
) -> AdvantageConfig:
    """Resolve explicit orthogonal axes or legacy ``adv_norm`` shorthand into an :class:`AdvantageConfig`.

    When either ``adv_baseline`` or ``adv_std_norm`` is explicitly provided,
    they take precedence (defaulting the other axis to ``"group_mean"`` / ``"none"``).
    Otherwise legacy ``adv_norm`` maps cleanly to:
      - ``"none"``  -> ``baseline="group_mean", std_norm="none"``
      - ``"group"`` -> ``baseline="group_mean", std_norm="group"``
      - ``"batch"`` -> ``baseline="batch_token_mean", std_norm="batch"``
    """
    if adv_baseline is not None or adv_std_norm is not None:
        baseline: AdvBaselineMode = adv_baseline if adv_baseline is not None else "group_mean"
        std_norm: AdvStdNormMode = adv_std_norm if adv_std_norm is not None else "none"
    elif adv_norm == "none":
        baseline, std_norm = "group_mean", "none"
    elif adv_norm == "group":
        baseline, std_norm = "group_mean", "group"
    elif adv_norm == "batch":
        baseline, std_norm = "batch_token_mean", "batch"
    else:
        raise ValueError(
            f"adv_norm must be one of 'none', 'group', 'batch', got {adv_norm!r}"
        )
    cfg = AdvantageConfig(
        baseline=baseline,
        std_norm=std_norm,
        turn_discount=turn_discount,
        drop_failed_trajectories=drop_failed_trajectories,
        eps=eps,
    )
    cfg.validate()
    return cfg


def compute_causal_returns_to_go(
    traj: Trajectory,
    final_reward: float,
    turn_discount: float = 1.0,
) -> list[float]:
    """Compute per-transition causal discounted return-to-go ``G_t = r_t + gamma * G_{t+1}``.

    The group/terminal ``final_reward`` is absorbed at the final transition ``T - 1``.
    When ``turn_discount == 1.0`` and intermediate ``r_t == 0``, every transition
    receives ``final_reward``. When ``0 < turn_discount < 1`` and intermediate
    ``r_t == 0``, transition ``t`` receives ``turn_discount ** (T - 1 - t) * final_reward``.
    """
    num_transitions = len(traj.transitions)
    if num_transitions == 0:
        return []
    if turn_discount == 1.0 and all(tr.reward == 0.0 for tr in traj.transitions):
        val = float(final_reward)
        return [val] * num_transitions

    returns = [0.0] * num_transitions
    running = float(final_reward)
    for t_idx in range(num_transitions - 1, -1, -1):
        running = float(traj.transitions[t_idx].reward) + running
        returns[t_idx] = running
        running *= turn_discount
    return returns


def _has_dense_step_rewards(traj_group: TrajectoryGroup) -> bool:
    for traj in traj_group.trajectories_G:
        for tr in traj.transitions:
            if tr.reward != 0.0:
                return True
    return False


def compute_group_turn_advantages(
    traj_group: TrajectoryGroup,
    cfg: AdvantageConfig,
) -> tuple[list[list[float]], list[bool]]:
    """Compute per-trajectory, per-transition pre-batch advantages and inclusion mask.

    Returns:
        (turn_advs_G, include_mask_G):
          - ``turn_advs_G[i]`` has length ``len(traj_group.trajectories_G[i].transitions)``.
          - ``include_mask_G[i]`` is ``False`` for trajectories excluded from training
            (failed trajectories when ``drop_failed_trajectories=True``, or groups with
            ``< 2`` valid trajectories when group statistics are required).
    """
    n_trajs = len(traj_group.trajectories_G)
    if n_trajs == 0:
        return [], []

    valid_mask = [
        (not cfg.drop_failed_trajectories) or (not is_failed_trajectory(m))
        for m in traj_group.metrics_G
    ]
    valid_indices = [i for i, ok in enumerate(valid_mask) if ok]

    # When group baseline/std is active, a group with <2 valid trajectories cannot
    # form a valid contrast; omit all trajectories from assembly so 0.0 placeholders
    # never leak into downstream batch normalization as fake negative trajectories.
    if cfg.uses_group_statistics and len(valid_indices) < 2:
        return [[0.0] * len(t.transitions) for t in traj_group.trajectories_G], [False] * n_trajs

    # Raw episode totals and (when discounting or causal_returns=True) causal
    # per-transition returns-to-go G_t = r_t + gamma * G_{t+1}.
    total_rewards_G = [float(r) for r in traj_group.get_total_rewards()]
    use_causal = cfg.causal_returns or cfg.turn_discount < 1.0
    dense_rewards = use_causal and _has_dense_step_rewards(traj_group)
    raw_returns_G = [
        (
            compute_causal_returns_to_go(traj, final_r, cfg.turn_discount)
            if use_causal
            else [total_rewards_G[i]] * len(traj.transitions)
        )
        for i, (traj, final_r) in enumerate(
            safezip(traj_group.trajectories_G, traj_group.final_rewards_G)
        )
    ]

    # Scalar reference per valid trajectory for group-level baseline/std
    # (initial return G_0 for causal dense rewards, episode total R otherwise).
    ref_scalars = {
        i: (raw_returns_G[i][0] if (dense_rewards and raw_returns_G[i]) else total_rewards_G[i])
        for i in valid_indices
    }
    valid_vals = [ref_scalars[i] for i in valid_indices]
    all_constant = bool(valid_vals) and all(v == valid_vals[0] for v in valid_vals)
    group_mean = valid_vals[0] if all_constant else (sum(valid_vals) / len(valid_vals) if valid_vals else 0.0)
    if cfg.std_norm == "group" and len(valid_vals) >= 2:
        var = 0.0 if all_constant else sum((v - group_mean) ** 2 for v in valid_vals) / len(valid_vals)
        group_std = math.sqrt(max(var, 0.0))
        group_degenerate = all_constant or group_std <= _DEGENERATE_STD_EPS
    else:
        group_std = 1.0
        group_degenerate = False

    turn_advs_G: list[list[float]] = []
    for i, (traj, raw_g) in enumerate(safezip(traj_group.trajectories_G, raw_returns_G)):
        num_t = len(traj.transitions)
        if not valid_mask[i] or num_t == 0:
            turn_advs_G.append([0.0] * num_t)
            continue

        if cfg.baseline in ("none", "batch_token_mean"):
            adv_t = list(raw_g)
        elif cfg.baseline in ("group_mean", "group_loo"):
            if dense_rewards:
                # For dense per-step rewards, center each timestep G_t against the
                # group's return-to-go at the SAME timestep t (not E[G_0]).
                adv_t = []
                for t_idx, g_val in enumerate(raw_g):
                    peers = [
                        raw_returns_G[j][t_idx]
                        for j in valid_indices
                        if t_idx < len(raw_returns_G[j])
                        and (cfg.baseline == "group_mean" or j != i)
                    ]
                    b_it = (sum(peers) / len(peers)) if peers else g_val
                    diff = g_val - b_it
                    adv_t.append(0.0 if abs(diff) < 1e-12 else diff)
            else:
                if cfg.baseline == "group_mean":
                    b_i = group_mean
                else:
                    # Leave-One-Out baseline (RLOO): mean of all OTHER valid trajectories in group
                    b_i = valid_vals[0] if all_constant else (sum(valid_vals) - ref_scalars[i]) / (len(valid_vals) - 1)
                centered = 0.0 if all_constant else (total_rewards_G[i] - b_i)
                if abs(centered) < 1e-12:
                    centered = 0.0
                if cfg.turn_discount == 1.0:
                    adv_t = [centered] * num_t
                else:
                    adv_t = [centered * (cfg.turn_discount ** (num_t - 1 - t)) for t in range(num_t)]
        else:
            raise AssertionError(f"Unhandled baseline: {cfg.baseline!r}")

        if cfg.std_norm == "group":
            if group_degenerate:
                adv_t = [0.0] * num_t
            else:
                denom = group_std + cfg.eps
                adv_t = [a / denom for a in adv_t]

        turn_advs_G.append(adv_t)

    include_mask = [valid_mask[i] and len(traj_group.trajectories_G[i].transitions) > 0 for i in range(n_trajs)]
    return turn_advs_G, include_mask


def compute_scalar_advantages_for_display(
    traj_group: TrajectoryGroup,
    cfg: AdvantageConfig,
) -> list[float]:
    """Return one representative scalar advantage per trajectory for logs/annotations."""
    turn_advs_G, include_mask = compute_group_turn_advantages(traj_group, cfg)
    out: list[float] = []
    for adv_t, inc in safezip(turn_advs_G, include_mask):
        if not inc or not adv_t:
            out.append(0.0)
        else:
            out.append(float(adv_t[-1]))
    return out


def normalize_datums_with_config(
    data_D: list[tinker.Datum],
    cfg: AdvantageConfig,
) -> list[tinker.Datum]:
    """Apply batch-level active-token centering and/or std scaling per :class:`AdvantageConfig`.

    - ``baseline == "batch_token_mean"`` subtracts the active-token batch mean.
    - ``std_norm == "batch"`` divides by ``batch_std + eps`` (scale-only when
      ``baseline != "batch_token_mean"``, preserving exact advantage signs!).
    - Handles float64 constant-value rounding (e.g. ``[0.3] * N``) safely via
      ``std <= 1e-12`` degeneracy detection.
    """
    do_center = cfg.baseline == "batch_token_mean"
    do_scale = cfg.std_norm == "batch"
    if (not do_center and not do_scale) or not data_D:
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
    is_constant = bool((flat == flat[0]).all().item()) or float(std.item()) <= _DEGENERATE_STD_EPS

    normalized: list[tinker.Datum] = []
    for datum in data_D:
        mask_bool = datum.loss_fn_inputs["mask"].to_torch() > 0
        adv_orig = datum.loss_fn_inputs["advantages"].to_torch()
        if is_constant:
            if do_center:
                # All active returns identical -> zero gradient when centering
                new_adv = torch.zeros_like(adv_orig)
            else:
                # Scale-only mode (e.g. group_mean + batch_std): if all active advs are
                # identical (e.g. all 0.0), zero out; otherwise avoid 1/eps explosion.
                if abs(float(flat[0].item())) <= _DEGENERATE_STD_EPS:
                    new_adv = torch.zeros_like(adv_orig)
                else:
                    new_adv = torch.where(mask_bool, adv_orig, torch.zeros_like(adv_orig))
        else:
            adv_f64 = adv_orig.to(torch.float64)
            if do_center:
                adv_f64 = adv_f64 - mean
            if do_scale:
                adv_f64 = adv_f64 / (std + cfg.eps)
            new_adv = torch.where(mask_bool, adv_f64.to(adv_orig.dtype), torch.zeros_like(adv_orig))
        new_inputs = dict(datum.loss_fn_inputs)
        new_inputs["advantages"] = TensorData.from_torch(new_adv)
        normalized.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=new_inputs))
    return normalized


def build_training_datums(
    trajectory_groups_P: Sequence[TrajectoryGroup],
    cfg: AdvantageConfig,
) -> tuple[list[tinker.Datum], list[dict[str, int]]]:
    """End-to-end advantage computation, datum assembly, and batch normalization."""
    cfg.validate()
    data_D: list[tinker.Datum] = []
    metadata_D: list[dict[str, int]] = []

    for i_group, traj_group in enumerate(trajectory_groups_P):
        turn_advs_G, include_mask_G = compute_group_turn_advantages(traj_group, cfg)
        for i_traj, (traj, adv_t, include) in enumerate(
            safezip(traj_group.trajectories_G, turn_advs_G, include_mask_G)
        ):
            if not include:
                continue
            new_data = trajectory_to_datums_with_turn_advantages(traj, adv_t)
            data_D.extend(new_data)
            metadata_D.extend([{"group_idx": i_group, "traj_idx": i_traj} for _ in new_data])

    data_D = normalize_datums_with_config(data_D, cfg)
    return data_D, metadata_D
