"""
Metrics and KL computation functions for RL training.

Contains functions for computing KL divergences, TIM / importance-sampling
diagnostics, policy dynamics & entropy-collapse indicators, incorporating KL
penalties, and aggregating forward-backward / optimizer / throughput metrics.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import tinker
import torch

from tinker_cookbook.utils import trace
from tinker_cookbook.utils.misc_utils import safezip

if TYPE_CHECKING:
    from tinker_cookbook.rl.types import TrajectoryGroup

# Clamp magnitude for exponentials of log-prob differences so exp(2 * _EXP_CLAMP)
# stays comfortably finite in float64 while covering extreme IS ratios (up to ~4.8e8).
_EXP_CLAMP = 20.0
_VETO_LOG_RATIO_THRESHOLD = math.log(1e4)
_GSPO_CLIP_LOW = 1.0 - 3e-4
_GSPO_CLIP_HIGH = 1.0 + 4e-4
_PPO_DEFAULTS = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}
_CISPO_DEFAULTS = {"clip_low_threshold": 0.0, "clip_high_threshold": 4.0}
_EPS = 1e-8


def compute_kl_sample_train(
    data_D: list[tinker.Datum],
    training_logprobs_D: list[torch.Tensor],
    training_entropies_D: list[torch.Tensor] | None = None,
    loss_fn: str | None = None,
    loss_fn_config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute TIM, importance-sampling, policy-dynamics, and advantage diagnostics.

    Compares the logprobs from when trajectories were sampled against the current
    training logprobs over action tokens (``mask > 0``). Preserves the original
    ``optim/kl_sample_train_v1``, ``optim/kl_sample_train_v2``, and
    ``optim/entropy`` keys while adding fine-grained IS, entropy-collapse,
    clipping, GSPO sequence-ratio, reproducibility, and advantage metrics.

    When ``training_entropies_D`` (per-token exact full-vocab Shannon entropies
    from the training server) is provided, exact entropy statistics
    (``entropy/all/mean`` and Wang et al. 80/20 fork/base split) are computed
    and ``optim/entropy`` reports the exact Shannon entropy; otherwise
    ``optim/entropy`` falls back to ``optim/sample_nll``.
    """
    all_deltas: list[torch.Tensor] = []
    all_sampling_logprobs: list[torch.Tensor] = []
    all_training_logprobs: list[torch.Tensor] = []
    all_advantages: list[torch.Tensor] = []
    all_entropies: list[torch.Tensor] = []

    seq_log_ppl_abs_diffs: list[float] = []
    seq_geo_ratios: list[float] = []
    seq_ratios: list[float] = []
    seq_active_advs: list[float] = []
    veto_seqs = 0
    pos_extreme_seqs = 0
    num_seqs = 0

    has_entropies = (
        training_entropies_D is not None and len(training_entropies_D) == len(data_D)
    )
    has_advantages = True

    for idx, (datum, training_logprobs) in enumerate(safezip(data_D, training_logprobs_D)):
        sampling_logprobs = datum.loss_fn_inputs["logprobs"].to_torch().to(torch.float64)
        training_lp_f64 = training_logprobs.to(torch.float64)
        action_mask = datum.loss_fn_inputs["mask"].to_torch() > 0

        s_lp = sampling_logprobs[action_mask]
        t_lp = training_lp_f64[action_mask]
        if s_lp.numel() == 0:
            continue

        # delta = log(pi_train / pi_sample) = logp_train - logp_sample
        delta = t_lp - s_lp
        all_deltas.append(delta)
        all_sampling_logprobs.append(s_lp)
        all_training_logprobs.append(t_lp)

        num_seqs += 1
        mean_delta = delta.mean().item()
        sum_delta = delta.sum().item()
        seq_log_ppl_abs_diffs.append(abs(-mean_delta))
        seq_geo_ratio = math.exp(max(-_EXP_CLAMP, min(_EXP_CLAMP, mean_delta)))
        seq_geo_ratios.append(seq_geo_ratio)
        seq_ratio = math.exp(max(-_EXP_CLAMP, min(_EXP_CLAMP, sum_delta)))
        seq_ratios.append(seq_ratio)
        # Canonical one-sided lower tail veto (rho_t < 1e-4) and separate upper tail (rho_t > 1e4).
        if bool((delta < -_VETO_LOG_RATIO_THRESHOLD).any().item()):
            veto_seqs += 1
        if bool((delta > _VETO_LOG_RATIO_THRESHOLD).any().item()):
            pos_extreme_seqs += 1

        if "advantages" in datum.loss_fn_inputs:
            adv_actions = datum.loss_fn_inputs["advantages"].to_torch().to(torch.float64)[
                action_mask
            ]
            all_advantages.append(adv_actions)
            seq_active_advs.append(adv_actions.mean().item())
        else:
            has_advantages = False

        if has_entropies:
            assert training_entropies_D is not None
            ent_actions = training_entropies_D[idx].to(torch.float64)[action_mask]
            all_entropies.append(ent_actions)

    if not all_deltas:
        # No datum in this step carried an action token: the whole batch died
        # before sampling (e.g. every sandbox was unreachable). There is no KL
        # to measure, so report nothing instead of concatenating an empty list.
        return {}

    flat_delta = torch.cat(all_deltas)
    flat_diffs = -flat_delta  # logp_sample - logp_train
    flat_abs_delta = flat_delta.abs()
    flat_delta_clamped = flat_delta.clamp(-_EXP_CLAMP, _EXP_CLAMP)
    ratios = torch.exp(flat_delta_clamped)

    kl_sample_train_v1 = flat_diffs.mean().item()
    kl_sample_train_v2 = 0.5 * (flat_diffs**2).mean().item()
    # Schulman k3: only upper-clamp before expm1 to avoid overflow on +delta
    # while keeping exact linear growth on large negative deltas and avoiding
    # catastrophic cancellation near 0.
    d_upper = flat_delta.clamp(max=_EXP_CLAMP)
    kl_k3 = (torch.expm1(d_upper) - d_upper).mean().item()
    kl_k3_over_k2 = (kl_k3 + _EPS) / (kl_sample_train_v2 + _EPS)

    token_mult_prob_error = torch.exp(flat_abs_delta.clamp(max=_EXP_CLAMP)).mean().item()
    ppl_ratio = math.exp(max(-_EXP_CLAMP, min(_EXP_CLAMP, -flat_delta.mean().item())))
    log_ppl_abs_diff = sum(seq_log_ppl_abs_diffs) / num_seqs

    # Non-negative Pearson chi-square divergence E[(r - 1)^2].
    # chi2_seq uses canonical sequence product ratio exp(sum_t delta_t) (Liu et al. 2025).
    chi2_token = ((ratios - 1.0) ** 2).mean().item()
    chi2_seq = sum((r - 1.0) ** 2 for r in seq_ratios) / num_seqs
    ratio_sum = ratios.sum().item()
    ratio_sq_sum = (ratios**2).sum().item()
    ess_ratio = (
        (ratio_sum * ratio_sum) / (ratios.numel() * ratio_sq_sum)
        if ratio_sq_sum > 0.0
        else 0.0
    )

    flat_sampling_logprobs = torch.cat(all_sampling_logprobs)
    flat_training_logprobs = torch.cat(all_training_logprobs)
    sample_nll = -flat_sampling_logprobs.mean().item()
    train_nll = -flat_training_logprobs.mean().item()

    seq_geo_tensor = torch.tensor(seq_geo_ratios, dtype=torch.float64)
    seq_is_geo_std = seq_geo_tensor.std(unbiased=False).item()
    seq_is_geo_max_dev = (seq_geo_tensor - 1.0).abs().max().item()

    metrics: dict[str, float] = {
        # Backward-compatible core keys
        "optim/kl_sample_train_v1": kl_sample_train_v1,
        "optim/kl_sample_train_v2": kl_sample_train_v2,
        "optim/entropy": sample_nll,
        # TIM & IS suite
        "mismatch_kl/all/mean": kl_k3,
        "is/kl_k3_over_k2": kl_k3_over_k2,
        "is/token_mult_prob_error": token_mult_prob_error,
        "is/log_ratio_abs_p99": float(np.quantile(flat_abs_delta.detach().cpu().numpy(), 0.99)),
        "is/log_ratio_abs_max": flat_abs_delta.max().item(),
        "is/log_ratio_std": flat_delta.std(unbiased=False).item(),
        "is/ppl_ratio": ppl_ratio,
        "is/log_ppl_abs_diff": log_ppl_abs_diff,
        "is/ratio_mean": ratios.mean().item(),
        "is/ratio_std": ratios.std(unbiased=False).item(),
        "is/ratio_min": ratios.min().item(),
        "is/ratio_p99": float(np.quantile(ratios.detach().cpu().numpy(), 0.99)),
        "is/ratio_max": ratios.max().item(),
        "is/chi2_token": chi2_token,
        "is/chi2_seq": chi2_seq,
        "is/ess_ratio": ess_ratio,
        "is/veto_seq_frac": veto_seqs / num_seqs,
        "is/pos_extreme_seq_frac": pos_extreme_seqs / num_seqs,
        "repro/logprob_exact_match_frac": (flat_abs_delta < 1e-6).to(torch.float64).mean().item(),
        "repro/logprob_zero_ulp_frac": (flat_abs_delta == 0.0).to(torch.float64).mean().item(),
        # Policy NLL & GSPO sequence ratios
        "optim/sample_nll": sample_nll,
        "optim/train_nll": train_nll,
        "optim/seq_is_geo_std": seq_is_geo_std,
        "optim/seq_is_geo_max_dev": seq_is_geo_max_dev,
    }

    # Exact full-vocab Shannon entropy + Wang et al. (2025) 80/20 fork/base split
    entropy_for_ratio = sample_nll
    if has_entropies and all_entropies:
        flat_entropies = torch.cat(all_entropies)
        if flat_entropies.numel() > 0:
            entropy_mean = flat_entropies.mean().item()
            sorted_h = torch.sort(flat_entropies).values
            n_h = sorted_h.numel()
            if n_h == 1:
                fork_top20_mean = sorted_h[0].item()
                base_bot80_mean = sorted_h[0].item()
            else:
                k_top = max(1, min(n_h - 1, int(math.ceil(0.2 * n_h))))
                fork_top20_mean = sorted_h[-k_top:].mean().item()
                base_bot80_mean = sorted_h[:-k_top].mean().item()
            metrics["entropy/all/mean"] = entropy_mean
            metrics["entropy/fork_top20_mean"] = fork_top20_mean
            metrics["entropy/base_bot80_mean"] = base_bot80_mean
            metrics["entropy/fork_ratio"] = fork_top20_mean / (max(base_bot80_mean, 0.0) + _EPS)
            metrics["optim/entropy"] = entropy_mean
            entropy_for_ratio = entropy_mean

    metrics["kl_ent_ratio/mean"] = kl_k3 / (max(entropy_for_ratio, 0.0) + _EPS)

    # Advantage-dependent diagnostics: Cui et al. entropy covariance, DAPO clipping,
    # GSPO sequence clipping, and advantage distribution stats.
    if has_advantages and len(all_advantages) == len(all_deltas):
        flat_adv = torch.cat(all_advantages)

        # Advantage distribution over mask > 0
        metrics["adv/mean"] = flat_adv.mean().item()
        metrics["adv/std"] = flat_adv.std(unbiased=False).item()
        metrics["adv/abs_mean"] = flat_adv.abs().mean().item()
        metrics["adv/min"] = flat_adv.min().item()
        metrics["adv/max"] = flat_adv.max().item()
        metrics["adv/frac_zero"] = (flat_adv == 0).to(torch.float64).mean().item()
        metrics["adv/frac_pos"] = (flat_adv > 0).to(torch.float64).mean().item()
        metrics["adv/frac_neg"] = (flat_adv < 0).to(torch.float64).mean().item()

        active_mask = flat_adv != 0
        cov_mask = active_mask

        # DAPO asymmetric clipping for PPO / CISPO on active tokens (mask > 0 & adv != 0)
        if loss_fn in ("ppo", "cispo"):
            cfg = loss_fn_config or {}
            defaults = _PPO_DEFAULTS if loss_fn == "ppo" else _CISPO_DEFAULTS
            raw_clip_low = cfg.get("clip_low_threshold")
            raw_clip_high = cfg.get("clip_high_threshold")
            clip_low = float(defaults["clip_low_threshold"] if raw_clip_low is None else raw_clip_low)
            clip_high = float(
                defaults["clip_high_threshold"] if raw_clip_high is None else raw_clip_high
            )
            if bool(active_mask.any().item()):
                r_active = ratios[active_mask]
                a_active = flat_adv[active_mask]
                if loss_fn == "ppo":
                    clip_high_mask = (r_active > clip_high) & (a_active > 0)
                    clip_low_mask = (r_active < clip_low) & (a_active < 0)
                    # PPO zeros gradient on clipped tokens; exclude them from entropy_cov.
                    unclipped_full = torch.zeros_like(active_mask)
                    unclipped_full[active_mask] = ~(clip_high_mask | clip_low_mask)
                    cov_mask = unclipped_full
                else:
                    clip_high_mask = r_active > clip_high
                    clip_low_mask = r_active < clip_low
                metrics["optim/clip_high_frac"] = clip_high_mask.to(torch.float64).mean().item()
                metrics["optim/clip_low_frac"] = clip_low_mask.to(torch.float64).mean().item()
                metrics["optim/clipfrac"] = (
                    (clip_high_mask | clip_low_mask).to(torch.float64).mean().item()
                )
            else:
                metrics["optim/clipfrac"] = 0.0
                metrics["optim/clip_high_frac"] = 0.0
                metrics["optim/clip_low_frac"] = 0.0

        # Cui et al. (2025) Entropy Mechanism: Cov(logp_train, A) & top-0.02% positive share
        # restricted to gradient-bearing active (and for PPO, unclipped) tokens.
        if bool(cov_mask.any().item()):
            lp_cov = flat_training_logprobs[cov_mask]
            adv_cov = flat_adv[cov_mask]
            lp_centered = lp_cov - lp_cov.mean()
            adv_centered = adv_cov - adv_cov.mean()
            cov_tokens = lp_centered * adv_centered
            metrics["optim/entropy_cov"] = cov_tokens.mean().item()
            pos_cov = cov_tokens.clamp(min=0.0)
            pos_cov_sum = pos_cov.sum().item()
            if pos_cov_sum > 0.0:
                k_002 = max(1, int(math.ceil(0.0002 * pos_cov.numel())))
                top_cov_sum = torch.topk(pos_cov, k_002).values.sum().item()
                metrics["optim/entropy_cov_top002_share"] = top_cov_sum / pos_cov_sum
            else:
                metrics["optim/entropy_cov_top002_share"] = 0.0
        else:
            metrics["optim/entropy_cov"] = 0.0
            metrics["optim/entropy_cov_top002_share"] = 0.0

        # Qwen3 GSPO sequence-level clip fraction on active sequences
        active_seq_pairs = [
            (s_i, a_i) for s_i, a_i in safezip(seq_geo_ratios, seq_active_advs) if a_i != 0.0
        ]
        if active_seq_pairs:
            seq_clipped = sum(
                1
                for s_i, a_i in active_seq_pairs
                if (s_i > _GSPO_CLIP_HIGH and a_i > 0.0) or (s_i < _GSPO_CLIP_LOW and a_i < 0.0)
            )
            metrics["optim/seq_clipfrac"] = seq_clipped / len(active_seq_pairs)
        else:
            metrics["optim/seq_clipfrac"] = 0.0

    # Strip any non-finite values (e.g. from diverged logprobs) so metrics.jsonl
    # stays strictly RFC-8259 JSON-compliant for orjson / dashboard readers.
    return {k: v for k, v in metrics.items() if _is_finite_number(v)}


@trace.scope
async def compute_post_kl(
    data_D: list[tinker.Datum], post_sampling_client: tinker.SamplingClient
) -> dict[str, float]:
    """Compute post-update KL divergence metrics.

    Measures how much the policy changed after a training update by computing
    logprobs on the same sequences using a post-update sampling client and
    comparing them against the original sampling logprobs. Reconstructs the
    full token sequence from the shifted inputs and targets before computing
    logprobs.

    Args:
        data_D (list[tinker.Datum]): List of datums containing the original
            sampling logprobs, target tokens, and action masks in
            ``loss_fn_inputs``.
        post_sampling_client (tinker.SamplingClient): A sampling client loaded
            with the post-update model weights.

    Returns:
        dict[str, float]: Dictionary with keys:
            - ``kl_pre_post_v1``: Mean logprob difference (first-order KL estimate).
            - ``kl_pre_post_v2``: Half mean squared logprob difference (second-order KL).
    """
    if not data_D:
        return {}
    # Compute logprobs at all data items
    # This is a bit ugly, but we first reconstruct the original sequence from before we did the
    # shifting to get the inputs and targets.
    full_sequence_inputs_D = [
        datum.model_input.append_int(cast(int, datum.loss_fn_inputs["target_tokens"].data[-1]))
        for datum in data_D
    ]
    new_logprobs_D = await asyncio.gather(
        *[
            post_sampling_client.compute_logprobs_async(sequence_input)
            for sequence_input in full_sequence_inputs_D
        ]
    )

    prev_logprobs_D = [datum.loss_fn_inputs["logprobs"].to_torch() for datum in data_D]
    action_masks = [datum.loss_fn_inputs["mask"].to_torch() > 0 for datum in data_D]
    flat_diffs = [
        (prev_logprobs - torch.tensor(new_logprobs[1:]))[action_mask]
        for new_logprobs, prev_logprobs, action_mask in safezip(
            new_logprobs_D, prev_logprobs_D, action_masks
        )
    ]
    flat_diffs = torch.cat(flat_diffs)
    kl_post_v1 = flat_diffs.mean().item()
    kl_post_v2 = 0.5 * (flat_diffs**2).mean().item()

    return {
        k: v
        for k, v in {"kl_pre_post_v1": kl_post_v1, "kl_pre_post_v2": kl_post_v2}.items()
        if _is_finite_number(v)
    }


@trace.scope
async def incorporate_kl_penalty(
    data_D: list[tinker.Datum],
    base_sampling_client: tinker.SamplingClient,
    kl_penalty_coef: float,
    kl_discount_factor: float,
) -> dict[str, float]:
    """Compute KL penalty against the base model and adjust advantages in-place.

    Computes the per-token logprob difference between the sampling policy and
    the base model, then adjusts each datum's advantages by adding a KL penalty
    term: ``kl_penalty_coef * (avg_kl - per_token_kl)``. When
    ``kl_discount_factor > 0``, the KL penalty is transformed into discounted
    future sums before being added to advantages.

    Returns ``kl_policy_base`` (k1), ``kl_policy_base_k2``, ``kl_policy_base_k3``,
    and ``kl_policy_base_k3_over_k2``.
    """
    if not data_D:
        return {}
    # Compute logprobs at all data items
    full_sequence_inputs_D = [
        datum.model_input.append_int(cast(int, datum.loss_fn_inputs["target_tokens"].data[-1]))
        for datum in data_D
    ]
    base_logprobs_D = await asyncio.gather(
        *[
            base_sampling_client.compute_logprobs_async(sequence_input)
            for sequence_input in full_sequence_inputs_D
        ]
    )
    # compute the logprob differences, zeroed out when the mask == 0
    sampled_logprobs_D = [datum.loss_fn_inputs["logprobs"].to_torch() for datum in data_D]
    float_masks = [datum.loss_fn_inputs["mask"].to_torch().float() for datum in data_D]
    logprob_diffs = [
        (sampled_logprobs - torch.tensor(base_logprobs[1:])) * mask
        for base_logprobs, sampled_logprobs, mask in safezip(
            base_logprobs_D, sampled_logprobs_D, float_masks
        )
    ]
    total_mask = sum(mask.sum() for mask in float_masks)
    if float(total_mask) <= 0.0:
        return {}
    avg_logp_diff = sum(diff.sum() for diff in logprob_diffs) / total_mask
    if kl_penalty_coef > 0.0:
        for i, datum in enumerate(data_D):
            kl_advantages = kl_penalty_coef * float_masks[i] * (avg_logp_diff - logprob_diffs[i])
            if kl_discount_factor > 0:
                kl_advantages = discounted_future_sum_vectorized(kl_advantages, kl_discount_factor)
            datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(
                datum.loss_fn_inputs["advantages"].to_torch() + kl_advantages
            )

    # Also compute k2 and Schulman k3 over masked action tokens.
    # For y ~ pi_sample and d = logp_sample - logp_base, log(pi_base / pi_sample) = -d,
    # so k2 = 0.5 * E[d^2] and k3 = E[exp(-d) - 1 + d] >= 0.
    action_diffs = [
        diff[mask > 0].to(torch.float64)
        for diff, mask in safezip(logprob_diffs, float_masks)
        if bool((mask > 0).any().item())
    ]
    flat_d = torch.cat(action_diffs)
    k2 = 0.5 * (flat_d**2).mean().item()
    neg_d_upper = (-flat_d).clamp(max=_EXP_CLAMP)
    k3 = (torch.expm1(neg_d_upper) - neg_d_upper).mean().item()

    return {
        k: v
        for k, v in {
            "kl_policy_base": float(avg_logp_diff),
            "kl_policy_base_k2": k2,
            "kl_policy_base_k3": k3,
            "kl_policy_base_k3_over_k2": (k3 + _EPS) / (max(k2, 0.0) + _EPS),
        }.items()
        if _is_finite_number(v)
    }


def discounted_future_sum_vectorized(x: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute discounted sum of future values for each position.

    For position i, computes: ``sum_{k=0}^{T-1-i} gamma^k * x[i+k]``.
    Uses a single backward pass for O(T) computation.

    Args:
        x (torch.Tensor): 1D tensor of values.
        gamma (float): Discount factor in [0, 1].

    Returns:
        torch.Tensor: 1D tensor of the same shape as ``x``, where each element
            is the discounted sum of current and future values.
    """
    result = torch.empty_like(x)
    running = torch.zeros(1, dtype=x.dtype, device=x.device)
    for t in range(len(x) - 1, -1, -1):
        running = x[t] + gamma * running
        result[t] = running
    return result


def compute_sampling_client_metrics(
    wrapped_trajectory_groups: list[Any],  # WrappedTrajectoryGroup
) -> dict[str, Any]:
    """Compute metrics about sampling clients used to generate trajectory groups.

    Aggregates statistics about which training step each sampling client was at
    when trajectories were generated, and how long sampling took. Useful for
    monitoring staleness of rollout data in asynchronous training.
    """
    if not wrapped_trajectory_groups:
        return {}
    sampling_client_steps = [
        wrapped_trajectory_group.sampling_client_step
        for wrapped_trajectory_group in wrapped_trajectory_groups
    ]
    sample_times = [
        wrapped_trajectory_group.metrics["time/trajectory_group_worker_loop/total"]
        for wrapped_trajectory_group in wrapped_trajectory_groups
    ]
    mean_time = sum(sample_times) / len(sample_times)
    max_time = max(sample_times)
    metrics: dict[str, Any] = {
        "sampling_client/step_max": max(sampling_client_steps),
        "sampling_client/step_min": min(sampling_client_steps),
        "sampling_client/step_mean": sum(sampling_client_steps) / len(sampling_client_steps),
        "time/sampling_time_max": max_time,
        "time/sampling_time_min": min(sample_times),
        "time/sampling_time_mean": mean_time,
    }
    if mean_time > 0.0:
        metrics["time/sampling_straggler_ratio"] = max_time / mean_time
    return {k: v for k, v in metrics.items() if _is_finite_number(v)}


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _namespace_optim_key(key: str) -> str:
    """Prefix bare keys with ``optim/`` while leaving namespaced keys intact."""
    return key if "/" in key else f"optim/{key}"


def _extract_output_loss_sum(output: dict[str, Any]) -> float | None:
    """Extract a scalar ``loss:sum`` from one per-datum loss_fn_output dict."""
    if "loss:sum" not in output:
        return None
    val = output["loss:sum"]
    if _is_finite_number(val):
        return float(val)
    if hasattr(val, "to_torch"):
        t = val.to_torch()
        s = float(t.to(torch.float64).sum().item())
        return s if math.isfinite(s) else None
    if isinstance(val, torch.Tensor):
        s = float(val.to(torch.float64).sum().item())
        return s if math.isfinite(s) else None
    return None


_TOTAL_TOKEN_WEIGHTED_FWD_BWD_KEYS: frozenset[str] = frozenset({"optim/z_loss"})


def aggregate_fwd_bwd_metrics(
    fwd_bwd_results: Sequence[tinker.ForwardBackwardOutput],
    action_tokens_per_call: Sequence[int] | None = None,
    total_action_tokens: int | None = None,
    total_tokens_per_call: Sequence[int] | None = None,
    *,
    loss_scale_per_call: Sequence[float] | None = None,
    loss_is_token_normalized: bool = False,
) -> dict[str, float]:
    """Aggregate ``ForwardBackwardOutput.metrics`` and per-datum losses across calls.

    - Sums ``loss:sum`` (from ``result.metrics`` or per-datum ``loss_fn_outputs``)
      into ``loss/sum`` and ``loss/per_action_token``.
    - When client advantages were pre-scaled by ``scale_i`` (e.g. ``1 / N_act``
      in sync token-mean mode or ``1 / (mb_toks * num_minibatches)`` in
      streaming minibatch mode), pass ``loss_scale_per_call`` so ``loss/sum``
      is reconstructed via ``sum(loss_i / scale_i)`` and ``loss/per_action_token``
      is exact without double-division. (``loss_is_token_normalized=True`` is
      supported as shorthand for ``scale_i = 1 / action_tokens_per_call[i]``.)
    - Forwards server-provided scalar metrics (e.g. ``z_loss:mean`` -> ``optim/z_loss``,
      ``logit_max_abs:max`` -> ``optim/logit_max_abs``), reducing ``:max`` / ``_max``
      by max, ``:min`` / ``_min`` by min, ``:sum`` by sum, and ``:mean`` / default
      by action-token-weighted mean (or total-token-weighted mean for full-sequence
      metrics such as ``optim/z_loss`` when ``total_tokens_per_call`` is provided,
      falling back to action tokens or unweighted mean when absent).
    """
    if not fwd_bwd_results:
        return {}

    weights: list[float] | None = None
    if action_tokens_per_call is not None and len(action_tokens_per_call) == len(fwd_bwd_results):
        weights = [float(max(0, w)) for w in action_tokens_per_call]

    total_weights: list[float] | None = None
    if total_tokens_per_call is not None and len(total_tokens_per_call) == len(fwd_bwd_results):
        total_weights = [float(max(0, w)) for w in total_tokens_per_call]

    scales: list[float] | None = None
    if loss_scale_per_call is not None and len(loss_scale_per_call) == len(fwd_bwd_results):
        scales = [float(s) for s in loss_scale_per_call]
    elif loss_is_token_normalized and weights is not None:
        scales = [(1.0 / w) if w > 0.0 else 1.0 for w in weights]

    loss_entries: list[tuple[float, float, float]] = []
    # Map target_key -> (agg_mode, [(val, weight), ...])
    grouped: dict[str, tuple[str, list[tuple[float, float]]]] = {}

    for idx, res in enumerate(fwd_bwd_results):
        res_metrics = res.metrics or {}
        action_weight = weights[idx] if weights is not None else 1.0
        scale = scales[idx] if scales is not None else 1.0

        # Extract loss:sum from result.metrics, falling back to per-datum outputs
        if "loss:sum" in res_metrics and _is_finite_number(res_metrics["loss:sum"]):
            loss_entries.append((float(res_metrics["loss:sum"]), action_weight, scale))
        elif res.loss_fn_outputs:
            per_datum_losses = [
                v for out in res.loss_fn_outputs if (v := _extract_output_loss_sum(out)) is not None
            ]
            if per_datum_losses:
                loss_entries.append((sum(per_datum_losses), action_weight, scale))

        for raw_key, raw_val in res_metrics.items():
            if raw_key == "loss:sum" or not _is_finite_number(raw_val):
                continue
            val = float(raw_val)
            if ":" in raw_key:
                base, suffix = raw_key.rsplit(":", 1)
                if suffix in ("max", "min", "sum", "mean"):
                    agg = suffix
                    clean_base = base
                else:
                    agg = "mean"
                    clean_base = raw_key
            else:
                clean_base = raw_key
                if (
                    clean_base == "logit_max_abs"
                    or clean_base.endswith("_max")
                    or clean_base.endswith("/max")
                ):
                    agg = "max"
                elif clean_base.endswith("_min") or clean_base.endswith("/min"):
                    agg = "min"
                else:
                    agg = "mean"

            target_key = _namespace_optim_key(clean_base)
            key_weight = (
                total_weights[idx]
                if target_key in _TOTAL_TOKEN_WEIGHTED_FWD_BWD_KEYS and total_weights is not None
                else action_weight
            )
            if target_key not in grouped:
                grouped[target_key] = (agg, [])
            grouped[target_key][1].append((val, key_weight))

    out: dict[str, float] = {}
    if loss_entries:
        denom = total_action_tokens
        if denom is None and weights is not None:
            denom = int(sum(weights))
        if scales is not None:
            total_loss = sum((val / sc) if sc > 0.0 else val for val, _, sc in loss_entries)
            out["loss/sum"] = total_loss
            if denom is not None and denom > 0:
                out["loss/per_action_token"] = total_loss / denom
        elif loss_is_token_normalized:
            mean_loss = sum(val for val, _, _ in loss_entries) / len(loss_entries)
            out["loss/per_action_token"] = mean_loss
            out["loss/sum"] = mean_loss * denom if (denom is not None and denom > 0) else mean_loss
        else:
            total_loss = sum(val for val, _, _ in loss_entries)
            out["loss/sum"] = total_loss
            if denom is not None and denom > 0:
                out["loss/per_action_token"] = total_loss / denom

    for target_key, (agg, entries) in grouped.items():
        vals = [v for v, _ in entries]
        if agg == "max":
            out[target_key] = max(vals)
        elif agg == "min":
            out[target_key] = min(vals)
        elif agg == "sum":
            out[target_key] = sum(vals)
        else:
            total_w = sum(w for _, w in entries)
            if total_w > 0.0:
                out[target_key] = sum(v * w for v, w in entries) / total_w
            else:
                out[target_key] = sum(vals) / len(vals)

    return out


def aggregate_optim_metrics(
    optim_metrics_list: Sequence[dict[str, Any] | None],
) -> dict[str, float]:
    """Aggregate ``OptimStepResponse.metrics`` across all optimizer substeps.

    Avoids silently overwriting earlier substeps and normalizes bare keys into
    the ``optim/`` namespace (leaving already-namespaced keys like ``optim/*``,
    ``lora/*``, ``moe/*`` unchanged).
    """
    non_empty = [m for m in optim_metrics_list if m]
    if not non_empty:
        return {}

    out: dict[str, float] = {}

    # Track skipped_nonfinite across all substeps
    skipped_flags: list[bool] = []
    skipped_vals: list[float] = []
    has_skipped_key = False
    for m in non_empty:
        raw_skip = m.get("skipped_nonfinite", m.get("optim/skipped_nonfinite"))
        if raw_skip is not None and _is_finite_number(raw_skip):
            has_skipped_key = True
            fval = float(raw_skip)
            skipped_vals.append(fval)
            skipped_flags.append(fval > 0.0)
        else:
            skipped_flags.append(False)

    if has_skipped_key:
        out["optim/skipped_nonfinite_steps"] = sum(skipped_vals)
        out["optim/skipped_nonfinite_frac"] = sum(1.0 for s in skipped_flags if s) / len(non_empty)

    # Known step-dependent optimizer metrics (computed across stepped/non-skipped substeps)
    grad_norms: list[float] = []
    grad_clipped_vals: list[float] = []
    grad_clip_ratios: list[float] = []
    post_clip_grad_norms: list[float] = []
    param_norms: list[float] = []

    _HANDLED_KEYS = {
        "skipped_nonfinite",
        "optim/skipped_nonfinite",
        "grad_norm",
        "optim/grad_norm",
        "grad_clipped",
        "optim/grad_clipped",
        "grad_clip_ratio",
        "optim/grad_clip_ratio",
        "post_clip_grad_norm",
        "optim/post_clip_grad_norm",
        "param_norm",
        "optim/param_norm",
    }

    passthrough: dict[str, tuple[str, list[float]]] = {}

    for m, is_skipped in safezip(non_empty, skipped_flags):
        if not is_skipped:
            gn = m.get("grad_norm", m.get("optim/grad_norm"))
            if _is_finite_number(gn):
                grad_norms.append(float(gn))
            gc = m.get("grad_clipped", m.get("optim/grad_clipped"))
            if _is_finite_number(gc):
                grad_clipped_vals.append(float(gc))
            gcr = m.get("grad_clip_ratio", m.get("optim/grad_clip_ratio"))
            if _is_finite_number(gcr):
                grad_clip_ratios.append(float(gcr))
            pcgn = m.get("post_clip_grad_norm", m.get("optim/post_clip_grad_norm"))
            if _is_finite_number(pcgn):
                post_clip_grad_norms.append(float(pcgn))

        pn = m.get("param_norm", m.get("optim/param_norm"))
        if _is_finite_number(pn):
            param_norms.append(float(pn))

        for raw_key, raw_val in m.items():
            if raw_key in _HANDLED_KEYS or not _is_finite_number(raw_val):
                continue
            val = float(raw_val)
            if ":" in raw_key:
                base, suffix = raw_key.rsplit(":", 1)
                if suffix in ("max", "min", "sum", "mean"):
                    agg = suffix
                    clean_base = base
                else:
                    agg = "mean"
                    clean_base = raw_key
            else:
                clean_base = raw_key
                if clean_base.endswith("_max") or clean_base.endswith("/max"):
                    agg = "max"
                elif clean_base.endswith("_min") or clean_base.endswith("/min"):
                    agg = "min"
                else:
                    agg = "mean"
            target_key = _namespace_optim_key(clean_base)
            if target_key not in passthrough:
                passthrough[target_key] = (agg, [])
            passthrough[target_key][1].append(val)

    if grad_norms:
        out["optim/grad_norm"] = sum(grad_norms) / len(grad_norms)
        out["optim/grad_norm_max"] = max(grad_norms)
    if grad_clipped_vals:
        out["optim/grad_clipped_frac"] = sum(grad_clipped_vals) / len(grad_clipped_vals)
    if grad_clip_ratios:
        out["optim/grad_clip_ratio"] = sum(grad_clip_ratios) / len(grad_clip_ratios)
    if post_clip_grad_norms:
        out["optim/post_clip_grad_norm"] = sum(post_clip_grad_norms) / len(post_clip_grad_norms)
    if param_norms:
        out["optim/param_norm"] = sum(param_norms) / len(param_norms)

    for target_key, (agg, vals) in passthrough.items():
        if agg == "max":
            out[target_key] = max(vals)
        elif agg == "min":
            out[target_key] = min(vals)
        elif agg == "sum":
            out[target_key] = sum(vals)
        else:
            out[target_key] = sum(vals) / len(vals)

    return out


def compute_batch_token_metrics(data_D: Sequence[tinker.Datum]) -> dict[str, float]:
    """Compute token composition counts for a training batch."""
    total_tokens = 0
    action_tokens = 0
    active_action_tokens = 0
    for datum in data_D:
        total_tokens += datum.model_input.length
        mask = datum.loss_fn_inputs["mask"].to_torch() > 0
        n_action = int(mask.sum().item())
        action_tokens += n_action
        if "advantages" in datum.loss_fn_inputs:
            adv = datum.loss_fn_inputs["advantages"].to_torch()
            active_action_tokens += int((mask & (adv != 0)).sum().item())
        else:
            active_action_tokens += n_action

    return {
        "batch/num_datums": float(len(data_D)),
        "batch/total_tokens": float(total_tokens),
        "batch/action_tokens": float(action_tokens),
        "batch/active_action_tokens": float(active_action_tokens),
        "batch/action_token_frac": (action_tokens / total_tokens) if total_tokens > 0 else 0.0,
        "batch/active_action_token_frac": (
            (active_action_tokens / action_tokens) if action_tokens > 0 else 0.0
        ),
    }


def compute_batch_prompt_hash(trajectory_groups_P: Sequence[TrajectoryGroup]) -> int:
    """Deterministic 52-bit integer hash of ordered first-transition prompt tokens.

    Masked to 52 bits (13 hex digits) so the value is represented losslessly in
    IEEE-754 float64 (JSON and JavaScript dashboards).
    """
    hasher = hashlib.sha256()
    for group in trajectory_groups_P:
        hasher.update(b"G:")
        prompt_ob: tinker.ModelInput | None = None
        for traj in group.trajectories_G:
            if traj.transitions and traj.transitions[0].ob.length > 0:
                prompt_ob = traj.transitions[0].ob
                break
        if prompt_ob is not None:
            for chunk in prompt_ob.chunks:
                if isinstance(chunk, tinker.EncodedTextChunk):
                    hasher.update(b"T:")
                    hasher.update(",".join(str(tok) for tok in chunk.tokens).encode("ascii"))
                else:
                    hasher.update(b"C:")
                    hasher.update(repr(chunk).encode("utf-8"))
        hasher.update(b"\n")
    return int(hasher.hexdigest()[:13], 16)


def compute_perf_metrics(
    metrics: dict[str, Any],
    *,
    sampling_action_tokens: int | float | None = None,
) -> dict[str, float]:
    """Compute token throughput (``perf/*``) and straggler ratio from timing & batch metrics.

    When ``time/run_evals`` (or ``time/run_evaluations_parallel``) is present, it
    is subtracted from ``time/total`` before computing ``perf/tokens_per_sec`` and
    ``perf/action_tokens_per_sec`` so periodic eval steps do not distort training
    throughput. When ``sampling_action_tokens`` (pre-filter generated tokens) is
    provided, ``perf/sample_tokens_per_sec`` uses it instead of post-filter
    ``batch/action_tokens``.
    """
    out: dict[str, float] = {}
    total_tokens = float(metrics.get("batch/total_tokens", 0.0))
    action_tokens = float(metrics.get("batch/action_tokens", 0.0))

    t_total = metrics.get("time/total", metrics.get("time/step"))
    if _is_finite_number(t_total) and float(t_total) > 0.0:
        t_total_f = float(t_total)
        t_eval = metrics.get("time/run_evals", metrics.get("time/run_evaluations_parallel"))
        if _is_finite_number(t_eval) and float(t_eval) > 0.0:
            t_net = t_total_f - float(t_eval)
            if t_net > 0.0:
                t_total_f = t_net
        out["perf/tokens_per_sec"] = total_tokens / t_total_f
        out["perf/action_tokens_per_sec"] = action_tokens / t_total_f

    t_train = metrics.get(
        "time/train_step",
        metrics.get(
            "time/do_train_step_and_get_sampling_client",
            metrics.get("time/do_train_step_streaming_and_get_sampling_client"),
        ),
    )
    if _is_finite_number(t_train) and float(t_train) > 0.0:
        out["perf/train_tokens_per_sec"] = total_tokens / float(t_train)

    t_sample = metrics.get("time/sampling", metrics.get("time/sampling_time_max"))
    if _is_finite_number(t_sample) and float(t_sample) > 0.0:
        sample_toks = (
            float(sampling_action_tokens)
            if sampling_action_tokens is not None and _is_finite_number(sampling_action_tokens)
            else float(metrics.get("batch/sampling_action_tokens", action_tokens))
        )
        out["perf/sample_tokens_per_sec"] = sample_toks / float(t_sample)

    if "time/sampling_straggler_ratio" not in metrics:
        t_max = metrics.get("time/sampling_time_max")
        t_mean = metrics.get("time/sampling_time_mean")
        if _is_finite_number(t_max) and _is_finite_number(t_mean) and float(t_mean) > 0.0:
            out["time/sampling_straggler_ratio"] = float(t_max) / float(t_mean)

    return out
