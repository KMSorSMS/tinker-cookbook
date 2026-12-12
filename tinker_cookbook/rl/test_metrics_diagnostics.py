"""Unit tests for Phase 1 RL & Reproducibility metrics, bug fixes, and Phase 2 client hooks."""

from __future__ import annotations

import asyncio
import json
import math
import types
from pathlib import Path
from typing import Any

import pytest
import tinker
import torch
from tinker import TensorData

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.recipes.verifiers_rl.test_verifiers_env_epochs import (
    _load_verifiers_env_module,
)
from tinker_cookbook.rl.data_processing import (
    compute_advantages,
    remove_constant_reward_groups_with_builders,
)
from tinker_cookbook.rl.metric_util import (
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
    compute_sampling_client_metrics,
    incorporate_kl_penalty,
)
from tinker_cookbook.rl.train import (
    _aggregate_streaming_kl_base_metrics,
    train_step,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    StopReason,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.utils.determinism import write_run_fingerprint


def _make_datum(
    sampling_logprobs: list[float],
    mask: list[float],
    advantages: list[float] | None = None,
    target_tokens: list[int] | None = None,
) -> tinker.Datum:
    n = len(sampling_logprobs)
    targets = target_tokens if target_tokens is not None else list(range(10, 10 + n))
    inputs: dict[str, TensorData] = {
        "target_tokens": TensorData.from_torch(torch.tensor(targets, dtype=torch.long)),
        "logprobs": TensorData.from_torch(torch.tensor(sampling_logprobs, dtype=torch.float32)),
        "mask": TensorData.from_torch(torch.tensor(mask, dtype=torch.float32)),
    }
    if advantages is not None:
        inputs["advantages"] = TensorData.from_torch(torch.tensor(advantages, dtype=torch.float32))
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(range(1, 1 + n))),
        loss_fn_inputs=inputs,
    )


def _make_traj(
    action_turns: list[list[int]],
    *,
    ob_tokens: list[int] | None = None,
    reward: float = 0.0,
    turn_metrics: list[dict[str, float | int]] | None = None,
    stop_reason: str | None = None,
) -> Trajectory:
    prompt = ob_tokens if ob_tokens is not None else [1, 2, 3]
    transitions: list[Transition] = []
    for idx, ac_toks in enumerate(action_turns):
        t_metrics = turn_metrics[idx] if turn_metrics and idx < len(turn_metrics) else {}
        transitions.append(
            Transition(
                ob=tinker.ModelInput.from_ints(prompt),
                ac=TokensWithLogprobs(tokens=ac_toks, maybe_logprobs=[-0.5] * len(ac_toks)),
                reward=reward if idx == len(action_turns) - 1 else 0.0,
                episode_done=(idx == len(action_turns) - 1),
                metrics=dict(t_metrics),
            )
        )
    return Trajectory(
        transitions=transitions,
        final_ob=tinker.ModelInput.empty(),
        stop_reason=stop_reason,
    )


class _TaggedBuilder(EnvGroupBuilder):
    def __init__(self, tags: list[str]):
        self._tags = tags

    async def make_envs(self):  # type: ignore[override]
        return []

    def logging_tags(self) -> list[str]:
        return list(self._tags)


# ---------------------------------------------------------------------------
# 1. TIM & IS diagnostics + policy dynamics + entropy + clipping + GSPO + adv
# ---------------------------------------------------------------------------


class TestComputeKlSampleTrainDiagnostics:
    def test_exact_match_zero_mismatch(self) -> None:
        d = _make_datum(
            sampling_logprobs=[0.0, -1.0, -2.0],
            mask=[0.0, 1.0, 1.0],
            advantages=[0.0, 1.0, -1.0],
        )
        t_lp = torch.tensor([999.0, -1.0, -2.0], dtype=torch.float32)  # masked pos ignored
        m = compute_kl_sample_train([d], [t_lp])

        assert m["optim/kl_sample_train_v1"] == pytest.approx(0.0, abs=1e-7)
        assert m["optim/kl_sample_train_v2"] == pytest.approx(0.0, abs=1e-7)
        assert m["mismatch_kl/all/mean"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/kl_k3_over_k2"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/token_mult_prob_error"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/log_ratio_abs_p99"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/log_ratio_abs_max"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/log_ratio_std"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/ppl_ratio"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/log_ppl_abs_diff"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/ratio_mean"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/ratio_std"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/ratio_min"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/ratio_p99"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/ratio_max"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/chi2_token"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/chi2_seq"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/ess_ratio"] == pytest.approx(1.0, abs=1e-7)
        assert m["is/veto_seq_frac"] == pytest.approx(0.0, abs=1e-7)
        assert m["is/pos_extreme_seq_frac"] == pytest.approx(0.0, abs=1e-7)
        assert m["repro/logprob_exact_match_frac"] == pytest.approx(1.0, abs=1e-7)
        assert m["repro/logprob_zero_ulp_frac"] == pytest.approx(1.0, abs=1e-7)
        assert m["optim/sample_nll"] == pytest.approx(1.5, abs=1e-6)
        assert m["optim/train_nll"] == pytest.approx(1.5, abs=1e-6)
        assert m["optim/entropy"] == pytest.approx(1.5, abs=1e-6)
        assert m["kl_ent_ratio/mean"] == pytest.approx(0.0, abs=1e-7)

    def test_known_mismatch_and_tail_probe_and_veto(self) -> None:
        # Seq 1: delta = [0.0, +0.2, -0.2] (mild)
        d1 = _make_datum(
            sampling_logprobs=[-1.0, -1.0, -1.0],
            mask=[1.0, 1.0, 1.0],
            advantages=[1.0, 1.0, 1.0],
        )
        t1 = torch.tensor([-1.0, -0.8, -1.2], dtype=torch.float32)

        # Seq 2: delta = [10.0, 0.0] -> r = exp(10) > 1e4 -> upper tail (pos_extreme), not lower veto
        d2 = _make_datum(
            sampling_logprobs=[-11.0, -1.0],
            mask=[1.0, 1.0],
            advantages=[-1.0, -1.0],
        )
        t2 = torch.tensor([-1.0, -1.0], dtype=torch.float32)

        m = compute_kl_sample_train([d1, d2], [t1, t2])
        assert all(math.isfinite(v) for v in m.values())
        assert m["is/veto_seq_frac"] == pytest.approx(0.0)
        assert m["is/pos_extreme_seq_frac"] == pytest.approx(0.5)
        assert m["is/kl_k3_over_k2"] > 2.0
        assert m["is/token_mult_prob_error"] > 1.0
        assert m["is/log_ratio_abs_max"] == pytest.approx(10.0, abs=1e-4)
        # 2 out of 5 tokens have |delta| == 0 < 1e-6
        assert m["repro/logprob_exact_match_frac"] == pytest.approx(0.4)
        assert m["repro/logprob_zero_ulp_frac"] == pytest.approx(0.4)
        assert 0.0 < m["is/ess_ratio"] < 1.0
        assert m["is/chi2_token"] > 0.0

    def test_chi2_is_always_non_negative_when_mean_ratio_below_one(self) -> None:
        # Regression: mean(r^2) - 1 can go negative on finite batches; Pearson E[(r - 1)^2] >= 0.
        # chi2_seq uses canonical sequence product exp(sum_t delta_t) (Liu et al. 2025).
        d = _make_datum(
            sampling_logprobs=[-0.5, -0.5, -0.5, -0.5],
            mask=[1.0, 1.0, 1.0, 1.0],
            advantages=[1.0, 1.0, 1.0, 1.0],
        )
        # training logprobs strictly lower than sampling -> token ratio exp(-0.2), seq ratio exp(-0.8)
        t_lp = torch.tensor([-0.7, -0.7, -0.7, -0.7], dtype=torch.float32)
        m = compute_kl_sample_train([d], [t_lp])
        expected_tok = (math.exp(-0.2) - 1.0) ** 2
        expected_seq = (math.exp(-0.8) - 1.0) ** 2
        assert m["is/chi2_token"] >= 0.0
        assert m["is/chi2_seq"] >= 0.0
        assert m["is/chi2_token"] == pytest.approx(expected_tok, rel=1e-5)
        assert m["is/chi2_seq"] == pytest.approx(expected_seq, rel=1e-5)

    def test_extreme_deltas_stay_finite(self) -> None:
        d = _make_datum(
            sampling_logprobs=[-500.0, -1.0],
            mask=[1.0, 1.0],
            advantages=[1.0, -1.0],
        )
        t_lp = torch.tensor([-1.0, -500.0], dtype=torch.float32)
        m = compute_kl_sample_train([d], [t_lp])
        assert all(math.isfinite(v) for v in m.values())
        assert m["is/veto_seq_frac"] == 1.0
        assert m["is/pos_extreme_seq_frac"] == 1.0

    def test_empty_action_mask_returns_empty_dict(self) -> None:
        d = _make_datum(sampling_logprobs=[-1.0], mask=[0.0], advantages=[0.0])
        assert compute_kl_sample_train([d], [torch.tensor([-1.0])]) == {}

    def test_exact_shannon_entropy_and_80_20_fork_split(self) -> None:
        # 10 action tokens: 8 base tokens with H=0.1, 2 fork tokens with H=2.0
        ent_vals = [99.0] + [0.1] * 8 + [2.0, 2.0]  # index 0 is masked out
        d = _make_datum(
            sampling_logprobs=[0.0] + [-0.5] * 10,
            mask=[0.0] + [1.0] * 10,
            advantages=[0.0] + [1.0] * 10,
        )
        t_lp = torch.tensor([0.0] + [-0.6] * 10, dtype=torch.float32)
        t_ent = torch.tensor(ent_vals, dtype=torch.float32)

        m = compute_kl_sample_train([d], [t_lp], training_entropies_D=[t_ent])
        expected_mean = (8 * 0.1 + 2 * 2.0) / 10.0
        assert m["entropy/all/mean"] == pytest.approx(expected_mean, rel=1e-5)
        assert m["optim/entropy"] == pytest.approx(expected_mean, rel=1e-5)
        assert m["optim/sample_nll"] == pytest.approx(0.5, rel=1e-5)
        assert m["entropy/fork_top20_mean"] == pytest.approx(2.0, rel=1e-5)
        assert m["entropy/base_bot80_mean"] == pytest.approx(0.1, rel=1e-5)
        assert m["entropy/fork_ratio"] == pytest.approx(20.0, rel=1e-4)
        assert m["kl_ent_ratio/mean"] == pytest.approx(
            m["mismatch_kl/all/mean"] / (expected_mean + 1e-8), rel=1e-5
        )

        # Tied / single-token edge case: no NaN
        d_single = _make_datum(sampling_logprobs=[-0.5], mask=[1.0], advantages=[1.0])
        m_single = compute_kl_sample_train(
            [d_single],
            [torch.tensor([-0.5])],
            training_entropies_D=[torch.tensor([0.4])],
        )
        assert m_single["entropy/fork_top20_mean"] == pytest.approx(0.4)
        assert m_single["entropy/base_bot80_mean"] == pytest.approx(0.4)
        assert m_single["entropy/fork_ratio"] == pytest.approx(1.0, rel=1e-5)

    def test_cui_entropy_cov_and_top002_share(self) -> None:
        # High-prob tokens paired with +adv, low-prob tokens paired with -adv -> positive cov
        d = _make_datum(
            sampling_logprobs=[-0.1, -0.2, -3.0, -3.1],
            mask=[1.0, 1.0, 1.0, 1.0],
            advantages=[2.0, 0.5, -0.5, -2.0],
        )
        t_lp = torch.tensor([-0.1, -0.2, -3.0, -3.1], dtype=torch.float32)
        m = compute_kl_sample_train([d], [t_lp])

        lp = torch.tensor([-0.1, -0.2, -3.0, -3.1], dtype=torch.float64)
        adv = torch.tensor([2.0, 0.5, -0.5, -2.0], dtype=torch.float64)
        cov = (lp - lp.mean()) * (adv - adv.mean())
        assert m["optim/entropy_cov"] == pytest.approx(cov.mean().item(), rel=1e-5)
        assert m["optim/entropy_cov"] > 0.0
        pos_cov = cov.clamp(min=0.0)
        expected_top1 = pos_cov.max().item() / pos_cov.sum().item()
        assert m["optim/entropy_cov_top002_share"] == pytest.approx(expected_top1, rel=1e-5)

    def test_dapo_asymmetric_clipping_ppo_and_cispo(self) -> None:
        # 5 action tokens:
        # 0: r=1.5, A=+1 -> PPO clip high (YES)
        # 1: r=0.5, A=-1 -> PPO clip low  (YES)
        # 2: r=0.5, A=+1 -> PPO NOT clipped
        # 3: r=1.5, A=-1 -> PPO NOT clipped
        # 4: r=5.0, A=0  -> inactive (excluded from active denominator!)
        deltas = [math.log(1.5), math.log(0.5), math.log(0.5), math.log(1.5), math.log(5.0)]
        s_lp = [-2.0] * 5
        t_lp = [s + dl for s, dl in zip(s_lp, deltas)]
        d = _make_datum(
            sampling_logprobs=s_lp,
            mask=[1.0] * 5,
            advantages=[1.0, -1.0, 1.0, -1.0, 0.0],
        )

        m_ppo = compute_kl_sample_train([d], [torch.tensor(t_lp)], loss_fn="ppo")
        assert m_ppo["optim/clip_high_frac"] == pytest.approx(0.25)
        assert m_ppo["optim/clip_low_frac"] == pytest.approx(0.25)
        assert m_ppo["optim/clipfrac"] == pytest.approx(0.50)

        # Custom asymmetric thresholds (Clip-Higher: high=2.0 -> token 0 no longer clipped)
        m_dapo = compute_kl_sample_train(
            [d],
            [torch.tensor(t_lp)],
            loss_fn="ppo",
            loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 2.0},
        )
        assert m_dapo["optim/clip_high_frac"] == pytest.approx(0.0)
        assert m_dapo["optim/clip_low_frac"] == pytest.approx(0.25)
        assert m_dapo["optim/clipfrac"] == pytest.approx(0.25)

        # CISPO with custom clip_high=1.4 clips tokens 0 and 3 (both have r=1.5 > 1.4)
        m_cispo = compute_kl_sample_train(
            [d],
            [torch.tensor(t_lp)],
            loss_fn="cispo",
            loss_fn_config={"clip_low_threshold": 0.0, "clip_high_threshold": 1.4},
        )
        assert m_cispo["optim/clip_high_frac"] == pytest.approx(0.50)
        assert m_cispo["optim/clip_low_frac"] == pytest.approx(0.0)
        assert m_cispo["optim/clipfrac"] == pytest.approx(0.50)

        # importance_sampling does not emit clipfrac
        m_is = compute_kl_sample_train([d], [torch.tensor(t_lp)], loss_fn="importance_sampling")
        assert "optim/clipfrac" not in m_is

    def test_gspo_sequence_clipfrac_and_advantage_stats(self) -> None:
        # Seq 1: mean delta = +6e-4 -> s1 ~ 1.0006 > 1 + 4e-4 with A=+1 -> clipped
        # Seq 2: mean delta = -5e-4 -> s2 ~ 0.9995 < 1 - 3e-4 with A=-2 -> clipped
        # Seq 3: mean delta = +1e-4 -> s3 ~ 1.0001 with A=+1 -> NOT clipped
        # Seq 4: mean delta = +0.01 -> inactive (A=0) -> excluded from seq_clipfrac
        datums = [
            _make_datum([-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]),
            _make_datum([-1.0, -1.0], [1.0, 1.0], [-2.0, -2.0]),
            _make_datum([-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]),
            _make_datum([-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]),
        ]
        t_lps = [
            torch.tensor([-1.0 + 6e-4, -1.0 + 6e-4]),
            torch.tensor([-1.0 - 5e-4, -1.0 - 5e-4]),
            torch.tensor([-1.0 + 1e-4, -1.0 + 1e-4]),
            torch.tensor([-1.0 + 1e-2, -1.0 + 1e-2]),
        ]
        m = compute_kl_sample_train(datums, t_lps)
        assert m["optim/seq_clipfrac"] == pytest.approx(2.0 / 3.0)
        assert m["optim/seq_is_geo_max_dev"] == pytest.approx(math.exp(1e-2) - 1.0, rel=1e-4)
        assert m["optim/seq_is_geo_std"] > 0.0

        # Advantage stats over 8 action tokens: [1, 1, -2, -2, 1, 1, 0, 0]
        assert m["adv/mean"] == pytest.approx(0.0)
        assert m["adv/abs_mean"] == pytest.approx(1.0)
        assert m["adv/min"] == pytest.approx(-2.0)
        assert m["adv/max"] == pytest.approx(1.0)
        assert m["adv/frac_zero"] == pytest.approx(0.25)
        assert m["adv/frac_pos"] == pytest.approx(0.50)
        assert m["adv/frac_neg"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 2. incorporate_kl_penalty k1/k2/k3
# ---------------------------------------------------------------------------


class TestIncorporateKlPenalty:
    def test_emits_k1_k2_k3_and_updates_advantages(self) -> None:
        class _FakeBaseClient:
            async def compute_logprobs_async(self, seq_input: tinker.ModelInput) -> list[float]:
                # Length is seq_input.length == datum len + 1; index 0 is BOS
                return [0.0, -0.5, -1.5, -2.5]

        d = _make_datum(
            sampling_logprobs=[0.0, -1.0, -2.0],
            mask=[0.0, 1.0, 1.0],
            advantages=[0.0, 1.0, 1.0],
            target_tokens=[10, 11, 12],
        )
        res = asyncio.run(
            incorporate_kl_penalty(
                [d],
                _FakeBaseClient(),  # type: ignore[arg-type]
                kl_penalty_coef=0.1,
                kl_discount_factor=0.0,
            )
        )
        # Action diffs d = logp_sample - logp_base = [-1.0 - (-1.5), -2.0 - (-2.5)] = [0.5, 0.5]
        expected_k1 = 0.5
        expected_k2 = 0.5 * (0.5**2)
        expected_k3 = math.exp(-0.5) - 1.0 + 0.5
        assert res["kl_policy_base"] == pytest.approx(expected_k1, rel=1e-5)
        assert res["kl_policy_base_k2"] == pytest.approx(expected_k2, rel=1e-5)
        assert res["kl_policy_base_k3"] == pytest.approx(expected_k3, rel=1e-5)
        assert res["kl_policy_base_k3_over_k2"] == pytest.approx(
            (expected_k3 + 1e-8) / (expected_k2 + 1e-8), rel=1e-5
        )


# ---------------------------------------------------------------------------
# 3. Trajectory metrics: sparse one-hot fix, Dr. GRPO lengths, agent health
# ---------------------------------------------------------------------------


class TestTrajectoryMetricsDiagnostics:
    def test_sparse_one_hot_rates_and_continuous_mean(self) -> None:
        # 4 episodes total, 5 turns total:
        # ep0: 1 turn, stop/length=1.0, reward=0.0, continuous format_score=0.5
        # ep1: 2 turns, turn 0 parse_error_masked=1.0, turn 1 stop/completed=1.0, reward=1.0, format_score=1.0
        # ep2: 1 turn, rollout_failed=1.0 (in traj_metrics), reward=0.0
        # ep3: 1 turn, zero_reward_on_limit=1.0 (in traj_metrics), stop/max_turns=1.0, reward=0.0
        t0 = _make_traj(
            [[1, 2, 3, 4]],
            reward=0.0,
            turn_metrics=[{"stop/length": 1.0, "format_score": 0.5}],
            stop_reason="length",
        )
        t1 = _make_traj(
            [[5, 6], [7, 8]],
            reward=1.0,
            turn_metrics=[
                {"parse_error_masked": 1.0},
                {"stop/completed": 1.0, "format_score": 1.0},
            ],
            stop_reason=StopReason.COMPLETED,
        )
        t2 = _make_traj([[9]], reward=0.0)
        t3 = _make_traj(
            [[10, 11]],
            reward=0.0,
            turn_metrics=[{"stop/max_turns": 1.0}],
            stop_reason=StopReason.MAX_TURNS,
        )

        tg = TrajectoryGroup(
            trajectories_G=[t0, t1, t2, t3],
            final_rewards_G=[0.0, 0.0, 0.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}, {"zero_reward_on_limit": 1.0}],
        )
        m = compute_trajectory_metrics([tg], [[]])

        # Sparse episode-level rates divided by total_episodes=4 (NOT 1.0!)
        assert m["env/all/stop/length"] == pytest.approx(0.25)
        assert m["env/all/stop/completed"] == pytest.approx(0.25)
        assert m["env/all/stop/max_turns"] == pytest.approx(0.25)
        assert m["env/all/rollout_failed"] == pytest.approx(0.25)
        assert m["env/all/zero_reward_on_limit"] == pytest.approx(0.25)
        assert m["env/all/frac_truncated"] == pytest.approx(0.25)
        # Sparse turn-level rate divided by total_turns=5 (NOT 1.0!)
        assert m["env/all/parse_error_masked"] == pytest.approx(0.20)
        # Continuous metric still averaged via dict_mean over present entries
        assert m["env/all/format_score"] == pytest.approx(0.75)

    def test_num_truncations_emits_frac_truncated_without_double_count(self) -> None:
        t0 = _make_traj(
            [[1, 2]],
            turn_metrics=[{"stop/max_tokens": 1.0, "num_truncations_max_turn_tokens": 2.0}],
        )
        t1 = _make_traj([[3, 4]], turn_metrics=[{"stop/completed": 1.0}])
        tg = TrajectoryGroup(trajectories_G=[t0, t1], final_rewards_G=[0.0, 1.0], metrics_G=[{}, {}])
        m = compute_trajectory_metrics([tg], [[]])
        assert m["env/all/frac_truncated"] == pytest.approx(0.5)
        assert m["env/all/num_truncations_max_turn_tokens"] == pytest.approx(1.0)

    def test_single_turn_action_stop_reason_length_emits_frac_truncated(self) -> None:
        # Regression: single-turn envs finish with episode_done=True and carry
        # stop_reason="length" / "stop" only on Transition.ac.stop_reason.
        ob = tinker.ModelInput.from_ints([1, 2])
        t_trunc = Trajectory(
            transitions=[
                Transition(
                    ob=ob,
                    ac=TokensWithLogprobs(tokens=[10, 11], maybe_logprobs=[-0.1, -0.2], stop_reason="length"),
                    reward=0.0,
                    episode_done=True,
                )
            ],
            final_ob=ob,
        )
        t_ok = Trajectory(
            transitions=[
                Transition(
                    ob=ob,
                    ac=TokensWithLogprobs(tokens=[10, 11], maybe_logprobs=[-0.1, -0.2], stop_reason="stop"),
                    reward=1.0,
                    episode_done=True,
                )
            ],
            final_ob=ob,
        )
        tg = TrajectoryGroup(
            trajectories_G=[t_trunc, t_ok, t_ok, t_trunc],
            final_rewards_G=[0.0, 1.0, 1.0, 0.0],
            metrics_G=[{}, {}, {}, {}],
        )
        m = compute_trajectory_metrics([tg], [[]])
        assert m["env/all/frac_truncated"] == pytest.approx(0.5)

    def test_dr_grpo_length_split_repeat_8gram_idle_turn_and_unique_frac(self) -> None:
        # Group 1 (diverse):
        #   ep0: correct (r=1.0), length 10, no repeat
        #   ep1: wrong (r=0.0), length 32, 8-gram repeated 4 times -> repeat_8gram
        repeated_pattern = [10, 11, 12, 13, 14, 15, 16, 17] * 4
        ep0 = _make_traj([list(range(10))], ob_tokens=[1, 2], reward=1.0)
        ep1 = _make_traj([repeated_pattern], ob_tokens=[1, 2], reward=0.0)
        tg1 = TrajectoryGroup(trajectories_G=[ep0, ep1], final_rewards_G=[0.0, 0.0], metrics_G=[{}, {}])

        # Group 2 (collapsed identical responses + idle multi-turn):
        #   both trajectories identical, 3 turns: [7, 8], [7, 8], [9] -> 1 idle pair out of 2 consec pairs
        ep2 = _make_traj([[7, 8], [7, 8], [9]], ob_tokens=[1, 2], reward=0.0)
        ep3 = _make_traj([[7, 8], [7, 8], [9]], ob_tokens=[1, 2], reward=0.0)
        tg2 = TrajectoryGroup(trajectories_G=[ep2, ep3], final_rewards_G=[0.0, 0.0], metrics_G=[{}, {}])

        m = compute_trajectory_metrics([tg1, tg2], [[], []])

        # Correct length = 10; wrong lengths = [32, 5, 5] -> mean = 14
        assert m["env/all/ac_tokens_correct_mean"] == pytest.approx(10.0)
        assert m["env/all/ac_tokens_wrong_mean"] == pytest.approx(14.0)
        assert m["env/all/len_wrong_over_correct"] == pytest.approx(1.4)

        # Length quantiles & reward stats
        assert m["env/all/ac_tokens/min"] == pytest.approx(5.0)
        assert m["env/all/ac_tokens/max"] == pytest.approx(32.0)
        assert m["env/all/reward/min"] == pytest.approx(0.0)
        assert m["env/all/reward/max"] == pytest.approx(1.0)
        assert m["env/all/reward/std"] > 0.0
        assert m["env/all/by_group/reward_std_mean"] == pytest.approx(0.25)

        # Multi-turn health
        assert m["env/all/turns/max"] == pytest.approx(3.0)
        assert m["env/all/repeat_8gram_frac"] == pytest.approx(0.25)  # 1 of 4 episodes
        assert m["env/all/idle_turn_frac"] == pytest.approx(0.50)  # 2 idle of 4 consec pairs
        assert 0.0 < m["env/all/loss_mask_ratio"] < 1.0

        # Group unique response frac: group1=1.0, group2=0.5 -> mean=0.75
        assert m["env/all/by_group/unique_response_frac"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 4. Bug fix: remove_constant_reward_groups_with_builders tag alignment
# ---------------------------------------------------------------------------


class TestRemoveConstantRewardGroupsAlignment:
    def test_builders_filtered_in_lockstep_with_groups(self) -> None:
        g_const = TrajectoryGroup(
            trajectories_G=[_make_traj([[1]], reward=1.0), _make_traj([[2]], reward=1.0)],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        g_mixed_b = TrajectoryGroup(
            trajectories_G=[_make_traj([[1]], reward=1.0), _make_traj([[2]], reward=0.0)],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        g_mixed_c = TrajectoryGroup(
            trajectories_G=[_make_traj([[1]], reward=0.0), _make_traj([[2]], reward=0.2)],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        builders = [_TaggedBuilder(["const_a"]), _TaggedBuilder(["mixed_b"]), _TaggedBuilder(["mixed_c"])]
        filtered_builders, filtered_groups = remove_constant_reward_groups_with_builders(
            builders, [g_const, g_mixed_b, g_mixed_c]
        )
        assert [b.logging_tags() for b in filtered_builders] == [["mixed_b"], ["mixed_c"]]
        assert filtered_groups == [g_mixed_b, g_mixed_c]

        tag_metrics = compute_trajectory_metrics(
            filtered_groups, [b.logging_tags() for b in filtered_builders]
        )
        assert "env/const_a/reward/total" not in tag_metrics
        assert tag_metrics["env/mixed_b/reward/total"] == pytest.approx(0.5)
        assert tag_metrics["env/mixed_c/reward/total"] == pytest.approx(0.1)

    def test_all_constant_returns_first_pair_aligned(self) -> None:
        g0 = TrajectoryGroup(
            trajectories_G=[_make_traj([[1]], reward=1.0)], final_rewards_G=[0.0], metrics_G=[{}]
        )
        g1 = TrajectoryGroup(
            trajectories_G=[_make_traj([[2]], reward=0.0)], final_rewards_G=[0.0], metrics_G=[{}]
        )
        b0, b1 = _TaggedBuilder(["first"]), _TaggedBuilder(["second"])
        fb, fg = remove_constant_reward_groups_with_builders([b0, b1], [g0, g1])
        assert fb == [b0]
        assert fg == [g0]


# ---------------------------------------------------------------------------
# 5. Multi-substep fwd_bwd & optim aggregation, train_step, streaming KL base
# ---------------------------------------------------------------------------


class TestFwdBwdAndOptimAggregation:
    def test_aggregate_fwd_bwd_metrics_sums_loss_and_forwards_scalars(self) -> None:
        r1 = tinker.ForwardBackwardOutput(
            loss_fn_output_type="rl",
            loss_fn_outputs=[{"logprobs": TensorData.from_torch(torch.tensor([-1.0]))}],
            metrics={"loss:sum": 10.0, "z_loss:mean": 2.0, "logit_max_abs:max": 18.5},
        )
        r2 = tinker.ForwardBackwardOutput(
            loss_fn_output_type="rl",
            loss_fn_outputs=[{"logprobs": TensorData.from_torch(torch.tensor([-1.0]))}],
            metrics={"loss:sum": 20.0, "z_loss:mean": 5.0, "logit_max_abs:max": 31.2},
        )
        out = aggregate_fwd_bwd_metrics([r1, r2], action_tokens_per_call=[10, 20])
        assert out["loss/sum"] == pytest.approx(30.0)
        assert out["loss/per_action_token"] == pytest.approx(1.0)
        # Action-token weighted mean: (2.0 * 10 + 5.0 * 20) / 30 = 4.0
        assert out["optim/z_loss"] == pytest.approx(4.0)
        # Max across substeps
        assert out["optim/logit_max_abs"] == pytest.approx(31.2)

    def test_aggregate_fwd_bwd_metrics_falls_back_to_per_datum_loss(self) -> None:
        r = tinker.ForwardBackwardOutput(
            loss_fn_output_type="rl",
            loss_fn_outputs=[
                {"logprobs": TensorData.from_torch(torch.tensor([-1.0])), "loss:sum": 3.5},
                {"logprobs": TensorData.from_torch(torch.tensor([-1.0])), "loss:sum": 6.5},
            ],
            metrics={},
        )
        out = aggregate_fwd_bwd_metrics([r], total_action_tokens=5)
        assert out["loss/sum"] == pytest.approx(10.0)
        assert out["loss/per_action_token"] == pytest.approx(2.0)

    def test_aggregate_optim_metrics_across_substeps_and_namespaces(self) -> None:
        substeps = [
            {
                "grad_norm": 1.0,
                "skipped_nonfinite": 0.0,
                "grad_clipped": 0.0,
                "grad_clip_ratio": 1.0,
                "post_clip_grad_norm": 1.0,
                "param_norm": 40.0,
                "lora/effective_rank_util": 0.5,
                "moe/max_vio": 0.2,
            },
            {
                "grad_norm": float("inf"),
                "skipped_nonfinite": 1.0,
                "param_norm": 40.0,
            },
            {
                "grad_norm": 3.0,
                "skipped_nonfinite": 0.0,
                "grad_clipped": 1.0,
                "grad_clip_ratio": 0.5,
                "post_clip_grad_norm": 1.5,
                "param_norm": 42.0,
                "lora/effective_rank_util": 0.7,
                "moe/max_vio": 0.4,
            },
        ]
        out = aggregate_optim_metrics(substeps)
        assert out["optim/grad_norm"] == pytest.approx(2.0)
        assert out["optim/grad_norm_max"] == pytest.approx(3.0)
        assert out["optim/skipped_nonfinite_steps"] == pytest.approx(1.0)
        assert out["optim/skipped_nonfinite_frac"] == pytest.approx(1.0 / 3.0)
        assert out["optim/grad_clipped_frac"] == pytest.approx(0.5)
        assert out["optim/grad_clip_ratio"] == pytest.approx(0.75)
        assert out["optim/post_clip_grad_norm"] == pytest.approx(1.25)
        assert out["optim/param_norm"] == pytest.approx((40.0 + 40.0 + 42.0) / 3.0)
        assert out["lora/effective_rank_util"] == pytest.approx(0.6)
        assert out["moe/max_vio"] == pytest.approx(0.3)
        # Ensure zero bare unnamespaced keys
        assert all("/" in k for k in out)

    def test_train_step_aggregates_all_substeps_and_extracts_entropies(self) -> None:
        class _ImmediateFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _FakeTrainingClient:
            def __init__(self) -> None:
                self.fwd_calls = 0
                self.opt_calls = 0

            async def forward_backward_async(
                self, batch: list[tinker.Datum], loss_fn: Any, loss_fn_config: Any = None
            ) -> _ImmediateFuture:
                idx = self.fwd_calls
                self.fwd_calls += 1
                outputs = [
                    {
                        "logprobs": TensorData.from_torch(torch.tensor([-0.5, -0.5])),
                        "entropy": TensorData.from_torch(torch.tensor([0.3, 0.9])),
                    }
                    for _ in batch
                ]
                return _ImmediateFuture(
                    tinker.ForwardBackwardOutput(
                        loss_fn_output_type="rl",
                        loss_fn_outputs=outputs,
                        metrics={
                            "loss:sum": 4.0 if idx == 0 else 8.0,
                            "z_loss:mean": 1.0 if idx == 0 else 3.0,
                            "logit_max_abs:max": 25.0 if idx == 0 else 19.0,
                        },
                    )
                )

            async def optim_step_async(self, adam_params: Any) -> _ImmediateFuture:
                idx = self.opt_calls
                self.opt_calls += 1
                return _ImmediateFuture(
                    tinker.OptimStepResponse(
                        metrics={
                            "grad_norm": 4.0 if idx == 0 else 2.0,
                            "skipped_nonfinite": 0.0,
                        }
                    )
                )

        d1 = _make_datum([-0.5, -0.5], [1.0, 1.0], [1.0, 1.0])
        d2 = _make_datum([-0.5, -0.5], [1.0, 1.0], [-1.0, -1.0])
        step_metrics: dict[str, Any] = {}
        entropies_out: list[torch.Tensor] = []

        lps = asyncio.run(
            train_step(
                data_D=[d1, d2],
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                learning_rate=1e-5,
                num_substeps=2,
                loss_fn="importance_sampling",
                metrics=step_metrics,
                training_entropies_out=entropies_out,
            )
        )
        assert len(lps) == 2
        assert len(entropies_out) == 2
        assert step_metrics["loss/sum"] == pytest.approx(12.0)
        assert step_metrics["loss/per_action_token"] == pytest.approx(3.0)
        assert step_metrics["optim/z_loss"] == pytest.approx(2.0)
        assert step_metrics["optim/logit_max_abs"] == pytest.approx(25.0)
        assert step_metrics["optim/grad_norm"] == pytest.approx(3.0)
        assert step_metrics["optim/grad_norm_max"] == pytest.approx(4.0)
        assert step_metrics["optim/skipped_nonfinite_steps"] == pytest.approx(0.0)
        assert "grad_norm" not in step_metrics

    def test_streaming_kl_base_aggregation_weights_minibatches(self) -> None:
        agg = _aggregate_streaming_kl_base_metrics(
            [
                ({"kl_policy_base": 0.1, "kl_policy_base_k2": 0.02, "kl_policy_base_k3": 0.04}, 10),
                ({"kl_policy_base": 0.4, "kl_policy_base_k2": 0.08, "kl_policy_base_k3": 0.16}, 30),
            ]
        )
        assert agg["kl_policy_base"] == pytest.approx((0.1 * 10 + 0.4 * 30) / 40)
        assert agg["kl_policy_base_k2"] == pytest.approx((0.02 * 10 + 0.08 * 30) / 40)
        assert agg["kl_policy_base_k3"] == pytest.approx((0.04 * 10 + 0.16 * 30) / 40)
        assert agg["kl_policy_base_k3_over_k2"] == pytest.approx(2.0, rel=1e-5)


# ---------------------------------------------------------------------------
# 6. Batch, perf, straggler ratio, prompt hash, fingerprint, verifiers_env
# ---------------------------------------------------------------------------


class TestReproBatchPerfAndVerifiersTags:
    def test_batch_token_perf_and_straggler_metrics(self) -> None:
        d1 = _make_datum([-0.5, -0.5, -0.5], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0])
        d2 = _make_datum([-0.5, -0.5], [1.0, 1.0], [-1.0, -1.0])
        bm = compute_batch_token_metrics([d1, d2])
        assert bm["batch/num_datums"] == 2.0
        assert bm["batch/total_tokens"] == 5.0
        assert bm["batch/action_tokens"] == 4.0
        assert bm["batch/active_action_tokens"] == 3.0
        assert bm["batch/action_token_frac"] == pytest.approx(0.8)
        assert bm["batch/active_action_token_frac"] == pytest.approx(0.75)

        combined = {
            **bm,
            "time/total": 2.0,
            "time/train_step": 0.5,
            "time/sampling": 1.0,
            "time/sampling_time_max": 3.0,
            "time/sampling_time_mean": 1.5,
        }
        pm = compute_perf_metrics(combined)
        assert pm["perf/tokens_per_sec"] == pytest.approx(2.5)
        assert pm["perf/action_tokens_per_sec"] == pytest.approx(2.0)
        assert pm["perf/train_tokens_per_sec"] == pytest.approx(10.0)
        assert pm["perf/sample_tokens_per_sec"] == pytest.approx(4.0)
        assert pm["time/sampling_straggler_ratio"] == pytest.approx(2.0)

        w1 = types.SimpleNamespace(
            sampling_client_step=1, metrics={"time/trajectory_group_worker_loop/total": 1.0}
        )
        w2 = types.SimpleNamespace(
            sampling_client_step=2, metrics={"time/trajectory_group_worker_loop/total": 3.0}
        )
        scm = compute_sampling_client_metrics([w1, w2])
        assert scm["time/sampling_straggler_ratio"] == pytest.approx(1.5)

    def test_batch_prompt_hash_deterministic_and_float64_exact(self) -> None:
        g1 = TrajectoryGroup(
            trajectories_G=[_make_traj([[10]], ob_tokens=[1, 2, 3])],
            final_rewards_G=[0.0],
            metrics_G=[{}],
        )
        g2 = TrajectoryGroup(
            trajectories_G=[_make_traj([[20]], ob_tokens=[4, 5, 6])],
            final_rewards_G=[0.0],
            metrics_G=[{}],
        )
        h1 = compute_batch_prompt_hash([g1, g2])
        h2 = compute_batch_prompt_hash([g1, g2])
        h_rev = compute_batch_prompt_hash([g2, g1])
        assert h1 == h2
        assert h1 != h_rev
        assert 0 <= h1 < (1 << 52)
        # Round-trip through IEEE-754 float64 without precision loss
        assert int(float(h1)) == h1

    def test_verifiers_env_tag_by_task_name_default_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_verifiers_env_module(monkeypatch)
        task_a = types.SimpleNamespace(data=types.SimpleNamespace(name="task_alpha"))
        task_b = types.SimpleNamespace(data=types.SimpleNamespace(name="task_beta"))

        class _FakeTaskSet:
            INFINITE = False

            def __iter__(self):
                return iter([task_a, task_b])

        fake_env = types.SimpleNamespace(taskset=_FakeTaskSet())
        mod.set_vf_env(fake_env)

        # Default tag_by_task_name=False -> no per-task tags
        ds_default, _ = asyncio.run(
            mod.VerifiersRLDatasetBuilder(vf_env_id="dummy", groups_per_batch=2)()
        )
        assert [b.logging_tags() for b in ds_default.get_batch(0)] == [[], []]

        # Opt-in tag_by_task_name=True -> per-task tags preserved
        ds_tagged, _ = asyncio.run(
            mod.VerifiersRLDatasetBuilder(
                vf_env_id="dummy", groups_per_batch=2, tag_by_task_name=True
            )()
        )
        assert [b.logging_tags() for b in ds_tagged.get_batch(0)] == [
            ["task_alpha"],
            ["task_beta"],
        ]

    def test_write_run_fingerprint_valid_json(self, tmp_path: Path) -> None:
        fp_path = write_run_fingerprint(
            tmp_path / "run_01",
            extra_metadata={"seed": 42, "deterministic": True, "model_name": "Qwen/Qwen3-4B"},
        )
        assert fp_path.exists()
        data = json.loads(fp_path.read_text(encoding="utf-8"))
        assert data["metadata"]["seed"] == 42
        assert data["metadata"]["deterministic"] is True
        assert data["metadata"]["model_name"] == "Qwen/Qwen3-4B"
        assert "torch" in data["versions"]
        assert "python_version" in data
        assert "git" in data
        assert "cuda" in data
        assert "timestamp_utc" in data
        assert "server" not in data

    def test_write_run_fingerprint_fetches_server_config_and_handles_404(self, tmp_path: Path) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        server_payload = {
            "schema_version": 1,
            "tinker": {"training_mode": "full_ft", "tinker_deterministic": True},
            "topology": {"dp_size": 2, "tp_size": 2, "num_gpus_per_node": 8},
            "hardware": {"device_count": 8, "device_name": "NVIDIA H20"},
            "versions": {"miles": "0.2.0", "sglang": "1.0.1"},
        }
        mode = {"ok": True}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/api/v1/server_config" and mode["ok"]:
                    body = json.dumps(server_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            fp_ok = write_run_fingerprint(
                tmp_path / "run_with_server",
                base_url=f"http://127.0.0.1:{port}",
                extra_metadata={"seed": 42},
            )
            data_ok = json.loads(fp_ok.read_text(encoding="utf-8"))
            assert data_ok["server"]["tinker"]["training_mode"] == "full_ft"
            assert data_ok["server"]["topology"]["tp_size"] == 2
            assert data_ok["server"]["hardware"]["device_name"] == "NVIDIA H20"

            mode["ok"] = False
            fp_404 = write_run_fingerprint(
                tmp_path / "run_old_server",
                base_url=f"http://127.0.0.1:{port}",
                extra_metadata={"seed": 42},
            )
            data_404 = json.loads(fp_404.read_text(encoding="utf-8"))
            assert data_404["server"]["available"] is False
            assert "404" in data_404["server"]["error"]
        finally:
            srv.shutdown()
            srv.server_close()


class TestAdversarialEdgeCasesAndWireIntegration:
    def test_nan_inf_logprobs_and_entropies_never_leak_into_json_metrics(self) -> None:
        d = _make_datum(
            sampling_logprobs=[-1.0, -2.0],
            mask=[1.0, 1.0],
            advantages=[1.0, -1.0],
        )
        t_lp = torch.tensor([float("nan"), -2.0], dtype=torch.float32)
        t_ent = torch.tensor([float("inf"), 0.5], dtype=torch.float32)
        m = compute_kl_sample_train([d], [t_lp], training_entropies_D=[t_ent], loss_fn="ppo")
        assert all(math.isfinite(v) for v in m.values())
        # Must strictly serialize with RFC-8259 JSON (no NaN/Infinity literals)
        payload = json.dumps(m, allow_nan=False)
        assert json.loads(payload) == m

    def test_all_substeps_skipped_nonfinite_and_miles_optim_key_mapping(self) -> None:
        # 4/4 substeps skipped_nonfinite=1.0
        all_skipped = aggregate_optim_metrics([{"skipped_nonfinite": 1.0}] * 4)
        assert all_skipped == {
            "optim/skipped_nonfinite_steps": 4.0,
            "optim/skipped_nonfinite_frac": 1.0,
        }
        json.dumps(all_skipped, allow_nan=False)

        # Full Miles Full-FT + LoRA optim_step keys map cleanly into optim/*
        miles_keys = {
            "grad_norm": 2.5,
            "post_clip_grad_norm": 1.0,
            "grad_clipped": 1.0,
            "grad_clip_ratio": 0.4,
            "param_norm": 50.0,
            "adam_g2v_ratio": 0.9,
            "adam_rms_update": 0.15,
            "adam_eps_dom_frac": 0.02,
            "update_norm": 0.005,
            "update_to_weight_ratio": 1e-4,
            "lora_b_over_a_norm_ratio": 0.35,
            "lora_effective_rank_util": 0.85,
            "lora_stable_rank": 6.8,
        }
        agg = aggregate_optim_metrics([miles_keys])
        expected_keys = {
            "optim/grad_norm",
            "optim/grad_norm_max",
            "optim/post_clip_grad_norm",
            "optim/grad_clipped_frac",
            "optim/grad_clip_ratio",
            "optim/param_norm",
            "optim/adam_g2v_ratio",
            "optim/adam_rms_update",
            "optim/adam_eps_dom_frac",
            "optim/update_norm",
            "optim/update_to_weight_ratio",
            "optim/lora_b_over_a_norm_ratio",
            "optim/lora_effective_rank_util",
            "optim/lora_stable_rank",
        }
        assert set(agg) == expected_keys
        assert all(math.isfinite(v) for v in agg.values())
        json.dumps(agg, allow_nan=False)

    def test_incorporate_kl_penalty_zero_coef_is_monitor_only(self) -> None:
        d = _make_datum([-1.0, -2.0, -0.5], [0.0, 1.0, 1.0], [0.0, 0.75, -0.25])
        adv_before = d.loss_fn_inputs["advantages"].to_torch().clone()

        class _FakeBaseClient:
            async def compute_logprobs_async(self, seq_input: Any) -> list[float]:
                return [0.0, -1.0, -2.5, -0.1]

        res = asyncio.run(
            incorporate_kl_penalty([d], _FakeBaseClient(), kl_penalty_coef=0.0, kl_discount_factor=0.0)
        )
        assert torch.equal(d.loss_fn_inputs["advantages"].to_torch(), adv_before)
        assert "kl_policy_base" in res
        assert res["kl_policy_base_k3"] >= 0.0


# ---------------------------------------------------------------------------
# 7. P0 & P1 metric precision, canonical definitions, and wiring regressions
# ---------------------------------------------------------------------------


class TestP0P1MetricRegressions:
    def test_compute_advantages_float32_uniform_and_centering_precision(self) -> None:
        # Uniform float32-imprecise rewards [-0.1] * 8 must produce exact zeros
        # (previously float32 mean subtraction yielded ~-7.45e-9 != 0).
        tg_uniform = TrajectoryGroup(
            trajectories_G=[_make_traj([[i]]) for i in range(8)],
            final_rewards_G=[-0.1] * 8,
            metrics_G=[{}] * 8,
        )
        # Non-uniform rewards where middle element equals exact mean (0.1)
        tg_centered = TrajectoryGroup(
            trajectories_G=[_make_traj([[i]]) for i in range(3)],
            final_rewards_G=[0.0, 0.1, 0.2],
            metrics_G=[{}, {}, {}],
        )
        # Empty group
        tg_empty = TrajectoryGroup(trajectories_G=[], final_rewards_G=[], metrics_G=[])

        advs = compute_advantages([tg_uniform, tg_centered, tg_empty])
        assert advs[0].dtype == torch.float32
        assert torch.equal(advs[0], torch.zeros(8, dtype=torch.float32))
        assert advs[1].dtype == torch.float32
        assert advs[1][1].item() == 0.0
        assert advs[1][0].item() == pytest.approx(-0.1, abs=1e-7)
        assert advs[1][2].item() == pytest.approx(0.1, abs=1e-7)
        assert advs[2].numel() == 0 and advs[2].dtype == torch.float32

    def test_chi2_seq_uses_sequence_product_distinct_from_gspo_geo_mean(self) -> None:
        # 4 tokens each with delta=+0.5:
        #   sequence product ratio = exp(2.0), chi2_seq = (exp(2.0) - 1)^2
        #   GSPO geometric-mean ratio = exp(0.5), seq_is_geo_max_dev = exp(0.5) - 1
        d = _make_datum(
            sampling_logprobs=[-2.0] * 4,
            mask=[1.0] * 4,
            advantages=[1.0] * 4,
        )
        t_lp = torch.tensor([-1.5] * 4, dtype=torch.float32)
        m = compute_kl_sample_train([d], [t_lp])
        assert m["is/chi2_seq"] == pytest.approx((math.exp(2.0) - 1.0) ** 2, rel=1e-5)
        assert m["optim/seq_is_geo_max_dev"] == pytest.approx(math.exp(0.5) - 1.0, rel=1e-5)

    def test_kl_k3_precision_tiny_and_large_negative_and_laplace_smoothing(self) -> None:
        # Tiny float64 delta (1e-9): expm1(d) - d == 0.5e-18 (no cancellation or negative)
        d_tiny = tinker.Datum(
            model_input=tinker.ModelInput.from_ints([1, 2]),
            loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor([10, 11], dtype=torch.long)),
                "logprobs": TensorData.from_torch(torch.tensor([-1.0, -1.0], dtype=torch.float64)),
                "mask": TensorData.from_torch(torch.tensor([1.0, 1.0], dtype=torch.float32)),
                "advantages": TensorData.from_torch(torch.tensor([1.0, -1.0], dtype=torch.float32)),
            },
        )
        t_tiny = torch.tensor([-1.0 + 1e-9, -1.0 - 1e-9], dtype=torch.float64)
        m_tiny = compute_kl_sample_train([d_tiny], [t_tiny])
        assert m_tiny["mismatch_kl/all/mean"] >= 0.0
        assert m_tiny["mismatch_kl/all/mean"] == pytest.approx(0.5e-18, rel=1e-3)
        assert m_tiny["is/kl_k3_over_k2"] == pytest.approx(1.0, rel=1e-6)

        # Large negative delta (-50): must NOT clamp negative side at -20 (should be ~49.0, not 19.0)
        d_neg = _make_datum(sampling_logprobs=[-1.0], mask=[1.0], advantages=[1.0])
        m_neg = compute_kl_sample_train([d_neg], [torch.tensor([-51.0], dtype=torch.float32)])
        assert m_neg["mismatch_kl/all/mean"] == pytest.approx(49.0, rel=1e-6)

        # incorporate_kl_penalty: exact match -> k3/k2 == 1.0; large d=+50 -> -d=-50 -> k3 == 49.0
        class _ExactClient:
            async def compute_logprobs_async(self, seq_input: Any) -> list[float]:
                return [0.0, -1.0, -2.0]

        d_eq = _make_datum([-1.0, -2.0], [1.0, 1.0], [1.0, -1.0])
        res_eq = asyncio.run(
            incorporate_kl_penalty([d_eq], _ExactClient(), kl_penalty_coef=0.0, kl_discount_factor=0.0)
        )
        assert res_eq["kl_policy_base_k3"] == pytest.approx(0.0, abs=1e-12)
        assert res_eq["kl_policy_base_k3_over_k2"] == pytest.approx(1.0, abs=1e-7)

        class _FarBaseClient:
            async def compute_logprobs_async(self, seq_input: Any) -> list[float]:
                return [0.0, -51.0]

        d_far = _make_datum([-1.0], [1.0], [1.0])
        res_far = asyncio.run(
            incorporate_kl_penalty([d_far], _FarBaseClient(), kl_penalty_coef=0.0, kl_discount_factor=0.0)
        )
        assert res_far["kl_policy_base_k3"] == pytest.approx(49.0, rel=1e-6)

        # Streaming KL base aggregation at exact match -> Laplace limit 1.0
        agg_zero = _aggregate_streaming_kl_base_metrics(
            [({"kl_policy_base": 0.0, "kl_policy_base_k2": 0.0, "kl_policy_base_k3": 0.0}, 10)]
        )
        assert agg_zero["kl_policy_base_k3_over_k2"] == pytest.approx(1.0, abs=1e-7)

    def test_veto_one_sided_lower_vs_pos_extreme_upper_and_zero_ulp_frac(self) -> None:
        # Seq 0: mild (1 bitwise exact, 1 within 1e-7 < 1e-6 but != 0)
        d0 = _make_datum([-1.0, -1.0], [1.0, 1.0], [1.0, 1.0])
        t0 = torch.tensor([-1.0, -1.0 + 1e-7], dtype=torch.float32)
        # Seq 1: lower tail veto (delta = -10 < -log(1e4))
        d1 = _make_datum([-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0])
        t1 = torch.tensor([-11.0, -1.0], dtype=torch.float32)
        # Seq 2: upper tail extreme (delta = +10 > +log(1e4))
        d2 = _make_datum([-11.0, -1.0], [1.0, 1.0], [1.0, 1.0])
        t2 = torch.tensor([-1.0, -1.0], dtype=torch.float32)

        m = compute_kl_sample_train([d0, d1, d2], [t0, t1, t2])
        assert m["is/veto_seq_frac"] == pytest.approx(1.0 / 3.0)
        assert m["is/pos_extreme_seq_frac"] == pytest.approx(1.0 / 3.0)
        # Out of 6 tokens: 3 bitwise identical (d0[0], d1[1], d2[1]), 1 within 1e-7 (d0[1])
        assert m["repro/logprob_zero_ulp_frac"] == pytest.approx(3.0 / 6.0)
        assert m["repro/logprob_exact_match_frac"] == pytest.approx(4.0 / 6.0)

    def test_entropy_cov_excludes_zero_adv_and_ppo_clipped_tokens(self) -> None:
        # Active unclipped tokens: idx 0 (lp=-0.1, A=+2), idx 1 (lp=-3.0, A=-2)
        # Inactive A=0 token: idx 2 (extreme lp=-50.0, must be excluded!)
        # PPO-clipped high token: idx 3 (r=2.0 > 1.2, A=+5.0, lp=-20.0, excluded only for PPO!)
        s_lp = [-0.1, -3.0, -50.0, -20.0 - math.log(2.0)]
        t_lp = [-0.1, -3.0, -50.0, -20.0]
        adv = [2.0, -2.0, 0.0, 5.0]
        d = _make_datum(s_lp, [1.0] * 4, adv)

        # Reference on active unclipped tokens [0, 1]
        lp_01 = torch.tensor([-0.1, -3.0], dtype=torch.float64)
        a_01 = torch.tensor([2.0, -2.0], dtype=torch.float64)
        expected_ppo_cov = ((lp_01 - lp_01.mean()) * (a_01 - a_01.mean())).mean().item()

        # Reference on all active tokens [0, 1, 3] (importance_sampling / cispo)
        lp_013 = torch.tensor([-0.1, -3.0, -20.0], dtype=torch.float64)
        a_013 = torch.tensor([2.0, -2.0, 5.0], dtype=torch.float64)
        expected_is_cov = ((lp_013 - lp_013.mean()) * (a_013 - a_013.mean())).mean().item()

        # Also test loss_fn_config with explicit None values (must fall back to defaults safely)
        m_ppo = compute_kl_sample_train(
            [d],
            [torch.tensor(t_lp, dtype=torch.float32)],
            loss_fn="ppo",
            loss_fn_config={"clip_low_threshold": None, "clip_high_threshold": None},
        )
        assert m_ppo["optim/entropy_cov"] == pytest.approx(expected_ppo_cov, rel=1e-5)

        m_is = compute_kl_sample_train(
            [d], [torch.tensor(t_lp, dtype=torch.float32)], loss_fn="importance_sampling"
        )
        assert m_is["optim/entropy_cov"] == pytest.approx(expected_is_cov, rel=1e-5)

        # CISPO keeps gradient on clipped tokens -> matches all-active tokens
        m_cispo = compute_kl_sample_train(
            [d],
            [torch.tensor(t_lp, dtype=torch.float32)],
            loss_fn="cispo",
            loss_fn_config={"clip_low_threshold": None, "clip_high_threshold": 1.5},
        )
        assert m_cispo["optim/entropy_cov"] == pytest.approx(expected_is_cov, rel=1e-5)

        # All-zero advantages or all-PPO-clipped active tokens -> both emit 0.0
        d_zero = _make_datum([-1.0, -2.0], [1.0, 1.0], [0.0, 0.0])
        m_zero = compute_kl_sample_train([d_zero], [torch.tensor([-1.0, -2.0])], loss_fn="ppo")
        assert m_zero["optim/entropy_cov"] == 0.0
        assert m_zero["optim/entropy_cov_top002_share"] == 0.0

        d_all_clip = _make_datum([-3.0, -3.0], [1.0, 1.0], [1.0, 1.0])
        m_all_clip = compute_kl_sample_train(
            [d_all_clip], [torch.tensor([-1.0, -1.0])], loss_fn="ppo"
        )
        assert m_all_clip["optim/entropy_cov"] == 0.0
        assert m_all_clip["optim/entropy_cov_top002_share"] == 0.0

    def test_canonical_repetition_seq_rep_20_and_repeat_40gram_token_frac(self) -> None:
        # Ep 0: P40 + P40 (80 tokens):
        #   40-gram at i=40 repeats i=0 -> covers tokens [40..79] -> 40/80 = 0.5
        #   20-grams: 61 total, i=40..60 duplicate i=0..20 (21 duplicates) -> 21/61
        p40 = list(range(100, 140))
        ep0 = _make_traj([p40 + p40], reward=0.0)

        # Ep 1: two turns, each < 40 tokens, identical 20-token content across turns:
        #   within-turn has NO repetition (cross-turn must NOT merge), so both == 0.0
        p20 = list(range(200, 220))
        ep1 = _make_traj([p20, p20], reward=1.0)

        # Ep 2: constant run [7] * 80:
        #   20-grams: 61 total, 1 unique -> 60/61
        #   40-grams: first occurrence at i=0, repeats at i=1..40 covering [1..79] -> 79/80
        ep2 = _make_traj([[7] * 80], reward=0.0)

        tg = TrajectoryGroup(
            trajectories_G=[ep0, ep1, ep2],
            final_rewards_G=[0.0, 0.0, 0.0],
            metrics_G=[{}, {}, {}],
        )
        m = compute_trajectory_metrics([tg], [[]])
        assert m["env/all/seq_rep_20"] == pytest.approx(((21.0 / 61.0) + 0.0 + (60.0 / 61.0)) / 3.0)
        assert m["env/all/repeat_40gram_token_frac"] == pytest.approx((0.5 + 0.0 + (79.0 / 80.0)) / 3.0)
        # Legacy key still emitted
        assert "env/all/repeat_8gram_frac" in m

    def test_multiturn_loss_mask_ratio_prefix_dedup_and_parse_error_masking(self) -> None:
        # 3-turn prefix-extending trajectory:
        #   turn 0: ob=[0..99] (100), ac=[1000..1009] (10)
        #   turn 1: ob=ob0+ac0+[200..219] (130, delta=20), ac=[2000..2009] (10)
        #   turn 2: ob=ob1+ac1+[300..319] (160, delta=20), ac=[3000..3009] (10)
        # Unique ob = 100 + 20 + 20 = 140; total ac = 30; total unique = 170.
        ob0 = list(range(100))
        ac0 = list(range(1000, 1010))
        ob1 = ob0 + ac0 + list(range(200, 220))
        ac1 = list(range(2000, 2010))
        ob2 = ob1 + ac1 + list(range(300, 320))
        ac2 = list(range(3000, 3010))

        def _build_mt(mask_turn1: bool) -> Trajectory:
            return Trajectory(
                transitions=[
                    Transition(
                        ob=tinker.ModelInput.from_ints(ob0),
                        ac=TokensWithLogprobs(tokens=ac0, maybe_logprobs=[-0.1] * 10),
                        reward=0.0,
                        episode_done=False,
                    ),
                    Transition(
                        ob=tinker.ModelInput.from_ints(ob1),
                        ac=TokensWithLogprobs(tokens=ac1, maybe_logprobs=[-0.1] * 10),
                        reward=0.0,
                        episode_done=False,
                        metrics={"parse_error_masked": 1.0} if mask_turn1 else {},
                    ),
                    Transition(
                        ob=tinker.ModelInput.from_ints(ob2),
                        ac=TokensWithLogprobs(tokens=ac2, maybe_logprobs=[-0.1] * 10),
                        reward=1.0,
                        episode_done=True,
                    ),
                ],
                final_ob=tinker.ModelInput.empty(),
            )

        tg_unmasked = TrajectoryGroup(
            trajectories_G=[_build_mt(False)], final_rewards_G=[0.0], metrics_G=[{}]
        )
        m_unmasked = compute_trajectory_metrics([tg_unmasked], [[]])
        assert m_unmasked["env/all/total_ac_tokens"] == 30
        assert m_unmasked["env/all/loss_mask_ratio"] == pytest.approx(30.0 / 170.0)

        tg_masked = TrajectoryGroup(
            trajectories_G=[_build_mt(True)], final_rewards_G=[0.0], metrics_G=[{}]
        )
        m_masked = compute_trajectory_metrics([tg_masked], [[]])
        assert m_masked["env/all/total_ac_tokens"] == 30
        assert m_masked["env/all/loss_mask_ratio"] == pytest.approx(20.0 / 170.0)

    def test_explicit_correct_metric_and_empty_group_and_context_overflow(self) -> None:
        # Group 0 (all good via explicit correct=1.0 despite shaped reward 0.3 < 0.5)
        g0 = TrajectoryGroup(
            trajectories_G=[
                _make_traj([[1, 2, 3, 4]], reward=0.3),  # len 4, correct via metrics_G
                _make_traj([[1, 2, 3, 4, 5, 6]], reward=0.3, turn_metrics=[{"correct": 1.0}]),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{"correct": 1.0}, {}],
        )
        # Group 1 (all bad via explicit correct=0.0 despite shaped reward 0.8 >= 0.5)
        g1 = TrajectoryGroup(
            trajectories_G=[
                _make_traj(
                    [[1] * 10],
                    reward=0.8,
                    turn_metrics=[{"context_overflow": 1.0, "stop/context_overflow": 1.0}],
                    stop_reason=StopReason.CONTEXT_OVERFLOW,
                ),
                _make_traj([[1] * 20], reward=0.8),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{"correct": 0.0}, {"correct": 0.0}],
        )
        # Group 2 (empty group — must not count as all_bad or dilute denominator)
        g_empty = TrajectoryGroup(trajectories_G=[], final_rewards_G=[], metrics_G=[])

        m = compute_trajectory_metrics([g0, g1, g_empty], [[], [], []])
        assert m["env/all/by_group/frac_all_good"] == pytest.approx(0.5)
        assert m["env/all/by_group/frac_all_bad"] == pytest.approx(0.5)
        assert m["env/all/by_group/frac_mixed"] == pytest.approx(0.0)
        assert m["env/all/ac_tokens_correct_mean"] == pytest.approx(5.0)
        assert m["env/all/ac_tokens_wrong_mean"] == pytest.approx(15.0)
        assert m["env/all/len_wrong_over_correct"] == pytest.approx(3.0)
        # 1 of 4 episodes had context_overflow
        assert m["env/all/context_overflow"] == pytest.approx(0.25)
        assert m["env/all/frac_truncated"] == pytest.approx(0.25)

    def test_no_fake_frac_truncated_when_stop_reason_absent(self) -> None:
        tg = TrajectoryGroup(
            trajectories_G=[_make_traj([[1, 2, 3]], reward=1.0)],
            final_rewards_G=[0.0],
            metrics_G=[{}],
        )
        assert tg.trajectories_G[0].transitions[0].ac.stop_reason is None
        m = compute_trajectory_metrics([tg], [[]])
        assert "env/all/frac_truncated" not in m

    def test_verifiers_env_truncation_propagation(self) -> None:
        vf = pytest.importorskip("verifiers.v1")
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        def _make_ep(
            finish_reason: str | None = None,
            stop_condition: str | None = None,
            include_call: bool = True,
        ) -> Any:
            nodes = [
                vf.MessageNode(
                    parent=None,
                    message=vf.UserMessage(content="q"),
                    sampled=False,
                    token_ids=[1, 2],
                    mask=[False, False],
                ),
                vf.MessageNode(
                    parent=0,
                    message=vf.AssistantMessage(content="a"),
                    sampled=True,
                    token_ids=[3, 4, 5],
                    mask=[False, True, True],
                    logprobs=[-0.1, -0.2],
                ),
            ]
            calls = [vf.ModelCall(node=1, finish_reason=finish_reason)] if include_call else []
            trace = vf.Trace(
                task=vf.TraceTask(type="Task", data=vf.TaskData.model_validate({"idx": 0})),
                agent=vf.AgentInfo(config=vf.AgentConfig.model_validate({})),
                nodes=nodes,
                calls=calls,
                stop_condition=stop_condition,
                is_completed=True,
                ok=True,
            )
            return vf.Episode(task=trace.task, traces=[trace], ok=True)

        # 1. Mixed length-truncated + normal-stop episodes -> accurate frac_truncated = 0.5
        tg_known = convert_episodes_to_trajectory_group(
            [_make_ep(finish_reason="length"), _make_ep(finish_reason="stop")]
        )
        assert tg_known.trajectories_G[0].transitions[0].ac.stop_reason == "length"
        assert tg_known.trajectories_G[0].stop_reason == "length"
        assert tg_known.trajectories_G[1].transitions[0].ac.stop_reason == "stop"
        m_known = compute_trajectory_metrics([tg_known], [[]])
        assert m_known["env/all/frac_truncated"] == pytest.approx(0.5)

        # 2. Unknown stop/finish signal -> stop_reason=None, NO fake 0.0 emitted
        tg_unknown = convert_episodes_to_trajectory_group(
            [_make_ep(include_call=False, stop_condition=None)]
        )
        assert tg_unknown.trajectories_G[0].transitions[0].ac.stop_reason is None
        assert tg_unknown.trajectories_G[0].stop_reason is None
        m_unknown = compute_trajectory_metrics([tg_unknown], [[]])
        assert "env/all/frac_truncated" not in m_unknown

        # 3. Context overflow stop_condition -> context_overflow & frac_truncated = 1.0
        tg_overflow = convert_episodes_to_trajectory_group(
            [_make_ep(include_call=False, stop_condition="prompt_too_long")]
        )
        assert tg_overflow.trajectories_G[0].stop_reason == "context_overflow"
        m_overflow = compute_trajectory_metrics([tg_overflow], [[]])
        assert m_overflow["env/all/frac_truncated"] == pytest.approx(1.0)

    def test_z_loss_total_token_weighting_and_perf_metrics_eval_exclusion(self) -> None:
        r1 = tinker.ForwardBackwardOutput(
            loss_fn_output_type="rl",
            loss_fn_outputs=[],
            metrics={"loss:sum": 10.0, "z_loss:mean": 1.0, "mis_seq_masked_frac:mean": 0.2},
        )
        r2 = tinker.ForwardBackwardOutput(
            loss_fn_output_type="rl",
            loss_fn_outputs=[],
            metrics={"loss:sum": 30.0, "z_loss:mean": 5.0, "mis_seq_masked_frac:mean": 0.6},
        )
        # Action tokens: [10, 30] -> action-weighted mean of mis_seq_masked_frac = (0.2*10+0.6*30)/40 = 0.5
        # Total tokens:  [100, 100] -> total-token-weighted mean of z_loss = (1*100+5*100)/200 = 3.0
        out = aggregate_fwd_bwd_metrics(
            [r1, r2],
            action_tokens_per_call=[10, 30],
            total_tokens_per_call=[100, 100],
        )
        assert out["optim/z_loss"] == pytest.approx(3.0)
        assert out["optim/mis_seq_masked_frac"] == pytest.approx(0.5)
        assert out["loss/per_action_token"] == pytest.approx(1.0)

        # Fallback without total_tokens_per_call still weights z_loss by action_tokens_per_call
        out_fb = aggregate_fwd_bwd_metrics([r1, r2], action_tokens_per_call=[10, 30])
        assert out_fb["optim/z_loss"] == pytest.approx(4.0)

        # compute_perf_metrics excludes time/run_evals and uses pre-filter sampling_action_tokens
        pm = compute_perf_metrics(
            {
                "batch/total_tokens": 200.0,
                "batch/action_tokens": 50.0,
                "time/total": 12.0,
                "time/run_evals": 10.0,
                "time/sampling": 2.0,
            },
            sampling_action_tokens=160,
        )
        assert pm["perf/tokens_per_sec"] == pytest.approx(100.0)
        assert pm["perf/action_tokens_per_sec"] == pytest.approx(25.0)
        assert pm["perf/sample_tokens_per_sec"] == pytest.approx(80.0)

    def test_train_step_passes_total_tokens_per_call_for_z_loss(self) -> None:
        class _ImmediateFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _FakeTrainingClient:
            def __init__(self) -> None:
                self.calls = 0

            async def forward_backward_async(
                self, batch: list[tinker.Datum], loss_fn: Any, loss_fn_config: Any = None
            ) -> _ImmediateFuture:
                idx = self.calls
                self.calls += 1
                outputs = [
                    {"logprobs": TensorData.from_torch(torch.zeros(d.model_input.length))}
                    for d in batch
                ]
                return _ImmediateFuture(
                    tinker.ForwardBackwardOutput(
                        loss_fn_output_type="rl",
                        loss_fn_outputs=outputs,
                        metrics={"loss:sum": 2.0, "z_loss:mean": 1.0 if idx == 0 else 5.0},
                    )
                )

            async def optim_step_async(self, adam_params: Any) -> _ImmediateFuture:
                return _ImmediateFuture(tinker.OptimStepResponse(metrics={"grad_norm": 1.0}))

        # Datum 1: 10 total tokens, 1 action token; Datum 2: 10 total tokens, 9 action tokens
        d1 = _make_datum([-0.5] * 10, [0.0] * 9 + [1.0], [0.0] * 9 + [1.0])
        d2 = _make_datum([-0.5] * 10, [0.0] + [1.0] * 9, [0.0] + [-1.0] * 9)
        m: dict[str, Any] = {}
        asyncio.run(
            train_step(
                data_D=[d1, d2],
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                learning_rate=1e-5,
                num_substeps=2,
                loss_fn="importance_sampling",
                metrics=m,
            )
        )
        # Equal total tokens (10 vs 10) -> z_loss == 3.0 (action-weighted would have been 4.6)
        assert m["optim/z_loss"] == pytest.approx(3.0)

    def test_distillation_wires_training_entropies(self) -> None:
        from tinker_cookbook.distillation import train_on_policy as dop

        class _ImmediateFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _FakeTrainingClient:
            async def forward_backward_async(
                self, batch: list[tinker.Datum], loss_fn: Any, loss_fn_config: Any = None
            ) -> _ImmediateFuture:
                outputs = [
                    {
                        "logprobs": TensorData.from_torch(torch.tensor([-0.5, -0.5])),
                        "entropy": TensorData.from_torch(torch.tensor([0.2, 0.8])),
                    }
                    for _ in batch
                ]
                return _ImmediateFuture(
                    tinker.ForwardBackwardOutput(
                        loss_fn_output_type="rl",
                        loss_fn_outputs=outputs,
                        metrics={"loss:sum": 1.0},
                    )
                )

            async def optim_step_async(self, adam_params: Any) -> _ImmediateFuture:
                return _ImmediateFuture(tinker.OptimStepResponse(metrics={"grad_norm": 1.0}))

            async def save_weights_and_get_sampling_client_async(self) -> Any:
                return object()

        class _FakeCheckpointMgr:
            def should_save_periodic(self, step: int) -> bool:
                return False

        class _FakeTokenizer:
            def decode(self, tokens: list[int]) -> str:
                return "x"

        tg = TrajectoryGroup(
            trajectories_G=[
                _make_traj([[10, 11]], ob_tokens=[1], reward=1.0),
                _make_traj([[12, 13]], ob_tokens=[1], reward=0.0),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        cfg = dop.Config(
            learning_rate=1e-5,
            dataset_configs=[],
            model_name="dummy",
            recipe_name="test",
            max_tokens=16,
            kl_penalty_coef=0.0,
            log_path="/tmp/test_dop",
        )
        _, metrics = asyncio.run(
            dop.do_train_step_and_get_sampling_client(
                config=cfg,
                i_batch=0,
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                checkpoint_mgr=_FakeCheckpointMgr(),  # type: ignore[arg-type]
                service_client=None,  # type: ignore[arg-type]
                tokenizer=_FakeTokenizer(),  # type: ignore[arg-type]
                env_group_builders_P=[_TaggedBuilder([])],
                trajectory_groups_P=[tg],
                dataset_indices_P=[0],
                teacher_clients=[],
            )
        )
        assert metrics["entropy/all/mean"] == pytest.approx(0.5)
        assert metrics["optim/entropy"] == pytest.approx(0.5)

    def test_sync_training_preserves_prefilter_repro_and_sampling_tokens(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from tinker_cookbook.rl import train as rl_train

        # Group 0: collapsed identical responses + constant reward (will be filtered out!)
        g_const = TrajectoryGroup(
            trajectories_G=[
                _make_traj([[10, 11, 12, 13]], ob_tokens=[1, 2], reward=0.0),
                _make_traj([[10, 11, 12, 13]], ob_tokens=[1, 2], reward=0.0),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        # Group 1: diverse responses + mixed reward (kept for training)
        g_mixed = TrajectoryGroup(
            trajectories_G=[
                _make_traj([[20, 21]], ob_tokens=[3, 4], reward=1.0),
                _make_traj([[30, 31]], ob_tokens=[3, 4], reward=0.0),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        expected_hash = compute_batch_prompt_hash([g_const, g_mixed])
        expected_unique = compute_group_unique_response_frac([g_const, g_mixed])
        assert expected_unique == pytest.approx(0.75)
        # Pre-filter action tokens: g_const has 8, g_mixed has 4 -> 12 total
        assert expected_hash != compute_batch_prompt_hash([g_mixed])

        builders = [_TaggedBuilder(["g0"]), _TaggedBuilder(["g1"])]
        rollout_map = {builders[0]: g_const, builders[1]: g_mixed}

        async def _fake_rollout(sampling_client: Any, builder: Any, **kwargs: Any) -> TrajectoryGroup:
            return rollout_map[builder]

        monkeypatch.setattr(rl_train, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
        monkeypatch.setattr(rl_train, "print_group", lambda *a, **kw: None)

        class _ImmediateFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _FakeTrainingClient:
            async def forward_backward_async(
                self, batch: list[tinker.Datum], loss_fn: Any, loss_fn_config: Any = None
            ) -> _ImmediateFuture:
                outputs = [
                    {"logprobs": TensorData.from_torch(torch.full((d.model_input.length,), -0.5))}
                    for d in batch
                ]
                return _ImmediateFuture(
                    tinker.ForwardBackwardOutput(
                        loss_fn_output_type="rl", loss_fn_outputs=outputs, metrics={"loss:sum": 1.0}
                    )
                )

            async def optim_step_async(self, adam_params: Any) -> _ImmediateFuture:
                return _ImmediateFuture(tinker.OptimStepResponse(metrics={"grad_norm": 1.0}))

            async def save_weights_and_get_sampling_client_async(self) -> Any:
                return object()

        class _FakeCheckpointMgr:
            def should_save_periodic(self, step: int) -> bool:
                return False

            async def maybe_save_rolling_async(self, **kwargs: Any) -> None:
                return None

        class _FakeDataset:
            def get_batch(self, idx: int) -> list[EnvGroupBuilder]:
                return builders

            def on_batch_complete(self, *args: Any) -> None:
                return None

        logged: list[dict[str, Any]] = []

        class _FakeLogger:
            store = None

            def log_metrics(self, m: dict[str, Any], step: int) -> None:
                logged.append(dict(m))

        cfg = rl_train.Config(
            learning_rate=1e-5,
            dataset_builder=None,  # type: ignore[arg-type]
            model_name="dummy",
            recipe_name="test",
            max_tokens=16,
            log_path=str(tmp_path / "sync_run"),
            eval_every=0,
            num_groups_to_log=0,
            rollout_json_export=False,
            remove_constant_reward_groups=True,
        )
        asyncio.run(
            rl_train.do_sync_training(
                start_batch=0,
                end_batch=1,
                num_batches=1,
                config=cfg,
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=_FakeDataset(),  # type: ignore[arg-type]
                ml_logger=_FakeLogger(),  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                checkpoint_mgr=_FakeCheckpointMgr(),  # type: ignore[arg-type]
            )
        )
        assert len(logged) == 1
        row = logged[0]
        assert row["repro/batch_prompt_hash"] == expected_hash
        assert row["repro/group_unique_response_frac"] == pytest.approx(0.75)
        # Post-filter batch/action_tokens is 4 (only g_mixed), while sampling generated 12 tokens
        assert row["batch/action_tokens"] == pytest.approx(4.0)
        assert row["perf/sample_tokens_per_sec"] == pytest.approx(12.0 / row["time/sampling"], rel=1e-4)
