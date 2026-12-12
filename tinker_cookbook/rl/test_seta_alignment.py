"""Unit tests for SETA paper alignment controls (C1/C2/C3).

Covers:
1. ``drop_failed_trajectories``: excludes ``rollout_failed > 0`` trajectories from
   group reward centering, uniform-group filtering, and datum assembly.
2. ``turn_discount``: applies geometric backward decay ``gamma ** (T - 1 - i)``
   across multi-turn trajectories while keeping final turn at weight 1.0.
3. ``adv_norm``: ``"none"``, ``"group"``, and ``"batch"`` (token-weighted
   standardization across active tokens, eliminating negative-token length bias
   and preserving zero gradient on uniform batches).
4. ``normalize_loss_by_active_tokens``: scales advantages sent to
   ``forward_backward_async`` by ``1 / active_tokens`` per substep without
   mutating ``data_D`` diagnostics.
5. ``lr_warmup_steps``: linear warmup ramp via ``effective_learning_rate``.
6. Default flag values preserve 100% backwards-compatible legacy behavior.
"""

from __future__ import annotations

import asyncio
import math
import types
from typing import Any

import chz
import pytest
import tinker
import torch
from tinker import TensorData

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.recipes.verifiers_rl.trace_annotations import _group_advantages
from tinker_cookbook.rl.advantages import (
    AdvantageConfig,
    build_training_datums,
    compute_causal_returns_to_go,
    compute_group_turn_advantages,
    compute_scalar_advantages_for_display,
    normalize_datums_with_config,
    resolve_advantage_config,
)
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
    compute_raw_rollout_metrics,
    filter_non_constant_reward_groups_with_builders,
    has_nonzero_advantage,
    normalize_datum_advantages,
    remove_constant_reward_groups,
    remove_constant_reward_groups_with_builders,
    scale_datum_advantages,
    trajectory_to_data,
    trajectory_to_datums_with_turn_advantages,
)
from tinker_cookbook.rl.dynamic_sampling import DynamicSamplingConfig, DynamicSamplingPool
from tinker_cookbook.rl.metrics import aggregate_fwd_bwd_metrics
from tinker_cookbook.rl.train import (
    AsyncConfig,
    Config,
    StreamMinibatchConfig,
    WrappedTrajectoryGroup,
    do_async_training,
    do_sync_training,
    do_train_step_and_get_sampling_client,
    do_train_step_streaming_and_get_sampling_client,
    effective_learning_rate,
    train_step,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    RLDatasetBuilder,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.exceptions import ConfigurationError


def _make_prefix_traj(
    action_turns: list[list[int]],
    *,
    prompt: list[int] | None = None,
    obs_between: list[int] | None = None,
) -> Trajectory:
    """Build a multi-turn trajectory with strictly growing prefix observations."""
    seq = list(prompt or [100, 101])
    between = list(obs_between or [200])
    transitions: list[Transition] = []
    for idx, ac_toks in enumerate(action_turns):
        if idx > 0:
            seq = seq + between
        transitions.append(
            Transition(
                ob=tinker.ModelInput.from_ints(list(seq)),
                ac=TokensWithLogprobs(
                    tokens=list(ac_toks), maybe_logprobs=[-0.5] * len(ac_toks)
                ),
                reward=0.0,
                episode_done=(idx == len(action_turns) - 1),
            )
        )
        seq = seq + list(ac_toks)
    return Trajectory(transitions=transitions, final_ob=tinker.ModelInput.from_ints(seq))


def _make_failed_traj() -> Trajectory:
    return Trajectory(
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


class _DummyBuilder(EnvGroupBuilder):
    def __init__(self, tag: str):
        self.tag = tag

    async def make_envs(self):  # type: ignore[override]
        return []

    def logging_tags(self) -> list[str]:
        return [self.tag]


class TestDropFailedTrajectories:
    def test_excludes_failed_from_centering_and_assembly(self) -> None:
        # 2 valid trajectories (rewards 1.0, 0.0) + 2 failed trajectories (reward 0.0)
        # Legacy centering sees mean=0.25 -> adv=[+0.75, -0.25, -0.25, -0.25].
        # With drop_failed_trajectories=True, mean=0.5 -> adv=[+0.5, -0.5, 0.0, 0.0],
        # and only the 2 valid trajectories emit datums.
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10, 11]]),
                _make_prefix_traj([[20, 21]]),
                _make_failed_traj(),
                _make_failed_traj(),
            ],
            final_rewards_G=[1.0, 0.0, 0.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}, {"rollout_failed": 1.0}],
        )

        legacy_adv = compute_advantages([tg])[0]
        assert torch.allclose(legacy_adv, torch.tensor([0.75, -0.25, -0.25, -0.25]))

        clean_cfg = AdvantageConfig(
            baseline="group_mean", std_norm="none", drop_failed_trajectories=True
        )
        clean_adv = compute_scalar_advantages_for_display(tg, clean_cfg)
        assert clean_adv == pytest.approx([0.5, -0.5, 0.0, 0.0])

        data_D, meta_D = build_training_datums([tg], clean_cfg)
        assert len(data_D) == 2
        assert [m["traj_idx"] for m in meta_D] == [0, 1]

        # Trace annotation helper matches
        ann_adv = _group_advantages(
            tg.get_total_rewards(), tg.metrics_G, drop_failed_trajectories=True
        )
        assert ann_adv == pytest.approx([0.5, -0.5, 0.0, 0.0])

    def test_filters_group_uniform_among_valid_trajectories(self) -> None:
        # Group A: 2 valid trajectories BOTH with reward=1.0, plus 1 failed (reward=0.0).
        # Legacy sees [1, 1, 0] -> NOT uniform!
        # With drop_failed_trajectories=True, valid rewards are [1, 1] -> uniform -> filtered!
        group_a = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10]]),
                _make_prefix_traj([[11]]),
                _make_failed_traj(),
            ],
            final_rewards_G=[1.0, 1.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        # Group B: genuinely mixed valid trajectories [1.0, 0.0] + 1 failed
        group_b = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[20]]),
                _make_prefix_traj([[21]]),
                _make_failed_traj(),
            ],
            final_rewards_G=[1.0, 0.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        # Group C: only 1 valid trajectory -> cannot form contrast -> filtered!
        group_c = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[30]]), _make_failed_traj()],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {"rollout_failed": 1.0}],
        )

        # Legacy keeps A, B, C (since each has 1.0 and 0.0 in raw rewards)
        assert len(remove_constant_reward_groups([group_a, group_b, group_c])) == 3

        builders = [_DummyBuilder("a"), _DummyBuilder("b"), _DummyBuilder("c")]
        kept_b, kept_g = remove_constant_reward_groups_with_builders(
            builders, [group_a, group_b, group_c], drop_failed_trajectories=True
        )
        assert [b.tag for b in kept_b] == ["b"]
        assert kept_g == [group_b]

        # Single valid trajectory group under group baseline gets all-zero display advs
        # AND is completely omitted from assembled datums (never leaks 0.0 placeholder!).
        clean_cfg = AdvantageConfig(
            baseline="group_mean", std_norm="none", drop_failed_trajectories=True
        )
        adv_c = compute_scalar_advantages_for_display(group_c, clean_cfg)
        assert adv_c == pytest.approx([0.0, 0.0])
        data_c, _ = build_training_datums([group_c], clean_cfg)
        assert data_c == []

        # Under batch_token_mean baseline, a single valid winning trajectory keeps its
        # raw return (1.0) rather than being zeroed or flipped negative!
        seta_cfg = AdvantageConfig(
            baseline="batch_token_mean", std_norm="batch", drop_failed_trajectories=True
        )
        adv_c_seta = compute_scalar_advantages_for_display(group_c, seta_cfg)
        assert adv_c_seta == pytest.approx([1.0, 0.0])
        # When combined with a mixed group in a batch, the single valid winning trajectory
        # gets strictly POSITIVE standardized advantage (never inverted negative!).
        data_mix, meta_mix = build_training_datums([group_b, group_c], seta_cfg)
        assert len(data_mix) == 3  # 2 from group_b + 1 valid from group_c
        g_c_datum = [d for d, m in zip(data_mix, meta_mix) if m["group_idx"] == 1][0]
        g_c_mask = g_c_datum.loss_fn_inputs["mask"].to_torch() > 0
        assert torch.all(g_c_datum.loss_fn_inputs["advantages"].to_torch()[g_c_mask] > 0.0)


class TestTurnDiscount:
    def test_geometric_backward_discount(self) -> None:
        # 3 turns: action tokens at turn 0 (2 toks), turn 1 (1 tok), turn 2 (3 toks)
        traj = _make_prefix_traj([[10, 11], [20], [30, 31, 32]])
        returns = compute_causal_returns_to_go(traj, final_reward=2.0, turn_discount=0.9)
        datums = trajectory_to_datums_with_turn_advantages(traj, returns)
        assert len(datums) == 1
        d = datums[0]
        mask = d.loss_fn_inputs["mask"].to_torch() > 0
        adv = d.loss_fn_inputs["advantages"].to_torch()
        active_adv = adv[mask].tolist()
        expected = [
            2.0 * (0.9**2),
            2.0 * (0.9**2),
            2.0 * (0.9**1),
            2.0 * 1.0,
            2.0 * 1.0,
            2.0 * 1.0,
        ]
        assert active_adv == pytest.approx(expected, rel=1e-6)
        # Masked (observation) tokens stay 0.0
        assert torch.all(adv[~mask] == 0.0)

    def test_default_turn_discount_is_one(self) -> None:
        traj = _make_prefix_traj([[10, 11], [20]])
        d_default = trajectory_to_data(traj, traj_advantage=1.5)[0]
        returns = compute_causal_returns_to_go(traj, final_reward=1.5, turn_discount=1.0)
        d_one = trajectory_to_datums_with_turn_advantages(traj, returns)[0]
        assert torch.equal(
            d_default.loss_fn_inputs["advantages"].to_torch(),
            d_one.loss_fn_inputs["advantages"].to_torch(),
        )

    def test_causal_return_to_go_on_dense_per_turn_rewards(self) -> None:
        # Dense rewards: r_0 = +1.0, r_1 = 0.0, r_2 = +2.0, terminal final_reward = +10.0, gamma = 0.5
        # Causal returns-to-go:
        #   G_2 = 2.0 + 10.0 = 12.0
        #   G_1 = 0.0 + 0.5 * 12.0 = 6.0
        #   G_0 = 1.0 + 0.5 * 6.0  = 4.0
        # Crucially: turn 1 and turn 2 must receive ZERO credit for turn 0's +1.0 reward!
        traj = _make_prefix_traj([[10], [20], [30]])
        traj.transitions[0].reward = 1.0
        traj.transitions[1].reward = 0.0
        traj.transitions[2].reward = 2.0
        returns = compute_causal_returns_to_go(traj, final_reward=10.0, turn_discount=0.5)
        assert returns == pytest.approx([4.0, 6.0, 12.0], rel=1e-6)

        # Verify pure causality when only turn 0 has a reward and final_reward == 0:
        traj_early = _make_prefix_traj([[10], [20], [30]])
        traj_early.transitions[0].reward = 5.0
        returns_early = compute_causal_returns_to_go(traj_early, final_reward=0.0, turn_discount=0.9)
        assert returns_early == pytest.approx([5.0, 0.0, 0.0], abs=1e-9)

        # Verify causal_returns=True works even with turn_discount=1.0 while default
        # (turn_discount=1.0, causal_returns=False) preserves legacy episode-level GRPO.
        tg_dense = TrajectoryGroup(
            trajectories_G=[traj_early, _make_prefix_traj([[40], [50], [60]])],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        causal_datums, _ = build_training_datums(
            [tg_dense], AdvantageConfig(baseline="none", std_norm="none", causal_returns=True)
        )
        m0 = causal_datums[0].loss_fn_inputs["mask"].to_torch() > 0
        assert causal_datums[0].loss_fn_inputs["advantages"].to_torch()[m0].tolist() == pytest.approx(
            [5.0, 0.0, 0.0], abs=1e-6
        )
        legacy_datums, _ = build_training_datums(
            [tg_dense], AdvantageConfig(baseline="group_mean", std_norm="none")
        )
        m0_leg = legacy_datums[0].loss_fn_inputs["mask"].to_torch() > 0
        assert legacy_datums[0].loss_fn_inputs["advantages"].to_torch()[m0_leg].tolist() == pytest.approx(
            [2.5, 2.5, 2.5], abs=1e-6
        )


class TestBatchAdvantageNormalization:
    def test_eliminates_length_asymmetry_bias(self) -> None:
        # Correct trajectory is short (2 tokens, R=1.0),
        # Wrong trajectory is 4x longer (8 tokens, R=0.0).
        # Batch normalization restores exact token-weighted mean=0.0, std=1.0.
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10, 11]]),
                _make_prefix_traj([[20, 21, 22, 23, 24, 25, 26, 27]]),
            ],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )
        cfg = resolve_advantage_config(adv_norm="batch")
        norm_D, _ = build_training_datums([tg], cfg)

        all_active = torch.cat(
            [
                d.loss_fn_inputs["advantages"].to_torch()[
                    d.loss_fn_inputs["mask"].to_torch() > 0
                ]
                for d in norm_D
            ]
        )
        assert all_active.mean().item() == pytest.approx(0.0, abs=1e-6)
        assert all_active.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-5)
        # Masked observation tokens remain strictly 0.0
        for d in norm_D:
            m = d.loss_fn_inputs["mask"].to_torch() > 0
            assert torch.all(d.loss_fn_inputs["advantages"].to_torch()[~m] == 0.0)

    def test_uniform_batch_and_non_dyadic_float64_preserve_zero_gradient(self) -> None:
        # Non-dyadic constant reward 0.3 repeated 10x would suffer float64 rounding
        # noise (~5.55e-17) divided by eps=1e-8 -> ~5.55e-9 without _DEGENERATE_STD_EPS guard!
        for const_reward in (1.0, 0.3):
            tg = TrajectoryGroup(
                trajectories_G=[_make_prefix_traj([[10 + i, 11 + i]]) for i in range(10)],
                final_rewards_G=[const_reward] * 10,
                metrics_G=[{} for _ in range(10)],
            )
            for cfg in (
                AdvantageConfig(baseline="batch_token_mean", std_norm="batch"),
                AdvantageConfig(baseline="group_mean", std_norm="group"),
                AdvantageConfig(baseline="group_mean", std_norm="batch"),
            ):
                norm_D, _ = build_training_datums([tg], cfg)
                for d in norm_D:
                    assert torch.all(d.loss_fn_inputs["advantages"].to_torch() == 0.0)
                assert not has_nonzero_advantage(norm_D)

        # Also test legacy normalize_datum_advantages helper directly on non-dyadic 0.3
        raw_datums = [trajectory_to_data(_make_prefix_traj([[10 + i]]), 0.3)[0] for i in range(10)]
        norm_legacy = normalize_datum_advantages(raw_datums, mode="batch")
        for d in norm_legacy:
            assert torch.all(d.loss_fn_inputs["advantages"].to_torch() == 0.0)

    def test_seta_turn_discount_never_flips_failed_trajectories_positive(self) -> None:
        # P0-1 regression: short winning trajectories (5 turns, R=1) vs long failing
        # trajectories (25 turns, R=0) with turn_discount=0.9 and adv_norm="batch".
        # Official SETA skips per-group centering and discounts raw non-negative rewards
        # BEFORE batch standardization so 100% of failed trajectory tokens stay strictly < 0.
        cfg = resolve_advantage_config(
            adv_norm="batch",
            turn_discount=0.9,
            drop_failed_trajectories=True,
        )
        assert cfg.baseline == "batch_token_mean"
        assert cfg.std_norm == "batch"

        for n_pass, n_fail in [(8, 8), (2, 14)]:
            trajs = [
                _make_prefix_traj([[10 + t, 11 + t] for t in range(5)])
                for _ in range(n_pass)
            ] + [
                _make_prefix_traj([[20 + t, 21 + t] for t in range(25)])
                for _ in range(n_fail)
            ]
            rewards = [1.0] * n_pass + [0.0] * n_fail
            tg = TrajectoryGroup(
                trajectories_G=trajs,
                final_rewards_G=rewards,
                metrics_G=[{} for _ in rewards],
            )
            norm_D, meta_D = build_training_datums([tg], cfg)

            all_active = []
            for d, m in zip(norm_D, meta_D):
                mask = d.loss_fn_inputs["mask"].to_torch() > 0
                adv = d.loss_fn_inputs["advantages"].to_torch()[mask]
                all_active.append(adv)
                if m["traj_idx"] >= n_pass:
                    # Failed trajectory: EVERY turn must be strictly negative (no sign-flip!)
                    assert torch.all(adv < 0.0), f"Failed traj flipped positive: {adv.min()}/{adv.max()}"
                    # All turns of a 0-reward trajectory share the exact same negative floor
                    assert torch.allclose(adv, adv[0].expand_as(adv), atol=1e-6)
                else:
                    # Winning trajectory: later turns have strictly higher advantage than earlier turns
                    per_turn = adv.view(5, 2)[:, 0]
                    assert torch.all(per_turn[1:] > per_turn[:-1])
                    assert per_turn[-1].item() > 0.0

            flat = torch.cat(all_active)
            assert flat.mean().item() == pytest.approx(0.0, abs=1e-5)
            assert flat.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)

    def test_orthogonal_rl_algorithms_grpo_dapo_rloo(self) -> None:
        # 1) GRPO: group_mean + group std
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10]]),
                _make_prefix_traj([[11]]),
                _make_failed_traj(),
            ],
            final_rewards_G=[1.0, 0.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        grpo_cfg = resolve_advantage_config(adv_norm="group", drop_failed_trajectories=True)
        adv_g = compute_scalar_advantages_for_display(tg, grpo_cfg)
        assert adv_g[0] == pytest.approx(1.0, abs=1e-5)
        assert adv_g[1] == pytest.approx(-1.0, abs=1e-5)
        assert adv_g[2] == 0.0

        # 2) DAPO / REINFORCE++-baseline: group_mean + batch std (scale-only! preserves signs!)
        # Even with huge length asymmetry (short winner 2 toks, long loser 8 toks) AND
        # negative rewards {-1, +1}, group_mean + batch std NEVER shifts the zero crossing!
        tg_dapo = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10, 11]]),
                _make_prefix_traj([[20, 21, 22, 23, 24, 25, 26, 27]]),
            ],
            final_rewards_G=[1.0, -1.0],
            metrics_G=[{}, {}],
        )
        dapo_cfg = AdvantageConfig(baseline="group_mean", std_norm="batch")
        dapo_D, _ = build_training_datums([tg_dapo], dapo_cfg)
        win_adv = dapo_D[0].loss_fn_inputs["advantages"].to_torch()[
            dapo_D[0].loss_fn_inputs["mask"].to_torch() > 0
        ]
        lose_adv = dapo_D[1].loss_fn_inputs["advantages"].to_torch()[
            dapo_D[1].loss_fn_inputs["mask"].to_torch() > 0
        ]
        # Exact opposite magnitudes (+c and -c), NEVER re-centered!
        assert torch.all(win_adv > 0.0)
        assert torch.all(lose_adv < 0.0)
        assert win_adv[0].item() == pytest.approx(-lose_adv[0].item(), rel=1e-5)

        # 3) RLOO: leave-one-out baseline!
        # Rewards [1.0, 0.0, 0.0]:
        #   i=0: 1.0 - mean([0, 0]) = +1.0
        #   i=1: 0.0 - mean([1, 0]) = -0.5
        #   i=2: 0.0 - mean([1, 0]) = -0.5
        tg_rloo = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10]]), _make_prefix_traj([[11]]), _make_prefix_traj([[12]])],
            final_rewards_G=[1.0, 0.0, 0.0],
            metrics_G=[{}, {}, {}],
        )
        rloo_cfg = AdvantageConfig(baseline="group_loo", std_norm="none")
        assert compute_scalar_advantages_for_display(tg_rloo, rloo_cfg) == pytest.approx(
            [1.0, -0.5, -0.5], abs=1e-6
        )

        # Validation rejects invalid turn_discount
        for bad in (0.0, -0.5, 1.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                AdvantageConfig(turn_discount=bad).validate()


class TestTokenMeanLossNormalization:
    def test_train_step_scales_sent_advantages_without_mutating_data_D(self) -> None:
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10, 11]]),  # 2 active tokens
                _make_prefix_traj([[20, 21, 22, 23]]),  # 4 active tokens -> total 6
            ],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )
        adv_P = compute_advantages([tg])
        data_D, _ = assemble_training_data([tg], adv_P)
        orig_advs = [d.loss_fn_inputs["advantages"].to_torch().clone() for d in data_D]

        captured_sent: list[list[tinker.Datum]] = []
        captured_lr: list[float] = []

        class _FakeFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _FakeTrainingClient:
            async def forward_backward_async(
                self, data: list[tinker.Datum], loss_fn: str, loss_fn_config: Any = None
            ) -> _FakeFuture:
                del loss_fn, loss_fn_config
                captured_sent.append(data)
                outputs = [
                    {
                        "logprobs": TensorData.from_torch(
                            d.loss_fn_inputs["logprobs"].to_torch().clone()
                        )
                    }
                    for d in data
                ]
                return _FakeFuture(
                    types.SimpleNamespace(loss_fn_outputs=outputs, metrics={"loss:sum": -0.25})
                )

            async def optim_step_async(self, adam_params: tinker.AdamParams) -> _FakeFuture:
                captured_lr.append(adam_params.learning_rate)
                return _FakeFuture(types.SimpleNamespace(metrics={"grad_norm": 0.5}))

        metrics: dict[str, Any] = {}
        asyncio.run(
            train_step(
                data_D=data_D,
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                learning_rate=1.7e-5,
                num_substeps=1,
                loss_fn="ppo",
                metrics=metrics,
                normalize_loss_by_active_tokens=True,
            )
        )

        # Original data_D is untouched
        for orig, d in zip(orig_advs, data_D):
            assert torch.equal(orig, d.loss_fn_inputs["advantages"].to_torch())

        # Forward-backward received advantages divided by 6 (total active tokens)
        assert len(captured_sent) == 1
        for orig, sent in zip(orig_advs, captured_sent[0]):
            assert torch.allclose(sent.loss_fn_inputs["advantages"].to_torch(), orig / 6.0)
        assert captured_lr == [pytest.approx(1.7e-5)]
        # P1-1 regression: loss/per_action_token must NOT be double-divided by 6!
        assert metrics["loss/per_action_token"] == pytest.approx(-0.25)
        assert metrics["loss/sum"] == pytest.approx(-1.5)

    def test_scale_datum_advantages_helper(self) -> None:
        traj = _make_prefix_traj([[10, 11]])
        data_D = trajectory_to_data(traj, 4.0)
        scaled = scale_datum_advantages(data_D, 0.25)
        assert torch.allclose(
            scaled[0].loss_fn_inputs["advantages"].to_torch(),
            data_D[0].loss_fn_inputs["advantages"].to_torch() * 0.25,
        )
        # Original unaffected
        mask = data_D[0].loss_fn_inputs["mask"].to_torch() > 0
        assert torch.allclose(
            data_D[0].loss_fn_inputs["advantages"].to_torch()[mask],
            torch.tensor([4.0, 4.0]),
        )


class TestLrWarmup:
    def test_effective_learning_rate_ramp(self) -> None:
        base = 1.7e-5
        assert effective_learning_rate(base, step=0, warmup_steps=0) == base
        assert effective_learning_rate(base, step=0, warmup_steps=3) == pytest.approx(base / 3.0)
        assert effective_learning_rate(base, step=1, warmup_steps=3) == pytest.approx(
            2.0 * base / 3.0
        )
        assert effective_learning_rate(base, step=2, warmup_steps=3) == pytest.approx(base)
        assert effective_learning_rate(base, step=10, warmup_steps=3) == pytest.approx(base)
        assert math.isfinite(effective_learning_rate(base, step=0, warmup_steps=3))
        # Official SETA: int(0.001 * 40 * 570) = 22 steps
        assert effective_learning_rate(base, step=0, warmup_steps=22) == pytest.approx(base / 22.0)
        assert effective_learning_rate(base, step=21, warmup_steps=22) == pytest.approx(base)


class TestZeroAdvantageSkipAndRawMetrics:
    def test_train_step_skips_fwd_bwd_and_optim_on_all_zero_advantages(self) -> None:
        tg = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10, 11]]), _make_prefix_traj([[20, 21]])],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        adv_P = compute_advantages([tg])
        data_D, _ = assemble_training_data([tg], adv_P)
        assert not has_nonzero_advantage(data_D)

        calls = {"fwd_bwd": 0, "optim": 0}

        class _BoomClient:
            async def forward_backward_async(self, *args: Any, **kwargs: Any) -> Any:
                calls["fwd_bwd"] += 1
                raise AssertionError("forward_backward_async must not be called on zero advantages")

            async def optim_step_async(self, *args: Any, **kwargs: Any) -> Any:
                calls["optim"] += 1
                raise AssertionError("optim_step_async must not be called on zero advantages")

        metrics: dict[str, Any] = {}
        out = asyncio.run(
            train_step(
                data_D=data_D,
                training_client=_BoomClient(),  # type: ignore[arg-type]
                learning_rate=1.7e-5,
                num_substeps=1,
                loss_fn="ppo",
                metrics=metrics,
            )
        )
        assert out == []
        assert calls == {"fwd_bwd": 0, "optim": 0}
        assert metrics["optim/skipped_zero_adv"] == 1.0

    def test_strict_filter_returns_empty_instead_of_singleton(self) -> None:
        g_bad = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10]]), _make_prefix_traj([[11]])],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        g_good_with_fail = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[20]]), _make_prefix_traj([[21]]), _make_failed_traj()],
            final_rewards_G=[1.0, 1.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        b_out, g_out = filter_non_constant_reward_groups_with_builders(
            [_DummyBuilder("b1"), _DummyBuilder("b2")],
            [g_bad, g_good_with_fail],
            drop_failed_trajectories=True,
        )
        assert b_out == []
        assert g_out == []

    def test_compute_raw_rollout_metrics_before_filtering(self) -> None:
        g_mixed = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10]]), _make_prefix_traj([[11]])],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )
        g_all_bad = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[20]]), _make_prefix_traj([[21]])],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        g_all_good_plus_fail = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[30]]), _make_prefix_traj([[31]]), _make_failed_traj()],
            final_rewards_G=[1.0, 1.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        m = compute_raw_rollout_metrics(
            [g_mixed, g_all_bad, g_all_good_plus_fail],
            drop_failed_trajectories=True,
        )
        assert m["env/all/raw_groups_sampled"] == 3.0
        assert m["env/all/raw_effective_groups"] == 1.0
        assert m["env/all/raw_effective_group_frac"] == pytest.approx(1.0 / 3.0)
        assert m["env/all/raw_frac_mixed"] == pytest.approx(1.0 / 3.0)
        assert m["env/all/raw_frac_all_good"] == pytest.approx(1.0 / 3.0)
        assert m["env/all/raw_frac_all_bad"] == pytest.approx(1.0 / 3.0)
        # 6 valid trajectories: [1, 0, 0, 0, 1, 1] -> mean = 3/6 = 0.5
        assert m["env/all/raw_reward_mean"] == pytest.approx(0.5)
        # 7 total trajectories (including 1 failed=0.0) -> mean = 3/7
        assert m["env/all/raw_reward_all_mean"] == pytest.approx(3.0 / 7.0)
        assert m["env/all/raw_rollout_failed"] == pytest.approx(1.0 / 7.0)
        assert m["env/all/raw_frac_insufficient_valid"] == pytest.approx(0.0)

    def test_raw_metrics_insufficient_valid_and_all_failed(self) -> None:
        g_one_valid = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10]]), _make_failed_traj()],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {"rollout_failed": 1.0}],
        )
        g_all_failed = TrajectoryGroup(
            trajectories_G=[_make_failed_traj(), _make_failed_traj()],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{"rollout_failed": 1.0}, {"rollout_failed": 1.0}],
        )
        m1 = compute_raw_rollout_metrics([g_one_valid, g_all_failed], drop_failed_trajectories=True)
        assert m1["env/all/raw_frac_all_good"] == 0.0
        assert m1["env/all/raw_frac_all_bad"] == 0.0
        assert m1["env/all/raw_frac_insufficient_valid"] == pytest.approx(1.0)
        # All-failed group alone must report raw_reward_mean == 0.0 (never leak failed reward 1.0)
        m2 = compute_raw_rollout_metrics([g_all_failed], drop_failed_trajectories=True)
        assert m2["env/all/raw_reward_mean"] == 0.0


class TestDynamicSamplingRefill:
    def test_sync_streaming_pool_refills_cancels_stragglers_and_rewinds(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        from tinker_cookbook.rl import train as train_mod

        class _StepBuilder(EnvGroupBuilder):
            def __init__(self, tag: str, rewards: list[float], delay: float = 0.0, step: int = 0):
                self.tag = tag
                self.rewards = rewards
                self.delay = delay
                self.step = step

            def with_step(self, step: int) -> "_StepBuilder":
                self.step = step
                return self

            async def make_envs(self):  # type: ignore[override]
                return []

            def logging_tags(self) -> list[str]:
                return [self.tag]

        # Batch size = 2, pool_size = 3.
        # Step 0 launches [t0_bad (fast), t1_slow_straggler (very slow!), t2_mixA (fast)].
        #   - t0_bad finishes first -> discarded -> pool immediately pulls t3_mixB (fast)!
        #   - t2_mixA and t3_mixB complete -> target_groups=2 reached!
        #   - t1_slow_straggler is CANCELLED cleanly (zero stall!) and REWOUND to Step 1!
        # Step 1 pulls rewound t1_slow_straggler (we shorten its delay on step 1) + t4_bad, t5_bad, t6_bad -> all bad -> skip optim_step!
        all_tasks = [
            _StepBuilder("t0_bad", [0.0, 0.0], delay=0.01, step=0),
            _StepBuilder("t1_straggler", [0.0, 0.0], delay=5.0, step=0),
            _StepBuilder("t2_mixA", [1.0, 0.0], delay=0.02, step=1),
            _StepBuilder("t3_mixB", [1.0, 0.0], delay=0.02, step=1),
            _StepBuilder("t4_bad", [0.0, 0.0], delay=0.01, step=2),
            _StepBuilder("t5_bad", [0.0, 0.0], delay=0.01, step=2),
            _StepBuilder("t6_bad", [0.0, 0.0], delay=0.01, step=3),
            _StepBuilder("t7_bad", [0.0, 0.0], delay=0.01, step=3),
        ]

        class _FakeDataset(RLDataset):
            def __len__(self) -> int:
                return len(all_tasks) // 2

            def get_batch(self, index: int):
                return all_tasks[index * 2 : (index + 1) * 2]

        @chz.chz
        class _FakeDatasetBuilder(RLDatasetBuilder):
            async def __call__(self):
                return _FakeDataset(), None

        observed_builder_steps: list[tuple[str, int]] = []
        cancelled_tags: list[str] = []

        async def _fake_rollout(sampling_client, builder, **kwargs):
            del sampling_client, kwargs
            observed_builder_steps.append((builder.tag, builder.step))
            # On step 1, let rewound straggler finish fast so step 1 tests all-bad skip quickly
            delay = 0.01 if (builder.tag == "t1_straggler" and builder.step == 1) else builder.delay
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
            except asyncio.CancelledError:
                cancelled_tags.append(builder.tag)
                raise
            return TrajectoryGroup(
                trajectories_G=[_make_prefix_traj([[10, 11]]) for _ in builder.rewards],
                final_rewards_G=list(builder.rewards),
                metrics_G=[{} for _ in builder.rewards],
            )

        train_calls: list[tuple[int, list[str]]] = []

        async def _fake_train_and_sample(
            config,
            i_batch,
            training_client,
            checkpoint_mgr,
            kl_ref,
            tokenizer,
            builders,
            groups,
            **kwargs,
        ):
            del config, training_client, checkpoint_mgr, kl_ref, tokenizer, groups, kwargs
            train_calls.append((i_batch, [b.tag for b in builders]))
            return "sampler_updated", {"optim/grad_norm": 0.25}

        async def _fake_save_ckpt(*args, **kwargs):
            return "sampler_init", {}

        monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
        monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_and_sample)
        monkeypatch.setattr(train_mod, "save_checkpoint_and_get_sampling_client", _fake_save_ckpt)

        logged_steps: list[tuple[int, dict[str, Any]]] = []

        class _FakeLogger:
            store = None

            def log_metrics(self, m: dict[str, Any], step: int) -> None:
                logged_steps.append((step, dict(m)))

        class _FakeCkptMgr:
            def __init__(self) -> None:
                self.periodic_saves: list[tuple[int, dict[str, Any]]] = []
                self.rolling_saves: list[tuple[int, dict[str, Any]]] = []

            def should_save_periodic(self, step: int) -> bool:
                return step == 2

            async def save_periodic_async(self, step: int, loop_state: dict[str, Any]) -> dict[str, str]:
                self.periodic_saves.append((step, dict(loop_state)))
                return {"sampler_path": f"sampler_{step}"}

            async def maybe_save_rolling_async(self, step: int, loop_state: dict[str, Any]) -> None:
                self.rolling_saves.append((step, dict(loop_state)))

        ckpt_mgr = _FakeCkptMgr()
        cfg = Config(
            learning_rate=1.7e-5,
            lr_warmup_steps=22,
            dataset_builder=_FakeDatasetBuilder(),
            model_name="Qwen/Qwen3-8B",
            recipe_name="test_refill",
            max_tokens=4096,
            log_path=str(tmp_path),
            eval_every=0,
            save_every=2,
            num_groups_to_log=0,
            rollout_json_export=False,
            remove_constant_reward_groups=True,
            dynamic_sampling_refill=True,
            dynamic_sampling_max_groups_multiplier=2,
            dynamic_sampling_max_inflight_groups=3,
            dynamic_sampling_max_straggler_rewinds=1,
            drop_failed_trajectories=True,
            turn_discount=0.9,
            adv_norm="batch",
            normalize_loss_by_active_tokens=True,
        )

        final_state = asyncio.run(
            do_sync_training(
                start_batch=0,
                end_batch=2,
                num_batches=2,
                config=cfg,
                training_client=None,  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=_FakeDataset(),
                ml_logger=_FakeLogger(),  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                checkpoint_mgr=ckpt_mgr,  # type: ignore[arg-type]
            )
        )
        assert final_state["batch"] == 2
        assert final_state["ds_batch_cursor"] >= 4
        assert "ds_buffered_refs" in final_state

        # Step 0 trained on EXACTLY [t2_mixA, t3_mixB] without waiting 5s for t1_straggler!
        assert train_calls == [(0, ["t2_mixA", "t3_mixB"])]
        # Straggler was cleanly cancelled on step 0 AND rewound behind pool_size=3 fresh tasks!
        assert cancelled_tags == ["t1_straggler"]
        assert ("t1_straggler", 0) in observed_builder_steps
        assert ("t1_straggler", 1) in observed_builder_steps
        # Verify anti-poison-pill ordering: fresh tasks t4_bad, t5_bad, t6_bad launch BEFORE rewound t1_straggler on step 1!
        step1_order = [tag for tag, st in observed_builder_steps if st == 1]
        assert step1_order[:3] == ["t4_bad", "t5_bad", "t6_bad"]
        assert step1_order[3] == "t1_straggler"
        # Step 1 saw 4 all-bad groups and SKIPPED train_step, YET still saved periodic checkpoint step=2 with ds_batch_cursor!
        assert len(logged_steps) == 2
        s0_metrics = logged_steps[0][1]
        s1_metrics = logged_steps[1][1]
        assert s0_metrics["env/all/raw_groups_sampled"] == 3.0
        assert s0_metrics["env/all/raw_effective_groups"] == 2.0
        assert s0_metrics["env/all/raw_cancelled_groups"] == 1.0
        assert s0_metrics["env/all/raw_dropped_stragglers"] == 0.0
        assert s0_metrics["env/all/raw_pool_size"] == 3.0
        assert s0_metrics["optim/lr"] == pytest.approx(1.7e-5 / 22.0)
        assert s1_metrics["env/all/raw_groups_sampled"] == 4.0
        assert s1_metrics["env/all/raw_effective_groups"] == 0.0
        assert s1_metrics["optim/skipped_zero_adv"] == 1.0
        # P0-4 & P0-5 regression: periodic checkpoint saved on skipped step with ds_batch_cursor persisted!
        assert len(ckpt_mgr.periodic_saves) == 1
        assert ckpt_mgr.periodic_saves[0][0] == 2
        assert ckpt_mgr.periodic_saves[0][1]["ds_batch_cursor"] >= 4

    def test_chronic_straggler_is_dropped_and_child_teardown_awaited(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        from tinker_cookbook.rl import train as train_mod

        class _StepBuilder(EnvGroupBuilder):
            def __init__(self, tag: str, rewards: list[float], slow: bool = False):
                self.tag = tag
                self.rewards = rewards
                self.slow = slow
                self.step = 0

            async def make_envs(self):  # type: ignore[override]
                return []

            def logging_tags(self) -> list[str]:
                return [self.tag]

        # Batch size=1, pool_size=2, max_straggler_rewinds=1.
        # t_slow is ALWAYS slow; gets cancelled on step 0 (rewound behind 2 fresh tasks),
        # cancelled again on step 2 (dropped -> raw_dropped_stragglers=1.0), never starves pool!
        all_tasks = [
            _StepBuilder("t_slow", [1.0, 0.0], slow=True),
            _StepBuilder("t_fast0", [1.0, 0.0]),
            _StepBuilder("t_fast1", [1.0, 0.0]),
            _StepBuilder("t_fast2", [1.0, 0.0]),
            _StepBuilder("t_fast3", [1.0, 0.0]),
            _StepBuilder("t_fast4", [1.0, 0.0]),
        ]

        class _FakeDataset(RLDataset):
            def __len__(self) -> int:
                return len(all_tasks)

            def get_batch(self, index: int):
                return [all_tasks[index]]

        @chz.chz
        class _FakeDatasetBuilder(RLDatasetBuilder):
            async def __call__(self):
                return _FakeDataset(), None

        teardown_done_at_train: list[bool] = []
        active_teardown_pending = {"count": 0}

        async def _fake_rollout(sampling_client, builder, **kwargs):
            del sampling_client, kwargs
            if builder.slow:
                # Mirror verifiers_do_group_rollout: slot 0 cancels instantaneously, slot 1 has async teardown!
                async def _fast_slot():
                    await asyncio.sleep(10.0)

                async def _slow_teardown_slot():
                    active_teardown_pending["count"] += 1
                    try:
                        await asyncio.sleep(10.0)
                    finally:
                        await asyncio.sleep(0.03)
                        active_teardown_pending["count"] -= 1

                slot_tasks = [asyncio.create_task(_fast_slot()), asyncio.create_task(_slow_teardown_slot())]
                try:
                    done, _ = await asyncio.wait(
                        slot_tasks, return_when=asyncio.FIRST_EXCEPTION
                    )
                    for st in done:
                        exc = st.exception()
                        if exc is not None:
                            raise exc
                except BaseException:
                    for st in slot_tasks:
                        if not st.done():
                            st.cancel()
                    await asyncio.gather(*slot_tasks, return_exceptions=True)
                    raise
            await asyncio.sleep(0.01)
            return TrajectoryGroup(
                trajectories_G=[_make_prefix_traj([[10, 11]]) for _ in builder.rewards],
                final_rewards_G=list(builder.rewards),
                metrics_G=[{} for _ in builder.rewards],
            )

        async def _fake_train_and_sample(*args, **kwargs):
            # P0-2 regression: when training starts, ZERO teardowns may still be pending!
            teardown_done_at_train.append(active_teardown_pending["count"] == 0)
            return "sampler", {"optim/grad_norm": 0.1}

        async def _fake_save_ckpt(*args, **kwargs):
            return "sampler_init", {}

        monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
        monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_and_sample)
        monkeypatch.setattr(train_mod, "save_checkpoint_and_get_sampling_client", _fake_save_ckpt)

        logged: list[dict[str, Any]] = []

        class _FakeLogger:
            store = None

            def log_metrics(self, m: dict[str, Any], step: int) -> None:
                del step
                logged.append(dict(m))

        class _FakeCkptMgr:
            def should_save_periodic(self, step: int) -> bool:
                return False

            async def maybe_save_rolling_async(self, **kwargs: Any) -> None:
                return None

        cfg = Config(
            learning_rate=1.7e-5,
            dataset_builder=_FakeDatasetBuilder(),
            model_name="Qwen/Qwen3-8B",
            recipe_name="test_poison",
            max_tokens=4096,
            log_path=str(tmp_path),
            eval_every=0,
            save_every=0,
            num_groups_to_log=0,
            rollout_json_export=False,
            remove_constant_reward_groups=True,
            dynamic_sampling_refill=True,
            dynamic_sampling_max_groups_multiplier=4,
            dynamic_sampling_max_inflight_groups=2,
            dynamic_sampling_max_straggler_rewinds=1,
            drop_failed_trajectories=True,
        )

        asyncio.run(
            do_sync_training(
                start_batch=0,
                end_batch=4,
                num_batches=4,
                config=cfg,
                training_client=None,  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=_FakeDataset(),
                ml_logger=_FakeLogger(),  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                checkpoint_mgr=_FakeCkptMgr(),  # type: ignore[arg-type]
            )
        )

        assert all(teardown_done_at_train)
        assert sum(m["env/all/raw_dropped_stragglers"] for m in logged) >= 1.0


class TestVerifiersNonTrainableBranches:
    def test_all_compaction_branches_marks_failed_instead_of_raising(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import _episode_to_trajectory

        fake_trace = types.SimpleNamespace(
            agent=types.SimpleNamespace(name="terminus-2", trainable=True),
            ok=True,
            reward=0.0,
            branches=[types.SimpleNamespace(trainable=False, nodes=[])],
            metrics={},
            num_turns=3,
            num_input_tokens=100,
            num_output_tokens=50,
            usage=None,
        )
        fake_episode = types.SimpleNamespace(ok=True, traces=[fake_trace], is_timeout=False)
        traj, reward, metrics = _episode_to_trajectory(fake_episode)  # type: ignore[arg-type]
        assert metrics["rollout_failed"] == 1.0
        assert reward == 0.0
        assert len(traj.transitions) == 1
        assert traj.transitions[0].ac.tokens == []


class TestTier1GeneralRLGuards:
    def test_dro_rejects_normalize_loss_by_active_tokens(self, tmp_path: Any) -> None:
        @chz.chz
        class _DummyDSBuilder(RLDatasetBuilder):
            async def __call__(self):
                raise NotImplementedError

        bad_cfg = Config(
            learning_rate=1e-5,
            dataset_builder=_DummyDSBuilder(),
            model_name="Qwen/Qwen3-8B",
            recipe_name="test_dro_guard",
            max_tokens=1024,
            log_path=str(tmp_path),
            loss_fn="dro",
            normalize_loss_by_active_tokens=True,
        )
        with pytest.raises(ConfigurationError, match="dro"):
            bad_cfg.validate()

        for ok_loss in ("ppo", "importance_sampling", "cispo"):
            ok_cfg = Config(
                learning_rate=1e-5,
                dataset_builder=_DummyDSBuilder(),
                model_name="Qwen/Qwen3-8B",
                recipe_name="test_ok_loss",
                max_tokens=1024,
                log_path=str(tmp_path),
                loss_fn=ok_loss,  # type: ignore[arg-type]
                normalize_loss_by_active_tokens=True,
            )
            ok_cfg.validate()

    def test_stream_minibatch_loss_scale_aggregation(self) -> None:
        # 2 minibatches of 10 and 30 active tokens, num_minibatches=2:
        #   scale_0 = 1 / (10 * 2) = 1/20, scale_1 = 1 / (30 * 2) = 1/60
        # Suppose true unscaled per-token loss is -2.0 on every token:
        #   true raw sum on mb0 = -20 -> reported scaled loss:sum = -20 * (1/20) = -1.0
        #   true raw sum on mb1 = -60 -> reported scaled loss:sum = -60 * (1/60) = -1.0
        # Reconstructed raw total sum = -20 + -60 = -80, per_action_token = -80 / 40 = -2.0!
        res0 = types.SimpleNamespace(metrics={"loss:sum": -1.0})
        res1 = types.SimpleNamespace(metrics={"loss:sum": -1.0})
        agg = aggregate_fwd_bwd_metrics(
            [res0, res1],  # type: ignore[list-item]
            action_tokens_per_call=[10, 30],
            loss_scale_per_call=[1.0 / 20.0, 1.0 / 60.0],
        )
        assert agg["loss/sum"] == pytest.approx(-80.0)
        assert agg["loss/per_action_token"] == pytest.approx(-2.0)

    def test_dynamic_sampling_pool_lossless_checkpoint_resume_no_id_aliasing(self) -> None:
        # Dataset creates FRESH EnvGroupBuilder instances on every get_batch() call
        # (simulating real datasets whose Python object id() changes across batches/restarts).
        task_specs = [
            ("t0_mix", [1.0, 0.0], 0.01),
            ("t1_slow", [1.0, 0.0], 5.0),
            ("t2_mix", [1.0, 0.0], 0.01),
            ("t3_mix", [1.0, 0.0], 0.01),
            ("t4_mix", [1.0, 0.0], 0.01),
            ("t5_mix", [1.0, 0.0], 0.01),
        ]

        class _FreshBuilder(EnvGroupBuilder):
            def __init__(self, tag: str, rewards: list[float], delay: float, step: int = -1):
                self.tag = tag
                self.rewards = rewards
                self.delay = delay
                self.step = step

            def with_step(self, step: int) -> "_FreshBuilder":
                return _FreshBuilder(self.tag, self.rewards, self.delay, step=step)

            async def make_envs(self):  # type: ignore[override]
                return []

            def logging_tags(self) -> list[str]:
                return [self.tag]

        class _FreshDataset(RLDataset):
            def __len__(self) -> int:
                return len(task_specs) // 2

            def get_batch(self, index: int):
                return [
                    _FreshBuilder(tag, rw, d)
                    for tag, rw, d in task_specs[index * 2 : (index + 1) * 2]
                ]

        ds = _FreshDataset()
        pool_cfg = DynamicSamplingConfig(
            enabled=True,
            max_groups_multiplier=4,
            max_inflight_groups=2,
            max_straggler_rewinds=1,
            drop_failed_trajectories=True,
        )
        pool1 = DynamicSamplingPool(ds, pool_cfg)

        async def _rollout_step0(builder: EnvGroupBuilder, seq_idx: int):
            del seq_idx
            assert isinstance(builder, _FreshBuilder)
            assert builder.step == 0
            if builder.delay > 0.5:
                await asyncio.sleep(builder.delay)
            await asyncio.sleep(builder.delay)
            return (
                TrajectoryGroup(
                    trajectories_G=[_make_prefix_traj([[10, 11]]) for _ in builder.rewards],
                    final_rewards_G=list(builder.rewards),
                    metrics_G=[{} for _ in builder.rewards],
                ),
                0.01,
            )

        # Target = 2 mixed groups, pool_size = 2:
        # Launches t0_mix + t1_slow -> t0_mix completes -> pulls t2_mix -> t2_mix completes ->
        # target=2 reached! t1_slow is cancelled (cancel_count=1) and queued BEHIND 2 fresh tasks (t3_mix, t4_mix).
        res0 = asyncio.run(pool1.sample_step(0, _rollout_step0))
        assert [b.logging_tags()[0] for b, _ in res0.successful] == ["t0_mix", "t2_mix"]
        assert res0.metrics["env/all/raw_cancelled_groups"] == 1.0

        saved = pool1.state_dict()
        # Buffer must preserve [t3_mix (0), t4_mix (0), t1_slow (cancel_count=1), t5_mix (0)]!
        assert saved["ds_batch_cursor"] == 3
        assert saved["ds_buffered_refs"] == [
            [1, 1, 0],  # t3_mix (batch 1, offset 1)
            [2, 0, 0],  # t4_mix (batch 2, offset 0)
            [0, 1, 1],  # t1_slow (batch 0, offset 1, cancel_count=1!)
            [2, 1, 0],  # t5_mix (batch 2, offset 1)
        ]

        # Restore into a brand-new pool instance (simulating full process restart!)
        pool2 = DynamicSamplingPool.from_checkpoint_state(
            ds, pool_cfg, start_batch=1, resume_state=saved
        )
        seen_tags_step1: list[tuple[str, int]] = []

        async def _rollout_step1(builder: EnvGroupBuilder, seq_idx: int):
            del seq_idx
            assert isinstance(builder, _FreshBuilder)
            seen_tags_step1.append((builder.tag, builder.step))
            await asyncio.sleep(0.01)
            return (
                TrajectoryGroup(
                    trajectories_G=[_make_prefix_traj([[10, 11]]) for _ in builder.rewards],
                    final_rewards_G=list(builder.rewards),
                    metrics_G=[{} for _ in builder.rewards],
                ),
                0.01,
            )

        # Step 1 pulls t3_mix & t4_mix first (exact anti-poison-pill order preserved!)
        res1 = asyncio.run(pool2.sample_step(1, _rollout_step1))
        assert seen_tags_step1 == [("t3_mix", 1), ("t4_mix", 1)]
        assert len(res1.successful) == 2

        # Step 2 pulls t1_slow (with preserved cancel_count=1!) and t5_mix; if t1_slow stalls
        # again, cancel_count becomes 2 > max_straggler_rewinds(1) -> DROPPED cleanly!
        async def _rollout_step2(builder: EnvGroupBuilder, seq_idx: int):
            del seq_idx
            assert isinstance(builder, _FreshBuilder)
            if builder.tag == "t1_slow":
                await asyncio.sleep(5.0)
            await asyncio.sleep(0.01)
            return (
                TrajectoryGroup(
                    trajectories_G=[_make_prefix_traj([[10, 11]]) for _ in builder.rewards],
                    final_rewards_G=list(builder.rewards),
                    metrics_G=[{} for _ in builder.rewards],
                ),
                0.01,
            )

        # Adjust dataset len=4 with one more fast task so target=2 finishes while t1_slow stalls
        task_specs.extend([("t6_mix", [1.0, 0.0], 0.01), ("t7_mix", [1.0, 0.0], 0.01)])
        res2 = asyncio.run(pool2.sample_step(2, _rollout_step2))
        assert res2.metrics["env/all/raw_dropped_stragglers"] == 1.0

    def test_async_training_zero_adv_skip_advances_step_without_livelock(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        from tinker_cookbook.rl import train as train_mod

        class _SimpleDataset(RLDataset):
            def __len__(self) -> int:
                return 6

            def get_batch(self, index: int):
                return [_DummyBuilder(f"b{index}")]

        @chz.chz
        class _SimpleDSBuilder(RLDatasetBuilder):
            async def __call__(self):
                return _SimpleDataset(), None

        async def _fake_save_ckpt(*args, **kwargs):
            return {"sampler_path": "sampler_0"}

        class _FakeTrainingClient:
            def create_sampling_client(self, path: str):
                return f"client:{path}"

        async def _fake_rollout(sampling_client, builder, **kwargs):
            del sampling_client, builder, kwargs
            await asyncio.sleep(0.01)
            return TrajectoryGroup(
                trajectories_G=[_make_prefix_traj([[10, 11]]), _make_prefix_traj([[20, 21]])],
                final_rewards_G=[1.0, 0.0],
                metrics_G=[{}, {}],
            )

        train_steps_seen: list[int] = []

        async def _fake_train_step(
            config,
            i_batch,
            training_client,
            checkpoint_mgr,
            kl_ref,
            tokenizer,
            builders,
            groups,
            *,
            current_sampling_client=None,
            **kwargs,
        ):
            del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kwargs
            train_steps_seen.append(i_batch)
            # Step 0 skips due to zero advantages; subsequent steps train normally.
            if i_batch == 0:
                return current_sampling_client, {"optim/skipped_zero_adv": 1.0}
            return f"client:sampler_{i_batch + 1}", {"optim/grad_norm": 0.1}

        monkeypatch.setattr(train_mod.checkpoint_utils, "save_checkpoint_async", _fake_save_ckpt)
        monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
        monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

        class _FakeLogger:
            store = None

            def log_metrics(self, m: dict[str, Any], step: int) -> None:
                del m, step

        class _FakeCkptMgr:
            def should_save_periodic(self, step: int) -> bool:
                return False

            async def maybe_save_rolling_async(self, **kwargs: Any) -> None:
                return None

        # max_steps_off_policy=0: if Step 0 skip failed to advance sampling_client_step
        # from 0 -> 1, Step 1 would treat ALL new rollouts (step 0) as stale (1 - 0 > 0)
        # and livelock forever!
        cfg = Config(
            learning_rate=1e-5,
            dataset_builder=_SimpleDSBuilder(),
            model_name="Qwen/Qwen3-8B",
            recipe_name="test_async_skip",
            max_tokens=1024,
            log_path=str(tmp_path),
            eval_every=0,
            save_every=0,
            num_groups_to_log=0,
            rollout_json_export=False,
            async_config=AsyncConfig(max_steps_off_policy=0, groups_per_batch=1),
        )

        async def _run() -> None:
            await asyncio.wait_for(
                do_async_training(
                    start_batch=0,
                    end_batch=3,
                    num_batches=3,
                    config=cfg,
                    training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                    kl_reference_client=None,
                    evaluators=[],
                    dataset=_SimpleDataset(),
                    ml_logger=_FakeLogger(),  # type: ignore[arg-type]
                    tokenizer=None,  # type: ignore[arg-type]
                    checkpoint_mgr=_FakeCkptMgr(),  # type: ignore[arg-type]
                ),
                timeout=3.0,
            )

        asyncio.run(_run())
        assert train_steps_seen[:2] == [0, 1]

