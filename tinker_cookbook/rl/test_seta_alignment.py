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
)
from tinker_cookbook.rl.train import (
    Config,
    do_sync_training,
    do_train_step_and_get_sampling_client,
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

        clean_adv = compute_advantages([tg], drop_failed_trajectories=True)[0]
        assert torch.allclose(clean_adv, torch.tensor([0.5, -0.5, 0.0, 0.0]))

        data_D, meta_D = assemble_training_data(
            [tg], [clean_adv], drop_failed_trajectories=True
        )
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

        # Single valid trajectory group gets all-zero advantages
        adv_c = compute_advantages([group_c], drop_failed_trajectories=True)[0]
        assert torch.allclose(adv_c, torch.tensor([0.0, 0.0]))


class TestTurnDiscount:
    def test_geometric_backward_discount(self) -> None:
        # 3 turns: action tokens at turn 0 (2 toks), turn 1 (1 tok), turn 2 (3 toks)
        traj = _make_prefix_traj([[10, 11], [20], [30, 31, 32]])
        datums = trajectory_to_data(traj, traj_advantage=2.0, turn_discount=0.9)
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
        d_one = trajectory_to_data(traj, traj_advantage=1.5, turn_discount=1.0)[0]
        assert torch.equal(
            d_default.loss_fn_inputs["advantages"].to_torch(),
            d_one.loss_fn_inputs["advantages"].to_torch(),
        )


class TestBatchAdvantageNormalization:
    def test_eliminates_length_asymmetry_bias(self) -> None:
        # Correct trajectory is short (2 tokens, adv=+0.5),
        # Wrong trajectory is 4x longer (8 tokens, adv=-0.5).
        # Raw token-weighted mean is (2*0.5 + 8*-0.5)/10 = -0.3 (strong negative bias!).
        # Batch normalization restores exact token-weighted mean=0.0, std=1.0.
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10, 11]]),
                _make_prefix_traj([[20, 21, 22, 23, 24, 25, 26, 27]]),
            ],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )
        adv_P = compute_advantages([tg], adv_norm="batch")
        data_D, _ = assemble_training_data([tg], adv_P)
        norm_D = normalize_datum_advantages(data_D, mode="batch")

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

    def test_uniform_batch_preserves_zero_gradient(self) -> None:
        tg = TrajectoryGroup(
            trajectories_G=[_make_prefix_traj([[10, 11]]), _make_prefix_traj([[20, 21]])],
            final_rewards_G=[1.0, 1.0],
            metrics_G=[{}, {}],
        )
        adv_P = compute_advantages([tg], adv_norm="batch")
        data_D, _ = assemble_training_data([tg], adv_P)
        norm_D = normalize_datum_advantages(data_D, mode="batch")
        for d in norm_D:
            assert torch.all(d.loss_fn_inputs["advantages"].to_torch() == 0.0)

    def test_seta_turn_discount_never_flips_failed_trajectories_positive(self) -> None:
        # P0-1 regression: short winning trajectories (5 turns, R=1) vs long failing
        # trajectories (25 turns, R=0) with turn_discount=0.9 and adv_norm="batch".
        # Official SETA skips per-group centering and discounts raw non-negative rewards
        # BEFORE batch standardization so 100% of failed trajectory tokens stay strictly < 0.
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
            adv_P = compute_advantages([tg], drop_failed_trajectories=True, adv_norm="batch")
            data_D, meta_D = assemble_training_data(
                [tg], adv_P, drop_failed_trajectories=True, turn_discount=0.9
            )
            norm_D = normalize_datum_advantages(data_D, mode="batch")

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

    def test_adv_norm_group_and_turn_discount_validation(self) -> None:
        tg = TrajectoryGroup(
            trajectories_G=[
                _make_prefix_traj([[10]]),
                _make_prefix_traj([[11]]),
                _make_failed_traj(),
            ],
            final_rewards_G=[1.0, 0.0, 0.0],
            metrics_G=[{}, {}, {"rollout_failed": 1.0}],
        )
        adv_g = compute_advantages([tg], drop_failed_trajectories=True, adv_norm="group")[0]
        assert adv_g[0].item() == pytest.approx(1.0, abs=1e-5)
        assert adv_g[1].item() == pytest.approx(-1.0, abs=1e-5)
        assert adv_g[2].item() == 0.0

        traj = _make_prefix_traj([[10]])
        for bad in (0.0, -0.5, 1.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                trajectory_to_data(traj, 1.0, turn_discount=bad)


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

        asyncio.run(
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
        assert s1_metrics["optim/lr"] == pytest.approx(2.0 * 1.7e-5 / 22.0)

