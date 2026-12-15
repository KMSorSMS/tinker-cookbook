"""Unit tests for full-parity async RL training, binary_reward telemetry,
provenance metadata, and AReaL decoupled PPO numerical gradient equivalence."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz
import pytest
import tinker
import torch

from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl import train as train_mod
from tinker_cookbook.rl.data_processing import (
    compute_raw_rollout_metrics,
    scale_datum_advantages,
)
from tinker_cookbook.rl.dynamic_sampling import DynamicSamplingConfig, InfraOutageError
from tinker_cookbook.rl.train import (
    AsyncConfig,
    Config,
    StreamMinibatchConfig,
    do_async_training,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    RLDatasetBuilder,
    TokensWithLogprobs,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.utils.ml_log import dump_config


class _TaggedBuilder(EnvGroupBuilder):
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.step: int | None = None

    async def make_envs(self):
        return []

    def with_step(self, step: int) -> "_TaggedBuilder":
        self.step = step
        return self

    def logging_tags(self) -> list[str]:
        return [self.tag]


class _ListDataset(RLDataset):
    def __init__(self, batches: list[list[str]]) -> None:
        self._batches = batches
        self.completed: list[tuple[int, list[str], int]] = []

    def __len__(self) -> int:
        return len(self._batches)

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        return [_TaggedBuilder(tag) for tag in self._batches[index]]

    def on_batch_complete(
        self,
        batch_idx: int,
        builders: Sequence[EnvGroupBuilder],
        trajectory_groups: Sequence[TrajectoryGroup],
    ) -> None:
        tags = [b.logging_tags()[0] for b in builders]
        self.completed.append((batch_idx, tags, len(trajectory_groups)))


@chz.chz
class _StubDSBuilder(RLDatasetBuilder):
    async def __call__(self):
        return _ListDataset([]), None


def _make_tg(
    rewards: list[float],
    *,
    failed_flags: list[bool] | None = None,
    binary_rewards: list[float | None] | None = None,
) -> TrajectoryGroup:
    trajs = []
    metrics = []
    for i, _r in enumerate(rewards):
        trajs.append(
            Trajectory(
                transitions=[
                    Transition(
                        ob=tinker.ModelInput.from_ints([1, 2]),
                        ac=TokensWithLogprobs(tokens=[3, 4], maybe_logprobs=[-0.1, -0.2]),
                        reward=0.0,
                        episode_done=True,
                    )
                ],
                final_ob=tinker.ModelInput.from_ints([1, 2, 3, 4]),
            )
        )
        m: dict[str, Any] = {}
        if failed_flags is not None and failed_flags[i]:
            m["rollout_failed"] = 1.0
        if binary_rewards is not None and binary_rewards[i] is not None:
            m["binary_reward"] = binary_rewards[i]
        metrics.append(m)
    return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=list(rewards), metrics_G=metrics)


class _FakeTrainingClient:
    def __init__(self) -> None:
        self.init_sampler_calls = 0

    async def save_weights_and_get_sampling_client_async(self):
        self.init_sampler_calls += 1
        return "client:init_0"

    def create_sampling_client(self, path: str):
        return f"client:{path}"


class _RecordingLogger:
    store = None

    def __init__(self) -> None:
        self.logged: list[tuple[int, dict[str, Any]]] = []

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        self.logged.append((step, dict(metrics)))


class _RecordingCkptMgr:
    def __init__(self, *, periodic_every: int = 0) -> None:
        self.periodic_every = periodic_every
        self.periodic_saves: list[tuple[int, dict[str, Any]]] = []
        self.rolling_saves: list[tuple[int, dict[str, Any]]] = []

    def should_save_periodic(self, step: int) -> bool:
        return self.periodic_every > 0 and step % self.periodic_every == 0

    async def save_periodic_async(self, *, step: int, loop_state: dict[str, Any]) -> dict[str, str]:
        self.periodic_saves.append((step, dict(loop_state)))
        return {"sampler_path": f"sampler_{step}"}

    async def maybe_save_rolling_async(self, *, step: int, loop_state: dict[str, Any]) -> None:
        self.rolling_saves.append((step, dict(loop_state)))


def _make_async_config(tmp_path: Path, **overrides: Any) -> Config:
    defaults: dict[str, Any] = dict(
        learning_rate=1e-5,
        dataset_builder=_StubDSBuilder(),
        model_name="Qwen/Qwen3-8B",
        recipe_name="test_async",
        max_tokens=128,
        log_path=str(tmp_path),
        eval_every=0,
        save_every=0,
        num_groups_to_log=0,
        rollout_json_export=False,
        async_config=AsyncConfig(max_steps_off_policy=2, groups_per_batch=2),
    )
    defaults.update(overrides)
    return Config(**defaults)


def test_async_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="max_steps_off_policy"):
        _make_async_config(
            tmp_path, async_config=AsyncConfig(max_steps_off_policy=-1, groups_per_batch=2)
        ).validate()
    with pytest.raises(ConfigurationError, match="groups_per_batch"):
        _make_async_config(
            tmp_path, async_config=AsyncConfig(max_steps_off_policy=1, groups_per_batch=0)
        ).validate()
    with pytest.raises(ConfigurationError, match="max_inflight_groups"):
        _make_async_config(
            tmp_path,
            async_config=AsyncConfig(
                max_steps_off_policy=1, groups_per_batch=2, max_inflight_groups=-1
            ),
        ).validate()


@pytest.mark.asyncio
async def test_async_max_inflight_groups_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _ListDataset([[f"t{i}"] for i in range(12)])
    active = 0
    peak_active = 0
    four_active = asyncio.Event()

    async def _fake_rollout(sampling_client, builder, **kwargs):
        nonlocal active, peak_active
        del sampling_client, builder, kwargs
        active += 1
        peak_active = max(peak_active, active)
        if active >= 4:
            four_active.set()
        try:
            await asyncio.wait_for(four_active.wait(), timeout=0.5)
        except asyncio.TimeoutError:
            pass
        finally:
            active -= 1
        return _make_tg([1.0, 0.0])

    async def _fake_train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        return f"client:step_{i_batch + 1}", {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=2, max_inflight_groups=4
        ),
    )
    tc = _FakeTrainingClient()
    ckpt_mgr = _RecordingCkptMgr()
    logger = _RecordingLogger()

    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,
            num_batches=2,
            config=cfg,
            training_client=tc,  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=logger,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=ckpt_mgr,  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    assert peak_active == 4
    assert tc.init_sampler_calls == 1


@pytest.mark.asyncio
async def test_async_cursor_exceeds_end_batch_logs_raw_metrics_and_resumes_losslessly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 10 batches of 1 group each; alternating constant & mixed tasks.
    # end_batch=2 with groups_per_batch=2 requires 4 mixed groups -> must pull
    # well past dataset index 2 (up to index 7+) without truncating!
    batches = [
        ["t0_const"],
        ["t1_mix"],
        ["t2_const"],
        ["t3_mix"],
        ["t4_const"],
        ["t5_mix"],
        ["t6_const"],
        ["t7_mix"],
        ["t8_mix"],
        ["t9_mix"],
    ]
    ds = _ListDataset(batches)
    trained_tags: list[str] = []
    periodic_seen_extra: list[tuple[int, int, dict[str, Any] | None]] = []

    async def _fake_rollout(sampling_client, builder, **kwargs):
        del sampling_client
        # Workers must NEVER pre-filter constant rewards!
        assert kwargs.get("do_remove_constant_reward_groups") is False
        tag = builder.logging_tags()[0]
        await asyncio.sleep(0.005)
        if tag.endswith("_const"):
            return _make_tg([0.0, 0.0], binary_rewards=[0.0, 0.0])
        return _make_tg([0.8, 0.2], binary_rewards=[1.0, 0.0])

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
        start_batch=0,
        extra_loop_state=None,
        **kw,
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, groups, kw
        trained_tags.extend(b.logging_tags()[0] for b in builders)
        periodic_seen_extra.append((i_batch, start_batch, extra_loop_state))
        return f"client:step_{i_batch + 1}", {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

    cfg = _make_async_config(
        tmp_path,
        remove_constant_reward_groups=True,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=2, max_inflight_groups=1
        ),
    )
    logger = _RecordingLogger()
    ckpt_mgr = _RecordingCkptMgr()

    # Run 1: steps [0, 2)
    final_state = await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,
            num_batches=3,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=logger,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=ckpt_mgr,  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )

    assert len(logger.logged) == 2
    assert trained_tags == ["t1_mix", "t3_mix", "t5_mix", "t7_mix"]
    # Step 0 saw 4 raw groups (2 const + 2 mix) -> raw_effective_group_frac == 0.5,
    # raw_binary_reward_mean == (0+0 + 1+0 + 0+0 + 1+0)/8 == 0.25!
    step0_metrics = logger.logged[0][1]
    assert step0_metrics["env/all/raw_groups_sampled"] == 4.0
    assert step0_metrics["env/all/raw_effective_group_frac"] == pytest.approx(0.5)
    assert step0_metrics["env/all/raw_binary_reward_mean"] == pytest.approx(0.25)
    assert step0_metrics["env/all/raw_binary_reward_all_mean"] == pytest.approx(0.25)
    assert step0_metrics["time/step"] == step0_metrics["time/total"] == step0_metrics["time/sampling"]
    assert step0_metrics["async/raw_groups_finished"] == 4.0
    assert "async/queue_depth" in step0_metrics
    assert step0_metrics["async/stale_dropped"] == 0.0

    # Rolling save ran at step 1 (skipped on final batch step 2 == end_batch!)
    assert [s for s, _ in ckpt_mgr.rolling_saves] == [1]
    assert "ds_batch_cursor" in ckpt_mgr.rolling_saves[0][1]
    # Periodic checkpoint call received start_batch=0 and extra_loop_state with ds_batch_cursor
    assert periodic_seen_extra[0][1] == 0
    assert periodic_seen_extra[0][2] is not None
    assert "ds_batch_cursor" in periodic_seen_extra[0][2]
    assert final_state["batch"] == 2
    assert final_state["ds_batch_cursor"] >= 8

    # Run 2: resume from final_state for step [2, 3) -> must train on t8_mix, t9_mix (ZERO dup/skip!)
    ds2 = _ListDataset(batches)
    trained_tags.clear()
    final_state2 = await asyncio.wait_for(
        do_async_training(
            start_batch=2,
            end_batch=3,
            num_batches=3,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds2,
            ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
            initial_ds_batch_cursor=final_state["ds_batch_cursor"],
            resume_state=final_state,
        ),
        timeout=3.0,
    )
    assert trained_tags == ["t8_mix", "t9_mix"]
    assert final_state2["batch"] == 3


@pytest.mark.asyncio
async def test_async_stale_requeue_deque_priority_no_deadlock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _ListDataset([["t0_slow"], ["t1_fast"], ["t2_fresh"]])
    attempts: dict[str, int] = {}
    step0_done = asyncio.Event()
    trained_order: list[str] = []

    async def _fake_rollout(sampling_client, builder, **kwargs):
        del sampling_client, kwargs
        tag = builder.logging_tags()[0]
        attempts[tag] = attempts.get(tag, 0) + 1
        if tag == "t0_slow" and attempts[tag] == 1:
            # Delay first attempt until step 0 finishes so it arrives stale (1 - 0 > 0)
            await asyncio.wait_for(step0_done.wait(), timeout=2.0)
            await asyncio.sleep(0.01)
        else:
            await asyncio.sleep(0.005)
        return _make_tg([1.0, 0.0])

    async def _fake_train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, groups, kw
        trained_order.extend(b.logging_tags()[0] for b in builders)
        if i_batch == 0:
            step0_done.set()
        return f"client:step_{i_batch + 1}", {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=0, groups_per_batch=1, max_inflight_groups=2
        ),
    )
    logger = _RecordingLogger()

    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=3,
            num_batches=3,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=logger,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    # t0_slow was requeued via deque and retried cleanly without deadlock!
    assert attempts["t0_slow"] == 2
    assert set(trained_order) == {"t0_slow", "t1_fast", "t2_fresh"}
    total_stale = sum(m["async/stale_dropped"] for _, m in logger.logged)
    assert total_stale >= 1.0


@pytest.mark.asyncio
async def test_async_infra_circuit_breaker_and_bounded_rewinds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Part A: 1 permanently broken task is dropped after max_infra_rewinds=1 while healthy tasks train.
    ds_a = _ListDataset([["broken"], ["ok1"], ["ok2"], ["ok3"], ["ok4"]])
    broken_attempts = 0

    async def _rollout_a(sampling_client, builder, **kwargs):
        nonlocal broken_attempts
        del sampling_client, kwargs
        tag = builder.logging_tags()[0]
        await asyncio.sleep(0.005)
        if tag == "broken":
            broken_attempts += 1
            return _make_tg([0.0, 0.0], failed_flags=[True, True])
        return _make_tg([1.0, 0.0])

    async def _fake_train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        return f"client:step_{i_batch + 1}", {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _rollout_a)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)
    monkeypatch.setattr(
        Config,
        "effective_dynamic_sampling_config",
        lambda self: DynamicSamplingConfig(
            enabled=False,
            max_infra_rewinds=1,
            drop_failed_trajectories=True,
            infra_failure_group_frac=0.8,
            max_consecutive_infra_failures=5,
            infra_backoff_base_s=0.0,
        ),
    )

    cfg_a = _make_async_config(
        tmp_path / "part_a",
        drop_failed_trajectories=True,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=1, max_inflight_groups=1
        ),
    )
    logger_a = _RecordingLogger()
    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=4,
            num_batches=4,
            config=cfg_a,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds_a,
            ml_logger=logger_a,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    assert broken_attempts == 2  # initial + 1 rewind, then dropped!
    assert sum(m["env/all/raw_dropped_infra_groups"] for _, m in logger_a.logged) == 1.0

    # Part B: systemic outage trips InfraOutageError and cancels in-flight workers cleanly!
    ds_b = _ListDataset([[f"t{i}"] for i in range(10)])
    cancelled_cleanups = 0

    async def _rollout_outage(sampling_client, builder, **kwargs):
        nonlocal cancelled_cleanups
        del sampling_client, kwargs
        tag = builder.logging_tags()[0]
        if tag == "t3":
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled_cleanups += 1
                raise
        await asyncio.sleep(0.005)
        return None  # rollout failure

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _rollout_outage)
    monkeypatch.setattr(
        Config,
        "effective_dynamic_sampling_config",
        lambda self: DynamicSamplingConfig(
            enabled=False,
            max_infra_rewinds=2,
            drop_failed_trajectories=True,
            max_consecutive_infra_failures=3,
            infra_backoff_base_s=0.0,
        ),
    )
    cfg_b = _make_async_config(
        tmp_path / "part_b",
        drop_failed_trajectories=True,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=1, max_inflight_groups=4
        ),
    )
    ckpt_b = _RecordingCkptMgr()
    with pytest.raises(InfraOutageError):
        await asyncio.wait_for(
            do_async_training(
                start_batch=0,
                end_batch=2,
                num_batches=2,
                config=cfg_b,
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=ds_b,
                ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                checkpoint_mgr=ckpt_b,  # type: ignore[arg-type]
            ),
            timeout=3.0,
        )
    assert cancelled_cleanups == 1
    assert ckpt_b.rolling_saves == []


@pytest.mark.asyncio
async def test_async_on_batch_complete_on_sampling_client_update_and_clean_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _ListDataset([[f"t{i}"] for i in range(8)])
    worker_cleanups = 0
    slow_started = asyncio.Event()

    async def _fake_rollout(sampling_client, builder, **kwargs):
        nonlocal worker_cleanups
        del sampling_client, kwargs
        tag = builder.logging_tags()[0]
        if tag in ("t2", "t3"):
            slow_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                worker_cleanups += 1
                raise
        await asyncio.sleep(0.005)
        return _make_tg([1.0, 0.0])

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
        on_sampling_client_update=None,
        **kw,
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        if i_batch == 0:
            # Skip zero-adv on step 0: weights unchanged!
            return current_sampling_client, {"optim/skipped_zero_adv": 1.0}
        await asyncio.wait_for(slow_started.wait(), timeout=1.0)
        new_client = f"client:step_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_client, i_batch + 1)
        return new_client, {"optim/grad_norm": 0.2}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

    updates: list[tuple[Any, int]] = []
    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=1, max_inflight_groups=4
        ),
    )

    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,
            num_batches=2,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
            on_sampling_client_update=lambda c, step: updates.append((c, step)),
        ),
        timeout=3.0,
    )

    # Initial update at step 0, NO update on skipped step 0->1, update on trained step 1->2
    assert updates == [("client:init_0", 0), ("client:step_2", 2)]
    # on_batch_complete called on both steps: empty on skipped step 0, populated on step 1
    assert ds.completed[0] == (0, [], 0)
    assert ds.completed[1][0] == 1 and ds.completed[1][2] == 1
    # In-flight slow workers were cleanly cancelled and ran finally: teardown!
    assert worker_cleanups >= 1


@pytest.mark.asyncio
async def test_async_with_stream_minibatch_preserves_filtering_and_hooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = _ListDataset([["c0_const"], ["m1_mix"], ["m2_mix"], ["m3_mix"]])
    updates: list[tuple[Any, int]] = []

    async def _fake_rollout(sampling_client, builder, **kwargs):
        del sampling_client
        assert kwargs.get("do_remove_constant_reward_groups") is False
        tag = builder.logging_tags()[0]
        await asyncio.sleep(0.005)
        if tag.endswith("_const"):
            return _make_tg([0.0, 0.0])
        return _make_tg([1.0, 0.0])

    async def _fake_stream_train(
        config,
        i_batch,
        trajectory_groups_queue,
        training_client,
        checkpoint_mgr,
        kl_ref,
        tokenizer,
        trajectory_group_filter,
        *,
        current_sampling_client=None,
        start_batch=0,
        extra_loop_state_fn=None,
        on_sampling_client_update=None,
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, current_sampling_client
        assert start_batch == 0
        assert extra_loop_state_fn is not None
        accepted = []
        while len(accepted) < 2:
            item = await trajectory_groups_queue.get()
            if trajectory_group_filter(item):
                accepted.append(item)
        assert "ds_batch_cursor" in extra_loop_state_fn()
        new_client = f"client:stream_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_client, i_batch + 1)
        return new_client, {"optim/grad_norm": 0.1}, accepted

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(
        train_mod, "do_train_step_streaming_and_get_sampling_client", _fake_stream_train
    )

    cfg = _make_async_config(
        tmp_path,
        remove_constant_reward_groups=True,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=2, max_inflight_groups=2
        ),
        stream_minibatch_config=StreamMinibatchConfig(groups_per_batch=2, num_minibatches=1),
    )
    logger = _RecordingLogger()

    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=1,
            num_batches=1,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=logger,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
            on_sampling_client_update=lambda c, step: updates.append((c, step)),
        ),
        timeout=3.0,
    )
    assert updates == [("client:init_0", 0), ("client:stream_1", 1)]
    assert len(ds.completed) == 1 and ds.completed[0][2] == 2
    assert logger.logged[0][1]["env/all/raw_effective_groups"] == 2.0


def test_compute_raw_rollout_metrics_binary_reward() -> None:
    # 1. Valid solved (1.0), valid unscored policy overflow (missing -> 0.0!),
    # valid failed test (0.0), and infra failed (missing -> 0.0).
    g1 = _make_tg(
        [1.0, 0.0, 0.25, 0.0],
        failed_flags=[False, False, False, True],
        binary_rewards=[1.0, None, 0.0, None],
    )
    m_drop = compute_raw_rollout_metrics([g1], drop_failed_trajectories=True)
    # Valid trajectories are [1.0, 0.0, 0.0] -> 1/3 (no survivorship bias!)
    assert m_drop["env/all/raw_binary_reward_mean"] == pytest.approx(1.0 / 3.0)
    assert m_drop["env/all/raw_binary_reward_all_mean"] == pytest.approx(0.25)

    m_keep = compute_raw_rollout_metrics([g1], drop_failed_trajectories=False)
    assert m_keep["env/all/raw_binary_reward_mean"] == pytest.approx(0.25)
    assert m_keep["env/all/raw_binary_reward_all_mean"] == pytest.approx(0.25)

    # 2. Absent when no trajectory carries binary_reward
    g_no_bin = _make_tg([1.0, 0.0])
    m2 = compute_raw_rollout_metrics([g_no_bin], drop_failed_trajectories=True)
    assert "env/all/raw_binary_reward_mean" not in m2
    assert "env/all/raw_binary_reward_all_mean" not in m2


def test_provenance_config_fields_serialize_cleanly(tmp_path: Path) -> None:
    cfg = _make_async_config(
        tmp_path,
        chat_template_kwargs={"enable_thinking": False},
        renderer_thinking_retention="all",
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=8, max_inflight_groups=12
        ),
    )
    dumped = dump_config(cfg)
    roundtrip = json.loads(json.dumps(dumped))
    assert roundtrip["chat_template_kwargs"] == {"enable_thinking": False}
    assert roundtrip["renderer_thinking_retention"] == "all"
    assert roundtrip["async_config"]["max_inflight_groups"] == 12


def test_importance_sampling_mis_token_high_matches_areal_decoupled_ppo_gradients() -> None:
    """Verify numerical equivalence (< 1e-6 in loss and dL/dlogprob) between:

    1. Verbatim Michaelsqj/AReaL@dc7eb48d ``ppo_actor_loss_fn``
       (``use_decoupled_loss=True``, ``behav_imp_weight_cap=5.0``, ``eps_clip=0.4``,
       ``ppo_n_minibatches=1``, original ``loss_mask_count`` denominator).
    2. ``tinker_cookbook.rl.data_processing.scale_datum_advantages(data_D, 1.0 / N_orig)``
       (``normalize_loss_by_active_tokens=True``) paired with an inline reproduction of
       Miles's ``importance_sampling`` + ``mis_token_high=5.0`` loss formula (Miles lives
       in a separate repo/venv and is not an installed dependency of ``tinker-cookbook``).
    """
    torch.manual_seed(42)
    cap = 5.0
    eps_clip = 0.4

    # Construct 3 variable-length sequences containing:
    # - prompt tokens (mask=0)
    # - very small ratio tokens (w ~ 0.002, MUST NOT be masked since no lower bound)
    # - in-bounds tokens (w in [0.5, 4.95])
    # - exact boundary token (w == 5.0)
    # - above-cap tokens (w in [5.05, 25.0] AND extreme exp(100) overflow test!)
    # - positive, negative, and zero advantages
    old_lp_seqs = [
        torch.tensor([0.0, 0.0, -5.0, -2.0, -2.0, -2.0, -10.0], dtype=torch.float32),
        torch.tensor([0.0, -3.0, -1.5, -2.5, -1.0], dtype=torch.float32),
        torch.tensor([0.0, -2.0, -2.0, -4.0], dtype=torch.float32),
    ]
    deltas_seqs = [
        torch.tensor([0.0, 0.0, -6.2, -0.3, 1.59, 1.62, 100.0], dtype=torch.float32),
        torch.tensor([0.0, 0.8, 1.609, 1.610, -0.5], dtype=torch.float32),
        torch.tensor([0.0, 0.0, 1.2, 2.0], dtype=torch.float32),
    ]
    mask_seqs = [
        torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
    ]
    adv_seqs = [
        torch.tensor([0.0, 0.0, 1.25, -0.75, 0.5, 2.0, -1.5], dtype=torch.float32),
        torch.tensor([0.0, -1.1, 0.9, 1.4, -0.4], dtype=torch.float32),
        torch.tensor([0.0, 0.0, 0.6, -0.8], dtype=torch.float32),
    ]

    # --- Path 1: Verbatim Michaelsqj/AReaL@dc7eb48d ppo_actor_loss_fn ---
    lp_areal = [(old + d).clone().detach().requires_grad_(True) for old, d in zip(old_lp_seqs, deltas_seqs)]
    orig_token_count = sum(int((m > 0).sum().item()) for m in mask_seqs)
    assert orig_token_count == 12

    areal_sum = torch.tensor(0.0, dtype=torch.float32)
    for lp, old_lp, mask, adv in zip(lp_areal, old_lp_seqs, mask_seqs, adv_seqs):
        loss_mask = mask.bool()
        prox_lp = lp.detach()  # ppo_n_minibatches=1 -> theta == theta_prox
        ratio = torch.where(loss_mask, torch.exp(lp - prox_lp), torch.zeros_like(lp))
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)
        pg_loss = torch.max(-adv * ratio, -adv * clipped_ratio)

        behav_kl = prox_lp - old_lp
        behav_imp_weight = torch.where(loss_mask, behav_kl.clamp(max=80.0).exp(), torch.zeros_like(lp))
        behav_mask = (behav_imp_weight <= cap) & loss_mask
        behav_imp_weight = torch.where(behav_mask, behav_imp_weight, torch.zeros_like(lp))

        areal_sum = areal_sum + torch.where(loss_mask, pg_loss * behav_imp_weight, torch.zeros_like(lp)).sum()
    areal_loss = areal_sum / float(orig_token_count)
    areal_loss.backward()

    # --- Path 2: tinker-cookbook scale_datum_advantages + Miles importance_sampling + mis_token_high=5.0 ---
    datums = [
        tinker.Datum(
            model_input=tinker.ModelInput.from_ints(list(range(len(m)))),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_torch(torch.arange(len(m))),
                "logprobs": tinker.TensorData.from_torch(old_lp),
                "advantages": tinker.TensorData.from_torch(adv),
                "mask": tinker.TensorData.from_torch(m),
            },
        )
        for old_lp, adv, m in zip(old_lp_seqs, adv_seqs, mask_seqs)
    ]
    scaled_datums = scale_datum_advantages(datums, 1.0 / float(orig_token_count))
    lp_miles = [(old + d).clone().detach().requires_grad_(True) for old, d in zip(old_lp_seqs, deltas_seqs)]

    miles_loss = torch.tensor(0.0, dtype=torch.float32)
    for lp, datum in zip(lp_miles, scaled_datums):
        old_lp = datum.loss_fn_inputs["logprobs"].to_torch()
        adv_scaled = datum.loss_fn_inputs["advantages"].to_torch()
        mask = datum.loss_fn_inputs["mask"].to_torch()
        # Exact Miles _apply_mis_masks (mis_token_high=5.0, mis_token_low=None)
        with torch.no_grad():
            active = (mask > 0) & (adv_scaled != 0)
            delta_det = lp.detach().to(torch.float64) - old_lp.to(torch.float64)
            tok_ratio = torch.exp(delta_det.clamp(-20.0, 20.0))
            in_bounds = tok_ratio <= cap
            eff_mask = torch.where(active, mask * in_bounds.to(mask.dtype), mask)
        # Exact Miles importance_sampling_loss_function with _safe_masked_delta
        safe_delta = torch.where(eff_mask > 0, lp - old_lp, torch.zeros_like(lp))
        ratio = torch.exp(safe_delta)
        miles_loss = miles_loss - (ratio * adv_scaled * eff_mask).sum()
    miles_loss.backward()

    assert torch.isfinite(areal_loss)
    assert torch.isfinite(miles_loss)
    assert abs(float(miles_loss.item()) - float(areal_loss.item())) < 1e-6
    for g_a, g_m in zip(lp_areal, lp_miles):
        assert g_a.grad is not None and g_m.grad is not None
        assert torch.isfinite(g_m.grad).all()
        assert float((g_m.grad - g_a.grad).abs().max().item()) < 1e-6
    # Specifically verify the extreme delta=100.0 outlier token got exact 0.0 gradient (no NaN!)
    assert float(lp_miles[0].grad[-1].item()) == 0.0
    # And the very small ratio token (delta=-6.2, w~0.002) was NOT masked (nonzero grad!)
    assert float(lp_miles[0].grad[2].item()) != 0.0


@pytest.mark.asyncio
async def test_verifiers_cli_wires_async_config_provenance_and_sampler_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from tinker_cookbook.recipes.verifiers_rl import train as vf_train

    captured: dict[str, Any] = {}

    async def _fake_train_main(config, rollout_executor=None, on_sampling_client_update=None):
        del rollout_executor
        captured["config"] = config
        captured["on_sampling_client_update"] = on_sampling_client_update

    class _FakeEnv:
        class _Serving:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

        def serving(self):
            return self._Serving()

    monkeypatch.setattr(vf_train.train, "main", _fake_train_main)
    monkeypatch.setattr(vf_train, "_discover_server_max_model_len", lambda *a, **kw: None)

    cli_cfg = vf_train.CLIConfig(
        model_name="Qwen/Qwen3-8B",
        vf_env_id="dummy-env",
        groups_per_batch=4,
        group_size=2,
        async_max_steps_off_policy=2,
        async_max_inflight_groups=6,
        chat_template_kwargs='{"enable_thinking": false}',
        renderer_thinking_retention="all",
        log_path=str(tmp_path / "run"),
        behavior_if_log_dir_exists="delete",
    )
    await vf_train.cli_main(cli_cfg, env=_FakeEnv())  # type: ignore[arg-type]

    cfg = captured["config"]
    assert cfg.async_config == AsyncConfig(
        max_steps_off_policy=2, groups_per_batch=4, max_inflight_groups=6
    )
    assert cfg.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.renderer_thinking_retention == "all"
    cb = captured["on_sampling_client_update"]
    assert callable(cb)
    # Callback updates generate_server monotonically without raising
    cb(SimpleNamespace(), 0)
    cb(SimpleNamespace(), 1)


@pytest.mark.asyncio
async def test_compute_full_batch_metrics_fires_on_sampling_client_update_before_post_kl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: on_sampling_client_update must fire immediately upon creating the new
    sampling client — strictly BEFORE compute_post_kl runs."""
    order: list[str] = []

    async def _fake_save_and_get(tc, cm, i_batch, start_batch, *, extra_loop_state=None):
        del tc, cm, start_batch, extra_loop_state
        order.append(f"save_sampler:{i_batch}")
        return f"client:{i_batch}", {}

    async def _fake_post_kl(data_D, sampling_client):
        del data_D
        order.append(f"post_kl:{sampling_client}")
        return {"kl_post_update": 0.01}

    monkeypatch.setattr(train_mod, "save_checkpoint_and_get_sampling_client", _fake_save_and_get)
    monkeypatch.setattr(train_mod, "compute_post_kl", _fake_post_kl)

    sc, metrics = await train_mod.compute_full_batch_metrics_and_get_sampling_client(
        training_client=None,  # type: ignore[arg-type]
        checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        i_batch=5,
        data_D=[],
        training_logprobs_D=[],
        do_compute_post_kl=True,
        on_sampling_client_update=lambda c, step: order.append(f"notify:{c}:{step}"),
    )
    assert sc == "client:5"
    assert metrics["kl_post_update"] == 0.01
    assert order == ["save_sampler:5", "notify:client:5:5", "post_kl:client:5"]


@pytest.mark.asyncio
async def test_async_pending_limit_backpressure_caps_inflight_and_queued(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-1: dataloader_loop must respect pending_limit = max(workers, (K+1)*gpb)
    so fast workers cannot flood trajectory_groups_queue during a slow train step."""
    ds = _ListDataset([[f"t{i}"] for i in range(20)])
    launched = 0
    in_train = asyncio.Event()
    release_train = asyncio.Event()

    async def _fast_rollout(sampling_client, builder, **kwargs):
        nonlocal launched
        del sampling_client, builder, kwargs
        launched += 1
        await asyncio.sleep(0.002)
        return _make_tg([1.0, 0.0])

    async def _slow_train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups,
        *, on_sampling_client_update=None, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        if i_batch == 0:
            in_train.set()
            await asyncio.wait_for(release_train.wait(), timeout=2.0)
        new_c = f"client:step_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_c, i_batch + 1)
        return new_c, {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fast_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _slow_train_step)

    # K=1, gpb=1, workers=1 -> pending_limit = max(1, (1+1)*1) = 2!
    # Step 0 consumes 1 group, then while step 0 is stalled in train_step, at most
    # 2 more groups may be launched (total launched <= 1 + 2 = 3, NOT all 20!).
    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=1, groups_per_batch=1, max_inflight_groups=1
        ),
    )

    async def _monitor_and_release() -> int:
        await asyncio.wait_for(in_train.wait(), timeout=1.0)
        await asyncio.sleep(0.05)  # plenty of time for unconstrained workers to flood 20 tasks
        count_during_stall = launched
        release_train.set()
        return count_during_stall

    mon_task = asyncio.create_task(_monitor_and_release())
    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,
            num_batches=2,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    count_during_stall = await mon_task
    assert count_during_stall <= 3


@pytest.mark.asyncio
async def test_async_chronically_stale_straggler_demoted_and_dropped_permanently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-2: A chronically slow task that arrives stale repeatedly is demoted behind
    fresh tasks and permanently dropped once cancel_count > max_straggler_rewinds."""
    ds = _ListDataset(
        [[f"fast{i}"] for i in range(8)]
    )
    ds._batches.insert(0, ["poison_slow"])
    poison_attempts = 0
    step_events = [asyncio.Event() for _ in range(9)]

    async def _rollout(sampling_client, builder, **kwargs):
        nonlocal poison_attempts
        del sampling_client, kwargs
        tag = builder.logging_tags()[0]
        if tag == "poison_slow":
            poison_attempts += 1
            # Stall past step (start_step + 1) so i_batch >= start_step + 2 > max_steps_off_policy(1)!
            start_step = getattr(builder, "step", 0) or 0
            await asyncio.wait_for(step_events[start_step + 1].wait(), timeout=2.0)
            await asyncio.sleep(0.002)
            return _make_tg([1.0, 0.0])
        await asyncio.sleep(0.015)
        return _make_tg([1.0, 0.0])

    async def _train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups,
        *, on_sampling_client_update=None, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        new_c = f"client:step_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_c, i_batch + 1)
        if i_batch < len(step_events):
            step_events[i_batch].set()
        return new_c, {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _train_step)

    cfg = _make_async_config(
        tmp_path,
        dynamic_sampling_max_straggler_rewinds=1,
        async_config=AsyncConfig(
            max_steps_off_policy=1, groups_per_batch=1, max_inflight_groups=2
        ),
    )
    logger = _RecordingLogger()

    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=8,
            num_batches=8,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=logger,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    # Attempt 1 -> stale (cancel_count=1 <= 1, demoted behind fresh);
    # Attempt 2 -> stale (cancel_count=2 > 1, permanently dropped!).
    assert poison_attempts == 2
    assert sum(m["async/stale_dropped_permanent"] for _, m in logger.logged) == 1.0


@pytest.mark.asyncio
async def test_async_stream_minibatch_final_batch_not_reordered_behind_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-3: Exact-sized dataset under stream_minibatch must complete its final step
    even when _Shutdown is already queued immediately behind the last valid group."""
    ds = _ListDataset([["m0"], ["m1"]])  # exact 1 batch of 2 groups!
    trained_steps: list[int] = []

    async def _fast_rollout(sampling_client, builder, **kwargs):
        del sampling_client, builder, kwargs
        return _make_tg([1.0, 0.0])

    async def _real_order_stream_train(
        config,
        i_batch,
        trajectory_groups_queue,
        training_client,
        checkpoint_mgr,
        kl_ref,
        tokenizer,
        trajectory_group_filter,
        *,
        current_sampling_client=None,
        start_batch=0,
        extra_loop_state_fn=None,
        on_sampling_client_update=None,
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, current_sampling_client
        del start_batch, extra_loop_state_fn
        # Sleep briefly so all workers finish AND push _Shutdown onto trajectory_groups_queue
        # BEFORE we start dequeuing — if training_loop had peeked and re-enqueued the first
        # item behind _Shutdown, this step would hit _Shutdown early and drop the batch!
        await asyncio.sleep(0.03)
        accepted = []
        while len(accepted) < 2:
            item = await trajectory_groups_queue.get()
            if isinstance(item, train_mod._Shutdown):
                return None
            if trajectory_group_filter(item):
                accepted.append(item)
        trained_steps.append(i_batch)
        new_c = f"client:s_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_c, i_batch + 1)
        return new_c, {"optim/grad_norm": 0.1}, accepted

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fast_rollout)
    monkeypatch.setattr(
        train_mod, "do_train_step_streaming_and_get_sampling_client", _real_order_stream_train
    )

    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=2, max_inflight_groups=2
        ),
        stream_minibatch_config=StreamMinibatchConfig(groups_per_batch=2, num_minibatches=1),
    )
    final_state = await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,  # asks for 2 steps, dataset has exactly 1 batch -> must train step 0!
            num_batches=2,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[],
            dataset=ds,
            ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    assert trained_steps == [0]
    assert final_state["batch"] == 1


@pytest.mark.asyncio
async def test_async_eval_every_fires_on_final_end_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-4: evaluation_loop mailbox must drain the final end_batch evaluation before exiting."""
    ds = _ListDataset([["t0"], ["t1"], ["t2"], ["t3"]])
    eval_steps_seen: list[int] = []

    async def _fast_rollout(sampling_client, builder, **kwargs):
        del sampling_client, builder, kwargs
        await asyncio.sleep(0.005)
        return _make_tg([1.0, 0.0])

    async def _train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups,
        *, on_sampling_client_update=None, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, kw
        new_c = f"client:step_{i_batch + 1}"
        if on_sampling_client_update is not None:
            on_sampling_client_update(new_c, i_batch + 1)
        return new_c, {"optim/grad_norm": 0.1}

    async def _fake_evals(evaluators, sampling_client, config, step, *, store=None):
        del evaluators, sampling_client, config, store
        eval_steps_seen.append(step)
        return {"eval/score": float(step)}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fast_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _train_step)
    monkeypatch.setattr(train_mod, "run_evaluations_parallel", _fake_evals)

    cfg = _make_async_config(
        tmp_path,
        eval_every=2,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=1, max_inflight_groups=1
        ),
    )
    await asyncio.wait_for(
        do_async_training(
            start_batch=0,
            end_batch=2,
            num_batches=2,
            config=cfg,
            training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
            kl_reference_client=None,
            evaluators=[object()],  # type: ignore[list-item]
            dataset=ds,
            ml_logger=_RecordingLogger(),  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
        ),
        timeout=3.0,
    )
    # Must have evaluated BOTH initial step 0 AND final step 2 == end_batch!
    assert eval_steps_seen == [0, 2]

@pytest.mark.asyncio
async def test_save_checkpoint_async_offloads_record_write_off_event_loop(
    tmp_path: Path,
) -> None:
    import threading
    from unittest.mock import AsyncMock, MagicMock

    from tinker_cookbook import checkpoint_utils

    started = threading.Event()
    release = threading.Event()

    class _SlowStore:
        def __init__(self) -> None:
            self.records: list[dict] = []

        def write_checkpoint(self, record: dict) -> None:
            started.set()
            release.wait(timeout=5.0)
            self.records.append(record)

    fake_future = MagicMock()
    fake_result = MagicMock(path="tinker://sess/weights/000010")
    fake_future.result_async = AsyncMock(return_value=fake_result)
    fake_client = MagicMock()
    fake_client.save_state_async = AsyncMock(return_value=fake_future)

    store = _SlowStore()
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    try:
        save_task = asyncio.create_task(
            checkpoint_utils.save_checkpoint_async(
                fake_client,
                name="000010",
                log_path=str(tmp_path),
                loop_state={"batch": 10},
                kind="state",
                store=store,  # type: ignore[arg-type]
            )
        )
        await asyncio.to_thread(started.wait, 5.0)
        await asyncio.sleep(0.10)
        ticks_during_write = ticks
        release.set()
        await save_task
    finally:
        done.set()
        await tick_task

    assert ticks_during_write >= 4
    assert len(store.records) == 1
    assert store.records[0]["name"] == "000010"


@pytest.mark.asyncio
async def test_checkpoint_manager_rolling_and_file_fallback_offload_off_event_loop(
    tmp_path: Path,
) -> None:
    import json
    from unittest.mock import AsyncMock, MagicMock

    from tinker_cookbook import checkpoint_utils

    # 1. store=None fallback writes checkpoints.jsonl via asyncio.to_thread
    fake_future = MagicMock()
    fake_future.result_async = AsyncMock(return_value=MagicMock(path="tinker://sess/weights/000020"))
    fake_client = MagicMock()
    fake_client.save_state_async = AsyncMock(return_value=fake_future)

    await checkpoint_utils.save_checkpoint_async(
        fake_client,
        name="000020",
        log_path=str(tmp_path),
        loop_state={"batch": 20},
        kind="state",
        store=None,
    )
    rows = [json.loads(ln) for ln in (tmp_path / "checkpoints.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["name"] == "000020"

    # 2. CheckpointManager._finish_rolling_save_async also offloads record append
    import threading

    started = threading.Event()
    release = threading.Event()

    class _SlowStore:
        def __init__(self) -> None:
            self.records: list[dict] = []

        def write_checkpoint(self, record: dict) -> None:
            started.set()
            release.wait(timeout=5.0)
            self.records.append(record)

    slow_store = _SlowStore()
    mgr = checkpoint_utils.CheckpointManager(
        training_client=fake_client,
        service_client=MagicMock(),
        log_path=str(tmp_path),
        save_every=20,
        rolling_save_every=10,
        store=slow_store,  # type: ignore[arg-type]
    )
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    try:
        task = asyncio.create_task(
            mgr._finish_rolling_save_async("000010", fake_future, {"batch": 10})
        )
        await asyncio.to_thread(started.wait, 5.0)
        await asyncio.sleep(0.08)
        ticks_during = ticks
        release.set()
        await task
    finally:
        done.set()
        await tick_task

    assert ticks_during >= 3
    assert len(slow_store.records) == 1 and slow_store.records[0]["rolling"] is True


def test_fsspec_storage_and_multiplex_logger_thread_safety() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tinker_cookbook.stores.storage import FsspecStorage
    from tinker_cookbook.utils.ml_log import Logger, MultiplexLogger

    # In-memory fake fsspec filesystem
    class _MemFS:
        protocol = "mem"

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._files: dict[str, bytes] = {}

        def mkdirs(self, path: str, exist_ok: bool = True) -> None:
            return

        def cat_file(self, path: str) -> bytes:
            with self._lock:
                if path not in self._files:
                    raise FileNotFoundError(path)
                return self._files[path]

        def pipe_file(self, path: str, data: bytes) -> None:
            with self._lock:
                self._files[path] = data

        def exists(self, path: str) -> bool:
            with self._lock:
                return path in self._files

        def rm_file(self, path: str) -> None:
            with self._lock:
                self._files.pop(path, None)

    storage = FsspecStorage(_MemFS(), root="run")
    try:
        def worker(idx: int) -> None:
            for j in range(25):
                storage.append("metrics.jsonl", f"{idx}:{j}\n".encode())
                if j % 5 == 0:
                    storage.flush()

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(worker, i) for i in range(6)]
            for f in futs:
                f.result()
        storage.flush()
        lines = storage.read("metrics.jsonl").decode().splitlines()
        assert len(lines) == 150
    finally:
        storage.close()

    # Verify MultiplexLogger serializes concurrent log_metrics calls
    in_flight = 0
    overlap = False

    class _CheckingLogger(Logger):
        def log_hparams(self, config) -> None:
            return

        def log_metrics(self, metrics, step=None) -> None:
            nonlocal in_flight, overlap
            in_flight += 1
            if in_flight > 1:
                overlap = True
            import time

            time.sleep(0.005)
            in_flight -= 1

    mux = MultiplexLogger([_CheckingLogger()])
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(mux.log_metrics, {"x": i}, i) for i in range(20)]
        for f in futs:
            f.result()
    assert not overlap


@pytest.mark.asyncio
async def test_aget_logtree_scope_offloads_persistence_off_event_loop(
    tmp_path: Path,
) -> None:
    import threading

    from tinker_cookbook.rl.train import _aget_logtree_scope
    from tinker_cookbook.utils import logtree

    started = threading.Event()
    release = threading.Event()

    class _SlowStore:
        def __init__(self) -> None:
            self.written: list[tuple[int, str]] = []

        def write_logtree(self, iteration: int, data: dict, base_name: str = "train") -> None:
            started.set()
            release.wait(timeout=5.0)
            self.written.append((iteration, base_name))

    store = _SlowStore()
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    try:
        async def _run_scope() -> None:
            async with _aget_logtree_scope(
                output_dir=tmp_path / "iter0",
                num_groups_to_log=1,
                f_name="eval_test",
                scope_name="Eval 0",
                iteration=0,
                store=store,  # type: ignore[arg-type]
            ):
                logtree.log_text("hello eval")

        task = asyncio.create_task(_run_scope())
        await asyncio.to_thread(started.wait, 5.0)
        await asyncio.sleep(0.08)
        ticks_during = ticks
        release.set()
        await task
    finally:
        done.set()
        await tick_task

    assert ticks_during >= 3
    assert (tmp_path / "iter0" / "eval_test.html").is_file()
    assert store.written == [(0, "eval_test")]


@pytest.mark.asyncio
async def test_async_training_step_end_io_offloads_and_preserves_contextvar_and_error_counter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import threading
    from contextvars import ContextVar

    from tinker_cookbook.rl.rollouts import RolloutErrorCounter

    marker_ctx: ContextVar[str | None] = ContextVar("marker_ctx", default=None)
    token = marker_ctx.set("propagated-tracker")
    main_tid = threading.get_ident()
    seen_on_batch_tid: list[int] = []
    seen_ctx_val: list[str | None] = []
    seen_log_tid: list[int] = []
    io_started = threading.Event()
    io_release = threading.Event()

    class _SlowBatchDataset(_ListDataset):
        def on_batch_complete(self, batch_idx, builders, trajectory_groups) -> None:
            seen_on_batch_tid.append(threading.get_ident())
            seen_ctx_val.append(marker_ctx.get())
            super().on_batch_complete(batch_idx, builders, trajectory_groups)

    class _SlowLogger(_RecordingLogger):
        def log_metrics(self, metrics, step=None) -> None:
            seen_log_tid.append(threading.get_ident())
            if step == 0:
                io_started.set()
                io_release.wait(timeout=5.0)
            super().log_metrics(metrics, step=step)

    ds = _SlowBatchDataset([[f"t{i}"] for i in range(6)])
    error_counter = RolloutErrorCounter()

    async def _fake_rollout(sampling_client, builder, **kwargs):
        del sampling_client, kwargs
        await asyncio.sleep(0.005)
        return _make_tg([1.0, 0.0], failed_flags=[False, True])

    async def _fake_train_step(
        config, i_batch, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups, **kw
    ):
        del config, training_client, checkpoint_mgr, kl_ref, tokenizer, builders, groups
        return kw.get("current_sampling_client"), {"optim/grad_norm": 0.1}

    monkeypatch.setattr(train_mod, "do_group_rollout_and_filter_constant_reward", _fake_rollout)
    monkeypatch.setattr(train_mod, "do_train_step_and_get_sampling_client", _fake_train_step)

    cfg = _make_async_config(
        tmp_path,
        async_config=AsyncConfig(
            max_steps_off_policy=2, groups_per_batch=1, max_inflight_groups=4
        ),
    )
    rec_logger = _SlowLogger()
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            # Continuously mutate error_counter on event loop while worker thread logs metrics.
            error_counter._counts[f"dyn_err_{ticks % 7}"] = ticks
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    try:
        train_task = asyncio.create_task(
            do_async_training(
                start_batch=0,
                end_batch=1,
                num_batches=1,
                config=cfg,
                training_client=_FakeTrainingClient(),  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=ds,
                ml_logger=rec_logger,  # type: ignore[arg-type]
                tokenizer=None,  # type: ignore[arg-type]
                error_counter=error_counter,
                checkpoint_mgr=_RecordingCkptMgr(),  # type: ignore[arg-type]
            )
        )
        await asyncio.to_thread(io_started.wait, 5.0)
        t0_ticks = ticks
        await asyncio.sleep(0.08)
        ticks_during_log = ticks - t0_ticks
        io_release.set()
        await asyncio.wait_for(train_task, timeout=5.0)
    finally:
        done.set()
        await tick_task
        marker_ctx.reset(token)

    assert ticks_during_log >= 3
    assert seen_on_batch_tid and seen_on_batch_tid[0] != main_tid
    assert seen_log_tid and seen_log_tid[0] != main_tid
    assert seen_ctx_val == ["propagated-tracker"]

