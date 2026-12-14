from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
import tinker

from tinker_cookbook.checkpoint_utils import CheckpointManager
from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer
from tinker_cookbook.rl.advantages import AdvantageConfig, compute_group_turn_advantages
from tinker_cookbook.rl.dynamic_sampling import (
    DynamicSamplingConfig,
    DynamicSamplingPool,
    InfraOutageError,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    TokensWithLogprobs,
    Trajectory,
    TrajectoryGroup,
    Transition,
)


class _DummyBuilder(EnvGroupBuilder):
    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.step = 0

    async def make_envs(self):
        return []

    def logging_tags(self) -> list[str]:
        return [f"task-{self.idx}"]


class _DummyDataset(RLDataset):
    def __init__(self, n_batches: int = 10, gpb: int = 4) -> None:
        self._batches = [
            [_DummyBuilder(b * gpb + o) for o in range(gpb)]
            for b in range(n_batches)
        ]

    def __len__(self) -> int:
        return len(self._batches)

    def get_batch(self, index: int):
        return self._batches[index]


def _make_tg(rewards: list[float], *, failed: bool = False) -> TrajectoryGroup:
    trajs = []
    metrics = []
    for _ in rewards:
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
        metrics.append({"rollout_failed": 1.0} if failed else {})
    return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=rewards, metrics_G=metrics)


@pytest.mark.asyncio
async def test_dynamic_sampling_infra_circuit_breaker_rewinds_without_burning():
    ds = _DummyDataset(n_batches=6, gpb=4)
    cfg = DynamicSamplingConfig(
        enabled=True,
        max_groups_multiplier=6,
        max_inflight_groups=4,
        drop_failed_trajectories=True,
        infra_failure_group_frac=0.8,
        max_consecutive_infra_failures=3,
        infra_backoff_base_s=0.0,
    )
    pool = DynamicSamplingPool(ds, cfg)

    async def all_failed_rollout(builder, seq_idx):
        return _make_tg([0.0, 0.0, 0.0, 0.0], failed=True), 0.1

    with pytest.raises(InfraOutageError):
        await pool.sample_step(0, all_failed_rollout)

    # All pulled entries must be rewound cleanly into _buffer with cancel_count=0
    state = pool.state_dict()
    assert len(state["ds_buffered_refs"]) >= 4
    assert all(ref[2] == 0 for ref in state["ds_buffered_refs"])


@pytest.mark.asyncio
async def test_tinker_generate_preserves_http_400_and_advertises_max_model_len():
    class _Fake400(Exception):
        status_code = 400

    fake_client = MagicMock()
    fake_client.sample_async = AsyncMock(side_effect=_Fake400("prompt is too long: 41030 > 40953"))

    async with TinkerGenerateServer(
        fake_client, model_name="Qwen/Qwen3-8B", max_model_len=40953
    ) as server:
        async with aiohttp.ClientSession() as session:
            async with session.get(server.base_url + "/models") as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["data"][0]["id"] == "Qwen/Qwen3-8B"
                assert data["data"][0]["max_model_len"] == 40953

            # Pre-flight reject when len(token_ids) >= max_model_len
            async with session.post(
                server.base_url.removesuffix("/v1") + "/inference/v1/generate",
                json={"token_ids": [1] * 40953, "sampling_params": {"max_tokens": 16}},
            ) as resp:
                assert resp.status == 400

            # Passthrough 400 from Tinker BadRequestError
            async with session.post(
                server.base_url.removesuffix("/v1") + "/inference/v1/generate",
                json={"token_ids": [1, 2, 3], "sampling_params": {"max_tokens": 16}},
            ) as resp:
                assert resp.status == 400


@pytest.mark.asyncio
async def test_checkpoint_manager_seq_order_final_ordering_and_initial_prev_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        call_order: list[str] = []
        release_rolling = asyncio.Event()

        def _make_future(path: str, gate: asyncio.Event | None = None):
            fut = MagicMock()

            async def _res():
                if gate is not None:
                    await gate.wait()
                r = MagicMock()
                r.path = path
                return r

            fut.result_async = _res
            return fut

        async def save_state(name: str, ttl_seconds: int | None = None):
            call_order.append(f"submit:{name}")
            gate = release_rolling if name == "000004" else None
            return _make_future(f"tinker://sess2/weights/{name}", gate=gate)

        async def save_sampler(name: str, ttl_seconds: int | None = None):
            return _make_future(f"tinker://sess2/sampler_weights/{name}")

        mock_tc = MagicMock()
        mock_tc.save_state_async = AsyncMock(side_effect=save_state)
        mock_tc.save_weights_for_sampler_async = AsyncMock(side_effect=save_sampler)
        mock_sc = MagicMock()
        mock_rest = MagicMock()
        mock_rest.delete_checkpoint_from_tinker_path_async = AsyncMock()
        mock_sc.create_rest_client.return_value = mock_rest

        mgr = CheckpointManager(
            training_client=mock_tc,
            service_client=mock_sc,
            log_path=tmpdir,
            save_every=20,
            rolling_save_every=1,
            initial_prev_rolling_path="tinker://sess1/weights/000003",
        )

        # Rolling save submits save_state_async SYNCHRONOUSLY before returning
        await mgr.maybe_save_rolling_async(step=4, loop_state={"batch": 4})
        assert call_order == ["submit:000004"]

        # Start save_final_async while 000004 is still awaiting result_async;
        # release 000004 shortly after so save_final must wait for 000004 first!
        async def _release_soon():
            await asyncio.sleep(0.02)
            release_rolling.set()

        asyncio.create_task(_release_soon())
        await mgr.save_final_async(loop_state={"batch": 4})

        # Verify checkpoints.jsonl ends with "final" (000004 strictly before final)
        records = [
            json.loads(line)
            for line in (Path(tmpdir) / "checkpoints.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert [r["name"] for r in records] == ["000004", "final"]
        # Verify BOTH orphaned sess1/000003 AND rolling sess2/000004 were deleted!
        deleted = [c.args[0] for c in mock_rest.delete_checkpoint_from_tinker_path_async.call_args_list]
        assert deleted == ["tinker://sess1/weights/000003", "tinker://sess2/weights/000004"]


def test_dense_rewards_group_baseline_uses_per_timestep_baseline():
    def _traj(step_rewards: list[float]) -> Trajectory:
        return Trajectory(
            transitions=[
                Transition(
                    ob=tinker.ModelInput.from_ints([1]),
                    ac=TokensWithLogprobs(tokens=[2], maybe_logprobs=[-0.1]),
                    reward=r,
                    episode_done=(i == len(step_rewards) - 1),
                )
                for i, r in enumerate(step_rewards)
            ],
            final_ob=tinker.ModelInput.from_ints([1, 2]),
        )

    # Identical dense trajectories [1, 1, 1] -> G = [3, 2, 1] -> must have 0.0 advantage at ALL timesteps!
    tg = TrajectoryGroup(
        trajectories_G=[_traj([1.0, 1.0, 1.0]), _traj([1.0, 1.0, 1.0])],
        final_rewards_G=[0.0, 0.0],
        metrics_G=[{}, {}],
    )
    cfg = AdvantageConfig(baseline="group_mean", std_norm="none", turn_discount=1.0, causal_returns=True)
    advs, mask = compute_group_turn_advantages(tg, cfg)
    assert mask == [True, True]
    assert advs == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_prune_stale_traces_on_resume(tmp_path: Path):
    from tinker_cookbook.recipes.verifiers_rl.trace_annotations import (
        prune_stale_traces_on_resume,
    )

    traces = tmp_path / "traces.jsonl"
    lines = [
        json.dumps({"id": "ep0", "group": {"id": "step0:task_a"}, "traces": []}),
        json.dumps({"id": "ep9", "group": {"id": "step9:task_b"}, "traces": []}),
        json.dumps({"id": "ep10a", "group": {"id": "step10:task_c"}, "traces": []}),
        json.dumps({"id": "ep10b", "traces": [{"info": {"dispatch": {"step": 10}}}]}),
        json.dumps({"id": "ep11", "group": {"id": "step11:task_d"}, "traces": []}),
        json.dumps({"id": "eval_unstepped", "traces": []}),
        '{"id": "truncated_crash',
    ]
    traces.write_text("\n".join(lines) + "\n", encoding="utf-8")

    pruned, kept = prune_stale_traces_on_resume(tmp_path, start_step=10)
    assert pruned == 4, (pruned, kept)
    assert kept == 3, (pruned, kept)
    remaining = [json.loads(l)["id"] for l in traces.read_text(encoding="utf-8").splitlines()]
    assert remaining == ["ep0", "ep9", "eval_unstepped"]

    # Idempotent second call rewrites nothing
    pruned2, kept2 = prune_stale_traces_on_resume(tmp_path, start_step=10)
    assert pruned2 == 0 and kept2 == 3


@pytest.mark.asyncio
async def test_dynamic_sampling_max_infra_rewinds_drops_permanently_broken_task():
    """A permanently failing infra task must be dropped after max_infra_rewinds retries
    instead of looping indefinitely across every subsequent training step."""
    # Batch 0 has [broken_task, mixed_ok_1]; Batches 1..3 have healthy mixed tasks.
    class _TaggedDataset(_DummyDataset):
        pass

    ds = _DummyDataset(n_batches=6, gpb=2)
    cfg = DynamicSamplingConfig(
        enabled=True,
        max_groups_multiplier=4,
        max_inflight_groups=2,
        max_straggler_rewinds=1,
        max_infra_rewinds=1,
        drop_failed_trajectories=True,
        max_consecutive_infra_failures=8,
        infra_backoff_base_s=0.0,
    )
    pool = DynamicSamplingPool(ds, cfg)
    broken_tag = ds.get_batch(0)[0].logging_tags()[0]
    broken_attempts = 0

    async def rollout_fn(builder, step_idx):
        nonlocal broken_attempts
        if builder.logging_tags()[0] == broken_tag:
            broken_attempts += 1
            return _make_tg([0.0, 0.0], failed=True), 0.01
        return _make_tg([0.0, 1.0], failed=False), 0.01

    # Step 0: broken_tag fails 1st time -> rewound (infra_fail_count=1 <= max_infra_rewinds=1).
    res0 = await pool.sample_step(0, rollout_fn)
    assert res0.metrics["env/all/raw_infra_failed_groups"] == 1.0
    assert res0.metrics["env/all/raw_dropped_infra_groups"] == 0.0
    sd0 = pool.state_dict()
    assert any(len(ref) == 4 and ref[:4] == [0, 0, 0, 1] for ref in sd0["ds_buffered_refs"])

    # Round-trip through checkpoint state (plus verify legacy 3-tuple compatibility).
    pool_resumed = DynamicSamplingPool.from_checkpoint_state(ds, cfg, start_batch=1, resume_state=sd0)
    legacy_pool = DynamicSamplingPool.from_checkpoint_state(
        ds, cfg, start_batch=1, resume_state={"ds_batch_cursor": 2, "ds_buffered_refs": [[0, 0, 1]]}
    )
    assert legacy_pool.state_dict()["ds_buffered_refs"] == [[0, 0, 1]]

    # Step 1 runs the 2 fresh tasks queued ahead of broken_tag (anti-poison-pill),
    # then Step 2 pulls broken_tag again -> fails 2nd time (2 > 1) -> dropped permanently!
    res1 = await pool_resumed.sample_step(1, rollout_fn)
    assert res1.metrics["env/all/raw_dropped_infra_groups"] == 0.0
    res2 = await pool_resumed.sample_step(2, rollout_fn)
    assert res2.metrics["env/all/raw_dropped_infra_groups"] == 1.0
    assert broken_attempts == 2
    assert not any(
        ref[0] == 0 and ref[1] == 0 for ref in pool_resumed.state_dict()["ds_buffered_refs"]
    )


@pytest.mark.asyncio
async def test_dynamic_sampling_infra_outage_preserves_infra_fail_count():
    """When systemic InfraOutageError trips, rewound groups must NOT have infra_fail_count
    incremented so healthy tasks are never dropped because of a transient cluster outage."""
    ds = _DummyDataset(n_batches=4, gpb=2)
    cfg = DynamicSamplingConfig(
        enabled=True,
        max_groups_multiplier=4,
        max_inflight_groups=2,
        max_infra_rewinds=0,
        drop_failed_trajectories=True,
        max_consecutive_infra_failures=2,
        infra_backoff_base_s=0.0,
    )
    pool = DynamicSamplingPool(ds, cfg)

    async def all_fail(builder, step_idx):
        return _make_tg([0.0, 0.0], failed=True), 0.01

    with pytest.raises(InfraOutageError):
        await pool.sample_step(0, all_fail)

    refs = pool.state_dict()["ds_buffered_refs"]
    assert len(refs) >= 2
    assert all(len(ref) == 3 for ref in refs)
