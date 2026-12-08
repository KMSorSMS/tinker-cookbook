"""Unit & end-to-end tests for Replayable Trajectory Dataflow (Trajectory Tape)."""

from __future__ import annotations

import ast
import asyncio
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tinker
import torch

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.trajectory_tape import (
    TAPE_DIRNAME,
    TAPE_MANIFEST_FILENAME,
    TrajectoryTapeReader,
    TrajectoryTapeWriter,
    apply_rescore_to_step,
    load_rescore_fn,
    rescore_trajectory_tape,
)
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    RLDataset,
    StopReason,
    Trajectory,
    TrajectoryGroup,
    Transition,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sample_group(base_tok: int = 10, rewards: tuple[float, float] = (1.0, 0.0)) -> TrajectoryGroup:
    """Build a realistic multi-turn TrajectoryGroup with exact float logprobs, metrics, and logs."""
    trajs = []
    for idx, r in enumerate(rewards):
        t0 = Transition(
            ob=tinker.ModelInput.from_ints([1, 2, base_tok + idx]),
            ac=TokensWithLogprobs(
                tokens=[20 + idx, 21 + idx],
                maybe_logprobs=[-0.1234567890123456, -1.9876543210987654],
            ),
            reward=0.25 if idx == 0 else 0.0,
            episode_done=False,
            metrics={"turn_latency_s": 0.42},
            logs={"tool_stdout": f"ok-{idx}"},
        )
        t1 = Transition(
            ob=tinker.ModelInput.from_ints([1, 2, base_tok + idx, 20 + idx, 21 + idx, 99]),
            ac=TokensWithLogprobs(
                tokens=[30 + idx, 31 + idx, 32 + idx],
                maybe_logprobs=[-0.5, -0.25, -0.0625],
            ),
            reward=0.0,
            episode_done=True,
            metrics={"stop/completed": 1.0},
            logs={"answer": f"ans-{idx}"},
        )
        trajs.append(
            Trajectory(
                transitions=[t0, t1],
                final_ob=tinker.ModelInput.from_ints(
                    [1, 2, base_tok + idx, 20 + idx, 21 + idx, 99, 30 + idx, 31 + idx, 32 + idx]
                ),
                stop_reason=StopReason.COMPLETED,
            )
        )
    return TrajectoryGroup(
        trajectories_G=trajs,
        final_rewards_G=list(rewards),
        metrics_G=[{"correct": 1.0}, {"correct": 0.0}],
    )


def _invert_rewards_rescore(
    step: int, group_idx: int, tags: list[str], tg: TrajectoryGroup
) -> TrajectoryGroup | None:
    """Example rescore_fn: invert final rewards and drop group_idx == 1."""
    if group_idx == 1:
        return None
    new_final = [1.0 - r for r in tg.final_rewards_G]
    return TrajectoryGroup(
        trajectories_G=tg.trajectories_G,
        final_rewards_G=new_final,
        metrics_G=tg.metrics_G,
    )


class TestTrajectoryTapeRoundTripAndIntegrity:
    def test_lossless_roundtrip_preserves_exact_datums_and_ieee754_logprobs(
        self, tmp_path: Path
    ) -> None:
        tape_dir = tmp_path / TAPE_DIRNAME
        writer = TrajectoryTapeWriter(tape_dir, metadata={"model": "test-model", "seed": 42})

        tg0 = _make_sample_group(base_tok=10, rewards=(1.0, 0.0))
        tg1 = _make_sample_group(base_tok=50, rewards=(0.5, 0.5))
        writer.write_step(
            step=0,
            trajectory_groups=[tg0, tg1],
            tags_per_group=[["task_a"], ["task_b"]],
            sampling_client_steps=[0, 0],
            metadata={"batch_prompt_hash": 123456},
        )
        writer.write_step(step=1, trajectory_groups=[], tags_per_group=[], skipped=True)

        assert (tape_dir / TAPE_MANIFEST_FILENAME).is_file()
        # Reader accepts either <log_path> or <log_path>/trajectory_tape
        reader = TrajectoryTapeReader(tmp_path)
        assert reader.available_steps() == [0, 1]
        assert reader.num_steps() == 2

        rec0 = reader.load_step(0)
        assert rec0.step == 0
        assert rec0.skipped is False
        assert rec0.tags_per_group == [["task_a"], ["task_b"]]
        assert rec0.sampling_client_steps == [0, 0]
        assert rec0.metadata["batch_prompt_hash"] == 123456

        # Bit-exact Datum equivalence after assemble_training_data
        orig_advs = compute_advantages([tg0, tg1])
        orig_datums, _ = assemble_training_data([tg0, tg1], orig_advs)
        rep_advs = compute_advantages(rec0.trajectory_groups)
        rep_datums, _ = assemble_training_data(rec0.trajectory_groups, rep_advs)
        assert len(orig_datums) == len(rep_datums)
        for d1, d2 in zip(orig_datums, rep_datums, strict=True):
            assert d1.model_input.to_ints() == d2.model_input.to_ints()
            for key in ("target_tokens", "logprobs", "advantages", "mask"):
                t1 = d1.loss_fn_inputs[key].to_torch()
                t2 = d2.loss_fn_inputs[key].to_torch()
                assert torch.equal(t1, t2), f"Mismatch in {key}"

        rec1 = reader.load_step(1)
        assert rec1.step == 1
        assert rec1.skipped is True
        assert rec1.trajectory_groups == []

    def test_checksum_tampering_detected_on_load(self, tmp_path: Path) -> None:
        tape_dir = tmp_path / TAPE_DIRNAME
        writer = TrajectoryTapeWriter(tape_dir)
        step_path = writer.write_step(
            step=0,
            trajectory_groups=[_make_sample_group()],
            tags_per_group=[["math"]],
        )
        # Tamper with a recorded reward inside the gzip file without updating payload_sha256
        envelope = json.loads(gzip.decompress(step_path.read_bytes()).decode("utf-8"))
        envelope["body"]["groups"][0]["final_rewards"][0] = 999.0
        step_path.write_bytes(gzip.compress(json.dumps(envelope).encode("utf-8")))

        reader = TrajectoryTapeReader(tape_dir)
        with pytest.raises(ValueError, match="checksum mismatch"):
            reader.load_step(0)

    def test_offline_rescore_trajectory_tape_and_import_spec(self, tmp_path: Path) -> None:
        src = tmp_path / "src_tape"
        dst = tmp_path / "dst_tape"
        writer = TrajectoryTapeWriter(src)
        writer.write_step(
            step=0,
            trajectory_groups=[
                _make_sample_group(base_tok=10, rewards=(1.0, 0.0)),
                _make_sample_group(base_tok=40, rewards=(1.0, 1.0)),
            ],
            tags_per_group=[["g0"], ["g1"]],
        )

        spec = f"{__name__}:_invert_rewards_rescore"
        resolved = load_rescore_fn(spec)
        assert resolved is _invert_rewards_rescore

        summary = rescore_trajectory_tape(src, dst, spec)
        assert summary["steps_processed"] == 1
        assert summary["groups_in"] == 2
        assert summary["groups_out"] == 1
        assert summary["groups_dropped"] == 1

        rescored_reader = TrajectoryTapeReader(dst)
        rec = rescored_reader.load_step(0)
        assert len(rec.trajectory_groups) == 1
        assert rec.tags_per_group == [["g0"]]
        assert rec.trajectory_groups[0].final_rewards_G == [0.0, 1.0]


class TestDoSyncTrainingRecordAndReplay:
    def test_record_then_replay_feeds_bit_identical_datums_without_touching_dataset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tinker_cookbook.rl import train as rl_train

        step_groups = {
            0: [_make_sample_group(base_tok=10, rewards=(1.0, 0.0))],
            1: [_make_sample_group(base_tok=30, rewards=(0.0, 1.0))],
        }

        class _DummyBuilder(EnvGroupBuilder):
            def __init__(self, step_idx: int, tag: str):
                self.step_idx = step_idx
                self.tag = tag

            async def make_envs(self) -> list[Env]:
                return []

            def logging_tags(self) -> list[str]:
                return [self.tag]

        class _LiveDataset(RLDataset):
            def __len__(self) -> int:
                return 2

            def get_batch(self, index: int):
                return [_DummyBuilder(index, f"step_{index}")]

        class _FakeFuture:
            def __init__(self, value: Any):
                self._value = value

            async def result_async(self) -> Any:
                return self._value

        class _RecordingTrainingClient:
            def __init__(self) -> None:
                self.captured_datums: list[list[tinker.Datum]] = []
                self.sampler_saves = 0

            async def save_weights_and_get_sampling_client_async(self):
                self.sampler_saves += 1
                return SimpleNamespace()

            async def forward_backward_async(
                self, data: list[tinker.Datum], loss_fn: str, loss_fn_config: dict | None = None
            ):
                self.captured_datums.append(data)
                outputs = [
                    {"logprobs": d.loss_fn_inputs["logprobs"], "loss:sum": tinker.TensorData.from_torch(torch.tensor([0.5]))}
                    for d in data
                ]
                return _FakeFuture(
                    SimpleNamespace(
                        loss_fn_outputs=outputs,
                        metrics={"loss:sum": 0.5 * len(data)},
                    )
                )

            async def optim_step_async(self, adam_params: Any):
                return _FakeFuture(SimpleNamespace(metrics={"grad_norm": 0.1}))

        class _DummyCheckpointMgr:
            def should_save_periodic(self, step: int) -> bool:
                return False

            async def save_periodic_async(self, *args, **kwargs):
                return {}

            async def save_checkpoint_async(self, *args, **kwargs):
                return {}

            async def maybe_save_rolling_async(self, *args, **kwargs):
                return None

        class _DummyLogger:
            store = None

            def __init__(self) -> None:
                self.logged: list[tuple[int, dict[str, Any]]] = []

            def log_metrics(self, m: dict[str, Any], step: int) -> None:
                self.logged.append((step, dict(m)))

        class _DummyTokenizer:
            def decode(self, ids: list[int]) -> str:
                return " ".join(str(i) for i in ids)

        async def _fake_save_and_get_sampler(training_client, checkpoint_mgr, i_batch, *args, **kwargs):
            return SimpleNamespace(step=i_batch), {}

        async def _fake_rollout(sampling_client, builder, **kwargs):
            return step_groups[builder.step_idx][0]

        monkeypatch.setattr(rl_train, "save_checkpoint_and_get_sampling_client", _fake_save_and_get_sampler)
        monkeypatch.setattr(rl_train, "do_group_rollout_and_filter_constant_reward", _fake_rollout)

        # 1. Live run with record_trajectory_tape=True
        rec_dir = tmp_path / "run_record"
        live_client = _RecordingTrainingClient()
        live_logger = _DummyLogger()
        live_cfg = rl_train.Config(
            learning_rate=1e-5,
            dataset_builder=SimpleNamespace(),  # type: ignore[arg-type]
            model_name="dummy/model",
            recipe_name="test_rtd",
            max_tokens=16,
            log_path=str(rec_dir),
            rollout_json_export=False,
            record_trajectory_tape=True,
        )
        asyncio.run(
            rl_train.do_sync_training(
                start_batch=0,
                end_batch=2,
                num_batches=2,
                config=live_cfg,
                training_client=live_client,  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=_LiveDataset(),
                ml_logger=live_logger,  # type: ignore[arg-type]
                tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
                checkpoint_mgr=_DummyCheckpointMgr(),  # type: ignore[arg-type]
            )
        )

        # 2. Replay run: dataset=None AND rollout function explodes if ever invoked!
        async def _forbid_rollout(*args, **kwargs):
            raise AssertionError("Live rollout must never be called during trajectory tape replay!")

        monkeypatch.setattr(rl_train, "do_group_rollout_and_filter_constant_reward", _forbid_rollout)

        replay_dir = tmp_path / "run_replay"
        replay_client = _RecordingTrainingClient()
        replay_logger = _DummyLogger()
        replay_cfg = rl_train.Config(
            learning_rate=1e-5,
            dataset_builder=SimpleNamespace(),  # type: ignore[arg-type]
            model_name="dummy/model",
            recipe_name="test_rtd",
            max_tokens=16,
            log_path=str(replay_dir),
            rollout_json_export=False,
            replay_trajectory_tape_path=str(rec_dir / TAPE_DIRNAME),
        )
        asyncio.run(
            rl_train.do_sync_training(
                start_batch=0,
                end_batch=2,
                num_batches=2,
                config=replay_cfg,
                training_client=replay_client,  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=None,
                ml_logger=replay_logger,  # type: ignore[arg-type]
                tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
                checkpoint_mgr=_DummyCheckpointMgr(),  # type: ignore[arg-type]
            )
        )

        assert len(live_client.captured_datums) == len(replay_client.captured_datums) == 2
        for live_batch, rep_batch in zip(live_client.captured_datums, replay_client.captured_datums, strict=True):
            assert len(live_batch) == len(rep_batch)
            for d1, d2 in zip(live_batch, rep_batch, strict=True):
                assert d1.model_input.to_ints() == d2.model_input.to_ints()
                for key in ("target_tokens", "logprobs", "advantages"):
                    assert torch.equal(
                        d1.loss_fn_inputs[key].to_torch(),
                        d2.loss_fn_inputs[key].to_torch(),
                    )
        assert all(m.get("repro/replay_from_tape") == 1.0 for _, m in replay_logger.logged)
        assert replay_client.sampler_saves == 0

        # 3. Replay with rescore_fn flips advantages cleanly
        rescore_dir = tmp_path / "run_rescore"
        rescore_client = _RecordingTrainingClient()
        rescore_logger = _DummyLogger()
        rescore_cfg = rl_train.Config(
            learning_rate=1e-5,
            dataset_builder=SimpleNamespace(),  # type: ignore[arg-type]
            model_name="dummy/model",
            recipe_name="test_rtd",
            max_tokens=16,
            log_path=str(rescore_dir),
            rollout_json_export=False,
            replay_trajectory_tape_path=str(rec_dir / TAPE_DIRNAME),
            replay_rescore_fn=f"{__name__}:_invert_rewards_rescore",
        )
        asyncio.run(
            rl_train.do_sync_training(
                start_batch=0,
                end_batch=2,
                num_batches=2,
                config=rescore_cfg,
                training_client=rescore_client,  # type: ignore[arg-type]
                kl_reference_client=None,
                evaluators=[],
                dataset=None,
                ml_logger=rescore_logger,  # type: ignore[arg-type]
                tokenizer=_DummyTokenizer(),  # type: ignore[arg-type]
                checkpoint_mgr=_DummyCheckpointMgr(),  # type: ignore[arg-type]
            )
        )
        # Live totals: traj0 = 0.25 + 1.0 = 1.25, traj1 = 0.0 -> mean 0.625 -> advs (+0.625, -0.625)
        # Rescored totals (final_rewards flipped 1->0, 0->1 while preserving turn reward 0.25):
        #   traj0 = 0.25 + 0.0 = 0.25, traj1 = 1.0 -> mean 0.625 -> advs (-0.375, +0.375)
        orig_adv = live_client.captured_datums[0][0].loss_fn_inputs["advantages"].to_torch()
        rescored_adv = rescore_client.captured_datums[0][0].loss_fn_inputs["advantages"].to_torch()
        orig_adv_1 = live_client.captured_datums[0][1].loss_fn_inputs["advantages"].to_torch()
        rescored_adv_1 = rescore_client.captured_datums[0][1].loss_fn_inputs["advantages"].to_torch()
        active_0 = orig_adv != 0
        active_1 = orig_adv_1 != 0
        assert active_0.any() and active_1.any()
        assert torch.allclose(orig_adv[active_0], torch.full_like(orig_adv[active_0], 0.625))
        assert torch.allclose(rescored_adv[active_0], torch.full_like(rescored_adv[active_0], -0.375))
        assert torch.allclose(orig_adv_1[active_1], torch.full_like(orig_adv_1[active_1], -0.625))
        assert torch.allclose(rescored_adv_1[active_1], torch.full_like(rescored_adv_1[active_1], 0.375))


def test_verifiers_rl_cli_wires_trajectory_tape_fields() -> None:
    src = (REPO_ROOT / "tinker_cookbook" / "recipes" / "verifiers_rl" / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cli_fields: set[str] = set()
    forwarded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "CLIConfig":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    cli_fields.add(stmt.target.id)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Config"
        ):
            forwarded.update(kw.arg for kw in node.keywords if kw.arg is not None)
    tape_fields = {
        "record_trajectory_tape",
        "replay_trajectory_tape_path",
        "replay_rescore_fn",
        "loss_fn",
        "loss_fn_config",
        "remove_constant_reward_groups",
        "compute_post_kl",
        "load_checkpoint_path",
    }
    assert tape_fields <= cli_fields
    assert tape_fields <= forwarded


def test_dirty_numpy_set_nan_metrics_serialize_strict_rfc8259_json(tmp_path: Path) -> None:
    import gzip
    import numpy as np

    writer = TrajectoryTapeWriter(tmp_path / TAPE_DIRNAME)
    tg = TrajectoryGroup(
        trajectories_G=[
            Trajectory(
                transitions=[
                    Transition(
                        ob=tinker.ModelInput.from_ints([1, 2]),
                        ac=TokensWithLogprobs(tokens=[3], maybe_logprobs=[-0.5]),
                        reward=0.0,
                        episode_done=True,
                        metrics={
                            "arr": np.array([1, 2, 3]),  # type: ignore[dict-item]
                            "f32": np.float32(1.5),  # type: ignore[dict-item]
                            "bad_nan": float("nan"),
                        },
                        logs={"tags_set": {"b", "a"}},  # type: ignore[dict-item]
                    )
                ],
                final_ob=tinker.ModelInput.from_ints([1, 2, 3]),
            )
        ],
        final_rewards_G=[1.0],
        metrics_G=[{"arr": np.array([4.0, 5.0]), "inf_v": float("inf")}],  # type: ignore[list-item]
    )
    step_path = writer.write_step(step=0, trajectory_groups=[tg], tags_per_group=[["dirty"]])
    raw_text = gzip.decompress(step_path.read_bytes()).decode("utf-8")
    # Strict RFC-8259: reject NaN/Infinity tokens
    json.loads(
        raw_text,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant {c}")),
    )
    rec = TrajectoryTapeReader(tmp_path / TAPE_DIRNAME).load_step(0)
    assert rec.trajectory_groups[0].metrics_G[0]["arr"] == [4.0, 5.0]
    assert rec.trajectory_groups[0].metrics_G[0]["inf_v"] is None
    assert rec.trajectory_groups[0].trajectories_G[0].transitions[0].metrics["arr"] == [1, 2, 3]
    assert rec.trajectory_groups[0].trajectories_G[0].transitions[0].metrics["bad_nan"] is None
    assert rec.trajectory_groups[0].trajectories_G[0].transitions[0].logs["tags_set"] == ["a", "b"]
