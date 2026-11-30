"""Unit tests for Prime-RL-compatible trace arrival stamping and batch annotations."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import verifiers.v1 as vf
from tinker_cookbook.recipes.verifiers_rl.trace_annotations import (
    BatchAnnotationTracker,
    append_step_annotations,
    backfill_run_annotations,
    stamp_episode_arrival,
)
from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
    VerifiersRLDataset,
    set_batch_annotation_tracker,
)
from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup


def _make_episode(trace_id: str, reward: float, *, start: float = 1000.0, task_name: str = "task_a") -> vf.Episode:
    trace_task = vf.TraceTask(type="Task", data=vf.TaskData.model_validate({"idx": 0, "name": task_name}))
    trace = vf.Trace(
        id=trace_id,
        task=trace_task,
        agent=vf.AgentInfo(name="agent", trainable=True, config=vf.AgentConfig.model_validate({})),
        timing=vf.Timing(start=start),
        reward=reward,
        rewards={"reward": vf.Reward(score=reward)},
        is_completed=True,
        ok=True,
    )
    return vf.Episode(
        task=trace_task,
        traces=[trace],
        ok=True,
    )


def _make_traj_group(rewards: list[float]) -> TrajectoryGroup:
    return TrajectoryGroup(
        trajectories_G=[Trajectory(transitions=[], final_ob=None) for _ in rewards],  # type: ignore[arg-type]
        final_rewards_G=rewards,
        metrics_G=[{} for _ in rewards],
    )


class TraceAnnotationsTest(unittest.TestCase):
    def test_stamp_episode_arrival_populates_standard_fields(self) -> None:
        ep = _make_episode("tr-1", 1.0, start=100.0)
        stamp_episode_arrival(ep, step=3, kind="train", group_id="step3:task_a", arrival_time=150.0)
        self.assertIsNotNone(ep.group)
        assert ep.group is not None
        self.assertEqual(ep.group.id, "step3:task_a")
        info = ep.traces[0].info
        self.assertEqual(info["kind"], "train")
        self.assertEqual(info["dispatch"], {"step": 3, "time": 100.0})
        self.assertEqual(info["arrival"], {"step": 3, "time": 150.0})

    def test_tracker_commits_only_shipped_batches_with_exact_advantages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            tracker = BatchAnnotationTracker(run_dir)
            ep1 = _make_episode("tr-a", 1.0)
            ep2 = _make_episode("tr-b", 0.0)
            tg = _make_traj_group([1.0, 0.0])
            tracker.record_group(2, tg, [ep1, ep2])

            # Uncommitted aborted step must NOT write anything to disk.
            aborted_ep = _make_episode("tr-aborted", 0.0)
            aborted_tg = _make_traj_group([0.0])
            tracker.record_group(3, aborted_tg, [aborted_ep])

            index_path = run_dir / "monitors" / "file" / "traces" / "annotations" / "cookbook.index.jsonl"
            self.assertFalse(index_path.exists())

            written = tracker.commit_batch(2, [tg], ship_time=1234.5)
            self.assertEqual(written, 2)

            idx_rows = [json.loads(l) for l in index_path.read_text().splitlines()]
            self.assertEqual([r["trace_id"] for r in idx_rows], ["tr-a", "tr-b"])
            self.assertAlmostEqual(idx_rows[0]["info"]["advantage"], 0.5)
            self.assertAlmostEqual(idx_rows[1]["info"]["advantage"], -0.5)
            self.assertEqual(idx_rows[0]["info"]["ship"], {"step": 2, "time": 1234.5})
            self.assertTrue(idx_rows[0]["info"]["effective"])

            # Verify byte offsets point directly to exact JSONL records in 00000.jsonl.
            chunk_path = run_dir / "monitors" / "file" / "traces" / "annotations" / "cookbook" / "00000.jsonl"
            with chunk_path.open("rb") as f:
                for row in idx_rows:
                    f.seek(row["offset"])
                    rec = json.loads(f.readline())
                    self.assertEqual(rec["version"], 2)
                    self.assertEqual(rec["trace_id"], row["trace_id"])
                    self.assertEqual(rec["info"], row["info"])

    def test_dataset_on_batch_complete_wires_step_to_tracker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            tracker = BatchAnnotationTracker(run_dir)
            set_batch_annotation_tracker(tracker)
            try:
                tasks = [vf.Task(data=vf.TaskData(name=f"t{i}", prompt="p")) for i in range(6)]
                ds = VerifiersRLDataset(tasks, vf_env=SimpleNamespace(), groups_per_batch=1)  # type: ignore[arg-type]
                builders = ds.get_batch(5)
                self.assertEqual(builders[0].step, 5)  # type: ignore[attr-defined]
                ep = _make_episode("tr-ds", 1.0)
                tg = _make_traj_group([1.0])
                tracker.record_group(5, tg, [ep])
                ds.on_batch_complete(5, builders, [tg])
                index_path = run_dir / "monitors" / "file" / "traces" / "annotations" / "cookbook.index.jsonl"
                rows = [json.loads(l) for l in index_path.read_text().splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["info"]["ship"]["step"], 5)
                self.assertEqual(rows[0]["info"]["advantage"], 0.0)
            finally:
                set_batch_annotation_tracker(None)

    def test_append_step_annotations_skip_existing_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            n1 = append_step_annotations(run_dir, step=0, entries=[("t1", 0.5), ("t2", -0.5)], ship_time=10.0)
            n2 = append_step_annotations(
                run_dir, step=0, entries=[("t1", 0.5), ("t2", -0.5)], ship_time=10.0, skip_existing=True
            )
            self.assertEqual(n1, 2)
            self.assertEqual(n2, 0)

    def test_backfill_run_annotations_matches_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            good1 = _make_episode("tr-1", 1.0, start=100.0, task_name="t_a")
            good2 = _make_episode("tr-2", 0.0, start=101.0, task_name="t_a")
            bad = _make_episode("tr-bad", 0.0, start=102.0, task_name="t_a")
            bad.ok = False
            bad.errors = [vf.Error(type="SandboxError", message="died")]
            with (run_dir / "traces.jsonl").open("w") as f:
                for ep in (good1, good2, bad):
                    f.write(json.dumps(ep.model_dump(mode="json")) + "\n")
            (run_dir / "metrics.jsonl").write_text(json.dumps({"step": 0}) + "\n")
            it_dir = run_dir / "iteration_000000"
            it_dir.mkdir()
            summaries = [
                {"group_idx": 0, "tags": ["t_a"], "final_reward": 1.0, "steps": []},
                {"group_idx": 0, "tags": ["t_a"], "final_reward": 0.0, "steps": []},
            ]
            (it_dir / "train_rollout_summaries.jsonl").write_text(
                "\n".join(json.dumps(r) for r in summaries) + "\n"
            )
            rep1 = backfill_run_annotations(run_dir)
            self.assertEqual(rep1[0]["matched"], 2)
            self.assertEqual(rep1[0]["unmatched"], 0)
            self.assertEqual(rep1[0]["written"], 2)
            rep2 = backfill_run_annotations(run_dir)
            self.assertEqual(rep2[0]["written"], 0)


if __name__ == "__main__":
    unittest.main()
