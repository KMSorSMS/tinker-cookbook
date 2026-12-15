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

    def test_tracker_cross_step_async_commit_and_pruning(self) -> None:
        import gc

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            tracker = BatchAnnotationTracker(run_dir, max_pending_step_lag=2)

            ep0_a = _make_episode("tr-s0-a", 1.0)
            tg0_a = _make_traj_group([1.0])
            ep0_b = _make_episode("tr-s0-b", 0.0)
            tg0_b = _make_traj_group([1.0, 0.0])
            ep0_b_2 = _make_episode("tr-s0-b2", 1.0)

            ep1_dropped = _make_episode("tr-dropped", 0.0)
            tg_dropped = _make_traj_group([0.0])

            ep_aged = _make_episode("tr-aged", 0.0)
            tg_aged = _make_traj_group([0.0])  # strong ref kept to test step-lag pruning

            tracker.record_group(0, tg0_a, [ep0_a])
            tracker.record_group(0, tg0_b, [ep0_b_2, ep0_b])
            tracker.record_group(0, tg_aged, [ep_aged])
            tracker.record_group(1, tg_dropped, [ep1_dropped])

            # Pending payload must store only trace ID strings, not vf.Episode objects.
            self.assertEqual(tracker._pending[id(tg0_a)][1], [["tr-s0-a"]])

            # Drop strong ref to tg_dropped and GC it; must be pruned even inside record_group!
            del tg_dropped
            gc.collect()
            tg_ping = _make_traj_group([0.0])
            tracker.record_group(1, tg_ping, [_make_episode("tr-ping", 0.0)])
            self.assertEqual(len(tracker._pending), 4)  # tg0_a, tg0_b, tg_aged, tg_ping (tg_dropped gone!)
            del tg_ping
            gc.collect()

            # Step 0 commits ONLY tg0_a; tg0_b must survive for a later async step!
            w0 = tracker.commit_batch(0, [tg0_a], ship_time=10.0)
            self.assertEqual(w0, 1)
            self.assertIn(id(tg0_b), tracker._pending)
            self.assertNotIn(id(tg0_a), tracker._pending)
            # GC'd dropped group was pruned immediately!
            self.assertEqual(len(tracker._pending), 2)  # tg0_b + tg_aged

            # Step 2 commits tg0_b (arrived at step 0, trained 2 steps later at step 2!)
            w2 = tracker.commit_batch(2, [tg0_b], ship_time=20.0)
            self.assertEqual(w2, 2)
            index_path = (
                run_dir / "monitors" / "file" / "traces" / "annotations" / "cookbook.index.jsonl"
            )
            rows = [json.loads(l) for l in index_path.read_text().splitlines()]
            ship_steps = {r["trace_id"]: r["info"]["ship"]["step"] for r in rows}
            self.assertEqual(ship_steps, {"tr-s0-a": 0, "tr-s0-b2": 2, "tr-s0-b": 2})

            # Step 3 exceeds max_pending_step_lag=2 for step-0 tg_aged -> pruned!
            tracker.commit_batch(3, [], ship_time=30.0)
            self.assertNotIn(id(tg_aged), tracker._pending)


if __name__ == "__main__":
    unittest.main()


def test_append_step_annotations_consecutive_batches_preserve_seek_offsets_and_flush_order(
    tmp_path: Path,
) -> None:
    w1 = append_step_annotations(
        tmp_path, step=0, entries=[("tr-0", 0.25), ("tr-1", -0.25)], ship_time=100.0
    )
    w2 = append_step_annotations(
        tmp_path, step=1, entries=[("tr-2", 0.5), ("tr-3", -0.5)], ship_time=200.0
    )
    assert w1 == 2 and w2 == 2

    base = tmp_path / "monitors" / "file" / "traces" / "annotations"
    chunk_path = base / "cookbook" / "00000.jsonl"
    index_path = base / "cookbook.index.jsonl"
    index_rows = [json.loads(ln) for ln in index_path.read_text().splitlines()]
    assert [r["trace_id"] for r in index_rows] == ["tr-0", "tr-1", "tr-2", "tr-3"]
    assert index_rows[2]["offset"] > 0

    with chunk_path.open("rb") as f:
        for row in index_rows:
            f.seek(row["offset"])
            rec = json.loads(f.readline())
            assert rec["trace_id"] == row["trace_id"]
            assert rec["info"]["ship"]["step"] == row["info"]["ship"]["step"]

