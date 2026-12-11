#!/usr/bin/env python3
"""Summarize and compare Terminal-Bench 2.0 vf-run traces (Base Qwen3-8B vs RL Checkpoints).

Reads one or more ``traces.jsonl`` files (or run directories containing ``traces.jsonl``),
computes overall pass rate / avg@k / error rate / mean turns, compares against the CAMEL-AI
SETA paper reference (Qwen3-8B Base 3.1% -> Qwen3-8B-SETA-Env-RL 12.0%), and prints exact
per-task gained / regressed diffs when comparing multiple runs.

Usage:
    python summarize_tb2_eval.py \\
        /mnt/devpod-home/yzwliam/rl-prj/evals/terminal-bench-2/tb2-qwen3-8b-base \\
        /mnt/devpod-home/yzwliam/rl-prj/evals/terminal-bench-2/tb2-qwen3-8b-step000010
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

SETA_PAPER_BASE_PCT = 3.1
SETA_PAPER_RL_PCT = 12.0


def _resolve_traces_path(p: Path) -> Path:
    if p.is_dir():
        cand = p / "traces.jsonl"
        if cand.is_file():
            return cand
    if p.is_file():
        return p
    raise FileNotFoundError(f"traces.jsonl not found at {p}")


def _extract_episode_fields(row: dict[str, Any]) -> tuple[str, float, bool, int]:
    task = row.get("task") or {}
    task_name = (
        task.get("name")
        or (task.get("data") or {}).get("name")
        or row.get("task_name")
        or row.get("task_id")
        or "unknown"
    )
    status = row.get("status")
    has_error = (
        row.get("ok") is False
        or bool(row.get("error"))
        or bool(row.get("errors"))
        or (status is not None and status != "ok")
    )

    reward = row.get("reward")
    if reward is None:
        traces = row.get("traces") or []
        if traces and isinstance(traces, list):
            first = traces[0]
            reward = first.get("reward")
            if first.get("ok") is False or first.get("error") or (first.get("status") not in (None, "ok")):
                has_error = True
    reward_val = float(reward) if reward is not None else 0.0

    turns = 0
    if isinstance(row.get("num_turns"), int):
        turns = row["num_turns"]
    elif isinstance(row.get("turns"), list):
        turns = len(row["turns"])
    else:
        traces = row.get("traces") or []
        if isinstance(traces, list) and traces:
            for tr in traces:
                turns += len(tr.get("turns") or tr.get("messages") or [])

    return str(task_name), reward_val, has_error, turns


def load_run_summary(path: Path) -> dict[str, Any]:
    traces_path = _resolve_traces_path(path)
    run_label = traces_path.parent.name
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with traces_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_name, reward, has_error, turns = _extract_episode_fields(row)
            by_task[task_name].append({"reward": reward, "error": has_error, "turns": turns})

    total_eps = sum(len(v) for v in by_task.values())
    ok_eps = sum(1 for v in by_task.values() for e in v if not e["error"])
    err_eps = total_eps - ok_eps
    passed_eps = sum(1 for v in by_task.values() for e in v if e["reward"] > 0.5)
    mean_reward = (
        sum(e["reward"] for v in by_task.values() for e in v) / total_eps if total_eps else 0.0
    )
    task_pass_any = sum(1 for v in by_task.values() if any(e["reward"] > 0.5 for e in v))
    task_mean_reward = (
        sum(sum(e["reward"] for e in v) / len(v) for v in by_task.values()) / len(by_task)
        if by_task
        else 0.0
    )
    mean_turns = (
        sum(e["turns"] for v in by_task.values() for e in v) / total_eps if total_eps else 0.0
    )

    per_task_score = {
        t: sum(e["reward"] for e in v) / len(v) for t, v in sorted(by_task.items())
    }
    error_tasks = sorted(t for t, v in by_task.items() if all(e["error"] for e in v))

    return {
        "run": run_label,
        "traces_path": str(traces_path),
        "num_tasks": len(by_task),
        "total_episodes": total_eps,
        "ok_episodes": ok_eps,
        "error_episodes": err_eps,
        "passed_episodes": passed_eps,
        "task_pass_any": task_pass_any,
        "avg_reward_pct": round(100.0 * mean_reward, 2),
        "task_avg_pct": round(100.0 * task_mean_reward, 2),
        "mean_turns": round(mean_turns, 1),
        "per_task_score": per_task_score,
        "error_tasks": error_tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and compare Terminal-Bench 2.0 eval runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="Paths to traces.jsonl files or run directories.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    args = parser.parse_args()

    summaries = [load_run_summary(p) for p in args.runs]
    if args.json:
        print(json.dumps(summaries, indent=2))
        return

    base_pct = summaries[0]["task_avg_pct"]
    print("=== Terminal-Bench 2.0 Evaluation Summary ===")
    print(f"Reference (CAMEL-AI SETA paper, Qwen3-8B): Base {SETA_PAPER_BASE_PCT:.1f}% -> RL {SETA_PAPER_RL_PCT:.1f}%")
    print()
    header = f"{'Run':<36} {'Tasks':>5} {'OK/Tot':>9} {'Pass':>6} {'Score%':>7} {'ΔBase':>7} {'Turns':>6}"
    print(header)
    print("-" * len(header))
    for i, s in enumerate(summaries):
        delta = f"{s['task_avg_pct'] - base_pct:+.2f}%" if i > 0 else "  base"
        print(
            f"{s['run']:<36} {s['num_tasks']:>5} "
            f"{s['ok_episodes']:>4}/{s['total_episodes']:<4} "
            f"{s['task_pass_any']:>6} "
            f"{s['task_avg_pct']:>6.2f}% "
            f"{delta:>7} "
            f"{s['mean_turns']:>6.1f}"
        )

    if len(summaries) >= 2:
        base_scores = summaries[0]["per_task_score"]
        for s in summaries[1:]:
            cur_scores = s["per_task_score"]
            common = sorted(set(base_scores) & set(cur_scores))
            gained = [t for t in common if cur_scores[t] > base_scores[t] + 1e-6]
            regressed = [t for t in common if cur_scores[t] < base_scores[t] - 1e-6]
            print(f"\n--- Diff: {summaries[0]['run']} -> {s['run']} (common={len(common)}) ---")
            print(f"  Gained    ({len(gained)}): {', '.join(gained[:20])}" + (" ..." if len(gained) > 20 else ""))
            print(f"  Regressed ({len(regressed)}): {', '.join(regressed[:20])}" + (" ..." if len(regressed) > 20 else ""))
            if s["error_tasks"]:
                print(f"  All-error ({len(s['error_tasks'])}): {', '.join(s['error_tasks'][:15])}")


if __name__ == "__main__":
    main()
