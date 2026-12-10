#!/usr/bin/env python3
"""Build a deterministic, audited verifiers-agentenv config for full SETA-Env.

Scans official CAMEL-AI SETA-Env directories (SETA_Synth + SETA_Evolve), keeps only
valid top-level Harbor task directories (<dataset>/<task>/task.toml), excludes
AppleDouble junk, nested test fixtures, GPU tasks (gpus > 0), and optionally
Docker Compose tasks (unsupported on Docker-less K8s CPU pods), then writes a
reproducible JSON config plus an audit summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any


def discover_tasks(
    root: Path,
    *,
    datasets: tuple[str, ...],
    exclude_gpu: bool = True,
    exclude_compose: bool = True,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    selected: list[str] = []
    by_dataset: dict[str, int] = {}
    excluded_gpu: list[str] = []
    excluded_compose: list[str] = []
    parse_errors: list[dict[str, str]] = []
    seen: set[str] = set()
    duplicates: list[str] = []

    for ds in datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Expected SETA dataset directory not found: {ds_dir}")
        ds_count = 0
        for task_dir in sorted(ds_dir.iterdir()):
            name = task_dir.name
            if not task_dir.is_dir() or name.startswith("."):
                continue
            toml_path = task_dir / "task.toml"
            if not toml_path.is_file():
                continue
            try:
                meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            except Exception as exc:
                parse_errors.append({"task": f"{ds}/{name}", "error": f"{type(exc).__name__}: {exc}"})
                continue

            env_cfg = meta.get("environment") or {}
            if exclude_gpu and (env_cfg.get("gpus") or 0) > 0:
                excluded_gpu.append(name)
                continue

            is_compose = (task_dir / "environment" / "docker-compose.yaml").is_file() or (
                task_dir / "tests" / "docker-compose.yaml"
            ).is_file()
            if exclude_compose and is_compose:
                excluded_compose.append(name)
                continue

            if name in seen:
                duplicates.append(name)
                continue
            seen.add(name)
            selected.append(name)
            ds_count += 1
        by_dataset[ds] = ds_count

    selected.sort()
    digest = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    return {
        "tasks": selected,
        "by_dataset": by_dataset,
        "excluded_gpu": sorted(excluded_gpu),
        "excluded_compose": sorted(excluded_compose),
        "duplicates": sorted(duplicates),
        "parse_errors": parse_errors,
        "tasks_sha256": digest,
    }


def build_vf_env_config(
    *,
    local_tasks_dir: str,
    tasks: list[str],
    aenv_path: str,
    api_url: str,
    tunnel_url: str,
    tunnel_port: int,
    max_turns: int,
    context_limit: int,
    summarize_threshold: int,
) -> dict[str, Any]:
    return {
        "taskset": {
            "tasks": tasks,
            "local_tasks_dir": local_tasks_dir,
        },
        "agent": {
            "max_turns": max_turns,
            "runtime": {
                "type": "custom",
                "import_path": "verifiers_agentenv.runtime.AgentENVBackend",
                "api_url": api_url,
                "aenv": aenv_path,
                "terminal_only": True,
                "ubuntu_apt_mirror": "http://mirrors.tuna.tsinghua.edu.cn/ubuntu",
                "ubuntu_image": "public.ecr.aws/docker/library/ubuntu@sha256:9a04f13b3f80ef056361e30868593b1cfd2279fe19e4081cb93a90bf56819d6a",
                "env": {
                    "APT_MIRROR_ROOT": "http://mirrors.tuna.tsinghua.edu.cn",
                    "PIP_EXTRA_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple",
                    "PIP_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple",
                    "UV_DEFAULT_INDEX": "https://mirrors.aliyun.com/pypi/simple",
                    "UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple",
                    "UV_PYTHON_INSTALL_MIRROR": "https://registry.npmmirror.com/-/binary/python-build-standalone",
                    "UV_INSTALLER_GITHUB_BASE_URL": "https://gh-proxy.com/https://github.com",
                },
                "sandbox_timeout": 1800,
                "stream_idle_timeout": 150,
                "max_sandbox_lifetime": 7200,
                "lease_warn_interval": 1800,
            },
            "harness": {
                "id": "terminus-2",
                "env": {
                    "UV_DEFAULT_INDEX": "https://mirrors.aliyun.com/pypi/simple",
                    "VF_CONTEXT_LIMIT": str(context_limit),
                    "VF_SUMMARIZE_THRESHOLD": str(summarize_threshold),
                },
            },
        },
        "interception": {
            "type": "server",
            "tunnel": {
                "type": "custom",
                "url": tunnel_url,
                "port": tunnel_port,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audited SETA-Env verifiers-agentenv config.")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path("/models/datasets/seta-env-release"),
        help="Root directory containing SETA_Synth and SETA_Evolve.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["SETA_Synth", "SETA_Evolve"],
        help="Dataset subdirectories under --tasks-root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for vf_env_args.",
    )
    parser.add_argument(
        "--aenv",
        default="/mnt/devpod-home/yzwliam/rl-prj/tools/agentenv/aenv",
        help="Absolute path to AgentENV CLI binary.",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:28300")
    parser.add_argument("--tunnel-url", default="http://192.168.200.15:28303")
    parser.add_argument("--tunnel-port", type=int, default=28301)
    parser.add_argument("--max-turns", type=int, default=64)
    parser.add_argument(
        "--context-limit",
        type=int,
        default=123072,
        help="Terminus-2 context limit (default 131072 - 8000 margin matching official SETA).",
    )
    parser.add_argument(
        "--summarize-threshold",
        type=int,
        default=96000,
        help="Terminus-2 summarization threshold.",
    )
    parser.add_argument("--include-gpu", action="store_true")
    parser.add_argument("--include-compose", action="store_true")
    parser.add_argument(
        "--validate-harbor",
        action="store_true",
        help="Run verifiers-agentenv's actual taskset loader to verify every selected task.",
    )
    args = parser.parse_args()

    report = discover_tasks(
        args.tasks_root,
        datasets=tuple(args.datasets),
        exclude_gpu=not args.include_gpu,
        exclude_compose=not args.include_compose,
    )
    cfg = build_vf_env_config(
        local_tasks_dir=str(args.tasks_root.resolve()),
        tasks=report["tasks"],
        aenv_path=args.aenv,
        api_url=args.api_url,
        tunnel_url=args.tunnel_url,
        tunnel_port=args.tunnel_port,
        max_turns=args.max_turns,
        context_limit=args.context_limit,
        summarize_threshold=args.summarize_threshold,
    )

    if args.validate_harbor:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import load_vf_env

        env = load_vf_env("verifiers-agentenv", cfg)
        loaded = list(env.taskset.load())
        if len(loaded) != len(report["tasks"]):
            raise RuntimeError(
                f"Taskset count mismatch: expected {len(report['tasks'])}, loaded {len(loaded)}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    summary_path = args.output.with_suffix(".summary.json")
    summary = {
        "tasks_root": str(args.tasks_root.resolve()),
        "total_selected": len(report["tasks"]),
        "by_dataset": report["by_dataset"],
        "excluded_gpu_count": len(report["excluded_gpu"]),
        "excluded_gpu": report["excluded_gpu"],
        "excluded_compose_count": len(report["excluded_compose"]),
        "excluded_compose": report["excluded_compose"],
        "duplicates": report["duplicates"],
        "parse_errors": report["parse_errors"],
        "tasks_sha256": report["tasks_sha256"],
        "max_turns": args.max_turns,
        "context_limit": args.context_limit,
        "summarize_threshold": args.summarize_threshold,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("excluded_gpu", "excluded_compose")}, indent=2))


if __name__ == "__main__":
    main()
