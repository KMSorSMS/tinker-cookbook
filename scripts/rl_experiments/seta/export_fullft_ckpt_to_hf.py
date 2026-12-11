#!/usr/bin/env python3
"""Export a Miles Full-FT Megatron torch_dist checkpoint to HuggingFace Safetensors on CPU.

Designed for Miles Tinker Full-FT checkpoints (format: ``miles_full_ft_torch_dist``),
which live under ``/models/.ckpts-<EXP_NAME>/<model-id>/weights/<step>/torch_dist/iter_*``
and store Megatron state in ``.distcp`` shards without a separate ``common.pt`` file.

Runs 100% on CPU (``no_dist=True``) so it can safely export checkpoints while GPUs remain
fully dedicated to RL training or SGLang inference.

Examples:
    # List all saved Full-FT checkpoints for an experiment
    python export_fullft_ckpt_to_hf.py --run-name exp-qwen3-8b-fullft-seta-4node-01 --list-steps

    # Export step 10 of Qwen3-8B Full-FT to /models/hf-exports/... and verify weights
    python export_fullft_ckpt_to_hf.py \\
        --run-name exp-qwen3-8b-fullft-seta-4node-01 \\
        --step 10 \\
        --origin-hf-dir /models/Qwen3-8B \\
        --output-dir /models/hf-exports/exp-qwen3-8b-fullft-seta-4node-01-step000010

    # Export from an explicit checkpoint directory
    python export_fullft_ckpt_to_hf.py \\
        --ckpt-dir /models/.fullft-12h-ckpts/model-169e9bf73fd6/weights/000025 \\
        --origin-hf-dir /models/Qwen3-4B \\
        --output-dir /tmp/qwen3-4b-step000025
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
import torch.distributed.checkpoint as dist_cp
from typing_extensions import override

from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf, remove_padding
from miles.backends.training_utils.model_companion import ModelCompanionInstallationUtils
from miles.utils.args.enhanced_argparse_namespace import EnhancedArgparseNamespace
from miles.utils.hf_utils.config import load_hf_config


class _UnpicklerWrapper(pickle.Unpickler):
    @override
    def find_class(self, mod_name: str, name: str):
        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

        if mod_name.startswith("megatron") or mod_name.startswith("glm"):
            return _Dummy
        return super().find_class(mod_name, name)


class _WrappedStorageReader(dist_cp.FileSystemReader):
    @override
    def read_metadata(self):
        path = self.fs.concat_path(self.path, ".metadata")
        with self.fs.create_stream(path, "rb") as metadata_file:
            metadata = _UnpicklerWrapper(metadata_file).load()
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = dist_cp.StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        if metadata.planner_data is None:
            metadata.planner_data = {}
        return metadata


class _ModelOnlyLoadPlanner(dist_cp.default_planner.DefaultLoadPlanner):
    """Load only model parameters from a torch_dist checkpoint (skip optimizer & extra state)."""

    @override
    def set_up_planner(
        self,
        state_dict: dist_cp.metadata.STATE_DICT_TYPE,
        metadata: dist_cp.metadata.Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        assert metadata is not None
        for k, v in metadata.state_dict_metadata.items():
            if "optimizer" in k or "_state" in k or ModelCompanionInstallationUtils.is_companion_parameter(k):
                continue
            if isinstance(v, dist_cp.metadata.TensorStorageMetadata):
                state_dict[k] = torch.empty(v.size, dtype=v.properties.dtype)
        super().set_up_planner(state_dict, metadata, is_coordinator)


def _discover_model_dirs(ckpt_root: Path) -> list[Path]:
    if not ckpt_root.is_dir():
        return []
    return sorted(p for p in ckpt_root.iterdir() if p.is_dir() and (p / "weights").is_dir())


def list_available_steps(ckpt_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_dir in _discover_model_dirs(ckpt_root):
        weights_dir = model_dir / "weights"
        for entry in sorted(weights_dir.iterdir()):
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            resolved = entry.resolve()
            manifest_path = resolved / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            td_dir = resolved / "torch_dist"
            latest_iter = None
            if (td_dir / "latest_checkpointed_iteration.txt").is_file():
                latest_iter = (td_dir / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip()
            rows.append(
                {
                    "model_id": model_dir.name,
                    "name": entry.name,
                    "step": manifest.get("step"),
                    "base_model": (manifest.get("metadata") or {}).get("base_model"),
                    "format": manifest.get("format"),
                    "latest_iter": latest_iter,
                    "path": str(entry),
                }
            )
    return rows


def resolve_checkpoint(
    *,
    ckpt_dir: Path | None,
    ckpt_root: Path | None,
    run_name: str | None,
    step: str | None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve user input into ``(iter_dir, manifest_dict)``."""
    manifest: dict[str, Any] = {}

    if ckpt_dir is None:
        if ckpt_root is None:
            if not run_name:
                raise ValueError("Provide either --ckpt-dir or --run-name (with --step).")
            ckpt_root = Path(f"/models/.ckpts-{run_name}")
        if not ckpt_root.is_dir():
            raise FileNotFoundError(f"Checkpoint root does not exist: {ckpt_root}")
        rows = list_available_steps(ckpt_root)
        if not rows:
            raise FileNotFoundError(f"No saved Full-FT weight checkpoints found under {ckpt_root}")
        if step is None or step == "latest":
            chosen = rows[-1]
        else:
            step_norm = step.lstrip("0") or "0"
            matches = [
                r
                for r in rows
                if r["name"] == step
                or (r["name"].lstrip("0") or "0") == step_norm
                or str(r.get("step")) == step_norm
            ]
            if not matches:
                avail = [r["name"] for r in rows]
                raise FileNotFoundError(f"Step {step!r} not found under {ckpt_root}. Available: {avail}")
            chosen = matches[-1]
        ckpt_dir = Path(chosen["path"])

    resolved = ckpt_dir.resolve(strict=True)
    if (resolved / "manifest.json").is_file():
        manifest = json.loads((resolved / "manifest.json").read_text(encoding="utf-8"))

    if (resolved / ".metadata").is_file():
        return resolved, manifest

    td_dir = resolved / "torch_dist" if (resolved / "torch_dist").is_dir() else resolved
    tracker = td_dir / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        raw_iter = tracker.read_text(encoding="utf-8").strip()
        iter_dir = td_dir / (raw_iter if raw_iter.startswith("iter_") else f"iter_{int(raw_iter):07d}")
        if (iter_dir / ".metadata").is_file():
            return iter_dir, manifest

    iter_dirs = sorted(p for p in td_dir.glob("iter_*") if (p / ".metadata").is_file())
    if iter_dirs:
        return iter_dirs[-1], manifest

    raise FileNotFoundError(f"Could not locate a torch_dist iter_* directory containing .metadata under {ckpt_dir}")


def infer_origin_hf_dir(manifest: dict[str, Any], models_dir: Path) -> Path | None:
    base_model = (manifest.get("metadata") or {}).get("base_model")
    if not base_model:
        return None
    candidates = [
        Path(base_model),
        models_dir / Path(base_model).name,
    ]
    for cand in candidates:
        if (cand / "config.json").is_file():
            return cand
    return None


def build_megatron_args(iter_dir: Path, origin_hf_dir: Path, hf_config: Any) -> argparse.Namespace:
    common_pt = iter_dir / "common.pt"
    if common_pt.is_file():
        megatron_args = torch.load(common_pt, weights_only=False)["args"]
        with (
            megatron_args.force_all_mutable()
            if isinstance(megatron_args, EnhancedArgparseNamespace)
            else nullcontext()
        ):
            megatron_args.hf_checkpoint = str(origin_hf_dir)
        return megatron_args

    # Miles Tinker Full-FT torch_dist checkpoints omit common.pt; reconstruct the
    # backend attributes required by miles.backends.megatron_utils.megatron_to_hf.
    hidden_size = int(getattr(hf_config, "hidden_size"))
    num_attention_heads = int(getattr(hf_config, "num_attention_heads"))
    num_query_groups = int(getattr(hf_config, "num_key_value_heads", num_attention_heads))
    head_dim = getattr(hf_config, "head_dim", None)
    if head_dim is None:
        head_dim = hidden_size // num_attention_heads
    return argparse.Namespace(
        num_layers=int(getattr(hf_config, "num_hidden_layers")),
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        kv_channels=int(head_dim),
        vocab_size=int(getattr(hf_config, "vocab_size")),
        num_experts=getattr(hf_config, "num_experts", None),
        hf_checkpoint=str(origin_hf_dir),
        q_lora_rank=getattr(hf_config, "q_lora_rank", None),
        kv_lora_rank=getattr(hf_config, "kv_lora_rank", None),
        qk_head_dim=getattr(hf_config, "qk_nope_head_dim", None),
        qk_pos_emb_head_dim=getattr(hf_config, "qk_rope_head_dim", None),
        v_head_dim=getattr(hf_config, "v_head_dim", None),
    )


def _iter_expert_params(backend_args: Any, name: str, param: torch.Tensor):
    if ".experts." not in name:
        yield name, param
        return
    num_experts = backend_args.num_experts
    if not re.search(r"mlp\.experts\.(.+)\.weight(\d+)", name):
        assert param.shape[0] == num_experts, f"Expected {num_experts} experts in {name}, got {param.shape}"
        for expert_id in range(num_experts):
            yield name.replace(".experts.experts.", ".experts.") + str(expert_id), param[expert_id]
    else:
        yield name, param


def _iter_layer_params(backend_args: Any, name: str, param: torch.Tensor):
    if ".layers." not in name:
        yield name, param
        return
    if not re.search(r"\.layers\.(\d+)\.", name):
        num_layers = backend_args.num_layers
        assert param.shape[0] == num_layers, f"Expected {num_layers} layers in {name}, got {param.shape}"
        for layer_id in range(num_layers):
            layer_name = name.replace(".layers.", f".layers.{layer_id}.")
            yield from _iter_expert_params(backend_args, layer_name, param[layer_id])
    else:
        yield from _iter_expert_params(backend_args, name, param)


def iter_megatron_named_params(backend_args: Any, state_dict: dict[str, torch.Tensor]):
    for name, param in state_dict.items():
        if not isinstance(param, torch.Tensor):
            continue
        yield from _iter_layer_params(backend_args, f"module.module.{name}", param)


def _expected_hf_weight_map(origin_hf_dir: Path) -> dict[str, str]:
    idx_path = origin_hf_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        return dict(json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {})
    single = origin_hf_dir / "model.safetensors"
    if single.is_file():
        with safetensors.safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}
    return {}


def export_to_hf(
    *,
    iter_dir: Path,
    origin_hf_dir: Path,
    output_dir: Path,
    manifest: dict[str, Any],
    chunk_size: int,
    force: bool,
    verify: bool,
) -> dict[str, Any]:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"Output directory already exists: {output_dir} (pass --force to overwrite)")
        shutil.rmtree(output_dir)

    hf_config = load_hf_config(str(origin_hf_dir))
    model_name = type(hf_config).__name__.lower()
    vocab_size = int(getattr(hf_config, "vocab_size"))
    megatron_args = build_megatron_args(iter_dir, origin_hf_dir, hf_config)

    print(f"[export] Loading torch_dist weights on CPU from: {iter_dir}")
    t0 = time.time()
    state_dict: dict[str, Any] = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict,
        storage_reader=_WrappedStorageReader(str(iter_dir)),
        planner=_ModelOnlyLoadPlanner(),
        no_dist=True,
    )
    load_sec = time.time() - t0
    print(f"[export] Loaded {len(state_dict)} Megatron parameter tensors in {load_sec:.2f}s")

    conversion_args = argparse.Namespace(backend=megatron_args, hf_checkpoint=origin_hf_dir)
    shards: list[dict[str, torch.Tensor]] = [{}]
    current_size = 0
    total_size = 0
    total_tensors = 0
    non_finite_keys: list[str] = []

    for m_name, m_param in iter_megatron_named_params(megatron_args, state_dict):
        m_param = remove_padding(m_name, m_param, vocab_size)
        for hf_name, hf_param in convert_to_hf(conversion_args, model_name, m_name, m_param):
            tensor = hf_param.detach().contiguous()
            if verify and not torch.isfinite(tensor).all().item():
                non_finite_keys.append(hf_name)
            nbytes = tensor.numel() * tensor.element_size()
            if shards[-1] and current_size + nbytes > chunk_size:
                shards.append({})
                current_size = 0
            shards[-1][hf_name] = tensor
            current_size += nbytes
            total_size += nbytes
            total_tensors += 1

    if non_finite_keys:
        raise RuntimeError(f"Non-finite values (NaN/Inf) detected in exported tensors: {non_finite_keys[:10]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    num_files = len(shards)
    weight_map: dict[str, str] = {}
    for idx, shard_tensors in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{num_files:05d}.safetensors" if num_files > 1 else "model.safetensors"
        for k in shard_tensors:
            weight_map[k] = fname

    if num_files > 1:
        index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )

    t1 = time.time()
    for idx, shard_tensors in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{num_files:05d}.safetensors" if num_files > 1 else "model.safetensors"
        safetensors.torch.save_file(shard_tensors, str(output_dir / fname))
    save_sec = time.time() - t1
    print(f"[export] Wrote {total_tensors} HF tensors across {num_files} shard(s) ({total_size / 1e9:.2f} GB) in {save_sec:.2f}s")

    # Copy tokenizer, config.json, generation_config.json, etc. from origin HF dir
    copied_assets: list[str] = []
    for item in sorted(origin_hf_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name == "model.safetensors.index.json" or item.name.endswith(".safetensors"):
            continue
        shutil.copy2(item, output_dir / item.name)
        copied_assets.append(item.name)

    verification: dict[str, Any] = {"enabled": verify}
    if verify:
        expected_map = _expected_hf_weight_map(origin_hf_dir)
        exported_keys = set(weight_map.keys())
        expected_keys = set(expected_map.keys())
        missing = sorted(expected_keys - exported_keys)
        unexpected = sorted(exported_keys - expected_keys)
        if missing or unexpected:
            raise RuntimeError(
                f"Exported HF key mismatch vs {origin_hf_dir}: "
                f"missing={missing[:10]} (total {len(missing)}), "
                f"unexpected={unexpected[:10]} (total {len(unexpected)})"
            )

        # Spot-check tensor shapes and L2 weight delta vs base HF model
        probe_candidates = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            f"model.layers.{megatron_args.num_layers - 1}.mlp.down_proj.weight",
            "lm_head.weight",
        ]
        probes: dict[str, Any] = {}
        for key in probe_candidates:
            if key not in weight_map or key not in expected_map:
                continue
            with safetensors.safe_open(str(origin_hf_dir / expected_map[key]), framework="pt", device="cpu") as f_base:
                base_t = f_base.get_tensor(key)
            with safetensors.safe_open(str(output_dir / weight_map[key]), framework="pt", device="cpu") as f_exp:
                exp_t = f_exp.get_tensor(key)
            if base_t.shape != exp_t.shape:
                raise RuntimeError(f"Shape mismatch on {key}: base={tuple(base_t.shape)} vs exported={tuple(exp_t.shape)}")
            diff = (exp_t.float() - base_t.float())
            l2 = float(torch.linalg.vector_norm(diff).item())
            max_abs = float(diff.abs().max().item())
            probes[key] = {
                "shape": list(exp_t.shape),
                "dtype": str(exp_t.dtype),
                "l2_delta_vs_base": round(l2, 6),
                "max_abs_delta_vs_base": round(max_abs, 6),
            }
        verification.update(
            {
                "key_match": True,
                "num_keys": len(exported_keys),
                "non_finite_keys": 0,
                "probes": probes,
            }
        )

    report = {
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_iter_dir": str(iter_dir),
        "origin_hf_dir": str(origin_hf_dir),
        "output_dir": str(output_dir),
        "model_config_class": model_name,
        "vocab_size": vocab_size,
        "num_shards": num_files,
        "num_tensors": total_tensors,
        "total_bytes": total_size,
        "copied_assets": copied_assets,
        "source_manifest": manifest,
        "verification": verification,
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Miles Full-FT Megatron torch_dist checkpoint to HuggingFace Safetensors on CPU.")
    parser.add_argument("--run-name", type=str, default=None, help="Experiment name (resolves /models/.ckpts-<run-name>).")
    parser.add_argument("--ckpt-root", type=Path, default=None, help="Explicit checkpoint root dir (e.g. /models/.fullft-12h-ckpts).")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="Explicit weights/<step> or torch_dist/iter_* directory.")
    parser.add_argument("--step", type=str, default="latest", help="Checkpoint step name/number or 'latest'.")
    parser.add_argument("--list-steps", action="store_true", help="List available saved Full-FT steps and exit.")
    parser.add_argument("--origin-hf-dir", type=Path, default=None, help="Base HuggingFace model dir (auto-inferred from manifest if omitted).")
    parser.add_argument("--models-dir", type=Path, default=Path("/models"), help="Local models root for inferring --origin-hf-dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for exported HF model.")
    parser.add_argument("--chunk-size-gb", type=float, default=4.5, help="Max safetensors shard size in GB (default: 4.5).")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite --output-dir if it already exists.")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-export key/NaN/delta verification.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths and print plan without reading/writing weights.")
    args = parser.parse_args()

    if args.list_steps:
        root = args.ckpt_root or (Path(f"/models/.ckpts-{args.run_name}") if args.run_name else None)
        if root is None:
            raise ValueError("--list-steps requires --run-name or --ckpt-root.")
        print(json.dumps(list_available_steps(root), indent=2))
        return

    iter_dir, manifest = resolve_checkpoint(
        ckpt_dir=args.ckpt_dir,
        ckpt_root=args.ckpt_root,
        run_name=args.run_name,
        step=args.step,
    )

    origin_hf_dir = args.origin_hf_dir or infer_origin_hf_dir(manifest, args.models_dir)
    if origin_hf_dir is None or not (origin_hf_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Could not find origin HF model directory (got {origin_hf_dir}). Pass --origin-hf-dir explicitly."
        )

    output_dir = args.output_dir
    if output_dir is None:
        tag = args.run_name or iter_dir.parent.parent.parent.parent.name
        step_tag = manifest.get("name") or iter_dir.name
        output_dir = args.models_dir / "hf-exports" / f"{tag}-step{step_tag}"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "source_iter_dir": str(iter_dir),
                    "origin_hf_dir": str(origin_hf_dir),
                    "output_dir": str(output_dir),
                    "source_manifest": manifest,
                },
                indent=2,
            )
        )
        return

    report = export_to_hf(
        iter_dir=iter_dir,
        origin_hf_dir=origin_hf_dir,
        output_dir=output_dir,
        manifest=manifest,
        chunk_size=int(math.floor(args.chunk_size_gb * (1024**3))),
        force=args.force,
        verify=not args.no_verify,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
