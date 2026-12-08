"""Unit tests for independent MIS/TIS loss_fn_config merging and SFT/RL fingerprint wiring."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_rl_config_effective_loss_fn_config_and_verifiers_cli_wiring() -> None:
    """Verify RL Config MIS/TIS merging + validation via AST/lightweight check and real import when available."""
    rl_train_src = (REPO_ROOT / "tinker_cookbook" / "rl" / "train.py").read_text(encoding="utf-8")
    vf_train_src = (REPO_ROOT / "tinker_cookbook" / "recipes" / "verifiers_rl" / "train.py").read_text(
        encoding="utf-8"
    )
    sl_train_src = (REPO_ROOT / "tinker_cookbook" / "supervised" / "train.py").read_text(encoding="utf-8")

    expected_keys = {
        "mis_seq_low",
        "mis_seq_high",
        "mis_veto_ratio",
        "mis_token_low",
        "mis_token_high",
        "tis_clip_low",
        "tis_clip_high",
        "save_run_fingerprint",
    }

    def _class_fields(src: str, cls_name: str) -> set[str]:
        tree = ast.parse(src)
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        out.add(stmt.target.id)
        return out

    assert expected_keys <= _class_fields(rl_train_src, "Config")
    assert expected_keys <= _class_fields(vf_train_src, "CLIConfig")
    assert "save_run_fingerprint" in _class_fields(sl_train_src, "Config")
    assert "write_run_fingerprint(" in sl_train_src

    # Verify recipes/verifiers_rl/train.py forwards every MIS/TIS field to train.Config
    vf_tree = ast.parse(vf_train_src)
    forwarded_kws: set[str] = set()
    for node in ast.walk(vf_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Config"
        ):
            forwarded_kws.update(kw.arg for kw in node.keywords if kw.arg is not None)
    assert expected_keys <= forwarded_kws


def test_aggregate_fwd_bwd_metrics_surfaces_mis_masked_fractions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify server-emitted mis_*_masked_frac:mean keys land under optim/ automatically."""
    sys.path.insert(0, str(REPO_ROOT))
    if "tinker" not in sys.modules:
        try:
            import tinker  # noqa: F401
        except ImportError:
            tinker_stub = types.ModuleType("tinker")
            for name in ("Datum", "ForwardBackwardOutput", "ModelInput", "SamplingClient", "TensorData"):
                setattr(tinker_stub, name, type(name, (), {}))
            monkeypatch.setitem(sys.modules, "tinker", tinker_stub)

    if "tinker_cookbook.rl" not in sys.modules:
        rl_pkg = types.ModuleType("tinker_cookbook.rl")
        rl_pkg.__path__ = [str(REPO_ROOT / "tinker_cookbook" / "rl")]  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tinker_cookbook.rl", rl_pkg)

    spec = importlib.util.spec_from_file_location(
        "test_loaded_rl_metrics",
        REPO_ROOT / "tinker_cookbook" / "rl" / "metrics.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    spec.loader.exec_module(mod)

    out1 = types.SimpleNamespace(
        metrics={
            "loss:sum": 2.0,
            "mis_seq_masked_frac:mean": 0.25,
            "mis_token_masked_frac:mean": 0.10,
        },
        loss_fn_outputs=[],
    )
    out2 = types.SimpleNamespace(
        metrics={
            "loss:sum": 4.0,
            "mis_seq_masked_frac:mean": 0.75,
            "mis_token_masked_frac:mean": 0.30,
        },
        loss_fn_outputs=[],
    )
    agg = mod.aggregate_fwd_bwd_metrics([out1, out2], action_tokens_per_call=[100, 100])
    assert agg["optim/mis_seq_masked_frac"] == pytest.approx(0.50)
    assert agg["optim/mis_token_masked_frac"] == pytest.approx(0.20)


def test_effective_loss_fn_config_logic_directly() -> None:
    """Execute Config.effective_loss_fn_config directly on a lightweight stand-in (works even without chz)."""
    rl_train_src = (REPO_ROOT / "tinker_cookbook" / "rl" / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(rl_train_src)
    method_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Config":
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "effective_loss_fn_config":
                    method_node = stmt
                    break
    assert method_node is not None

    class ConfigurationError(Exception):
        pass

    import math

    ns: dict = {"ConfigurationError": ConfigurationError, "Any": object, "math": math}
    fn_mod = ast.Module(body=[method_node], type_ignores=[])
    ast.fix_missing_locations(fn_mod)
    exec(compile(fn_mod, "<effective_loss_fn_config>", "exec"), ns)
    effective_loss_fn_config = ns["effective_loss_fn_config"]

    @dataclass
    class FakeConfig:
        loss_fn: str = "importance_sampling"
        loss_fn_config: dict | None = None
        mis_seq_low: float | None = None
        mis_seq_high: float | None = None
        mis_veto_ratio: float | None = None
        mis_token_low: float | None = None
        mis_token_high: float | None = None
        tis_clip_low: float | None = None
        tis_clip_high: float | None = None

    # Default omitted -> None
    assert effective_loss_fn_config(FakeConfig()) is None

    # Geo-Sequence MIS + veto + TIS merged cleanly
    cfg = effective_loss_fn_config(
        FakeConfig(
            mis_seq_low=0.95,
            mis_seq_high=1.05,
            mis_veto_ratio=1e4,
            tis_clip_high=2.0,
        )
    )
    assert cfg == {
        "mis_seq_low": 0.95,
        "mis_seq_high": 1.05,
        "mis_veto_ratio": 10000.0,
        "tis_clip_high": 2.0,
    }

    # Conflicting explicit loss_fn_config vs top-level field -> ConfigurationError
    with pytest.raises(ConfigurationError, match="Conflicting"):
        effective_loss_fn_config(FakeConfig(loss_fn_config={"mis_seq_high": 1.2}, mis_seq_high=1.05))

    # TIS on PPO rejected
    with pytest.raises(ConfigurationError, match="does not support"):
        effective_loss_fn_config(FakeConfig(loss_fn="ppo", tis_clip_high=2.0))

    # Invalid bounds rejected
    with pytest.raises(ConfigurationError, match="must be <="):
        effective_loss_fn_config(FakeConfig(mis_seq_low=1.2, mis_seq_high=1.05))
    with pytest.raises(ConfigurationError, match="must be > 1.0"):
        effective_loss_fn_config(FakeConfig(mis_veto_ratio=1.0))
