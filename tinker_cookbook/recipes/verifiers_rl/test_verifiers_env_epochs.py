"""Unit tests for VerifiersRLDatasetBuilder multi-epoch support and deterministic shuffling."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_verifiers_env_module(monkeypatch: pytest.MonkeyPatch):
    """Load verifiers_env.py even in minimal environments without optional chz/verifiers packages."""
    sys.path.insert(0, str(REPO_ROOT))
    if "chz" not in sys.modules:
        try:
            import chz  # noqa: F401
        except ImportError:
            chz_stub = types.ModuleType("chz")
            chz_stub.chz = dataclass  # type: ignore[attr-defined]
            chz_stub.field = field  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "chz", chz_stub)

    if "tinker" not in sys.modules:
        try:
            import tinker  # noqa: F401
        except ImportError:
            tinker_stub = types.ModuleType("tinker")
            tinker_stub.ModelInput = type("ModelInput", (), {})  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "tinker", tinker_stub)

    if "verifiers" not in sys.modules:
        try:
            import verifiers.v1  # noqa: F401
        except ImportError:
            vf_pkg = types.ModuleType("verifiers")
            vf_v1 = types.ModuleType("verifiers.v1")
            for name in ("Env", "EnvConfig", "Episode", "Task"):
                setattr(vf_v1, name, type(name, (), {}))
            vf_pkg.v1 = vf_v1  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "verifiers", vf_pkg)
            monkeypatch.setitem(sys.modules, "verifiers.v1", vf_v1)

    # Load rl.types, completers, determinism without pulling optional rl/__init__ deps
    if "tinker_cookbook.rl" not in sys.modules:
        rl_pkg = types.ModuleType("tinker_cookbook.rl")
        rl_pkg.__path__ = [str(REPO_ROOT / "tinker_cookbook" / "rl")]  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tinker_cookbook.rl", rl_pkg)
    if "tinker_cookbook.completers" not in sys.modules:
        comp_stub = types.ModuleType("tinker_cookbook.completers")
        comp_stub.TokensWithLogprobs = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tinker_cookbook.completers", comp_stub)
    if "tinker_cookbook.rl.types" not in sys.modules:
        rl_types_stub = types.ModuleType("tinker_cookbook.rl.types")
        for name in (
            "EnvGroupBuilder",
            "Metrics",
            "RLDataset",
            "RLDatasetBuilder",
            "Trajectory",
            "TrajectoryGroup",
            "Transition",
        ):
            setattr(rl_types_stub, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, "tinker_cookbook.rl.types", rl_types_stub)

    spec = importlib.util.spec_from_file_location(
        "test_loaded_verifiers_env",
        REPO_ROOT / "tinker_cookbook" / "recipes" / "verifiers_rl" / "verifiers_env.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    spec.loader.exec_module(mod)
    return mod


class _SinglePassTaskSet:
    """TaskSet double that fails if iterated more than once (verifying single materialization)."""

    INFINITE = False

    def __init__(self, items: list[str]):
        self._items = list(items)
        self.iter_count = 0

    def take(self, n: int) -> "_SinglePassTaskSet":
        return _SinglePassTaskSet(self._items[:n])

    def __iter__(self):
        self.iter_count += 1
        if self.iter_count > 1:
            raise AssertionError("taskset was iterated more than once across epochs")
        return iter(self._items)


def test_multi_epoch_single_materialization_and_deterministic_shuffle(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_verifiers_env_module(monkeypatch)
    base_items = [f"task-{i}" for i in range(12)]

    async def _build(seed: int | None, num_epochs: int, dataset_n: int = -1):
        ts = _SinglePassTaskSet(base_items)
        fake_env = types.SimpleNamespace(taskset=ts)
        mod.set_vf_env(fake_env)
        builder = mod.VerifiersRLDatasetBuilder(
            vf_env_id="dummy",
            groups_per_batch=4,
            dataset_n=dataset_n,
            dataset_seed=seed,
            num_epochs=num_epochs,
        )
        ds, eval_ds = await builder()
        assert eval_ds is None
        return ds.tasks

    # 1. Seeded multi-epoch: reproducible across runs, distinct order per epoch, single-pass safe
    run1 = asyncio.run(_build(seed=42, num_epochs=3))
    run2 = asyncio.run(_build(seed=42, num_epochs=3))
    assert run1 == run2
    assert len(run1) == 36
    ep0, ep1, ep2 = run1[:12], run1[12:24], run1[24:36]
    assert sorted(ep0) == sorted(base_items)
    assert sorted(ep1) == sorted(base_items)
    assert sorted(ep2) == sorted(base_items)
    assert ep0 != ep1 and ep1 != ep2 and ep0 != ep2

    # 2. Adjacent base seeds (42 vs 43) must not collide across epochs
    other_seed = asyncio.run(_build(seed=43, num_epochs=2))
    assert other_seed[:12] != ep1

    # 3. Unseeded multi-epoch preserves original order verbatim each epoch
    unseeded = asyncio.run(_build(seed=None, num_epochs=2, dataset_n=5))
    assert unseeded == base_items[:5] * 2

    # 4. Invalid num_epochs < 1 fails fast
    with pytest.raises(ValueError, match="num_epochs must be >= 1"):
        asyncio.run(_build(seed=42, num_epochs=0))


def test_train_cli_wires_num_epochs() -> None:
    """Ensure recipes/verifiers_rl/train.py declares CLIConfig.num_epochs and passes it to VerifiersRLDatasetBuilder."""
    src = (REPO_ROOT / "tinker_cookbook" / "recipes" / "verifiers_rl" / "train.py").read_text()
    tree = ast.parse(src)

    cli_fields = set()
    passed_num_epochs = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "CLIConfig":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    cli_fields.add(stmt.target.id)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "VerifiersRLDatasetBuilder"
        ):
            if any(kw.arg == "num_epochs" for kw in node.keywords):
                passed_num_epochs = True

    assert "num_epochs" in cli_fields
    assert passed_num_epochs
