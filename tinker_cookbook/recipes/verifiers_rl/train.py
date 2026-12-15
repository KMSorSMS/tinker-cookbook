from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import chz
import verifiers.v1 as vf
from tinker.types import LossFnType
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.trace_store import EpisodeWriter

from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer
from tinker_cookbook.recipes.verifiers_rl.trace_annotations import (
    BatchAnnotationTracker,
    prune_stale_traces_on_resume,
    stamp_episode_arrival,
)
from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
    VerifiersEnvGroupBuilder,
    VerifiersRLDatasetBuilder,
    convert_episodes_to_trajectory_group,
    get_vf_env,
    load_vf_env,
    set_batch_annotation_tracker,
    set_vf_env,
)
from tinker_cookbook.rl import rollouts, train
from tinker_cookbook.rl.advantages import AdvBaselineMode, AdvNormMode, AdvStdNormMode
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_strategy import RolloutStrategy
from tinker_cookbook.rl.types import EnvGroupBuilder, TrajectoryGroup
from tinker_cookbook.utils.determinism import derive_seed, seed_everything

logger = logging.getLogger(__name__)


@chz.chz
class CLIConfig:
    # model configuration
    model_name: str = "Qwen/Qwen3.5-4B"
    # Local tokenizer directory for training and rollouts. Defaults to the model ID.
    tokenizer_path: str | None = None
    lora_rank: int = 32
    renderer_name: str | None = "qwen3_5_disable_thinking"

    # environment configuration
    vf_env_id: str = "reverse-text"
    vf_env_args: str | None = None  # JSON string or @/path/to/file.json merged over the taskset id
    dataset_n: int = -1
    dataset_seed: int | None = None
    num_epochs: int = 1

    # training hyperparameters
    group_size: int = 8
    groups_per_batch: int = 32
    num_substeps: int = 1
    learning_rate: float = 1e-5
    lr_warmup_steps: int = 0
    grad_clip_norm: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    loss_fn: LossFnType = "importance_sampling"
    loss_fn_config: str | None = None  # optional JSON dict or @/path/to/file.json forwarded to train.Config.loss_fn_config
    remove_constant_reward_groups: bool = False
    dynamic_sampling_refill: bool = False
    dynamic_sampling_max_groups_multiplier: int = 6
    dynamic_sampling_max_inflight_groups: int = 0
    dynamic_sampling_max_straggler_rewinds: int = 1
    dynamic_sampling_max_infra_rewinds: int = 2
    async_max_steps_off_policy: int | None = None
    async_max_inflight_groups: int = 0
    drop_failed_trajectories: bool = False
    turn_discount: float = 1.0
    adv_norm: AdvNormMode = "none"
    adv_baseline: AdvBaselineMode | None = None
    adv_std_norm: AdvStdNormMode | None = None
    normalize_loss_by_active_tokens: bool = False
    compute_post_kl: bool = False
    load_checkpoint_path: str | None = None
    max_tokens: int = 512
    temperature: float = 1.0
    # JSON chat-template kwargs passed through verifiers' train client to the
    # `renderers` chat template that tokenizes
    # each turn, e.g. '{"enable_thinking": false}' for Qwen thinking control.
    chat_template_kwargs: str | None = None
    renderer_thinking_retention: str | None = None
    kl_penalty_coef: float = 0.0
    max_concurrent_rollouts: int = 32

    # logging configuration
    eval_every: int = 0
    save_every: int = 10
    rolling_save_every: int = 0
    rolling_ttl_seconds: int = 7200
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    max_steps: int | None = None
    seed: int | None = None
    deterministic: bool = False
    save_run_fingerprint: bool = True
    # Optional independent MIS/TIS guardrails
    mis_seq_low: float | None = None
    mis_seq_high: float | None = None
    mis_veto_ratio: float | None = None
    mis_token_low: float | None = None
    mis_token_high: float | None = None
    tis_clip_low: float | None = None
    tis_clip_high: float | None = None
    # Optional Replayable Trajectory Dataflow (RTD) tape record / offline replay
    record_trajectory_tape: bool = False
    replay_trajectory_tape_path: str | None = None
    replay_rescore_fn: str | None = None


def _discover_server_max_model_len(base_url: str | None) -> int | None:
    """Best-effort query of Miles /api/v1/server_config for max_tokens_per_sample."""
    url_root = (base_url or os.environ.get("TINKER_BASE_URL") or "").strip().rstrip("/")
    if not url_root:
        return None
    try:
        import urllib.request

        headers: dict[str, str] = {}
        api_key = os.environ.get("TINKER_API_KEY")
        if api_key:
            headers["X-API-Key"] = api_key
        req = urllib.request.Request(f"{url_root}/api/v1/server_config", headers=headers)
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tinker_cfg = data.get("tinker") if isinstance(data.get("tinker"), dict) else {}
        for candidate in (
            tinker_cfg.get("max_tokens_per_sample"),
            data.get("max_tokens_per_sample"),
            tinker_cfg.get("max_tokens_per_datum"),
            data.get("max_tokens_per_datum"),
        ):
            if isinstance(candidate, int) and candidate > 0:
                return int(candidate)
        return None
    except Exception:
        return None


def _load_json_arg(raw: str | None) -> Any:
    """Parse an inline JSON string or load JSON from an `@path` file."""
    if not raw:
        return None
    if raw.startswith("@"):
        return json.loads(Path(raw[1:]).expanduser().read_text(encoding="utf-8"))
    return json.loads(raw)


async def cli_main(cli_config: CLIConfig, env: vf.Env | None):
    if cli_config.deterministic and cli_config.seed is None:
        raise ValueError("deterministic=True requires an explicit seed")
    if cli_config.seed is not None:
        seed_everything(cli_config.seed)
    dataset_seed = cli_config.dataset_seed if cli_config.dataset_seed is not None else cli_config.seed

    model_name_short = cli_config.model_name.replace("/", "-")
    date_and_time = datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_name = (
        f"verifiers_rl_{model_name_short}_gp{cli_config.groups_per_batch}_gs{cli_config.group_size}"
        f"_lr{cli_config.learning_rate}_rank{cli_config.lora_rank}_{date_and_time}"
    )

    log_path = cli_config.log_path or f"/tmp/tinker-examples/verifiers_rl/{run_name}"
    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)
    if cli_config.behavior_if_log_dir_exists == "resume":
        last_ckpt = checkpoint_utils.get_last_checkpoint(log_path)
        if last_ckpt is not None and isinstance(last_ckpt.batch, int):
            resume_step = int(last_ckpt.batch)
            pruned, kept = prune_stale_traces_on_resume(Path(log_path), resume_step)
            if pruned > 0:
                logger.info(
                    "Resume from batch %d: pruned %d stale trace(s) with step >= %d "
                    "from traces.jsonl (kept %d)",
                    resume_step,
                    pruned,
                    resume_step,
                    kept,
                )

    env_args = _load_json_arg(cli_config.vf_env_args) or {}
    loss_fn_config = _load_json_arg(cli_config.loss_fn_config)
    chat_template_kwargs = _load_json_arg(cli_config.chat_template_kwargs)
    if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
        raise ValueError(
            f"chat_template_kwargs must decode to a JSON object, got {type(chat_template_kwargs).__name__}"
        )
    async_config = (
        train.AsyncConfig(
            max_steps_off_policy=cli_config.async_max_steps_off_policy,
            groups_per_batch=cli_config.groups_per_batch,
            max_inflight_groups=cli_config.async_max_inflight_groups,
        )
        if cli_config.async_max_steps_off_policy is not None
        else None
    )
    dataset_builder = VerifiersRLDatasetBuilder(
        vf_env_id=cli_config.vf_env_id,
        vf_env_args=env_args,
        groups_per_batch=cli_config.groups_per_batch,
        dataset_n=cli_config.dataset_n,
        dataset_seed=dataset_seed,
        num_epochs=cli_config.num_epochs,
    )

    config = train.Config(
        learning_rate=cli_config.learning_rate,
        lr_warmup_steps=cli_config.lr_warmup_steps,
        grad_clip_norm=cli_config.grad_clip_norm,
        adam_beta1=cli_config.adam_beta1,
        adam_beta2=cli_config.adam_beta2,
        adam_eps=cli_config.adam_eps,
        weight_decay=cli_config.weight_decay,
        dataset_builder=dataset_builder,
        model_name=cli_config.model_name,
        tokenizer_path=cli_config.tokenizer_path,
        recipe_name="recipe_verifiers_rl",
        renderer_name=cli_config.renderer_name,
        chat_template_kwargs=chat_template_kwargs,
        renderer_thinking_retention=cli_config.renderer_thinking_retention,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        lora_rank=cli_config.lora_rank,
        loss_fn=cli_config.loss_fn,
        loss_fn_config=loss_fn_config,
        remove_constant_reward_groups=cli_config.remove_constant_reward_groups,
        dynamic_sampling_refill=cli_config.dynamic_sampling_refill,
        dynamic_sampling_max_groups_multiplier=cli_config.dynamic_sampling_max_groups_multiplier,
        dynamic_sampling_max_inflight_groups=cli_config.dynamic_sampling_max_inflight_groups,
        dynamic_sampling_max_straggler_rewinds=cli_config.dynamic_sampling_max_straggler_rewinds,
        dynamic_sampling_max_infra_rewinds=cli_config.dynamic_sampling_max_infra_rewinds,
        drop_failed_trajectories=cli_config.drop_failed_trajectories,
        turn_discount=cli_config.turn_discount,
        adv_norm=cli_config.adv_norm,
        adv_baseline=cli_config.adv_baseline,
        adv_std_norm=cli_config.adv_std_norm,
        normalize_loss_by_active_tokens=cli_config.normalize_loss_by_active_tokens,
        compute_post_kl=cli_config.compute_post_kl,
        load_checkpoint_path=cli_config.load_checkpoint_path,
        kl_penalty_coef=cli_config.kl_penalty_coef,
        num_substeps=cli_config.num_substeps,
        wandb_project=cli_config.wandb_project,
        wandb_name=cli_config.wandb_name or run_name,
        log_path=log_path,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        rolling_save_every=cli_config.rolling_save_every,
        rolling_ttl_seconds=cli_config.rolling_ttl_seconds,
        async_config=async_config,
        stream_minibatch_config=None,
        max_steps=cli_config.max_steps,
        seed=cli_config.seed,
        deterministic=cli_config.deterministic,
        save_run_fingerprint=cli_config.save_run_fingerprint,
        mis_seq_low=cli_config.mis_seq_low,
        mis_seq_high=cli_config.mis_seq_high,
        mis_veto_ratio=cli_config.mis_veto_ratio,
        mis_token_low=cli_config.mis_token_low,
        mis_token_high=cli_config.mis_token_high,
        tis_clip_low=cli_config.tis_clip_low,
        tis_clip_high=cli_config.tis_clip_high,
        record_trajectory_tape=cli_config.record_trajectory_tape,
        replay_trajectory_tape_path=cli_config.replay_trajectory_tape_path,
        replay_rescore_fn=cli_config.replay_rescore_fn,
    )

    # Offline tape replay bypasses verifiers sandboxes and TinkerGenerateServer completely.
    if cli_config.replay_trajectory_tape_path is not None:
        await train.main(config)
        return

    sampling_extra = (
        {"chat_template_kwargs": chat_template_kwargs}
        if chat_template_kwargs
        else {}
    )
    vf_env = env or get_vf_env()
    if vf_env is None:
        vf_env = load_vf_env(cli_config.vf_env_id, env_args)
    set_vf_env(vf_env)

    server_max_model_len = _discover_server_max_model_len(getattr(cli_config, "base_url", None))
    generate_server = TinkerGenerateServer(
        model_name=cli_config.model_name,
        max_model_len=server_max_model_len,
    )
    # Bounds concurrent episodes across the whole batch (each live episode is a
    # harness program plus a sampling stream).
    rollout_semaphore = asyncio.Semaphore(cli_config.max_concurrent_rollouts)
    trace_dir = Path(log_path)
    trace_writer = EpisodeWriter(trace_dir, maxsize=256)
    annotation_tracker = BatchAnnotationTracker(
        trace_dir,
        drop_failed_trajectories=cli_config.drop_failed_trajectories,
        advantage_config=config.effective_advantage_config(),
        max_pending_step_lag=(
            max(16, cli_config.async_max_steps_off_policy + 4)
            if cli_config.async_max_steps_off_policy is not None
            else 16
        ),
    )
    set_batch_annotation_tracker(annotation_tracker)

    async def verifiers_do_group_rollout(
        builder: EnvGroupBuilder,
        policy: TokenCompleter,
        strategy: RolloutStrategy | None = None,
        termination: TerminationRewardPolicy | None = None,
    ) -> TrajectoryGroup:
        # `strategy` and `termination` are accepted for signature compatibility
        # but unused: the verifiers environment runs and scores each episode
        # itself.
        del strategy, termination
        tinker_policy = cast(TinkerTokenCompleter, policy)
        group_seed = tinker_policy.seed
        client_cfg = generate_server.train_client_config(
            cli_config.model_name,
            tokenizer_path=cli_config.tokenizer_path,
            thinking_retention=cli_config.renderer_thinking_retention,
        )

        def _make_ctx(slot_idx: int) -> vf.ModelContext:
            sampling_dict = {
                "max_tokens": cli_config.max_tokens,
                "temperature": cli_config.temperature,
                **sampling_extra,
            }
            if group_seed is not None:
                sampling_dict["seed"] = derive_seed(group_seed, slot_idx)
            return vf.ModelContext(
                model=cli_config.model_name,
                client=client_cfg,
                sampling=vf.SamplingConfig.model_validate(sampling_dict),
            )

        vf_builder = cast(VerifiersEnvGroupBuilder, builder)
        step = vf_builder.step
        task_name = getattr(getattr(vf_builder.task, "data", None), "name", None)
        group_id = (
            f"step{step}:{task_name}"
            if step is not None and task_name
            else task_name
        )

        async def save_episode(episode: vf.Episode) -> None:
            stamp_episode_arrival(episode, step=step, kind="train", group_id=group_id)
            await run_shielded(trace_writer.enqueue(episode))

        slots = vf_builder.vf_env.slots(vf_builder.task, cli_config.group_size)
        slot_tasks = [
            asyncio.create_task(
                vf_builder.vf_env.run_slot(
                    slot, _make_ctx(slot_idx), rollout_semaphore, on_complete=save_episode
                )
            )
            for slot_idx, slot in enumerate(slots)
        ]
        try:
            if slot_tasks:
                # Use asyncio.wait(FIRST_EXCEPTION) instead of asyncio.gather so outer
                # cancellation does NOT pre-cancel children before our except handler
                # cancels each non-done task exactly once (avoiding double-cancelling
                # inside a slot's finally/sandbox-teardown block) and awaits all of them.
                done, _ = await asyncio.wait(
                    slot_tasks, return_when=asyncio.FIRST_EXCEPTION
                )
                for st in done:
                    exc = st.exception()
                    if exc is not None:
                        raise exc
            episodes = [st.result() for st in slot_tasks]
        except BaseException:
            for st in slot_tasks:
                if not st.done():
                    st.cancel()
            if slot_tasks:
                await asyncio.gather(*slot_tasks, return_exceptions=True)
            raise
        traj_group = convert_episodes_to_trajectory_group(episodes)
        if step is not None:
            annotation_tracker.record_group(step, traj_group, episodes)
        return traj_group

    # Override do_group_rollout in the rollouts module, where the rollout
    # pipeline resolves it. (Rebinding the name re-exported on rl.train has
    # no effect on calls made inside tinker_cookbook.rl.rollouts.)
    rollouts.do_group_rollout = verifiers_do_group_rollout

    try:
        async with generate_server, vf_env.serving(), trace_writer:
            await train.main(
                config,
                on_sampling_client_update=lambda client, step: generate_server.set_sampling_client(
                    client, version=step
                ),
            )
    finally:
        if trace_writer.failed_writes:
            logger.warning(
                "EpisodeWriter encountered %d failed write(s) to %s/traces.jsonl (last_error=%r)",
                trace_writer.failed_writes,
                trace_dir,
                trace_writer.last_error,
            )


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cli_config, None))
