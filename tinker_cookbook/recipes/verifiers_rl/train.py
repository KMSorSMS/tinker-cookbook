from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import cast

import chz
import verifiers.v1 as vf
from verifiers.v1.utils.trace_store import append_episode

from tinker_cookbook import cli_utils
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer
from tinker_cookbook.recipes.verifiers_rl.trace_annotations import (
    BatchAnnotationTracker,
    stamp_episode_arrival,
)
from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
    VerifiersEnvGroupBuilder,
    VerifiersRLDatasetBuilder,
    check_single_retry_layer,
    convert_episodes_to_trajectory_group,
    episode_infra_error,
    get_vf_env,
    load_vf_env,
    run_group_episodes,
    set_batch_annotation_tracker,
    set_vf_env,
)
from tinker_cookbook.rl import rollouts, train
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_strategy import RolloutStrategy
from tinker_cookbook.rl.types import EnvGroupBuilder, TrajectoryGroup

logger = logging.getLogger(__name__)


class _DowngradeTryAgainFilter(logging.Filter):
    """Downgrade the tinker SDK's routine long-poll heartbeat to DEBUG.

    ``tinker.lib.api_future_impl`` logs every retry of a long-poll whose answer
    was "try_again" at WARNING. That is the SDK's normal poll cycle, not a fault,
    and it buries the warnings that do matter (a dead sandbox, a dropped group).
    Only that exact message is touched: a transport failure or a 5xx from the
    same module still logs at WARNING.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if "because of try_again" not in record.getMessage():
            return True
        record.levelno = logging.DEBUG
        record.levelname = "DEBUG"
        # The root logger runs at INFO and the handlers are NOTSET, so rewriting
        # the level alone would still print it: drop it unless DEBUG is enabled.
        return logging.getLogger(record.name).isEnabledFor(logging.DEBUG)


@chz.chz
class CLIConfig:
    # model configuration
    model_name: str = "Qwen/Qwen3.5-4B"
    # Local tokenizer directory for training and rollouts. Defaults to the model ID.
    tokenizer_path: str | None = None
    lora_rank: int = 32
    renderer_name: str | None = "qwen3_5_disable_thinking"

    # Re-sample the episodes an infrastructure failure killed (dead sandbox, reset
    # connection, broken task hook) instead of training on them as reward-0
    # samples. A slot qualifies only while its own execution time — queueing
    # excluded — stays under `max_infra_failure_duration_s`, so an outage is
    # retried and a task that burns 20 minutes before dying is not. Below 75%
    # survivors the whole group is skipped.
    infra_resamples: int = 3
    max_infra_failure_duration_s: float = 120.0
    # Re-sample a whole batch whose every group an outage skipped, instead of
    # spending a training step on nothing. See `train.Config.batch_retries`.
    batch_retries: int = 5

    # environment configuration
    vf_env_id: str = "reverse-text"
    vf_env_args: str | None = None  # JSON vf.EnvConfig data merged over the taskset id
    dataset_n: int = -1
    dataset_seed: int | None = None

    # training hyperparameters
    group_size: int = 8
    groups_per_batch: int = 32
    num_substeps: int = 1
    learning_rate: float = 1e-5
    max_tokens: int = 512
    temperature: float = 1.0
    # JSON chat-template kwargs passed through verifiers' train client to the
    # `renderers` chat template that tokenizes
    # each turn, e.g. '{"enable_thinking": false}' for Qwen thinking control.
    chat_template_kwargs: str | None = None
    kl_penalty_coef: float = 0.0
    max_concurrent_rollouts: int = 32

    # logging configuration
    eval_every: int = 0
    save_every: int = 10
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    max_steps: int | None = None


async def cli_main(cli_config: CLIConfig, env: vf.Env | None):
    model_name_short = cli_config.model_name.replace("/", "-")
    date_and_time = datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_name = (
        f"verifiers_rl_{model_name_short}_gp{cli_config.groups_per_batch}_gs{cli_config.group_size}"
        f"_lr{cli_config.learning_rate}_rank{cli_config.lora_rank}_{date_and_time}"
    )

    log_path = cli_config.log_path or f"/tmp/tinker-examples/verifiers_rl/{run_name}"
    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)
    # `train.main()` only replaces the root handlers, so a filter on the SDK's own
    # logger survives it; the isinstance guard keeps a second cli_main() call from
    # stacking duplicates.
    api_future_logger = logging.getLogger("tinker.lib.api_future_impl")
    if not any(isinstance(f, _DowngradeTryAgainFilter) for f in api_future_logger.filters):
        api_future_logger.addFilter(_DowngradeTryAgainFilter())

    env_args = json.loads(cli_config.vf_env_args) if cli_config.vf_env_args else {}
    # Two retry layers would multiply, and verifiers' inner retry runs before the
    # failure is classified: fail at startup instead of overriding the config.
    check_single_retry_layer(env_args, cli_config.infra_resamples)
    sampling_extra = (
        {"chat_template_kwargs": json.loads(cli_config.chat_template_kwargs)}
        if cli_config.chat_template_kwargs
        else {}
    )
    vf_env = env or get_vf_env()
    if vf_env is None:
        vf_env = load_vf_env(cli_config.vf_env_id, env_args)
    set_vf_env(vf_env)

    generate_server = TinkerGenerateServer()
    # Bounds concurrent episodes across the whole batch (each live episode is a
    # harness program plus a sampling stream).
    rollout_semaphore = asyncio.Semaphore(cli_config.max_concurrent_rollouts)
    trace_dir = Path(log_path)
    write_lock = asyncio.Lock()
    annotation_tracker = BatchAnnotationTracker(trace_dir)
    set_batch_annotation_tracker(annotation_tracker)

    async def verifiers_do_group_rollout(
        builder: EnvGroupBuilder,
        policy: TokenCompleter,
        strategy: RolloutStrategy | None = None,
        termination: TerminationRewardPolicy | None = None,
    ) -> TrajectoryGroup | None:
        # `strategy` and `termination` are accepted for signature compatibility
        # but unused: the verifiers environment runs and scores each episode
        # itself.
        del strategy, termination
        generate_server.set_sampling_client(cast(TinkerTokenCompleter, policy).sampling_client)
        ctx = vf.ModelContext(
            model=cli_config.model_name,
            client=generate_server.train_client_config(
                cli_config.model_name, tokenizer_path=cli_config.tokenizer_path
            ),
            sampling=vf.SamplingConfig.model_validate(
                {
                    "max_tokens": cli_config.max_tokens,
                    "temperature": cli_config.temperature,
                    **sampling_extra,
                }
            ),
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
            await append_episode(trace_dir, episode, write_lock)

        episodes = await run_group_episodes(
            vf_builder.vf_env,
            vf_builder.task,
            ctx,
            group_size=cli_config.group_size,
            semaphore=rollout_semaphore,
            on_complete=save_episode,
            infra_resamples=cli_config.infra_resamples,
            max_infra_failure_duration_s=cli_config.max_infra_failure_duration_s,
        )
        traj_group = convert_episodes_to_trajectory_group(episodes)
        if traj_group is not None and step is not None:
            surviving = [ep for ep in episodes if episode_infra_error(ep) is None]
            annotation_tracker.record_group(step, traj_group, surviving)
        return traj_group

    # Override do_group_rollout in the rollouts module, where the rollout
    # pipeline resolves it. (Rebinding the name re-exported on rl.train has
    # no effect on calls made inside tinker_cookbook.rl.rollouts.)
    rollouts.do_group_rollout = verifiers_do_group_rollout

    dataset_builder = VerifiersRLDatasetBuilder(
        vf_env_id=cli_config.vf_env_id,
        vf_env_args=env_args,
        groups_per_batch=cli_config.groups_per_batch,
        dataset_n=cli_config.dataset_n,
        dataset_seed=cli_config.dataset_seed,
    )

    config = train.Config(
        learning_rate=cli_config.learning_rate,
        dataset_builder=dataset_builder,
        model_name=cli_config.model_name,
        tokenizer_path=cli_config.tokenizer_path,
        recipe_name="recipe_verifiers_rl",
        renderer_name=cli_config.renderer_name,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        lora_rank=cli_config.lora_rank,
        kl_penalty_coef=cli_config.kl_penalty_coef,
        num_substeps=cli_config.num_substeps,
        wandb_project=cli_config.wandb_project,
        wandb_name=cli_config.wandb_name or run_name,
        log_path=log_path,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        stream_minibatch_config=None,
        max_steps=cli_config.max_steps,
        batch_retries=cli_config.batch_retries,
    )

    async with generate_server, vf_env.serving():
        await train.main(config)


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cli_config, None))
