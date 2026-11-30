"""Tests for the verifiers episode -> tinker trajectory conversion (no API calls)."""

import pytest

try:
    import verifiers.v1 as _verifiers  # noqa: F401

    _has_verifiers = True
except ImportError:
    _has_verifiers = False

pytestmark = pytest.mark.skipif(not _has_verifiers, reason="verifiers not installed")


def _user_node(token_ids: list[int], parent: int | None = None):
    import verifiers.v1 as vf

    return vf.MessageNode(
        parent=parent,
        message=vf.UserMessage(content="q"),
        sampled=False,
        token_ids=token_ids,
        mask=[False] * len(token_ids),
    )


def _assistant_node(
    parent: int,
    scaffold: list[int],
    sampled: list[int],
    logprobs: list[float],
):
    import verifiers.v1 as vf

    return vf.MessageNode(
        parent=parent,
        message=vf.AssistantMessage(content="a"),
        sampled=True,
        token_ids=scaffold + sampled,
        mask=[False] * len(scaffold) + [True] * len(sampled),
        logprobs=logprobs,
    )


def _episode(nodes, rewards=None, metrics=None):
    import verifiers.v1 as vf

    trace = vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData.model_validate({"idx": 0})),
        agent=vf.AgentInfo(config=vf.AgentConfig.model_validate({})),
        nodes=nodes,
        rewards=rewards or {},
        metrics=metrics or {},
        is_completed=True,
        ok=True,
    )
    episode = vf.Episode(task=trace.task, traces=[trace], ok=True)
    return episode


class TestConvertEpisodesToTrajectoryGroup:
    def test_single_turn_episode(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1, 2, 3]),
                _assistant_node(parent=0, scaffold=[4, 5], sampled=[6, 7], logprobs=[-0.1, -0.2]),
            ],
            rewards={"correct": vf.Reward(score=1.0)},
            metrics={"accuracy": 1.0, "unscored": None},
        )
        group = convert_episodes_to_trajectory_group([episode])

        assert group.final_rewards_G == [1.0]
        assert group.metrics_G == [{"accuracy": 1.0}]
        [trajectory] = group.trajectories_G
        [transition] = trajectory.transitions
        # The observation is the full context: prompt plus the assistant
        # node's unsampled generation-prompt scaffold.
        assert transition.ob.to_ints() == [1, 2, 3, 4, 5]
        assert transition.ac.tokens == [6, 7]
        assert transition.ac.maybe_logprobs == pytest.approx([-0.1, -0.2])
        assert transition.episode_done
        assert trajectory.final_ob.to_ints() == [1, 2, 3, 4, 5, 6, 7]

    def test_multi_turn_episode_extends_by_prefix(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1, 2]),
                _assistant_node(parent=0, scaffold=[3], sampled=[4, 5], logprobs=[-0.1, -0.2]),
                _user_node([6, 7], parent=1),
                _assistant_node(parent=2, scaffold=[8], sampled=[9], logprobs=[-0.3]),
            ]
        )
        group = convert_episodes_to_trajectory_group([episode])

        [trajectory] = group.trajectories_G
        first, second = trajectory.transitions
        assert first.ob.to_ints() == [1, 2, 3]
        assert first.ac.tokens == [4, 5]
        assert not first.episode_done
        # The second observation extends the first observation+action, so
        # trajectory_to_data can merge the turns into one datum.
        assert second.ob.to_ints() == [1, 2, 3, 4, 5, 6, 7, 8]
        assert second.ac.tokens == [9]
        assert second.ac.maybe_logprobs == pytest.approx([-0.3])
        assert second.episode_done

    def test_weighted_rewards_sum(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ],
            rewards={
                "correct": vf.Reward(score=1.0),
                "style": vf.Reward(score=0.5, weight=0.2),
                "unscored": None,
            },
        )
        group = convert_episodes_to_trajectory_group([episode])
        assert group.final_rewards_G == [pytest.approx(1.1)]

    def test_failed_episode_stays_in_group(self) -> None:
        """An episode that produced no trace trains on nothing but keeps its
        group slot, so reward centering sees the failure."""
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ok = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ],
            rewards={"correct": vf.Reward(score=1.0)},
        )
        failed = vf.Episode(task=ok.task, traces=[], ok=False)
        group = convert_episodes_to_trajectory_group([ok, failed])

        assert group.final_rewards_G == [1.0, 0.0]
        assert group.metrics_G[1] == {"rollout_failed": 1.0}
        [transition] = group.trajectories_G[1].transitions
        assert transition.ac.tokens == []
        assert transition.episode_done

    def test_multi_agent_episode_is_rejected(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(nodes=[_user_node([1])])
        episode.traces.append(
            vf.Trace(
                task=episode.task,
                agent=vf.AgentInfo(config=vf.AgentConfig.model_validate({}), name="judge"),
            )
        )
        with pytest.raises(ValueError, match="single-agent"):
            convert_episodes_to_trajectory_group([episode])

    def test_branched_trace_folds_into_one_trajectory(self) -> None:
        """A trace with two root-to-leaf paths — what a context-summary handoff
        produces — is still one trajectory: every branch is the policy's own
        tokens, and the group keeps exactly one entry per episode."""
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        #      0 user [1]
        #       ├── 1 assistant [2]
        #       │     └── 4 assistant [3]
        #       └── 2 user [10] ── 3 assistant [4]
        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
                _user_node([10], parent=0),
                _assistant_node(parent=2, scaffold=[], sampled=[4], logprobs=[-0.2]),
                _assistant_node(parent=1, scaffold=[], sampled=[3], logprobs=[-0.3]),
            ]
        )
        assert len(episode.traces[0].branches) == 2
        group = convert_episodes_to_trajectory_group([episode])

        [trajectory] = group.trajectories_G
        spans = {(tuple(t.ob.to_ints()), tuple(t.ac.tokens)) for t in trajectory.transitions}
        assert spans == {((1,), (2,)), ((1, 2), (3,)), ((1, 10), (4,))}
        assert len(trajectory.transitions) == 3
        assert sum(t.episode_done for t in trajectory.transitions) == 1

    def test_shared_node_is_trained_once(self) -> None:
        """A fork below a sampled turn puts that turn on both branches; it must
        be emitted once, with its own context, not twice."""
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        #      0 user [1] ── 1 assistant [2]
        #                       ├── 2 user [10]
        #                       └── 3 assistant [4]
        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
                _user_node([10], parent=1),
                _assistant_node(parent=1, scaffold=[], sampled=[4], logprobs=[-0.2]),
            ]
        )
        assert len(episode.traces[0].branches) == 2
        group = convert_episodes_to_trajectory_group([episode])

        [trajectory] = group.trajectories_G
        assert [t.ac.tokens for t in trajectory.transitions] == [[2], [4]]
        assert [t.ob.to_ints() for t in trajectory.transitions] == [[1], [1, 2]]

    def test_errored_trace_is_failed(self) -> None:
        """A trace that errored keeps its tokens on the graph but must not train."""
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ],
            rewards={"correct": vf.Reward(score=0.0)},
            metrics={"accuracy": 0.0},
        )
        episode.traces[0].ok = False
        group = convert_episodes_to_trajectory_group([episode])

        assert group.final_rewards_G == [0.0]
        assert group.metrics_G == [{"accuracy": 0.0, "rollout_failed": 1.0}]
        [transition] = group.trajectories_G[0].transitions
        assert transition.ac.tokens == []

    def test_failed_episode_standing_wins_over_ok_trace(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ]
        )
        episode.ok = False
        group = convert_episodes_to_trajectory_group([episode])
        assert group.metrics_G == [{"rollout_failed": 1.0}]
        assert group.trajectories_G[0].transitions[0].ac.tokens == []

    def test_non_trainable_agent_is_rejected(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ]
        )
        episode.traces[0].agent.trainable = False
        with pytest.raises(ValueError, match="not trainable"):
            convert_episodes_to_trajectory_group([episode])

    def test_missing_logprobs_raise(self) -> None:
        """The endpoint must return one logprob per sampled token; never invent them."""
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2, 3], logprobs=[]),
            ]
        )
        with pytest.raises(ValueError, match="logprobs"):
            convert_episodes_to_trajectory_group([episode])

    def test_failed_slot_yields_no_datum_and_keeps_centering(self) -> None:
        """Through the cookbook's own advantage and datum assembly: the failed
        slot contributes no training datum, but its zero reward still centers
        the successful slot's advantage."""
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )
        from tinker_cookbook.rl.data_processing import (
            assemble_training_data,
            compute_advantages,
        )

        ok = _episode(
            nodes=[
                _user_node([1, 2]),
                _assistant_node(parent=0, scaffold=[3], sampled=[4, 5], logprobs=[-0.1, -0.2]),
            ],
            rewards={"correct": vf.Reward(score=1.0)},
        )
        failed = vf.Episode(task=ok.task, traces=[], ok=False)
        group = convert_episodes_to_trajectory_group([ok, failed])
        advantages = compute_advantages([group])
        data, metadata = assemble_training_data([group], advantages)

        assert advantages[0].tolist() == [pytest.approx(0.5), pytest.approx(-0.5)]
        assert metadata == [{"group_idx": 0, "traj_idx": 0}]
        [datum] = data
        # The datum is the right-shifted input with left-shifted targets.
        assert datum.model_input.to_ints() == [1, 2, 3, 4]
        assert datum.loss_fn_inputs["target_tokens"].tolist() == [2, 3, 4, 5]


class TestInfrastructureFailures:
    """An outage is not a policy failure: it must not become a reward-0 sample."""

    @staticmethod
    def _good() -> "vf.Episode":
        import verifiers.v1 as vf

        return _episode(
            nodes=[
                _user_node([1, 2]),
                _assistant_node(parent=0, scaffold=[], sampled=[3], logprobs=[-0.1]),
            ],
            rewards={"correct": vf.Reward(score=1.0)},
        )

    @staticmethod
    def _casualty(error_type: str, task) -> "vf.Episode":
        import verifiers.v1 as vf

        episode = vf.Episode(task=task, traces=[], ok=False)
        episode.errors.append(vf.Error(type=error_type, message="the sandbox went away"))
        return episode

    def test_infra_casualty_is_dropped_not_trained(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        good = self._good()
        episodes = [good for _ in range(7)] + [self._casualty("ConnectionResetError", good.task)]
        group = convert_episodes_to_trajectory_group(episodes)

        assert group is not None
        # Seven samples, all still rewarded 1.0: the dead sandbox does not drag
        # the group mean down and hand its siblings a fabricated advantage.
        assert group.final_rewards_G == [1.0] * 7
        assert [error.error_type for error in group.rollout_errors] == ["ConnectionResetError"]

    def test_group_below_the_floor_is_skipped(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        good = self._good()
        episodes = [good for _ in range(5)] + [
            self._casualty("RemoteDisconnected", good.task) for _ in range(3)
        ]
        # 5 of 8 survivors is below ceil(0.75 * 8) = 6: a baseline that small is
        # noisier than the signal it carries.
        assert convert_episodes_to_trajectory_group(episodes) is None
        assert convert_episodes_to_trajectory_group(episodes, min_successful=5) is not None

    def test_recovered_attempt_errors_do_not_drop_an_ok_episode(self) -> None:
        """verifiers keeps the errors of attempts that were later retried
        successfully; a success stamp still means the episode is fine."""
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = self._good()
        episode.errors.append(vf.Error(type="SandboxError", message="first attempt died"))
        group = convert_episodes_to_trajectory_group([episode])

        assert group is not None
        assert group.final_rewards_G == [1.0]
        assert group.rollout_errors == []

    def test_policy_failure_still_trains_as_reward_zero(self) -> None:
        """A failure the policy owns keeps its slot, so centering sees it."""
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        good = self._good()
        policy_failure = vf.Episode(task=good.task, traces=[], ok=False)
        policy_failure.errors.append(vf.Error(type="BadRequestError", message="too long"))
        group = convert_episodes_to_trajectory_group(
            [good, policy_failure, *[good for _ in range(6)]]
        )

        assert group is not None
        assert group.final_rewards_G == [1.0, 0.0] + [1.0] * 6
        assert group.metrics_G[1] == {"rollout_failed": 1.0}


class TestRunGroupEpisodes:
    """Re-sampling only pays for failures that were cheap to learn about."""

    class _Slot:
        def __init__(self, task) -> None:
            import uuid

            self.task = task
            self.id = uuid.uuid4().hex
            self.n = 0
            self.attempts = 0
            self.started = None  # verifiers stamps this inside the permit

    class _Env:
        """Plans slots and plays back a scripted outcome per slot attempt."""

        def __init__(self, plan) -> None:
            import verifiers.v1 as vf

            self.plan = plan  # plan(slot) -> (sleep_s, ok)
            self.calls = 0
            self.task = vf.TraceTask(
                type="Task", data=vf.TaskData.model_validate({"idx": 0, "name": "t"})
            )

        def slots(self, task, n: int = 1):
            import uuid

            planned = []
            for _ in range(n):
                slot = TestRunGroupEpisodes._Slot(task)
                slot.n = len(planned)
                planned.append(slot)
            return planned

        async def run_slot(self, slot, ctx, semaphore, on_complete=None, on_trace=None):
            import asyncio

            import verifiers.v1 as vf

            self.calls += 1
            slot.attempts += 1
            # verifiers holds the permit for the whole attempt and never sets
            # RunSlot.started, so the fake does the same: the clock passed in as
            # `semaphore` is what knows when real work began.
            async with semaphore:
                sleep_s, ok = self.plan(slot)
                if sleep_s:
                    await asyncio.sleep(sleep_s)
            if ok:
                episode = _episode(
                    nodes=[
                        _user_node([1]),
                        _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
                    ]
                )
            else:
                episode = vf.Episode(task=slot.task, traces=[], ok=False)
                episode.errors.append(
                    vf.Error(type="ConnectionResetError", message="the sandbox went away")
                )
            episode.id = slot.id
            if on_complete is not None:
                await on_complete(episode)
            return episode

    @staticmethod
    def _run(env, **kwargs):
        import asyncio

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import run_group_episodes

        kwargs.setdefault("group_size", 8)
        kwargs.setdefault("semaphore", asyncio.Semaphore(4))
        kwargs.setdefault("infra_resamples", 1)
        kwargs.setdefault("max_infra_failure_duration_s", 120.0)
        return asyncio.run(run_group_episodes(env, env.task, None, **kwargs))

    def test_cheap_failure_is_resampled_with_fresh_slots(self) -> None:
        env = self._Env(lambda slot: (0.0, False))
        seen: list[str] = []

        async def on_complete(episode):
            seen.append(episode.id)

        episodes = self._run(env, on_complete=on_complete)

        assert env.calls == 16, env.calls  # 8 slots, one re-sampling round
        assert len(episodes) == 8
        assert len(set(seen)) == 16, "a re-run must not reuse the previous episode id"

    def test_cheap_failure_keeps_trying_until_the_budget(self) -> None:
        env = self._Env(lambda slot: (0.0, False))
        self._run(env, infra_resamples=3)
        assert env.calls == 32, env.calls  # 4 rounds of 8

    def test_slow_failure_is_not_resampled(self) -> None:
        # A bad image: every slot burns 0.2s before dying, well over the 0.05s bar.
        env = self._Env(lambda slot: (0.2, False))
        episodes = self._run(env, max_infra_failure_duration_s=0.05)

        assert env.calls == 8, env.calls  # one round, no re-sampling
        assert len(episodes) == 8
        assert all(not episode.ok for episode in episodes)

    def test_queue_time_does_not_hide_a_cheap_failure(self) -> None:
        """The 00:28 case: a group that waited behind the batch, then lost the
        tunnel for 50ms. The round's wall time is over the bar; each slot is
        judged on its own execution window, so the cheap ones still come back."""
        # Call 1 is the slot that burns 0.2s; calls 2-8 fail instantly; the retry
        # round (calls 9+) recovers the cheap ones.
        env = self._Env(
            lambda slot: (0.2, False) if env.calls == 1 else (0.0, env.calls > 8)
        )
        episodes = self._run(env, max_infra_failure_duration_s=0.05)

        assert env.calls == 15, env.calls  # 8 + the 7 cheap siblings, not the slow one
        assert [episode.ok for episode in episodes] == [False] + [True] * 7

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        group = convert_episodes_to_trajectory_group(episodes)
        assert group is not None and len(group.trajectories_G) == 7


class TestRetryLayerGuard:
    def test_two_retry_layers_are_rejected_at_startup(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            check_single_retry_layer,
        )

        doubled = {
            "taskset": {"id": "verifiers-agentenv"},
            "retries": {"rules": [{"type": "SandboxError", "max_retries": 2}]},
        }
        with pytest.raises(ValueError, match="two layers"):
            check_single_retry_layer(doubled, infra_resamples=3)

        # Either layer alone is fine, and an all-zero config is what training wants.
        check_single_retry_layer(doubled, infra_resamples=0)
        check_single_retry_layer({}, infra_resamples=3)
        check_single_retry_layer({"retries": {"max_retries": 0}}, infra_resamples=3)


class TestRolloutErrorMetrics:
    def test_skipped_group_is_counted(self) -> None:
        from tinker_cookbook.rl.rollouts import RolloutErrorCounter

        counter = RolloutErrorCounter()
        counter.ingest(None)
        assert counter.get_metrics()["rollout_errors/groups_skipped"] == 1.0

    def test_none_group_survives_the_constant_reward_filter(self) -> None:
        import asyncio
        from unittest.mock import patch

        from tinker_cookbook.rl import rollouts

        async def no_group(*args, **kwargs):
            return None

        with patch.object(rollouts, "do_group_rollout", no_group):
            result = asyncio.run(
                rollouts.do_group_rollout_and_filter_constant_reward(
                    sampling_client=None,
                    env_group_builder=object(),
                    max_tokens=8,
                    temperature=1.0,
                    do_remove_constant_reward_groups=True,
                )
            )
        assert result is None


class TestNonTrainableBranches:
    """A rejected compaction attempt is a dangling leaf verifiers marks non-trainable."""

    @staticmethod
    def _compaction_attempt(parent: int, sampled: list[int], logprobs: list[float]):
        import verifiers.v1 as vf

        node = _assistant_node(parent=parent, scaffold=[], sampled=sampled, logprobs=logprobs)
        # Built from data so this file also type-checks against releases without
        # semantic edges; the class is skipped there at runtime.
        return vf.MessageNode.model_validate(
            {
                **node.model_dump(),
                "semantic_parents": [{"node": parent, "type": "compaction_attempt"}],
            }
        )

    def test_rejected_attempt_beside_real_path_is_excluded(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
                self._compaction_attempt(parent=0, sampled=[9], logprobs=[-0.9]),
            ]
        )
        assert [getattr(b, "trainable", None) for b in episode.traces[0].branches] == [True, False]
        group = convert_episodes_to_trajectory_group([episode])
        [transition] = group.trajectories_G[0].transitions
        assert transition.ac.tokens == [2]

    def test_only_rejected_attempts_is_rejected(self) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        episode = _episode(
            nodes=[
                _user_node([1]),
                self._compaction_attempt(parent=0, sampled=[9], logprobs=[-0.9]),
            ]
        )
        assert [getattr(b, "trainable", None) for b in episode.traces[0].branches] == [False]
        with pytest.raises(ValueError, match="compaction"):
            convert_episodes_to_trajectory_group([episode])


class TestBuildErrorHandling:
    """AgentENV BuildError is an infrastructure failure, not a policy reward-0 sample."""

    def test_build_error_is_classified_as_infra_and_dropped(self) -> None:
        import verifiers.v1 as vf
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
            episode_infra_error,
        )

        good = _episode(
            nodes=[
                _user_node([1]),
                _assistant_node(parent=0, scaffold=[], sampled=[2], logprobs=[-0.1]),
            ],
        )
        broken = _episode(nodes=[])
        broken.ok = False
        broken.traces = []
        broken.errors.append(vf.Error(type="BuildError", message="AgentENV build exited 1"))
        assert episode_infra_error(broken) == "BuildError"

        # 1/8 BuildError: drop the broken episode, keep the 7 healthy siblings' true mean (1.0).
        group = convert_episodes_to_trajectory_group([broken] + [good] * 7)
        assert group is not None
        assert len(group.trajectories_G) == 7
        assert all(r == good.traces[0].reward for r in group.final_rewards_G)

        # 8/8 BuildError: drop the whole group instead of reporting 8 policy 0-reward failures.
        assert convert_episodes_to_trajectory_group([broken] * 8) is None
