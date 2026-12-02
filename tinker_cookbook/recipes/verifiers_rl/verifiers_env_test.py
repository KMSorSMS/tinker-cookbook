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

    def test_provider_error_distinguishes_4xx_policy_vs_5xx_or_429_infra(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            episode_infra_error,
        )

        good = self._good()
        bad_400 = vf.Episode(task=good.task, traces=[], ok=False)
        bad_400.errors.append(vf.Error(type="ProviderError", message="context too long", status_code=400))
        assert episode_infra_error(bad_400) is None

        bad_429 = vf.Episode(task=good.task, traces=[], ok=False)
        bad_429.errors.append(vf.Error(type="ProviderError", message="rate limited", status_code=429))
        assert episode_infra_error(bad_429) == "ProviderError"

        bad_503 = vf.Episode(task=good.task, traces=[], ok=False)
        bad_503.errors.append(vf.Error(type="ProviderError", message="upstream down", status_code=503))
        assert episode_infra_error(bad_503) == "ProviderError"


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

