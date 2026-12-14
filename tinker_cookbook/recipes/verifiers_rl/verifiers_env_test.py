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

    def test_only_rejected_attempts_is_marked_rollout_failed(self) -> None:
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
        group = convert_episodes_to_trajectory_group([episode])
        assert group.metrics_G[0]["rollout_failed"] == 1.0
        assert group.trajectories_G[0].transitions[0].ac.tokens == []


class TestOverflowGradingAndTimeoutGuards:
    def _make_ep(
        self,
        *,
        stop_condition: str | None,
        ok: bool = True,
        rewards: dict | None = None,
        errors: list | None = None,
    ):
        import verifiers.v1 as vf

        trace = vf.Trace(
            task=vf.TraceTask(type="Task", data=vf.TaskData.model_validate({"idx": 0})),
            agent=vf.AgentInfo(config=vf.AgentConfig.model_validate({})),
            nodes=[
                _user_node([1, 2]),
                _assistant_node(parent=0, scaffold=[3], sampled=[4, 5], logprobs=[-0.1, -0.2]),
            ],
            rewards=rewards if rewards is not None else {},
            metrics={},
            errors=errors if errors is not None else [],
            is_completed=True,
            ok=ok,
            stop_condition=stop_condition,
        )
        return vf.Episode(task=trace.task, traces=[trace], ok=ok)

    def test_graded_policy_overflow_preserves_verified_reward(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ep = self._make_ep(
            stop_condition="prompt_too_long",
            ok=True,
            rewards={"reward": vf.Reward(score=0.75)},
        )
        group = convert_episodes_to_trajectory_group([ep])
        assert group.final_rewards_G == [pytest.approx(0.75)]
        assert "rollout_failed" not in group.metrics_G[0]
        assert group.trajectories_G[0].stop_reason == "context_overflow"
        assert group.trajectories_G[0].transitions[0].ac.tokens == [4, 5]

    @pytest.mark.parametrize("sc", ["prompt_too_long", "context_length_exceeded"])
    def test_unscored_crash_overflow_gives_zero_reward_and_trains(self, sc: str) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        # Unscored crash (rewards empty or all-None) falls back to 0.0 while keeping
        # rollout_failed absent so policy overflow remains trainable.
        ep_empty = self._make_ep(stop_condition=sc, ok=False, rewards={})
        ep_none = self._make_ep(stop_condition=sc, ok=False, rewards={"reward": None})
        group = convert_episodes_to_trajectory_group([ep_empty, ep_none])
        assert group.final_rewards_G == [0.0, 0.0]
        assert all("rollout_failed" not in m for m in group.metrics_G)
        assert all(t.stop_reason == "context_overflow" for t in group.trajectories_G)
        assert all(t.transitions[0].ac.tokens == [4, 5] for t in group.trajectories_G)

    @pytest.mark.parametrize("sc", ["setup_timeout", "finalize_timeout", "scoring_timeout"])
    def test_infra_timeouts_marked_rollout_failed_even_when_trace_ok(self, sc: str) -> None:
        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ep = self._make_ep(stop_condition=sc, ok=True, rewards={})
        group = convert_episodes_to_trajectory_group([ep])
        assert group.metrics_G[0]["rollout_failed"] == 1.0
        assert group.trajectories_G[0].transitions[0].ac.tokens == []

    def test_agent_timeout_and_max_tokens_exceeded_preserve_grade(self) -> None:
        import verifiers.v1 as vf

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ep_timeout = self._make_ep(
            stop_condition="agent_timeout",
            ok=True,
            rewards={"reward": vf.Reward(score=0.4)},
        )
        ep_max_tok = self._make_ep(
            stop_condition="max_tokens_exceeded",
            ok=True,
            rewards={"reward": vf.Reward(score=0.5)},
        )
        group = convert_episodes_to_trajectory_group([ep_timeout, ep_max_tok])
        assert group.final_rewards_G == [pytest.approx(0.4), pytest.approx(0.5)]
        assert all("rollout_failed" not in m for m in group.metrics_G)
        assert group.trajectories_G[0].stop_reason == "timeout"
        assert group.trajectories_G[1].stop_reason == "max_tokens"

    @pytest.mark.parametrize("err_type", ["SandboxError", "TaskError", "HarnessError"])
    def test_overflow_followed_by_infra_error_is_marked_rollout_failed(self, err_type: str) -> None:
        """If Rollout.close() hits SandboxError/TaskError after prompt_too_long,
        stop_condition stays prompt_too_long (override=False) — must NOT swallow as 0.0!"""
        from verifiers.v1.trace import Error

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ep = self._make_ep(
            stop_condition="prompt_too_long",
            ok=False,
            rewards={},
            errors=[Error(type=err_type, message="container died during scoring")],
        )
        group = convert_episodes_to_trajectory_group([ep])
        assert group.metrics_G[0]["rollout_failed"] == 1.0
        assert group.trajectories_G[0].transitions[0].ac.tokens == []

    def test_overflow_with_provider_error_only_stays_trainable(self) -> None:
        from verifiers.v1.trace import Error

        from tinker_cookbook.recipes.verifiers_rl.verifiers_env import (
            convert_episodes_to_trajectory_group,
        )

        ep = self._make_ep(
            stop_condition="prompt_too_long",
            ok=False,
            rewards={},
            errors=[Error(type="ProviderError", message="context_length_exceeded", status_code=400)],
        )
        group = convert_episodes_to_trajectory_group([ep])
        assert group.final_rewards_G == [0.0]
        assert "rollout_failed" not in group.metrics_G[0]
        assert group.trajectories_G[0].stop_reason == "context_overflow"
        assert group.trajectories_G[0].transitions[0].ac.tokens == [4, 5]
