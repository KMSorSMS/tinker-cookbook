"""Tests for the Tinker-backed /inference/v1/generate endpoint (no API calls)."""

import logging
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest

try:
    import verifiers.v1 as _verifiers  # noqa: F401

    _has_verifiers = True
except ImportError:
    _has_verifiers = False

pytestmark = pytest.mark.skipif(not _has_verifiers, reason="verifiers not installed")


class _FakeSamplingClient:
    """Records sample_async calls and returns a fixed sequence."""

    def __init__(self, stop_reason: str = "stop") -> None:
        self.calls: list[dict[str, Any]] = []
        self.stop_reason = stop_reason

    async def sample_async(self, prompt, num_samples, sampling_params):
        self.calls.append(
            {"prompt": prompt, "num_samples": num_samples, "sampling_params": sampling_params}
        )
        sequence = SimpleNamespace(
            tokens=[7, 8, 9], logprobs=[-0.1, -0.2, -0.3], stop_reason=self.stop_reason
        )
        return SimpleNamespace(sequences=[sequence])


async def _post_generate(server, body: dict) -> tuple[int, dict]:
    url = server.base_url.removesuffix("/v1") + "/inference/v1/generate"
    async with aiohttp.ClientSession() as session, session.post(url, json=body) as response:
        return response.status, await response.json()


@pytest.mark.asyncio
async def test_generate_returns_vllm_wire_format() -> None:
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    fake = _FakeSamplingClient()
    async with TinkerGenerateServer(fake) as server:  # type: ignore[arg-type]
        status, data = await _post_generate(
            server,
            {
                "model": "tinker",
                "token_ids": [1, 2, 3],
                "sampling_params": {
                    "max_tokens": 32,
                    "temperature": 0.7,
                    "stop_token_ids": [42],
                    # Always sent by the renderer client; must be ignored.
                    "logprobs": 1,
                    "skip_special_tokens": False,
                },
            },
        )

    assert status == 200
    [choice] = data["choices"]
    assert choice["token_ids"] == [7, 8, 9]
    assert choice["finish_reason"] == "stop"
    # The renderer client requires one logprob entry per completion token,
    # each tagged "token_id:<id>".
    entries = choice["logprobs"]["content"]
    assert [entry["token"] for entry in entries] == ["token_id:7", "token_id:8", "token_id:9"]
    assert [entry["logprob"] for entry in entries] == [-0.1, -0.2, -0.3]

    [call] = fake.calls
    assert call["prompt"].to_ints() == [1, 2, 3]
    assert call["num_samples"] == 1
    params = call["sampling_params"]
    assert params.max_tokens == 32
    assert params.temperature == 0.7
    assert params.stop == [42]


@pytest.mark.asyncio
async def test_generate_maps_length_stop_reason() -> None:
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    async with TinkerGenerateServer(_FakeSamplingClient(stop_reason="length")) as server:  # type: ignore[arg-type]
        _, data = await _post_generate(
            server, {"model": "tinker", "token_ids": [1], "sampling_params": {}}
        )
    assert data["choices"][0]["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_generate_rejects_bad_requests() -> None:
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    async with TinkerGenerateServer(_FakeSamplingClient()) as server:  # type: ignore[arg-type]
        status, _ = await _post_generate(server, {"model": "tinker", "token_ids": []})
        assert status == 400
        status, _ = await _post_generate(
            server, {"model": "tinker", "token_ids": [1], "features": {"mm_hashes": []}}
        )
        assert status == 400


@pytest.mark.asyncio
async def test_generate_without_sampling_client_is_503() -> None:
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    async with TinkerGenerateServer() as server:
        status, _ = await _post_generate(server, {"model": "tinker", "token_ids": [1]})
    assert status == 503


@pytest.mark.asyncio
async def test_train_client_config_points_at_the_server() -> None:
    import verifiers.v1 as vf

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    server = TinkerGenerateServer()
    with pytest.raises(RuntimeError, match="not running"):
        server.train_client_config("Qwen/Qwen3.5-4B")
    async with server:
        config = server.train_client_config("Qwen/Qwen3.5-4B")
        assert isinstance(config, vf.TrainClientConfig)
        assert config.base_url == server.base_url
        assert config.renderer_model_name == "Qwen/Qwen3.5-4B"

        # The models listing the train client probes for max_model_len.
        async with (
            aiohttp.ClientSession() as session,
            session.get(server.base_url + "/models") as response,
        ):
            assert response.status == 200
            assert (await response.json())["data"] == []


@pytest.mark.asyncio
async def test_generate_rejects_unsupported_sampling_params() -> None:
    """A sampling key the endpoint cannot honor is an error, never a silent drop; so is
    ``min_p`` at any value but the neutral one the train client sends."""
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    fake = _FakeSamplingClient()
    async with TinkerGenerateServer(fake) as server:  # type: ignore[arg-type]
        status, data = await _post_generate(
            server,
            {
                "token_ids": [1, 2, 3],
                "sampling_params": {
                    "max_tokens": 8,
                    "logprobs": 1,
                    "skip_special_tokens": False,
                    "repetition_penalty": 1.1,
                    "min_p": 0.05,
                    "stop": ["</answer>"],
                },
            },
        )

    assert status == 400
    assert all(key in data["error"] for key in ("repetition_penalty", "min_p", "stop"))
    assert fake.calls == []


class _MessageTokenRenderer:
    """An asset-free renderer: one token per message, a generation-prompt token, and a
    bridge that extends the previous turn's tokens with the new tail."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        from renderers import RenderedTokens

        n = len(messages)
        return RenderedTokens(
            token_ids=[100 + i for i in range(n)] + [1],
            message_indices=list(range(n)) + [-1],
        )

    def bridge_to_next_turn(self, prompt_ids, completion_ids, new_messages, tools=None, **kwargs):
        from renderers import RenderedTokens

        previous = [*prompt_ids, *completion_ids]
        n = len(new_messages)
        return RenderedTokens(
            token_ids=previous + [200 + i for i in range(n)] + [1],
            message_indices=[-1] * len(previous) + list(range(n)) + [-1],
        )

    def get_stop_token_ids(self) -> list[int]:
        return [0]

    def parse_response(self, completion_ids, prompt_ids=None, tools=None):
        from renderers.base import ParsedResponse

        return ParsedResponse(content="ok")


@pytest.mark.asyncio
async def test_bridged_second_turn_through_the_train_client(monkeypatch) -> None:
    """verifiers' TrainClient sends `routed_experts_prompt_start` on a turn it bridged from
    the previous one; the endpoint samples it, and still rejects other unsupported keys."""
    import renderers
    import renderers.base
    import verifiers.v1 as vf
    from verifiers.v1 import graph
    from verifiers.v1.clients import TrainClient
    from verifiers.v1.dialects import ChatDialect

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    monkeypatch.setattr(renderers.base, "load_tokenizer", lambda name: None)
    monkeypatch.setattr(renderers, "create_renderer", lambda *a, **kw: _MessageTokenRenderer())

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig.model_validate({})),
        task=vf.TraceTask(type="Task", data=vf.TaskData.model_validate({"idx": 0})),
    )
    user = vf.UserMessage(content="u1")
    fake = _FakeSamplingClient()
    async with TinkerGenerateServer(fake) as server:  # type: ignore[arg-type]
        client = TrainClient(server.train_client_config("message-token-renderer-bridge-test"))

        async def turn(prompt, **sampling):
            pending = graph.prepare_turn(trace, prompt)
            response = await client.get_response(
                ChatDialect(),
                {"model": "tinker"},
                vf.SamplingConfig.model_validate({"max_tokens": 8, **sampling}),
                turn=pending,
            )
            pending.commit(response)
            return response

        try:
            first = await turn([user])
            second_prompt = [user, first.message, vf.UserMessage(content="u2")]
            await turn(second_prompt)
            # Same prompt again: nothing new to bridge, so this turn renders fresh.
            with pytest.raises(vf.ProviderError) as rejected:
                await turn(second_prompt, repetition_penalty=1.1)
        finally:
            await client.close()

    assert rejected.value.status_code == 400
    first_call, second_call = fake.calls
    # The second turn is the bridge: the first turn's prompt and completion, then the tail.
    assert second_call["prompt"].to_ints() == [100, 1, 7, 8, 9, 200, 1]
    assert first_call["prompt"].to_ints() == [100, 1]


def test_discover_server_max_model_len_reads_nested_tinker_config(monkeypatch) -> None:
    """Miles /api/v1/server_config nests max_tokens_per_sample under data['tinker']."""
    import io
    import json
    import urllib.request

    from tinker_cookbook.recipes.verifiers_rl.train import _discover_server_max_model_len

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    payload = json.dumps({"schema_version": 1, "tinker": {"max_tokens_per_sample": 40953}}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=3: _FakeResp(payload))
    assert _discover_server_max_model_len("http://127.0.0.1:26917") == 40953


@pytest.mark.asyncio
async def test_tinker_generate_maps_prompt_too_long_to_context_length_exceeded() -> None:
    """Both pre-flight length checks and upstream HTTP 400 prompt-too-long errors must
    return OpenAI's canonical code='context_length_exceeded'."""
    import aiohttp

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    class _OverlongSamplingClient:
        async def sample_async(self, prompt, num_samples, sampling_params):
            exc = RuntimeError(
                "Error code: 400 - {'error': 'prompt is too long: 41030 prompt tokens leave no generation budget in the 40953-token context window'}"
            )
            exc.status_code = 400  # type: ignore[attr-defined]
            raise exc

    async with TinkerGenerateServer(
        _OverlongSamplingClient(), model_name="Qwen/Qwen3-8B", max_model_len=16  # type: ignore[arg-type]
    ) as server:
        async with aiohttp.ClientSession() as http:
            # 1) Pre-flight length overflow (token_ids >= max_model_len)
            async with http.post(
                f"{server.base_url.removesuffix('/v1')}/inference/v1/generate",
                json={"token_ids": list(range(20)), "sampling_params": {"max_tokens": 8}},
            ) as resp:
                assert resp.status == 400
                body = await resp.json()
                assert body["error"]["code"] == "context_length_exceeded"
                assert body["error"]["type"] == "invalid_request_error"

            # 2) Upstream Miles 400 prompt-too-long overflow
            async with http.post(
                f"{server.base_url.removesuffix('/v1')}/inference/v1/generate",
                json={"token_ids": [1, 2, 3], "sampling_params": {"max_tokens": 8}},
            ) as resp:
                assert resp.status == 400
                body = await resp.json()
                assert body["error"]["code"] == "context_length_exceeded"
                assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.asyncio
async def test_train_client_config_applies_thinking_retention() -> None:
    """Passing thinking_retention='all' configures Qwen3RendererConfig for exact
    single-branch prefix bridging across user-role observation turns."""
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    async with TinkerGenerateServer(_FakeSamplingClient(), model_name="Qwen/Qwen3-8B") as server:  # type: ignore[arg-type]
        cfg = server.train_client_config(
            "Qwen/Qwen3-8B", tokenizer_path="/models/Qwen3-8B", thinking_retention="all"
        )
        assert cfg.renderer is not None
        assert getattr(cfg.renderer, "thinking_retention", None) == "all"


@pytest.mark.asyncio
async def test_tinker_generate_monotonic_version_and_superseded_retry() -> None:
    """Monotonic version guards prevent older async workers from downgrading the sampler,
    and HTTP 400 Full-FT superseded-weight errors wait for the new client and retry cleanly."""
    import asyncio

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    class _SupersededClient:
        def __init__(self, msg: str) -> None:
            self.msg = msg
            self.calls = 0

        async def sample_async(self, prompt, num_samples, sampling_params):
            del prompt, num_samples, sampling_params
            self.calls += 1
            exc = RuntimeError(self.msg)
            exc.status_code = 400  # type: ignore[attr-defined]
            raise exc

    old_client = _SupersededClient(
        "sampling session weights (version 0) were superseded by full-FT weight update"
    )
    stale_client = _SupersededClient("should never be installed")
    new_client = _FakeSamplingClient()

    async with TinkerGenerateServer(
        old_client, model_name="Qwen/Qwen3-8B", superseded_wait_timeout_s=1.0  # type: ignore[arg-type]
    ) as server:
        server.set_sampling_client(old_client, version=0)  # type: ignore[arg-type]
        assert server.client_version == 0

        # Case 1: Request hits superseded 400 BEFORE update arrives -> waits on swapped Event,
        # wakes up immediately when set_sampling_client(new_client, version=1) runs, retries!
        async def _publish_soon() -> None:
            await asyncio.sleep(0.03)
            server.set_sampling_client(new_client, version=1)  # type: ignore[arg-type]

        pub_task = asyncio.create_task(_publish_soon())
        status, data = await _post_generate(
            server, {"model": "tinker", "token_ids": [1, 2], "sampling_params": {}}
        )
        await pub_task

        assert status == 200
        assert data["choices"][0]["token_ids"] == [7, 8, 9]
        assert old_client.calls == 1
        assert len(new_client.calls) == 1
        assert server.client_version == 1

        # Case 2: Monotonic guard rejects older version 0 downgrade!
        server.set_sampling_client(stale_client, version=0)  # type: ignore[arg-type]
        assert server.client_version == 1
        status2, _ = await _post_generate(
            server, {"model": "tinker", "token_ids": [1, 2], "sampling_params": {}}
        )
        assert status2 == 200
        assert stale_client.calls == 0
        assert len(new_client.calls) == 2

        # Case 3: Bounded timeout when no newer client arrives -> returns HTTP 400 cleanly
        stuck_client = _SupersededClient(
            "sampling session checkpoint 'p0' is no longer active on the engine"
        )
        server._superseded_wait_timeout_s = 0.05
        server.set_sampling_client(stuck_client, version=2)  # type: ignore[arg-type]
        status3, _ = await _post_generate(
            server, {"model": "tinker", "token_ids": [1, 2], "sampling_params": {}}
        )
        assert status3 == 400
        assert stuck_client.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "category"),
    [
        ("sampling session weights (version 0) were superseded by full-FT weight update", "user"),
        ("sampling session checkpoint 'p0' is no longer active on the engine", "user"),
        ("base model sampling is unavailable after full-FT weights updated", "user"),
        ("request targets stale full-FT weights (v0 != v1)", "user"),
        ("the engine aborted this sample; resubmit the request", "server"),
    ],
)
async def test_tinker_generate_retries_real_request_failed_error_without_status_code(
    phrase: str, category: str
) -> None:
    """Miles async sample failures raise tinker.RequestFailedError (no .status_code)."""
    import asyncio
    import tinker

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    cat = (
        tinker.types.RequestErrorCategory.User
        if category == "user"
        else tinker.types.RequestErrorCategory.Server
    )

    class _AsyncFailClient:
        def __init__(self) -> None:
            self.calls = 0

        async def sample_async(self, prompt, num_samples, sampling_params):
            del prompt, num_samples, sampling_params
            self.calls += 1
            err = tinker.RequestFailedError(phrase, request_id="req-1", category=cat)
            assert not hasattr(err, "status_code")
            raise err

    old_c = _AsyncFailClient()
    new_c = _FakeSamplingClient()
    async with TinkerGenerateServer(
        old_c, model_name="Qwen/Qwen3-8B", superseded_wait_timeout_s=1.0  # type: ignore[arg-type]
    ) as server:
        server.set_sampling_client(old_c, version=0)  # type: ignore[arg-type]

        async def _swap() -> None:
            await asyncio.sleep(0.02)
            server.set_sampling_client(new_c, version=1)  # type: ignore[arg-type]

        t = asyncio.create_task(_swap())
        status, data = await _post_generate(
            server, {"model": "tinker", "token_ids": [1, 2], "sampling_params": {}}
        )
        await t

        assert status == 200
        assert data["choices"][0]["token_ids"] == [7, 8, 9]
        assert old_c.calls == 1
        assert len(new_c.calls) == 1


@pytest.mark.asyncio
async def test_tinker_generate_maps_async_user_request_failed_context_overflow_to_400_and_rejects_unversioned_after_versioned() -> None:
    import tinker

    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    class _UserOverflowClient:
        async def sample_async(self, prompt, num_samples, sampling_params):
            del prompt, num_samples, sampling_params
            raise tinker.RequestFailedError(
                "prompt is too long: 41000 tokens leave no generation budget",
                request_id="req-overflow",
                category=tinker.types.RequestErrorCategory.User,
            )

    async with TinkerGenerateServer(
        _UserOverflowClient(), model_name="Qwen/Qwen3-8B"  # type: ignore[arg-type]
    ) as server:
        server.set_sampling_client(_UserOverflowClient(), version=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cannot overwrite versioned sampler"):
            server.set_sampling_client(_FakeSamplingClient())  # type: ignore[arg-type]

        status, body = await _post_generate(
            server, {"model": "tinker", "token_ids": [1, 2], "sampling_params": {}}
        )
        assert status == 400
        assert body["error"]["code"] == "context_length_exceeded"
        assert body["error"]["type"] == "invalid_request_error"

@pytest.mark.asyncio
async def test_generate_server_disables_aiohttp_access_log(caplog: pytest.LogCaptureFixture) -> None:
    import aiohttp
    from tinker_cookbook.recipes.verifiers_rl.tinker_generate import TinkerGenerateServer

    caplog.set_level(logging.INFO, logger="aiohttp.access")
    async with TinkerGenerateServer(model_name="test-model") as server:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{server.base_url}/models") as resp:
                assert resp.status == 200
    assert not [r for r in caplog.records if r.name == "aiohttp.access"]

