"""A local ``/inference/v1/generate`` endpoint backed by Tinker sampling.

The verifiers v1 train client (``vf.TrainClientConfig``) renders each turn to
token IDs with Prime Intellect's ``renderers`` package and POSTs them to a vLLM
``/inference/v1/generate`` endpoint, expecting sampled token IDs and per-token
logprobs back. That endpoint is the one seam where an inference engine plugs
into the v1 rollout stack, so this module serves its wire format over a
``tinker.SamplingClient`` — everything else (harness programs, interception,
renderer bridging, trace/token bookkeeping) is verifiers running natively.

The server binds a random loopback port; ``train_client_config()`` returns the
``vf.TrainClientConfig`` that points a rollout at it.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

import tinker
import verifiers.v1 as vf
from aiohttp import web

from tinker_cookbook.utils.determinism import derive_seed

logger = logging.getLogger(__name__)


_SAMPLING_KEYS = frozenset(
    {"max_tokens", "temperature", "top_p", "top_k", "seed", "stop_token_ids"}
)
"""Request keys mapped onto ``tinker.SamplingParams``."""
_WIRE_KEYS = frozenset({"logprobs", "skip_special_tokens", "routed_experts_prompt_start"})
"""Engine bookkeeping keys the verifiers train client sends: ``logprobs`` and
``skip_special_tokens`` on every turn, ``routed_experts_prompt_start`` on a turn bridged
from the previous one. The endpoint always returns per-token logprobs and raw token ids
and Tinker returns no routed experts, so none of them changes the sampled distribution."""
_NEUTRAL_KEYS = {"min_p": 0.0}
"""Keys Tinker cannot apply, accepted only at the value that leaves sampling unchanged.
The verifiers train client sends ``min_p=0.0`` on every turn."""
_SUPERSEDED_CLIENT_PHRASES = (
    "superseded by full-ft weight update",
    "no longer active on the engine",
    "base model sampling is unavailable after full-ft weights updated",
    "targets stale full-ft weights",
    "the engine aborted this sample; resubmit the request",
)
_MAX_SUPERSEDED_RETRIES = 3
_SUPERSEDED_WAIT_TIMEOUT_S = 60.0


def _is_superseded_client_error(exc: Exception) -> bool:
    """Return True if ``exc`` indicates a superseded or engine-aborted Full-FT sample."""
    if not (
        getattr(exc, "status_code", None) == 400
        or isinstance(exc, tinker.RequestFailedError)
    ):
        return False
    msg_low = str(exc).lower()
    return any(phrase in msg_low for phrase in _SUPERSEDED_CLIENT_PHRASES)


class TinkerGenerateServer:
    """Serves vLLM's token-in/token-out generate API over Tinker sampling.

    The sampling client is swappable (``set_sampling_client``) so an RL loop
    can point the same endpoint at each new policy checkpoint without
    rebuilding the verifiers client stack that connects to it.
    """

    def __init__(
        self,
        sampling_client: tinker.SamplingClient | None = None,
        *,
        model_name: str | None = None,
        max_model_len: int | None = None,
        superseded_wait_timeout_s: float = _SUPERSEDED_WAIT_TIMEOUT_S,
    ) -> None:
        self._sampling_client = sampling_client
        self._client_version: int = -1
        self._client_updated: asyncio.Event = asyncio.Event()
        self._superseded_wait_timeout_s = float(superseded_wait_timeout_s)
        self._model_name = model_name
        self._max_model_len = int(max_model_len) if max_model_len is not None and max_model_len > 0 else None
        self._runner: web.AppRunner | None = None
        self._seed_turns: dict[int, int] = {}
        self.base_url = ""

    @property
    def client_version(self) -> int:
        """Monotonic policy version last installed via ``set_sampling_client(..., version=...)``."""
        return self._client_version

    def set_sampling_client(
        self,
        sampling_client: tinker.SamplingClient,
        *,
        version: int | None = None,
    ) -> None:
        """Point the endpoint at a new policy checkpoint.

        When ``version`` is provided, updates are monotonic: an older
        ``version < self._client_version`` is ignored so async rollout workers
        cannot downgrade the active Full-FT sampler. Swapping and setting
        ``_client_updated`` synchronously wakes any in-flight turns waiting for
        a Full-FT weight transition.
        """
        if version is None:
            if self._client_version >= 0:
                raise ValueError(
                    f"set_sampling_client(version=None) cannot overwrite versioned sampler "
                    f"(current version={self._client_version}); pass an explicit monotonic version"
                )
        elif version < self._client_version:
            return
        client_changed = sampling_client is not self._sampling_client
        if client_changed:
            self._seed_turns.clear()
        self._sampling_client = sampling_client
        if version is not None:
            self._client_version = version
        if client_changed:
            old_event = self._client_updated
            self._client_updated = asyncio.Event()
            old_event.set()

    async def start(self) -> None:
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_post("/inference/v1/generate", self._handle_generate)
        app.router.add_get("/v1/models", self._handle_models)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        host, port = self._runner.addresses[0][:2]
        # The `/v1` suffix matches vLLM's OpenAI-style base URL; the train
        # client strips it before POSTing to `/inference/v1/generate` and keeps
        # it for `GET /v1/models`.
        self.base_url = f"http://{host}:{port}/v1"
        logger.info("Tinker generate endpoint listening on %s", self.base_url)

    async def stop(self) -> None:
        self._client_updated.set()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self.base_url = ""

    async def __aenter__(self) -> TinkerGenerateServer:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    def train_client_config(
        self,
        renderer_model_name: str,
        *,
        tokenizer_path: str | None = None,
        thinking_retention: str | None = None,
    ) -> vf.TrainClientConfig:
        """The verifiers client config that samples through this endpoint.

        ``renderer_model_name`` identifies the base model for renderer selection.
        ``tokenizer_path`` can point to a local copy of that model's tokenizer.
        ``thinking_retention`` (e.g. ``"all"`` for interleaved multi-turn thinking
        harnesses that return observations as user messages) overrides the
        renderer config's thinking retention when supported.
        """
        if not self.base_url:
            raise RuntimeError("server is not running; call start() first")
        renderer = None
        if tokenizer_path or thinking_retention:
            from renderers import config_from_name
            from renderers.base import MODEL_RENDERER_MAP

            # Auto-selection normally looks up the model ID in tokenizer.name_or_path.
            renderer = config_from_name(MODEL_RENDERER_MAP.get(renderer_model_name, "auto"))
            if (
                thinking_retention
                and renderer is not None
                and "thinking_retention" in type(renderer).model_fields
            ):
                renderer = renderer.model_copy(update={"thinking_retention": thinking_retention})
        return vf.TrainClientConfig.model_validate(
            {
                "base_url": self.base_url,
                # No key is checked; the var is named so the default
                # PRIME_API_KEY config resolution does not kick in for this
                # loopback endpoint.
                "api_key_var": "TINKER_GENERATE_API_KEY",
                "renderer_model_name": tokenizer_path or renderer_model_name,
                "renderer": renderer,
            }
        )

    async def _handle_models(self, request: web.Request) -> web.Response:
        del request
        if self._max_model_len is not None and self._model_name:
            return web.json_response(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self._model_name,
                            "object": "model",
                            "max_model_len": self._max_model_len,
                        }
                    ],
                }
            )
        return web.json_response({"object": "list", "data": []})

    async def _handle_generate(self, request: web.Request) -> web.Response:
        if self._sampling_client is None:
            return web.json_response(
                {"error": "no sampling client attached to the generate endpoint"},
                status=503,
            )
        body = await request.json()
        token_ids = body.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            return web.json_response(
                {"error": "request must carry a non-empty `token_ids` list"}, status=400
            )
        if body.get("features"):
            return web.json_response(
                {"error": "multimodal `features` are not supported by the Tinker endpoint"},
                status=400,
            )
        sampling_params = body.get("sampling_params") or {}
        unsupported = sorted(
            key
            for key, value in sampling_params.items()
            if key not in _SAMPLING_KEYS
            and key not in _WIRE_KEYS
            and not (key in _NEUTRAL_KEYS and value == _NEUTRAL_KEYS[key])
        )
        if unsupported:
            # verifiers passes provider-specific sampling keys through; silently
            # dropping one would run a different distribution than requested.
            return web.json_response(
                {"error": f"unsupported sampling_params for the Tinker endpoint: {unsupported}"},
                status=400,
            )
        stop = sampling_params.get("stop_token_ids") or None
        max_tokens = sampling_params.get("max_tokens")
        raw_seed = sampling_params.get("seed")
        if raw_seed is not None:
            base_seed = int(raw_seed)
            turn_idx = self._seed_turns.get(base_seed, 0)
            self._seed_turns[base_seed] = turn_idx + 1
            effective_seed: int | None = derive_seed(base_seed, turn_idx)
        else:
            effective_seed = None
        params = tinker.SamplingParams(
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            temperature=float(sampling_params.get("temperature", 1.0)),
            top_p=float(sampling_params.get("top_p", 1.0)),
            top_k=int(sampling_params.get("top_k", -1)),
            seed=effective_seed,
            stop=[int(t) for t in stop] if stop else None,
        )
        if self._max_model_len is not None and len(token_ids) >= self._max_model_len:
            return web.json_response(
                {
                    "error": {
                        "message": (
                            f"This model's maximum context length is {self._max_model_len} tokens. "
                            f"However, your prompt resulted in {len(token_ids)} tokens."
                        ),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                    }
                },
                status=400,
            )
        prompt_input = tinker.ModelInput.from_ints([int(t) for t in token_ids])
        result = None
        for attempt in range(_MAX_SUPERSEDED_RETRIES):
            client = self._sampling_client
            if client is None:
                return web.json_response(
                    {"error": "no sampling client attached to the generate endpoint"},
                    status=503,
                )
            try:
                result = await client.sample_async(
                    prompt=prompt_input,
                    num_samples=1,
                    sampling_params=params,
                )
                break
            except Exception as e:
                if _is_superseded_client_error(e) and attempt + 1 < _MAX_SUPERSEDED_RETRIES:
                    if self._sampling_client is client:
                        ev = self._client_updated
                        try:
                            await asyncio.wait_for(
                                ev.wait(), timeout=self._superseded_wait_timeout_s
                            )
                        except asyncio.TimeoutError:
                            pass
                    if self._sampling_client is not client and self._sampling_client is not None:
                        logger.info(
                            "Sampling client superseded by full-FT weight update; retrying turn "
                            "on version %d (attempt %d/%d)",
                            self._client_version,
                            attempt + 2,
                            _MAX_SUPERSEDED_RETRIES,
                        )
                        continue
                # Preserve client 4xx status codes (especially HTTP 400 context-length
                # overflows from Tinker/Miles) so verifiers/LiteLLM does not retry
                # unrecoverable prompts as 500s and classifies prompt_too_long cleanly.
                status_code = getattr(e, "status_code", None)
                if (
                    status_code is None
                    and isinstance(e, tinker.RequestFailedError)
                    and getattr(e, "category", None) == tinker.types.RequestErrorCategory.User
                ):
                    status_code = 400
                if isinstance(status_code, int) and 400 <= status_code < 500:
                    logger.warning("Tinker sampling rejected request (HTTP %d): %s", status_code, e)
                    msg = f"{type(e).__name__}: {e}"
                    msg_low = msg.lower()
                    is_ctx_overflow = status_code == 400 and any(
                        phrase in msg_low
                        for phrase in (
                            "prompt is too long",
                            "maximum context length",
                            "context_length_exceeded",
                            "context length exceeded",
                            "leave no generation budget",
                        )
                    )
                    payload = (
                        {
                            "error": {
                                "message": msg,
                                "type": "invalid_request_error",
                                "code": "context_length_exceeded",
                            }
                        }
                        if is_ctx_overflow
                        else {"error": msg}
                    )
                    return web.json_response(payload, status=status_code)
                logger.exception("Tinker sampling failed")
                return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)
        assert result is not None
        sequence = result.sequences[0]
        completion_ids = [int(t) for t in sequence.tokens]
        logprobs = sequence.logprobs
        if logprobs is None or len(logprobs) != len(completion_ids):
            return web.json_response(
                {"error": "Tinker sampling returned no per-token logprobs"}, status=500
            )
        return web.json_response(
            {
                "request_id": uuid.uuid4().hex,
                "usage": {
                    "prompt_tokens": len(token_ids),
                    "completion_tokens": len(completion_ids),
                    "total_tokens": len(token_ids) + len(completion_ids),
                },
                "choices": [
                    {
                        "index": 0,
                        "token_ids": completion_ids,
                        # Tinker's stop_reason is already "stop" | "length",
                        # matching vLLM's finish_reason vocabulary.
                        "finish_reason": sequence.stop_reason,
                        "logprobs": {
                            "content": [
                                {"token": f"token_id:{token}", "logprob": float(logprob)}
                                for token, logprob in zip(completion_ids, logprobs)
                            ]
                        },
                    }
                ],
            }
        )
