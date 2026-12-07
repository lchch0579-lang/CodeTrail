from __future__ import annotations

from types import SimpleNamespace

import pytest

from codetrail.client import OpenAICompatClient
from codetrail.config import ProviderConfig
from codetrail.conversation import ConversationManager
from codetrail.tools.base import StreamEnd, TextDelta


class _ChunkStream:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _Completions:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks
        self.kwargs: dict = {}

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return _ChunkStream(list(self._chunks))


def _choice(*, content: str | None = None, finish_reason: str | None = None):
    delta = SimpleNamespace(
        content=content,
        reasoning_content=None,
        tool_calls=None,
    )
    return SimpleNamespace(delta=delta, finish_reason=finish_reason)


def _usage(prompt: int, completion: int, cached: int = 0):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def _client(chunks: list[SimpleNamespace]) -> OpenAICompatClient:
    config = ProviderConfig(
        name="compatible",
        protocol="openai-compat",
        base_url="https://provider.example",
        model="test-model",
        api_key="test-key",
    )
    client = OpenAICompatClient(config)
    completions = _Completions(chunks)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return client


async def _events(client: OpenAICompatClient):
    conversation = ConversationManager()
    conversation.add_user_message("hello")
    return [event async for event in client.stream(conversation)]


@pytest.mark.asyncio
async def test_usage_only_chunk_is_emitted_once_at_stream_end() -> None:
    chunks = [
        SimpleNamespace(
            choices=[_choice(content="done")],
            usage=None,
        ),
        SimpleNamespace(
            choices=[_choice(finish_reason="stop")],
            usage=None,
        ),
        SimpleNamespace(
            choices=[],
            usage=_usage(prompt=100, completion=25, cached=10),
        ),
    ]

    events = await _events(_client(chunks))

    assert [event.text for event in events if isinstance(event, TextDelta)] == [
        "done"
    ]
    ends = [event for event in events if isinstance(event, StreamEnd)]
    assert ends == [
        StreamEnd(
            stop_reason="end_turn",
            input_tokens=90,
            output_tokens=25,
            cache_read=10,
            cache_creation=0,
        )
    ]


@pytest.mark.asyncio
async def test_usage_on_final_choice_chunk_is_not_dropped() -> None:
    chunks = [
        SimpleNamespace(
            choices=[_choice(content="done", finish_reason="stop")],
            usage=_usage(prompt=42, completion=7),
        )
    ]

    events = await _events(_client(chunks))

    ends = [event for event in events if isinstance(event, StreamEnd)]
    assert ends == [
        StreamEnd(
            stop_reason="end_turn",
            input_tokens=42,
            output_tokens=7,
            cache_read=0,
            cache_creation=0,
        )
    ]
