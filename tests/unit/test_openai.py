import types

import openai
import pytest
from openai.types import chat as openai_chat

from genai import errors
from genai.framework import chat
from genai.providers import openai as openai_provider

_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-test",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hi!", "refusal": None},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
}


def _sdk_chunk(content=None, finish_reason=None):
    return openai_chat.ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": finish_reason,
                }
            ],
        }
    )


class _FakeStream:
    """Stands in for the SDK's sync and async streams."""

    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.closed = True

    def __iter__(self):
        yield from self.chunks
        if self.error is not None:
            raise self.error

    async def __aiter__(self):
        for chunk in self:
            yield chunk


class _FakeCompletions:
    """Stands in for `chat.completions` and records the requests."""

    def __init__(self, result):
        self.result = result
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _FakeAsyncCompletions(_FakeCompletions):

    async def create(self, **kwargs):
        return super().create(**kwargs)


def _use_fake_completions(llm_provider, result):
    completions = _FakeCompletions(result)
    async_completions = _FakeAsyncCompletions(result)
    llm_provider.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions)
    )
    llm_provider.async_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=async_completions)
    )
    return completions, async_completions


@pytest.fixture(name="llm_provider")
def fixture_llm_provider():
    return openai_provider.OpenAIProvider(api_key="test-key")


def test_create_sends_openai_messages_and_returns_a_canonical_completion(
    llm_provider,
):
    completions, _ = _use_fake_completions(
        llm_provider, openai_chat.ChatCompletion.model_validate(_COMPLETION)
    )
    messages = [
        {"role": "system", "content": "Be brief."},
        chat.Message(
            role="assistant", content="Hello.", reasoning_content="Hm"
        ),
        {"role": "user", "content": "Hi"},
    ]

    completion = llm_provider.chat_completions_create(
        "gpt-test", messages, temperature=0.2
    )

    assert completions.requests == [
        {
            "model": "gpt-test",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Hi"},
            ],
            "temperature": 0.2,
        }
    ]
    assert isinstance(completion, chat.ChatCompletion)
    assert completion.choices[0].message.content == "Hi!"
    assert completion.usage.total_tokens == 7


def test_create_sends_the_response_format_as_it_is(llm_provider):
    completions, _ = _use_fake_completions(
        llm_provider, openai_chat.ChatCompletion.model_validate(_COMPLETION)
    )
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }

    llm_provider.chat_completions_create(
        "gpt-test", [], response_format=response_format
    )

    assert completions.requests[0]["response_format"] == response_format


def test_create_wraps_sdk_errors(llm_provider):
    error = openai.OpenAIError("Rate limit reached.")
    _use_fake_completions(llm_provider, error)

    with pytest.raises(
        errors.GenAIError, match="The OpenAI request failed: Rate limit"
    ) as raised:
        llm_provider.chat_completions_create("gpt-test", [])

    assert raised.value.__cause__ is error


def test_stream_converts_chunks_and_closes_the_sdk_stream(llm_provider):
    stream = _FakeStream([_sdk_chunk("Hel"), _sdk_chunk("lo", "stop")])
    completions, _ = _use_fake_completions(llm_provider, stream)

    chunks = list(
        llm_provider.chat_completions_create_stream(
            "gpt-test", [{"role": "user", "content": "Hi"}]
        )
    )

    assert all(isinstance(chunk, chat.ChatCompletionChunk) for chunk in chunks)
    assert [chunk.choices[0].delta.content for chunk in chunks] == [
        "Hel",
        "lo",
    ]
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert completions.requests[0]["stream"] is True
    assert stream.closed


def test_stream_wraps_errors_raised_while_streaming(llm_provider):
    stream = _FakeStream(
        [_sdk_chunk("Hel")], error=openai.OpenAIError("Connection lost.")
    )
    _use_fake_completions(llm_provider, stream)
    chunks = llm_provider.chat_completions_create_stream("gpt-test", [])

    assert next(chunks).choices[0].delta.content == "Hel"
    with pytest.raises(errors.GenAIError, match="Connection lost."):
        next(chunks)
    assert stream.closed


@pytest.mark.asyncio
async def test_acreate_uses_the_async_client(llm_provider):
    _, async_completions = _use_fake_completions(
        llm_provider, openai_chat.ChatCompletion.model_validate(_COMPLETION)
    )

    completion = await llm_provider.achat_completions_create(
        "gpt-test", [{"role": "user", "content": "Hi"}]
    )

    assert completion.choices[0].message.content == "Hi!"
    assert async_completions.requests[0]["model"] == "gpt-test"


@pytest.mark.asyncio
async def test_astream_converts_chunks_from_the_async_client(llm_provider):
    stream = _FakeStream([_sdk_chunk("Hi"), _sdk_chunk(None, "stop")])
    _, async_completions = _use_fake_completions(llm_provider, stream)

    chunks = [
        chunk
        async for chunk in llm_provider.achat_completions_create_stream(
            "gpt-test", []
        )
    ]

    assert [chunk.choices[0].finish_reason for chunk in chunks] == [
        None,
        "stop",
    ]
    assert async_completions.requests[0]["stream"] is True
    assert stream.closed


def test_provider_without_api_key_raises_llm_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)

    with pytest.raises(
        errors.GenAIError, match="Could not create the OpenAI client"
    ):
        openai_provider.OpenAIProvider()


def test_provider_passes_the_base_url_to_both_clients(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ignored.example.com/v1")

    llm_provider = openai_provider.OpenAIProvider(
        api_key="test-key", base_url="https://gateway.example.com/v1"
    )

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://gateway.example.com/v1")


def test_provider_reads_the_base_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/v1")

    llm_provider = openai_provider.OpenAIProvider(api_key="test-key")

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://gateway.example.com/v1")
