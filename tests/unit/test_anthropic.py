import types

import anthropic
import pytest
from anthropic import types as anthropic_types

from genai import errors
from genai.framework import chat
from genai.providers import anthropic as anthropic_provider

_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Returns the weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
_EVENT_TYPES = {
    "message_start": anthropic_types.RawMessageStartEvent,
    "content_block_start": anthropic_types.RawContentBlockStartEvent,
    "content_block_delta": anthropic_types.RawContentBlockDeltaEvent,
    "content_block_stop": anthropic_types.RawContentBlockStopEvent,
    "message_delta": anthropic_types.RawMessageDeltaEvent,
    "message_stop": anthropic_types.RawMessageStopEvent,
}


def _sdk_message(content, stop_reason="end_turn", **usage):
    return anthropic_types.Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 20, **usage},
        }
    )


def _events(*payloads):
    return [
        _EVENT_TYPES[payload["type"]].model_validate(payload)
        for payload in payloads
    ]


_STREAM_EVENTS = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_read_input_tokens": 4,
            },
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "Use the tool."},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "c2ln"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "text_delta", "text": "Checking."},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_weather",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": '{"city": '},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'},
    },
    {"type": "content_block_stop", "index": 2},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 12},
    },
    {"type": "message_stop"},
)


class _FakeStream:
    """Stands in for the SDK's sync and async event streams."""

    def __init__(self, events, error=None):
        self.events = events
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
        yield from self.events
        if self.error is not None:
            raise self.error

    async def __aiter__(self):
        for event in self:
            yield event


class _FakeMessages:
    """Stands in for `client.messages` and records the requests."""

    def __init__(self, result):
        self.result = result
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _FakeAsyncMessages(_FakeMessages):

    async def create(self, **kwargs):
        return super().create(**kwargs)


def _use_fake_messages(llm_provider, result):
    messages = _FakeMessages(result)
    async_messages = _FakeAsyncMessages(result)
    llm_provider.client = types.SimpleNamespace(messages=messages)
    llm_provider.async_client = types.SimpleNamespace(messages=async_messages)
    return messages, async_messages


@pytest.fixture(name="message_converter")
def fixture_message_converter():
    return anthropic_provider.AnthropicMessageConverter()


@pytest.fixture(name="llm_provider")
def fixture_llm_provider():
    return anthropic_provider.AnthropicProvider(api_key="test-key")


def test_convert_request_collects_every_system_prompt(message_converter):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {
            "role": "developer",
            "content": [{"type": "text", "text": "No emoji."}],
        },
        chat.Message(role="assistant", content="Hello."),
    ]
    original = list(messages)

    system, converted = message_converter.convert_request(messages)

    assert system == "Be brief.\n\nNo emoji."
    assert converted == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
    ]
    assert messages == original


def test_convert_request_merges_the_results_of_parallel_tool_calls(
    message_converter,
):
    assistant = chat.Message(
        role="assistant",
        content="Checking both.",
        tool_calls=[
            chat.ChatCompletionMessageToolCall(
                id="toolu_1",
                function=chat.Function(
                    name="get_weather", arguments='{"city": "Paris"}'
                ),
            ),
            chat.ChatCompletionMessageToolCall(
                id="toolu_2",
                function=chat.Function(name="get_time", arguments=""),
            ),
        ],
    )
    messages = [
        {"role": "user", "content": "Weather and time?"},
        assistant,
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny"},
        {"role": "tool", "tool_call_id": "toolu_2", "content": "Noon"},
        {"role": "user", "content": "Thanks!"},
    ]

    _, converted = message_converter.convert_request(messages)

    assert converted[1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking both."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Paris"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "get_time",
                    "input": {},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "Sunny",
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_2",
                    "content": "Noon",
                },
                {"type": "text", "text": "Thanks!"},
            ],
        },
    ]


def test_convert_request_converts_images(message_converter):
    content = [
        {"type": "text", "text": "Compare these."},
        {"type": "text", "text": ""},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBOR"},
        },
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/b.jpg"},
        },
    ]

    _, converted = message_converter.convert_request(
        [{"role": "user", "content": content}]
    )

    assert converted[0]["content"] == [
        {"type": "text", "text": "Compare these."},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "iVBOR",
            },
        },
        {
            "type": "image",
            "source": {"type": "url", "url": "https://example.com/b.jpg"},
        },
    ]


@pytest.mark.parametrize(
    ("part", "error"),
    [
        (
            {"type": "image_url", "image_url": {"url": "ftp://example.com/a"}},
            "Unsupported image URL",
        ),
        (
            {
                "type": "input_audio",
                "input_audio": {"data": "", "format": "mp3"},
            },
            "Unsupported content part type",
        ),
    ],
)
def test_convert_request_rejects_unsupported_parts(
    message_converter, part, error
):
    with pytest.raises(ValueError, match=error):
        message_converter.convert_request([{"role": "user", "content": [part]}])


def test_convert_parameters_defaults_max_tokens_and_maps_stop(
    message_converter,
):
    assert message_converter.convert_parameters({}) == {"max_tokens": 4096}
    assert message_converter.convert_parameters(
        {"max_completion_tokens": 100, "stop": "END", "top_k": 5}
    ) == {"max_tokens": 100, "stop_sequences": ["END"], "top_k": 5}


def test_convert_parameters_converts_tools_and_tool_choice(message_converter):
    server_tool = {"type": "web_search_20250305", "name": "web_search"}

    parameters = message_converter.convert_parameters(
        {
            "max_tokens": 50,
            "tools": [_WEATHER_TOOL, server_tool],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"},
            },
            "parallel_tool_calls": False,
        }
    )

    assert parameters == {
        "max_tokens": 50,
        "tools": [
            {
                "name": "get_weather",
                "description": "Returns the weather in a city.",
                "input_schema": _WEATHER_TOOL["function"]["parameters"],
            },
            server_tool,
        ],
        "tool_choice": {
            "type": "tool",
            "name": "get_weather",
            "disable_parallel_tool_use": True,
        },
    }


@pytest.mark.parametrize(
    ("tool_choice", "converted"),
    [("auto", "auto"), ("required", "any"), ("none", "none")],
)
def test_convert_parameters_maps_tool_choice_strings(
    message_converter, tool_choice, converted
):
    parameters = message_converter.convert_parameters(
        {"tool_choice": tool_choice}
    )

    assert parameters["tool_choice"] == {"type": converted}


def test_convert_parameters_rejects_an_unknown_tool_choice(message_converter):
    with pytest.raises(ValueError, match="Unsupported tool_choice 'sometimes'"):
        message_converter.convert_parameters({"tool_choice": "sometimes"})


def test_convert_parameters_makes_a_json_schema_format_the_output_format(
    message_converter,
):
    schema = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "reason": {"type": "string", "description": "Why."},
        },
        "required": ["score", "reason"],
        "additionalProperties": False,
    }

    parameters = message_converter.convert_parameters(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "rating",
                    "schema": schema,
                    "strict": True,
                },
            },
            "output_config": {"effort": "low"},
        }
    )

    assert parameters == {
        "max_tokens": 4096,
        "output_config": {
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "score": {
                            "type": "integer",
                            "description": "{minimum: 1, maximum: 5}",
                        },
                        "reason": {"type": "string", "description": "Why."},
                    },
                    "additionalProperties": False,
                    "required": ["score", "reason"],
                },
            },
        },
    }
    assert "description" not in schema["properties"]["score"]


def test_convert_parameters_keeps_the_format_of_output_config(
    message_converter,
):
    output_format = {"type": "json_schema", "schema": {"type": "string"}}

    parameters = message_converter.convert_parameters(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "integer"}},
            },
            "output_config": {"format": output_format},
        }
    )

    assert parameters["output_config"] == {"format": output_format}


def test_convert_parameters_drops_a_text_response_format(message_converter):
    parameters = message_converter.convert_parameters(
        {"response_format": {"type": "text"}}
    )

    assert parameters == {"max_tokens": 4096}


@pytest.mark.parametrize(
    ("response_format", "error"),
    [
        (
            {"type": "json_object"},
            "Unsupported response_format type 'json_object' for Anthropic",
        ),
        (
            {"type": "json_schema", "json_schema": {"name": "a"}},
            "A json_schema response_format needs a schema",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"description": "Any"}},
            },
            "Cannot convert the response_format schema for Anthropic",
        ),
    ],
    ids=["json_object", "no_schema", "untyped_schema"],
)
def test_convert_parameters_rejects_unsupported_response_formats(
    message_converter, response_format, error
):
    with pytest.raises(ValueError, match=error):
        message_converter.convert_parameters(
            {"response_format": response_format}
        )


def test_create_sends_the_response_format_as_the_output_format(llm_provider):
    messages, _ = _use_fake_messages(
        llm_provider, _sdk_message([{"type": "text", "text": '"Paris"'}])
    )

    completion = llm_provider.chat_completions_create(
        "claude-test",
        [{"role": "user", "content": "Name a city."}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "string"}},
        },
    )

    [request] = messages.requests
    assert request["output_config"] == {
        "format": {"type": "json_schema", "schema": {"type": "string"}}
    }
    assert "response_format" not in request
    assert completion.choices[0].message.content == '"Paris"'


def test_convert_response_returns_text_reasoning_and_parallel_tool_calls(
    message_converter,
):
    response = _sdk_message(
        [
            {
                "type": "thinking",
                "thinking": "Use both tools.",
                "signature": "s",
            },
            {"type": "text", "text": "Checking."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            },
            {
                "type": "tool_use",
                "id": "toolu_2",
                "name": "get_time",
                "input": {},
            },
        ],
        stop_reason="tool_use",
        cache_read_input_tokens=30,
        cache_creation_input_tokens=5,
        output_tokens_details={"thinking_tokens": 8},
    )

    completion = message_converter.convert_response(response)

    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == "Checking."
    assert choice.message.reasoning_content == "Use both tools."
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in choice.message.tool_calls
    ] == [
        ("toolu_1", "get_weather", '{"city": "Paris"}'),
        ("toolu_2", "get_time", "{}"),
    ]
    assert completion.id == "msg_1"
    assert completion.model == "claude-test"
    assert completion.usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 45,
        "completion_tokens": 20,
        "total_tokens": 65,
        "prompt_tokens_details": {"cached_tokens": 30},
        "completion_tokens_details": {"reasoning_tokens": 8},
    }


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
    ],
)
def test_convert_response_maps_stop_reasons(
    message_converter, stop_reason, finish_reason
):
    response = _sdk_message([{"type": "text", "text": "Hi"}], stop_reason)

    completion = message_converter.convert_response(response)

    assert completion.choices[0].finish_reason == finish_reason


def test_convert_stream_event_assembles_the_stream(message_converter):
    state = anthropic_provider.StreamState()

    chunks = [
        chunk
        for event in _events(*_STREAM_EVENTS)
        if (chunk := message_converter.convert_stream_event(event, state))
    ]

    deltas = [
        chunk.choices[0].delta.model_dump(exclude_none=True) for chunk in chunks
    ]
    assert deltas == [
        {"role": "assistant"},
        {"reasoning_content": "Use the tool."},
        {"content": "Checking."},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": ""},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]},
        {},
    ]
    assert {(chunk.id, chunk.model) for chunk in chunks} == {
        ("msg_1", "claude-test")
    }
    assert chunks[-1].choices[0].finish_reason == "tool_calls"
    assert chunks[-1].usage.prompt_tokens == 14
    assert chunks[-1].usage.completion_tokens == 12
    assert chunks[-1].usage.prompt_tokens_details.cached_tokens == 4


def test_create_sends_the_converted_request(llm_provider):
    messages, _ = _use_fake_messages(
        llm_provider, _sdk_message([{"type": "text", "text": "Hello!"}])
    )

    completion = llm_provider.chat_completions_create(
        "claude-test",
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        tools=[_WEATHER_TOOL],
    )

    [request] = messages.requests
    assert request["model"] == "claude-test"
    assert request["system"] == "Be brief."
    assert request["messages"] == [{"role": "user", "content": "Hi"}]
    assert request["max_tokens"] == 4096
    assert request["tools"][0]["name"] == "get_weather"
    assert completion.choices[0].message.content == "Hello!"


def test_create_wraps_sdk_errors(llm_provider):
    error = anthropic.AnthropicError("Overloaded.")
    _use_fake_messages(llm_provider, error)

    with pytest.raises(
        errors.GenAIError, match="The Anthropic request failed: Overloaded."
    ) as raised:
        llm_provider.chat_completions_create("claude-test", [])

    assert raised.value.__cause__ is error


def test_stream_converts_events_and_closes_the_sdk_stream(llm_provider):
    stream = _FakeStream(_events(*_STREAM_EVENTS))
    messages, _ = _use_fake_messages(llm_provider, stream)

    chunks = list(
        llm_provider.chat_completions_create_stream("claude-test", [])
    )

    assert len(chunks) == 7
    assert messages.requests[0]["stream"] is True
    assert stream.closed


def test_stream_wraps_errors_raised_while_streaming(llm_provider):
    stream = _FakeStream(
        _events(_STREAM_EVENTS[0]), error=anthropic.AnthropicError("Lost.")
    )
    _use_fake_messages(llm_provider, stream)

    with pytest.raises(errors.GenAIError, match="Lost."):
        list(llm_provider.chat_completions_create_stream("claude-test", []))
    assert stream.closed


@pytest.mark.asyncio
async def test_acreate_uses_the_async_client(llm_provider):
    _, async_messages = _use_fake_messages(
        llm_provider, _sdk_message([{"type": "text", "text": "Hello!"}])
    )

    completion = await llm_provider.achat_completions_create(
        "claude-test", [{"role": "user", "content": "Hi"}]
    )

    assert completion.choices[0].message.content == "Hello!"
    assert async_messages.requests[0]["model"] == "claude-test"


@pytest.mark.asyncio
async def test_astream_converts_events_from_the_async_client(llm_provider):
    stream = _FakeStream(_events(*_STREAM_EVENTS))
    _use_fake_messages(llm_provider, stream)

    chunks = [
        chunk
        async for chunk in llm_provider.achat_completions_create_stream(
            "claude-test", []
        )
    ]

    assert chunks[-1].choices[0].finish_reason == "tool_calls"
    assert stream.closed


def test_provider_passes_the_base_url_to_both_clients(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ignored.example.com")

    llm_provider = anthropic_provider.AnthropicProvider(
        api_key="test-key", base_url="https://gateway.example.com"
    )

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://gateway.example.com")


def test_provider_reads_the_base_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example.com")

    llm_provider = anthropic_provider.AnthropicProvider(api_key="test-key")

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://gateway.example.com")
