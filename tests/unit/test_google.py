import base64
import copy
import types

import httpx2
import pytest
from google.genai import errors as google_errors
from google.genai import types as google_types

from genai import errors
from genai.framework import chat
from genai.providers import google as google_provider

_SIGNATURE = base64.b64encode(b"signature-1").decode("ascii")
_USAGE = {
    "promptTokenCount": 10,
    "toolUsePromptTokenCount": 2,
    "candidatesTokenCount": 5,
    "thoughtsTokenCount": 7,
    "cachedContentTokenCount": 4,
    "totalTokenCount": 24,
}


def _sdk_response(parts=None, finish_reason="STOP", **fields):
    candidate = {"content": {"role": "model", "parts": parts or []}, "index": 0}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    return google_types.GenerateContentResponse.model_validate(
        {
            "candidates": [candidate],
            "modelVersion": "gemini-test-001",
            "responseId": "resp-1",
            **fields,
        }
    )


def _tool_call(call_id, name, arguments, signature=None):
    tool_call = chat.ChatCompletionMessageToolCall(
        id=call_id, function=chat.Function(name=name, arguments=arguments)
    )
    if signature is not None:
        tool_call.extra_content = {"google": {"thought_signature": signature}}
    return tool_call


class _FakeModels:
    """Stands in for `client.models` and `client.aio.models`."""

    def __init__(self, result):
        self.result = result
        self.requests = []
        self.stream_closed = False

    def _respond(self, kwargs):
        self.requests.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def generate_content(self, **kwargs):
        return self._respond(kwargs)

    def generate_content_stream(self, **kwargs):
        responses = self._respond(kwargs)
        try:
            yield from responses
        finally:
            self.stream_closed = True


class _FakeAsyncModels(_FakeModels):

    async def generate_content(self, **kwargs):
        return self._respond(kwargs)

    async def generate_content_stream(self, **kwargs):
        responses = self._respond(kwargs)

        async def stream():
            try:
                for response in responses:
                    yield response
            finally:
                self.stream_closed = True

        return stream()


def _use_fake_models(llm_provider, result):
    models = _FakeModels(result)
    async_models = _FakeAsyncModels(result)
    llm_provider.client = types.SimpleNamespace(
        models=models, aio=types.SimpleNamespace(models=async_models)
    )
    return models, async_models


@pytest.fixture(name="message_converter")
def fixture_message_converter():
    return google_provider.GoogleMessageConverter()


@pytest.fixture(name="llm_provider")
def fixture_llm_provider():
    return google_provider.GoogleProvider(api_key="test-key")


def test_convert_request_builds_the_system_instruction_and_contents(
    message_converter,
):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        chat.Message(role="assistant", content="Hello."),
        {"role": "developer", "content": "No emoji."},
        {"role": "user", "content": "How are you?"},
        {"role": "user", "content": [{"type": "text", "text": "Answer now."}]},
    ]
    original = list(messages)

    system, contents = message_converter.convert_request(messages)

    assert system == "Be brief.\n\nNo emoji."
    assert contents == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello."}]},
        {
            "role": "user",
            "parts": [{"text": "How are you?"}, {"text": "Answer now."}],
        },
    ]
    assert messages == original


def test_convert_request_merges_parallel_results_and_keeps_signatures(
    message_converter,
):
    assistant = chat.Message(
        role="assistant",
        tool_calls=[
            _tool_call(
                "call_0", "get_weather", '{"city": "Paris"}', _SIGNATURE
            ),
            _tool_call("call_1", "get_time", "{}"),
        ],
    )
    messages = [
        {"role": "user", "content": "Weather and time in Paris?"},
        assistant,
        {"role": "tool", "tool_call_id": "call_0", "content": '{"temp": 21}'},
        {"role": "tool", "tool_call_id": "call_1", "content": "Noon"},
    ]

    _, contents = message_converter.convert_request(messages)

    assert contents[1:] == [
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": b"signature-1",
                },
                {"function_call": {"name": "get_time", "args": {}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "get_weather",
                        "response": {"temp": 21},
                    }
                },
                {
                    "function_response": {
                        "name": "get_time",
                        "response": {"output": "Noon"},
                    }
                },
            ],
        },
    ]
    for content in contents:
        google_types.Content.model_validate(content)


def test_convert_request_names_an_unknown_call_by_the_tool_message(
    message_converter,
):
    _, contents = message_converter.convert_request(
        [
            {
                "role": "tool",
                "tool_call_id": "call_9",
                "name": "get_time",
                "content": "[1, 2]",
            }
        ]
    )

    assert contents[0]["parts"][0]["function_response"] == {
        "name": "get_time",
        "response": {"output": [1, 2]},
    }


def test_convert_request_converts_images(message_converter):
    content = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AQID"},
        },
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/b.jpg"},
        },
    ]

    _, contents = message_converter.convert_request(
        [{"role": "user", "content": content}]
    )

    assert contents[0]["parts"] == [
        {"inline_data": {"mime_type": "image/png", "data": b"\x01\x02\x03"}},
        {
            "file_data": {
                "file_uri": "https://example.com/b.jpg",
                "mime_type": "image/jpeg",
            }
        },
    ]
    google_types.Content.model_validate(contents[0])


def test_convert_request_rejects_an_image_url_without_media_type(
    message_converter,
):
    part = {"type": "image_url", "image_url": {"url": "https://example.com/i"}}

    with pytest.raises(ValueError, match="Cannot tell the media type"):
        message_converter.convert_request([{"role": "user", "content": [part]}])


def test_convert_parameters_maps_openai_parameters_and_prunes_schemas(
    message_converter,
):
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Returns the weather.",
            "parameters": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "place": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"city": {"type": "string"}},
                    },
                    "days": {
                        "type": "array",
                        "items": {"type": "integer", "$comment": "1-7"},
                    },
                    "unit": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                    },
                },
                "required": ["place"],
            },
        },
    }
    time_tool = {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    config = message_converter.convert_parameters(
        {
            "max_tokens": 50,
            "stop": "END",
            "temperature": 0.2,
            "tools": [weather_tool, time_tool, {"google_search": {}}],
            "tool_choice": "required",
        }
    )

    assert config == {
        "max_output_tokens": 50,
        "stop_sequences": ["END"],
        "temperature": 0.2,
        "tools": [
            {
                "function_declarations": [
                    {
                        "name": "get_weather",
                        "description": "Returns the weather.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "place": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                },
                                "days": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                },
                                "unit": {
                                    "anyOf": [
                                        {"type": "string"},
                                        {"type": "null"},
                                    ],
                                    "default": None,
                                },
                            },
                            "required": ["place"],
                        },
                    },
                    {"name": "get_time"},
                ]
            },
            {"google_search": {}},
        ],
        "tool_config": {"function_calling_config": {"mode": "ANY"}},
    }
    google_types.GenerateContentConfig.model_validate(config)


@pytest.mark.parametrize(
    ("tool_choice", "function_calling_config"),
    [
        ("auto", {"mode": "AUTO"}),
        ("none", {"mode": "NONE"}),
        (
            {"type": "function", "function": {"name": "get_time"}},
            {"mode": "ANY", "allowed_function_names": ["get_time"]},
        ),
    ],
)
def test_convert_parameters_maps_tool_choice(
    message_converter, tool_choice, function_calling_config
):
    config = message_converter.convert_parameters({"tool_choice": tool_choice})

    assert config["tool_config"] == {
        "function_calling_config": function_calling_config
    }


def test_convert_parameters_rejects_an_unknown_tool_choice(message_converter):
    with pytest.raises(ValueError, match="Unsupported tool_choice"):
        message_converter.convert_parameters({"tool_choice": "sometimes"})


def test_convert_parameters_makes_a_json_schema_format_the_response_schema(
    message_converter,
):
    schema = {
        "$defs": {"Step": {"type": "object", "properties": {}}},
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {"$ref": "#/$defs/Step"}}
        },
        "required": ["steps"],
        "additionalProperties": False,
    }

    config = message_converter.convert_parameters(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "plan", "schema": schema},
            }
        }
    )

    assert config == {
        "response_mime_type": "application/json",
        "response_json_schema": schema,
    }
    google_types.GenerateContentConfig.model_validate(config)


@pytest.mark.parametrize(
    ("response_format", "fields"),
    [
        ({"type": "text"}, {}),
        ({"type": "json_object"}, {"response_mime_type": "application/json"}),
        (
            {"type": "json_schema", "json_schema": {"name": "a"}},
            {"response_mime_type": "application/json"},
        ),
    ],
    ids=["text", "json_object", "no_schema"],
)
def test_convert_parameters_maps_other_response_formats(
    message_converter, response_format, fields
):
    config = message_converter.convert_parameters(
        {"response_format": response_format}
    )

    assert config == fields


def test_convert_parameters_keeps_the_given_response_fields(
    message_converter,
):
    config = message_converter.convert_parameters(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "integer"}},
            },
            "response_mime_type": "text/x.enum",
            "response_json_schema": {"type": "string", "enum": ["a", "b"]},
        }
    )

    assert config == {
        "response_mime_type": "text/x.enum",
        "response_json_schema": {"type": "string", "enum": ["a", "b"]},
    }


def test_convert_parameters_rejects_an_unknown_response_format(
    message_converter,
):
    with pytest.raises(
        ValueError, match="Unsupported response_format type 'yaml' for Google"
    ):
        message_converter.convert_parameters(
            {"response_format": {"type": "yaml"}}
        )


def test_convert_response_maps_parts_tool_calls_and_usage(message_converter):
    response = _sdk_response(
        [
            {"text": "Use both tools.", "thought": True},
            {"text": "Checking."},
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"city": "Paris"},
                },
                "thoughtSignature": _SIGNATURE,
            },
            {"functionCall": {"id": "fc-7", "name": "get_time", "args": {}}},
        ],
        usageMetadata=_USAGE,
    )

    completion = message_converter.convert_response(response, "gemini-test")

    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == "Checking."
    assert choice.message.reasoning_content == "Use both tools."
    assert [
        tool_call.model_dump(exclude_none=True)
        for tool_call in choice.message.tool_calls
    ] == [
        {
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            },
            "extra_content": {"google": {"thought_signature": _SIGNATURE}},
        },
        {
            "id": "fc-7",
            "type": "function",
            "function": {"name": "get_time", "arguments": "{}"},
        },
    ]
    assert (completion.id, completion.model) == ("resp-1", "gemini-test-001")
    assert completion.usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 12,
        "completion_tokens": 12,
        "total_tokens": 24,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 7},
    }


def test_converted_tool_calls_go_back_with_their_signatures(message_converter):
    response = _sdk_response(
        [
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"city": "Paris"},
                },
                "thoughtSignature": _SIGNATURE,
            }
        ]
    )
    message = (
        message_converter.convert_response(response, "m").choices[0].message
    )

    _, contents = message_converter.convert_request(
        [chat.Message.model_validate_json(message.model_dump_json())]
    )

    assert contents[0]["parts"][0]["thought_signature"] == b"signature-1"


@pytest.mark.parametrize(
    ("finish_reason", "converted"),
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("MALFORMED_FUNCTION_CALL", "malformed_function_call"),
    ],
)
def test_convert_response_maps_finish_reasons(
    message_converter, finish_reason, converted
):
    response = _sdk_response([{"text": "Hi"}], finish_reason)

    completion = message_converter.convert_response(response, "m")

    assert completion.choices[0].finish_reason == converted


def test_convert_response_without_candidates_has_an_empty_choice(
    message_converter,
):
    response = google_types.GenerateContentResponse.model_validate(
        {"promptFeedback": {"blockReason": "SAFETY"}}
    )

    completion = message_converter.convert_response(response, "gemini-test")

    [choice] = completion.choices
    assert choice.message == chat.Message(role="assistant")
    assert choice.finish_reason == "content_filter"
    assert completion.model == "gemini-test"


def test_stream_chunks_carry_text_and_indexed_tool_calls(message_converter):
    responses = [
        _sdk_response([{"text": "Hel"}], None),
        _sdk_response(
            [
                {"text": "lo"},
                {
                    "functionCall": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    }
                },
            ],
            None,
        ),
        _sdk_response(
            [{"functionCall": {"name": "get_time", "args": {}}}], None
        ),
        _sdk_response([], "STOP", usageMetadata=_USAGE),
    ]
    state = google_provider.StreamState(model="gemini-test")

    chunks = [
        chunk
        for response in responses
        if (chunk := message_converter.convert_stream_chunk(response, state))
    ]
    chunks.append(message_converter.finish_stream(state))

    deltas = [
        chunk.choices[0].delta.model_dump(exclude_none=True) for chunk in chunks
    ]
    assert deltas == [
        {"role": "assistant", "content": "Hel"},
        {
            "content": "lo",
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "tool_calls": [
                {
                    "index": 1,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                }
            ]
        },
        {},
    ]
    assert {(chunk.id, chunk.model) for chunk in chunks} == {
        ("resp-1", "gemini-test-001")
    }
    assert chunks[-1].choices[0].finish_reason == "tool_calls"
    assert chunks[-1].usage.total_tokens == 24


def test_create_sends_the_converted_request(llm_provider):
    models, _ = _use_fake_models(llm_provider, _sdk_response([{"text": "Hi!"}]))

    completion = llm_provider.chat_completions_create(
        "gemini-test",
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        max_tokens=20,
    )

    assert models.requests == [
        {
            "model": "gemini-test",
            "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
            "config": {
                "max_output_tokens": 20,
                "system_instruction": "Be brief.",
            },
        }
    ]
    assert completion.choices[0].message.content == "Hi!"


def test_create_wraps_api_errors(llm_provider):
    error = google_errors.APIError(
        500, {"error": {"code": 500, "message": "Boom.", "status": "INTERNAL"}}
    )
    _use_fake_models(llm_provider, error)

    with pytest.raises(
        errors.GenAIError, match="The Google request failed"
    ) as raised:
        llm_provider.chat_completions_create("gemini-test", [])

    assert raised.value.__cause__ is error


def test_stream_closes_the_sdk_stream_and_finishes_with_usage(llm_provider):
    responses = [
        _sdk_response([{"text": "Hi"}], None),
        _sdk_response([], "STOP", usageMetadata=_USAGE),
    ]
    models, _ = _use_fake_models(llm_provider, responses)

    chunks = list(
        llm_provider.chat_completions_create_stream("gemini-test", [])
    )

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["Hi", None]
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert models.stream_closed


def test_stream_closes_the_sdk_stream_when_the_consumer_stops(llm_provider):
    responses = [_sdk_response([{"text": text}], None) for text in "abc"]
    models, _ = _use_fake_models(llm_provider, responses)

    stream = llm_provider.chat_completions_create_stream("gemini-test", [])
    next(stream)
    stream.close()

    assert models.stream_closed


@pytest.mark.asyncio
async def test_acreate_uses_the_async_client(llm_provider):
    _, async_models = _use_fake_models(
        llm_provider, _sdk_response([{"text": "Hi!"}])
    )

    completion = await llm_provider.achat_completions_create(
        "gemini-test", [{"role": "user", "content": "Hi"}]
    )

    assert completion.choices[0].message.content == "Hi!"
    assert async_models.requests[0]["model"] == "gemini-test"


@pytest.mark.asyncio
async def test_astream_converts_chunks_from_the_async_client(llm_provider):
    responses = [
        _sdk_response([{"text": "Hi"}], None),
        _sdk_response([], "STOP", usageMetadata=_USAGE),
    ]
    _, async_models = _use_fake_models(llm_provider, responses)

    chunks = [
        chunk
        async for chunk in llm_provider.achat_completions_create_stream(
            "gemini-test", []
        )
    ]

    assert chunks[-1].usage.total_tokens == 24
    assert async_models.stream_closed


def test_provider_without_api_key_raises_llm_error(monkeypatch):
    for variable in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)

    with pytest.raises(
        errors.GenAIError, match="Could not create the Google client"
    ):
        google_provider.GoogleProvider()


class _RecordingClient:
    """Stands in for `google.genai.Client` and records its arguments."""

    def __init__(self, **config):
        self.config = config


@pytest.mark.parametrize(
    "http_options",
    [
        None,
        {
            "base_url": "https://ignored.example.com",
            "headers": {"x-gateway-key": "gateway-key"},
        },
        google_types.HttpOptions(
            base_url="https://ignored.example.com",
            headers={"x-gateway-key": "gateway-key"},
        ),
    ],
    ids=["none", "dict", "http-options"],
)
def test_provider_sets_the_base_url_of_the_http_options(
    monkeypatch, http_options
):
    monkeypatch.setenv("GOOGLE_BASE_URL", "https://ignored.example.com")
    monkeypatch.setattr(
        google_provider.google_genai, "Client", _RecordingClient
    )
    original_http_options = copy.deepcopy(http_options)

    llm_provider = google_provider.GoogleProvider(
        api_key="test-key",
        base_url="https://gateway.example.com",
        http_options=http_options,
    )

    sdk_options = llm_provider.client.config["http_options"]
    assert sdk_options.base_url == "https://gateway.example.com"
    assert http_options == original_http_options
    if http_options is not None:
        assert sdk_options.headers == {"x-gateway-key": "gateway-key"}


def test_provider_sends_requests_to_the_base_url():
    requests = []

    def handle(request):
        requests.append(request)
        candidate = {
            "content": {"role": "model", "parts": [{"text": "Hi!"}]},
            "finishReason": "STOP",
        }
        return httpx2.Response(200, json={"candidates": [candidate]})

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http_client:
        llm_provider = google_provider.GoogleProvider(
            api_key="test-key",
            base_url="https://gateway.example.com",
            http_options={"api_version": "v1beta", "httpx_client": http_client},
        )
        completion = llm_provider.chat_completions_create(
            "gemini-test", [{"role": "user", "content": "Hi"}]
        )

    assert completion.choices[0].message.content == "Hi!"
    assert [str(request.url) for request in requests] == [
        "https://gateway.example.com/v1beta/models/"
        "gemini-test:generateContent"
    ]


def test_provider_without_base_url_passes_the_http_options_as_they_are(
    monkeypatch,
):
    monkeypatch.setenv("GOOGLE_BASE_URL", "https://ignored.example.com")
    monkeypatch.setattr(
        google_provider.google_genai, "Client", _RecordingClient
    )
    http_options = {"base_url": "https://proxy.example.com"}

    llm_provider = google_provider.GoogleProvider(
        api_key="test-key", http_options=http_options
    )

    assert llm_provider.client.config["http_options"] is http_options


def test_provider_reads_the_base_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_BASE_URL", "https://gateway.example.com")
    monkeypatch.setattr(
        google_provider.google_genai, "Client", _RecordingClient
    )

    llm_provider = google_provider.GoogleProvider(
        api_key="test-key", http_options={"headers": {"x-test": "yes"}}
    )

    sdk_options = llm_provider.client.config["http_options"]
    assert sdk_options.base_url == "https://gateway.example.com"
    assert sdk_options.headers == {"x-test": "yes"}


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_provider_without_any_base_url_leaves_the_sdk_default(
    monkeypatch, value
):
    if value is None:
        monkeypatch.delenv("GOOGLE_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_BASE_URL", value)
    monkeypatch.setattr(
        google_provider.google_genai, "Client", _RecordingClient
    )

    llm_provider = google_provider.GoogleProvider(api_key="test-key")

    assert "http_options" not in llm_provider.client.config
