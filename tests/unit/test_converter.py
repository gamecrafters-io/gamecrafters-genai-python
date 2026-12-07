import copy

import pytest

from genai.framework import chat
from genai.framework import converter

_ARGUMENTS = '{"city": "Paris"}'


def _assistant_tool_call_message():
    return chat.Message(
        role="assistant",
        reasoning_content="Look the weather up.",
        tool_calls=[
            chat.ChatCompletionMessageToolCall(
                id="call_1",
                function=chat.Function(
                    name="get_weather", arguments=_ARGUMENTS
                ),
                extra_content={"google": {"thought_signature": "c2ln"}},
            )
        ],
    )


def test_convert_request_drops_fields_the_openai_format_lacks():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        _assistant_tool_call_message(),
        chat.Message(
            role="tool",
            tool_call_id="call_1",
            name="get_weather",
            content="Sunny",
        ),
    ]

    request = converter.OpenAICompliantMessageConverter().convert_request(
        messages
    )

    assert request == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": _ARGUMENTS,
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "Sunny",
            "tool_call_id": "call_1",
            "name": "get_weather",
        },
    ]


def test_convert_request_keeps_reasoning_content_when_asked():
    message_converter = converter.OpenAICompliantMessageConverter(
        send_reasoning_content=True
    )

    [assistant] = message_converter.convert_request(
        [_assistant_tool_call_message()]
    )

    assert assistant["reasoning_content"] == "Look the weather up."
    assert "extra_content" not in assistant["tool_calls"][0]


def test_convert_request_does_not_modify_the_messages():
    message = {
        "role": "assistant",
        "reasoning_content": "Hm.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": _ARGUMENTS},
                "extra_content": {"google": {"thought_signature": "c2ln"}},
            }
        ],
    }
    original = copy.deepcopy(message)

    converter.OpenAICompliantMessageConverter().convert_request([message])

    assert message == original


def test_message_to_dict_turns_tool_call_models_into_dicts():
    [tool_call] = _assistant_tool_call_message().tool_calls

    message_dict = converter.message_to_dict(
        {"role": "assistant", "tool_calls": [tool_call]}
    )

    assert message_dict["tool_calls"] == [
        tool_call.model_dump(exclude_none=True)
    ]


def test_convert_response_reads_an_openai_shaped_payload():
    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "It is sunny.",
                    "reasoning_content": "The tool said so.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 4,
            "total_tokens": 13,
            "prompt_cache_hit_tokens": 8,
        },
    }

    completion = converter.OpenAICompliantMessageConverter().convert_response(
        payload
    )

    message = completion.choices[0].message
    assert message.content == "It is sunny."
    assert message.reasoning_content == "The tool said so."
    assert completion.usage.total_tokens == 13


def test_convert_chunk_reads_an_openai_shaped_payload():
    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-test",
        "choices": [
            {
                "index": 0,
                "delta": {"reasoning_content": "Hm", "content": None},
                "finish_reason": None,
            }
        ],
    }

    chunk = converter.OpenAICompliantMessageConverter().convert_chunk(payload)

    assert chunk.choices[0].delta.reasoning_content == "Hm"


@pytest.mark.parametrize(
    ("content", "text"),
    [
        (None, ""),
        ("Be brief.", "Be brief."),
        (
            [
                {"type": "text", "text": "Be brief."},
                {"type": "image_url", "image_url": {"url": "https://x/a.png"}},
                {"type": "text", "text": "Use English."},
            ],
            "Be brief.\nUse English.",
        ),
    ],
)
def test_content_text_joins_text_parts(content, text):
    assert converter.content_text(content) == text


def test_parse_data_url_splits_base64_data_urls():
    assert converter.parse_data_url("data:Image/PNG;base64,iVBOR") == (
        "image/png",
        "iVBOR",
    )
    assert converter.parse_data_url("https://example.com/a.png") is None


@pytest.mark.parametrize(
    ("arguments", "parsed"),
    [
        (_ARGUMENTS, {"city": "Paris"}),
        ("", {}),
        (None, {}),
        ({"city": "Paris"}, {"city": "Paris"}),
    ],
)
def test_parse_arguments_returns_a_dict(arguments, parsed):
    assert converter.parse_arguments(arguments) == parsed


@pytest.mark.parametrize("arguments", ['{"city": ', "[1, 2]"])
def test_parse_arguments_rejects_anything_but_a_json_object(arguments):
    with pytest.raises(ValueError, match="must be a JSON object"):
        converter.parse_arguments(arguments)
