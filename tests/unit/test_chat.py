import pydantic
import pytest

from genai.framework import chat

_COMPLETION_PAYLOAD = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1765000000,
    "model": "gpt-5-mini",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "refusal": None,
                "annotations": [],
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    },
                ],
            },
            "finish_reason": "tool_calls",
            "logprobs": None,
        },
    ],
    "usage": {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
        "prompt_tokens_details": {"cached_tokens": 100, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 12},
    },
    "service_tier": "default",
    "system_fingerprint": "fp_123",
}

_CHUNK_PAYLOAD = {
    "id": "chatcmpl-123",
    "object": "chat.completion.chunk",
    "created": 1765000000,
    "model": "gpt-5-mini",
    "choices": [
        {
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    },
                ],
            },
            "finish_reason": None,
        },
    ],
}


def _completion(
    message: chat.Message, finish_reason: str
) -> chat.ChatCompletion:
    return chat.ChatCompletion(
        id="chatcmpl-123",
        created=1765000000,
        model="gpt-5-mini",
        choices=[
            chat.Choice(index=0, message=message, finish_reason=finish_reason)
        ],
    )


def test_chat_completion_reads_wire_payload():
    response = chat.ChatCompletion.model_validate(_COMPLETION_PAYLOAD)

    message = response.choices[0].message
    assert message.role == "assistant"
    assert message.content is None
    assert message.tool_calls[0].id == "call_1"
    assert message.tool_calls[0].function.name == "get_weather"
    assert message.tool_calls[0].function.arguments == '{"city": "Paris"}'
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.usage.total_tokens == 150
    assert response.usage.prompt_tokens_details.cached_tokens == 100
    assert response.usage.completion_tokens_details.reasoning_tokens == 12
    assert response.system_fingerprint == "fp_123"


def test_chat_completion_ignores_fields_outside_the_canonical_schema():
    response = chat.ChatCompletion.model_validate(_COMPLETION_PAYLOAD)

    assert "annotations" not in response.choices[0].message.model_dump()


def test_chat_completion_defaults():
    response = _completion(
        chat.Message(role="assistant", content="Hello!"), "stop"
    )

    assert response.object == "chat.completion"
    assert response.usage is None
    assert response.intermediate_responses is None
    assert response.choices[0].intermediate_messages is None
    assert response.choices[0].message.content == "Hello!"


def test_chat_completion_round_trips_through_json():
    response = chat.ChatCompletion.model_validate(_COMPLETION_PAYLOAD)

    restored = chat.ChatCompletion.model_validate_json(
        response.model_dump_json()
    )

    assert restored == response


def test_chat_completion_carries_tool_loop_history():
    first = chat.ChatCompletion.model_validate(_COMPLETION_PAYLOAD)
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "get_weather",
        "content": '"Sunny"',
    }
    final = _completion(
        chat.Message(role="assistant", content="It is sunny in Paris."),
        "stop",
    )

    final.intermediate_responses = [first]
    final.choices[0].intermediate_messages = [
        first.choices[0].message,
        tool_message,
        final.choices[0].message,
    ]

    dumped = final.model_dump()
    assert dumped["intermediate_responses"][0]["id"] == "chatcmpl-123"
    assert dumped["choices"][0]["intermediate_messages"][1] == tool_message
    restored = chat.ChatCompletion.model_validate_json(final.model_dump_json())
    history = restored.choices[0].intermediate_messages
    assert history[0].tool_calls[0].function.name == "get_weather"
    assert history[1].tool_call_id == "call_1"
    assert history[1].name == "get_weather"
    assert history[2].content == "It is sunny in Paris."
    assert restored.intermediate_responses[0] == first


def test_choice_validates_history_without_losing_message_fields():
    tool_message = {"role": "tool", "tool_call_id": "call_1", "content": "1"}
    image_message = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "a.png"}}],
    }

    choice = chat.Choice(
        index=0,
        message=chat.Message(role="assistant", content="Done."),
        intermediate_messages=[tool_message, image_message],
    )

    history = choice.intermediate_messages
    assert history[0] == chat.Message(
        role="tool", tool_call_id="call_1", content="1"
    )
    assert history[1] == image_message


def test_message_dump_without_none_fields_is_a_wire_message():
    message = chat.Message(role="user", content="Hi")

    assert message.model_dump(exclude_none=True) == {
        "role": "user",
        "content": "Hi",
    }


def test_message_rejects_unknown_role():
    with pytest.raises(pydantic.ValidationError):
        chat.Message(role="robot", content="Beep.")


def test_chat_completion_requires_wire_fields():
    with pytest.raises(pydantic.ValidationError):
        chat.ChatCompletion.model_validate({"choices": []})


def test_chat_completion_chunk_reads_tool_call_fragment():
    chunk = chat.ChatCompletionChunk.model_validate(_CHUNK_PAYLOAD)

    assert chunk.object == "chat.completion.chunk"
    delta = chunk.choices[0].delta
    assert delta.role == "assistant"
    assert delta.content is None
    assert delta.tool_calls[0].index == 0
    assert delta.tool_calls[0].id == "call_1"
    assert delta.tool_calls[0].function.name == "get_weather"
    assert chunk.choices[0].finish_reason is None


def test_chat_completion_chunk_reports_usage_without_choices():
    chunk = chat.ChatCompletionChunk(
        id="chatcmpl-123",
        created=1765000000,
        model="gpt-5-mini",
        choices=[],
        usage=chat.CompletionUsage(
            prompt_tokens=5, completion_tokens=7, total_tokens=12
        ),
    )

    assert chunk.choices == []
    assert chunk.usage.total_tokens == 12


def test_chat_completion_chunk_round_trips_through_json():
    chunk = chat.ChatCompletionChunk(
        id="chatcmpl-123",
        created=1765000000,
        model="gpt-5-mini",
        choices=[
            chat.StreamChoice(
                index=0,
                delta=chat.ChoiceDelta(reasoning_content="Thinking"),
            ),
        ],
    )

    restored = chat.ChatCompletionChunk.model_validate_json(
        chunk.model_dump_json()
    )

    assert restored == chunk
    assert restored.choices[0].delta.reasoning_content == "Thinking"
