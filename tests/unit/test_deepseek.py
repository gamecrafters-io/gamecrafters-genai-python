import json
import types

import openai
import pytest
from openai.types import chat as openai_chat

from genai import errors
from genai.framework import chat
from genai.providers import deepseek

_RATING_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "required": ["score"],
    "additionalProperties": False,
}


def _sdk_completion(content):
    return openai_chat.ChatCompletion.model_validate(
        {
            "id": "1",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }
    )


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


def _use_fake_completions(llm_provider, result):
    completions = _FakeCompletions(result)
    llm_provider.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions)
    )
    return completions


def test_provider_uses_the_deepseek_api_and_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    llm_provider = deepseek.DeepSeekProvider()

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://api.deepseek.com")
        assert client.api_key == "deepseek-key"


def test_provider_config_overrides_the_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://ignored.example.com")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")

    llm_provider = deepseek.DeepSeekProvider(
        api_key="configured-key", base_url="https://proxy.example.com"
    )

    assert llm_provider.client.api_key == "configured-key"
    assert str(llm_provider.client.base_url).startswith(
        "https://proxy.example.com"
    )


def test_provider_takes_a_base_url_of_none_as_unset(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example.com/v1")

    llm_provider = deepseek.DeepSeekProvider(api_key="test-key", base_url=None)

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://api.deepseek.com")


def test_provider_reads_the_base_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://gateway.example.com")

    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")

    for client in (llm_provider.client, llm_provider.async_client):
        assert str(client.base_url).startswith("https://gateway.example.com")


def test_provider_never_falls_back_to_the_openai_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    with pytest.raises(errors.GenAIError, match="No DeepSeek API key"):
        deepseek.DeepSeekProvider()


def test_create_sends_reasoning_content_back():
    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")
    completions = _use_fake_completions(
        llm_provider,
        openai_chat.ChatCompletion.model_validate(
            {
                "id": "1",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "4",
                            "reasoning_content": "2 + 2 = 4.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ),
    )
    history = [
        {"role": "user", "content": "What is 1 + 1?"},
        chat.Message(role="assistant", content="2", reasoning_content="Add."),
        {"role": "user", "content": "And 2 + 2?"},
    ]

    completion = llm_provider.chat_completions_create("deepseek-flash", history)

    assert completions.requests[0]["messages"][1] == {
        "role": "assistant",
        "content": "2",
        "reasoning_content": "Add.",
    }
    assert completion.choices[0].message.reasoning_content == "2 + 2 = 4."


def test_create_asks_for_a_json_object_that_matches_the_schema():
    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")
    completions = _use_fake_completions(
        llm_provider, _sdk_completion('{"score": 4}')
    )
    messages = [{"role": "user", "content": "Rate the answer."}]

    completion = llm_provider.chat_completions_create(
        "deepseek-flash",
        messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "rating",
                "schema": _RATING_SCHEMA,
                "strict": True,
            },
        },
    )

    [request] = completions.requests
    assert request["response_format"] == {"type": "json_object"}
    assert request["messages"] == [
        {"role": "user", "content": "Rate the answer."},
        {
            "role": "system",
            "content": (
                "Reply with a JSON object that matches this JSON schema,"
                " rather than the schema itself: "
                + json.dumps(_RATING_SCHEMA)
            ),
        },
    ]
    assert messages == [{"role": "user", "content": "Rate the answer."}]
    assert completion.choices[0].message.content == '{"score": 4}'


def test_create_without_a_schema_asks_for_a_json_object():
    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")
    completions = _use_fake_completions(llm_provider, _sdk_completion("{}"))

    llm_provider.chat_completions_create(
        "deepseek-flash",
        [],
        response_format={"type": "json_schema", "json_schema": {"name": "a"}},
    )

    [request] = completions.requests
    assert request["response_format"] == {"type": "json_object"}
    assert request["messages"] == [
        {"role": "system", "content": "Reply with a JSON object."}
    ]


@pytest.mark.parametrize(
    "response_format",
    [{"type": "json_object"}, {"type": "text"}],
    ids=["json_object", "text"],
)
def test_create_sends_other_response_formats_as_they_are(response_format):
    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")
    completions = _use_fake_completions(llm_provider, _sdk_completion("{}"))
    messages = [{"role": "user", "content": "Reply in JSON."}]

    llm_provider.chat_completions_create(
        "deepseek-flash", messages, response_format=response_format
    )

    [request] = completions.requests
    assert request["response_format"] == response_format
    assert request["messages"] == messages


def test_errors_name_deepseek():
    llm_provider = deepseek.DeepSeekProvider(api_key="test-key")
    _use_fake_completions(llm_provider, openai.OpenAIError("Bad request."))

    with pytest.raises(errors.GenAIError, match="The DeepSeek request failed"):
        llm_provider.chat_completions_create("deepseek-flash", [])
