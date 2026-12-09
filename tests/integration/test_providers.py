import os

import pydantic
import pytest

import genai

# A provider's live tests run only when one of its API key variables is set.
# GENAI_TEST_<PROVIDER>_MODEL, such as GENAI_TEST_OPENAI_MODEL, overrides the
# model they use.
_PROVIDERS = {
    "anthropic": (("ANTHROPIC_API_KEY",), "claude-haiku-5-5"),
    "deepseek": (("DEEPSEEK_API_KEY",), "deepseek-flash"),
    "google": (("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini-flash-latest"),
    "openai": (("OPENAI_API_KEY",), "gpt-5-mini"),
}
_PING = [{"role": "user", "content": "Reply with the single word: pong"}]
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Returns the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _models():
    models = []
    for provider_key, (variables, default_model) in _PROVIDERS.items():
        model = os.environ.get(
            f"GENAI_TEST_{provider_key.upper()}_MODEL", default_model
        )
        has_key = any(os.environ.get(variable) for variable in variables)
        models.append(
            pytest.param(
                f"{provider_key}/{model}",
                id=provider_key,
                marks=pytest.mark.skipif(
                    not has_key, reason=f"{' or '.join(variables)} is not set"
                ),
            )
        )
    return models


_MODELS = _models()


@pytest.mark.parametrize("model", _MODELS)
def test_create_answers(model):
    response = genai.Client().chat.completions.create(
        model=model, messages=_PING
    )

    assert "pong" in response.choices[0].message.content.lower()
    assert response.usage.total_tokens > 0


@pytest.mark.parametrize("model", _MODELS)
def test_stream_answers(model):
    stream = genai.Client().chat.completions.create(
        model=model, messages=_PING, stream=True
    )

    content = "".join(
        chunk.choices[0].delta.content or ""
        for chunk in stream
        if chunk.choices
    )

    assert "pong" in content.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", _MODELS)
async def test_acreate_answers(model):
    response = await genai.Client().chat.completions.acreate(
        model=model, messages=_PING
    )

    assert "pong" in response.choices[0].message.content.lower()


@pytest.mark.parametrize("model", _MODELS)
def test_tool_call_round_trip(model):
    client = genai.Client()
    messages = [
        {
            "role": "user",
            "content": "Use the tool: what is the weather in Paris?",
        }
    ]

    first = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=[_WEATHER_TOOL],
        tool_choice="required",
    )
    assistant = first.choices[0].message
    assert first.choices[0].finish_reason == "tool_calls"
    assert assistant.tool_calls
    messages.append(assistant)
    for tool_call in assistant.tool_calls:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": '{"forecast": "sunny", "celsius": 21}',
            }
        )
    final = client.chat.completions.create(
        model=model, messages=messages, tools=[_WEATHER_TOOL]
    )

    answer = final.choices[0].message.content.lower()
    assert "21" in answer or "sunny" in answer


class Capital(pydantic.BaseModel):
    """A country's capital city."""

    country: str
    city: str


@pytest.mark.parametrize("model", _MODELS)
def test_create_answers_in_the_response_format(model):
    response = genai.Client().chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "What is the capital of France?"}
        ],
        response_format=Capital,
    )

    capital = Capital.model_validate_json(response.choices[0].message.content)
    assert "paris" in capital.city.lower()


def get_weather(city: str) -> dict[str, str | int]:
    """Returns the current weather in a city.

    Args:
        city: The city's name.
    """
    return {"city": city, "forecast": "sunny", "celsius": 21}


@pytest.mark.parametrize("model", _MODELS)
def test_tool_loop_answers(model):
    response = genai.Client().chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Use the tool: what is the weather in Paris?",
            }
        ],
        tools=[get_weather],
        max_turns=3,
    )

    answer = response.choices[0].message.content.lower()
    assert "21" in answer or "sunny" in answer
    assert response.intermediate_responses


@pytest.mark.asyncio
@pytest.mark.parametrize("model", _MODELS)
async def test_async_tool_loop_answers(model):
    response = await genai.Client().chat.completions.acreate(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Use the tool: what is the weather in Paris?",
            }
        ],
        tools=[get_weather],
        max_turns=3,
    )

    answer = response.choices[0].message.content.lower()
    assert "21" in answer or "sunny" in answer
