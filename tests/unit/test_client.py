import concurrent.futures
import threading
import time

import pydantic
import pytest

import genai
from genai import provider
from genai.framework import chat
from genai.utilities import structured_output


def _completion(model, content, reasoning_content=None):
    message = chat.Message(
        role="assistant", content=content, reasoning_content=reasoning_content
    )
    return _response(model, message)


def _response(model, message):
    finish_reason = "tool_calls" if message.tool_calls else "stop"
    return chat.ChatCompletion(
        id="fake",
        created=0,
        model=model,
        choices=[
            chat.Choice(index=0, message=message, finish_reason=finish_reason)
        ],
    )


def _tool_call(call_id, name, arguments):
    return chat.ChatCompletionMessageToolCall(
        id=call_id, function=chat.Function(name=name, arguments=arguments)
    )


def _calls_tools(*tool_calls):
    return chat.Message(role="assistant", tool_calls=list(tool_calls))


def _role(message):
    return message["role"] if isinstance(message, dict) else message.role


def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b


async def multiply(a: int, b: int) -> int:
    """Multiplies two numbers."""
    return a * b


class Rating(pydantic.BaseModel):
    """A rating of an answer."""

    score: int
    reason: str


def _chunk(model, content):
    return chat.ChatCompletionChunk(
        id="fake",
        created=0,
        model=model,
        choices=[
            chat.StreamChoice(index=0, delta=chat.ChoiceDelta(content=content))
        ],
    )


class _FakeProvider(provider.Provider):
    """Records its calls and answers as it was configured to.

    It answers with its replies, one message per request, and then with its
    content.
    """

    def __init__(self, content="Hello!", reasoning_content=None, replies=()):
        self.content = content
        self.reasoning_content = reasoning_content
        self.replies = list(replies)
        self.calls = []

    def _answer(self, model):
        if self.replies:
            return _response(model, self.replies.pop(0))
        return _completion(model, self.content, self.reasoning_content)

    def chat_completions_create(self, model, messages, **kwargs):
        self.calls.append(("create", model, messages, kwargs))
        return self._answer(model)

    async def achat_completions_create(self, model, messages, **kwargs):
        self.calls.append(("acreate", model, messages, kwargs))
        return self._answer(model)

    def chat_completions_create_stream(self, model, messages, **kwargs):
        self.calls.append(("stream", model, messages, kwargs))
        yield _chunk(model, self.content)

    async def achat_completions_create_stream(self, model, messages, **kwargs):
        self.calls.append(("astream", model, messages, kwargs))
        yield _chunk(model, self.content)


@pytest.fixture(name="created")
def fixture_created(monkeypatch):
    """Supports the "fake" and "other" providers and records their creation."""
    created = []

    def create_provider(provider_key, config=None):
        time.sleep(0.01)  # Widens the window for concurrent creation.
        fake = _FakeProvider(**(config or {}))
        created.append((provider_key, fake))
        return fake

    monkeypatch.setattr(
        provider.ProviderFactory,
        "get_supported_providers",
        lambda: ("fake", "other"),
    )
    monkeypatch.setattr(
        provider.ProviderFactory, "create_provider", create_provider
    )
    return created


def test_create_routes_the_model_to_its_provider(created):
    messages = [{"role": "user", "content": "Hi"}]

    response = genai.Client().chat.completions.create(
        model="fake/fake-model", messages=messages, temperature=0.2
    )

    assert response.choices[0].message.content == "Hello!"
    [(provider_key, fake)] = created
    assert provider_key == "fake"
    assert fake.calls == [
        ("create", "fake-model", messages, {"temperature": 0.2})
    ]


def test_create_splits_the_model_at_the_first_slash(created):
    genai.Client().chat.completions.create(
        model="fake/org/model:v1", messages=[]
    )

    [(_, fake)] = created
    assert fake.calls[0][1] == "org/model:v1"


@pytest.mark.parametrize(
    "model", ["fake-model", "fake:fake-model", "/fake-model", "fake/"]
)
def test_create_rejects_a_model_without_provider_and_name(created, model):
    with pytest.raises(
        ValueError, match="expected the format '<provider>/<model>'"
    ):
        genai.Client().chat.completions.create(model=model, messages=[])

    assert not created


def test_create_rejects_an_unsupported_provider(created):
    with pytest.raises(
        ValueError,
        match=(
            "Unsupported provider 'nope'; the supported providers are:"
            " fake, other."
        ),
    ):
        genai.Client().chat.completions.create(model="nope/m", messages=[])

    assert not created


def test_client_creates_each_provider_once_with_its_config(created):
    client = genai.Client({"fake": {"content": "Configured."}})

    first = client.chat.completions.create(model="fake/a", messages=[])
    client.chat.completions.create(model="fake/b", messages=[])
    client.chat.completions.create(model="other/c", messages=[])

    assert [provider_key for provider_key, _ in created] == ["fake", "other"]
    assert first.choices[0].message.content == "Configured."
    assert client.providers == {
        provider_key: fake for provider_key, fake in created
    }


def test_concurrent_first_requests_share_one_provider(created):
    client = genai.Client()
    barrier = threading.Barrier(8)

    def request(_):
        barrier.wait()
        client.chat.completions.create(model="fake/m", messages=[])
        return client.providers["fake"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        used = list(executor.map(request, range(8)))

    [(_, fake)] = created
    assert all(llm_provider is fake for llm_provider in used)
    assert len(fake.calls) == 8


def test_configure_recreates_the_provider_with_the_new_config(created):
    client = genai.Client({"fake": {"content": "Old."}})
    client.chat.completions.create(model="fake/m", messages=[])

    client.configure({"fake": {"content": "New."}})
    response = client.chat.completions.create(model="fake/m", messages=[])

    assert response.choices[0].message.content == "New."
    assert len(created) == 2


@pytest.mark.usefixtures("created")
def test_client_copies_the_provider_configs():
    provider_configs = {"fake": {"content": "Original."}}
    client = genai.Client(provider_configs)

    provider_configs["fake"]["content"] = "Changed."
    response = client.chat.completions.create(model="fake/m", messages=[])

    assert response.choices[0].message.content == "Original."


@pytest.mark.usefixtures("created")
def test_client_rejects_the_config_of_an_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported provider 'nope'"):
        genai.Client({"nope": {"api_key": "key"}})


def test_chat_api_is_created_once():
    client = genai.Client()

    assert client.chat is client.chat
    assert client.chat.completions is client.chat.completions


@pytest.mark.usefixtures("created")
def test_create_moves_a_leading_think_block_into_reasoning_content():
    client = genai.Client(
        {"fake": {"content": "  <think>\nAdd 2 and 2.\n</think>\n\nIt is 4."}}
    )

    response = client.chat.completions.create(model="fake/m", messages=[])

    message = response.choices[0].message
    assert message.reasoning_content == "Add 2 and 2."
    assert message.content == "It is 4."


@pytest.mark.usefixtures("created")
def test_create_keeps_reasoning_the_provider_returned():
    client = genai.Client(
        {
            "fake": {
                "content": "<think>Then check it.</think>It is 4.",
                "reasoning_content": "Add 2 and 2.",
            }
        }
    )

    response = client.chat.completions.create(model="fake/m", messages=[])

    message = response.choices[0].message
    assert message.reasoning_content == "Add 2 and 2.\n\nThen check it."
    assert message.content == "It is 4."


@pytest.mark.parametrize(
    "content",
    ["It is 4.", "<think>No closing tag.", "It is <think>4</think>."],
)
@pytest.mark.usefixtures("created")
def test_create_keeps_content_without_a_leading_think_block(content):
    client = genai.Client({"fake": {"content": content}})

    response = client.chat.completions.create(model="fake/m", messages=[])

    message = response.choices[0].message
    assert message.content == content
    assert message.reasoning_content is None


def test_create_with_stream_returns_the_provider_stream(created):
    stream = genai.Client().chat.completions.create(
        model="fake/m", messages=[], stream=True, max_tokens=3
    )

    chunks = list(stream)

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["Hello!"]
    [(_, fake)] = created
    assert fake.calls == [("stream", "m", [], {"max_tokens": 3})]


@pytest.mark.asyncio
async def test_acreate_awaits_the_provider(created):
    client = genai.Client({"fake": {"content": "<think>Hm.</think>Hi!"}})

    response = await client.chat.completions.acreate(
        model="fake/m", messages=[], top_p=0.9
    )

    assert response.choices[0].message.content == "Hi!"
    assert response.choices[0].message.reasoning_content == "Hm."
    [(_, fake)] = created
    assert fake.calls == [("acreate", "m", [], {"top_p": 0.9})]


@pytest.mark.asyncio
async def test_acreate_with_stream_returns_the_provider_async_stream(created):
    stream = await genai.Client().chat.completions.acreate(
        model="fake/m", messages=[], stream=True
    )

    contents = [chunk.choices[0].delta.content async for chunk in stream]

    assert contents == ["Hello!"]
    [(_, fake)] = created
    assert fake.calls == [("astream", "m", [], {})]


def test_create_with_tools_only_sends_their_definitions(created):
    calls_tools = _calls_tools(_tool_call("call_1", "add", '{"a": 1, "b": 1}'))
    client = genai.Client({"fake": {"replies": [calls_tools]}})
    server_tool = {"google_search": {}}

    response = client.chat.completions.create(
        model="fake/m", messages=[], tools=[add, server_tool]
    )

    [(_, fake)] = created
    assert fake.calls == [
        (
            "create",
            "m",
            [],
            {"tools": [*genai.Tools([add]).definitions(), server_tool]},
        )
    ]
    assert response.choices[0].message == calls_tools
    assert response.intermediate_responses is None
    assert response.choices[0].intermediate_messages is None


def test_create_with_stream_sends_the_tool_definitions(created):
    tools = genai.Tools([add])

    list(
        genai.Client().chat.completions.create(
            model="fake/m", messages=[], stream=True, tools=tools
        )
    )

    [(_, fake)] = created
    assert fake.calls == [("stream", "m", [], {"tools": tools.definitions()})]


def test_create_sends_a_model_as_a_json_schema_response_format(created):
    genai.Client().chat.completions.create(
        model="fake/m", messages=[], response_format=Rating
    )

    [(_, fake)] = created
    assert fake.calls == [
        (
            "create",
            "m",
            [],
            {"response_format": structured_output.to_response_format(Rating)},
        )
    ]


def test_create_with_stream_sends_the_response_format(created):
    list(
        genai.Client().chat.completions.create(
            model="fake/m",
            messages=[],
            stream=True,
            response_format={"type": "json_object"},
        )
    )

    [(_, fake)] = created
    assert fake.calls == [
        ("stream", "m", [], {"response_format": {"type": "json_object"}})
    ]


@pytest.mark.asyncio
async def test_acreate_sends_a_model_as_a_json_schema_response_format(created):
    await genai.Client().chat.completions.acreate(
        model="fake/m", messages=[], response_format=Rating
    )

    [(_, fake)] = created
    assert fake.calls == [
        (
            "acreate",
            "m",
            [],
            {"response_format": structured_output.to_response_format(Rating)},
        )
    ]


def test_create_rejects_a_response_format_of_another_type(created):
    with pytest.raises(TypeError, match="response_format must be"):
        genai.Client().chat.completions.create(
            model="fake/m", messages=[], response_format="json"
        )

    assert not created


def test_create_with_max_turns_runs_the_tool_calls_until_the_answer(created):
    calls_tools = _calls_tools(
        _tool_call("call_1", "add", '{"a": 2, "b": 3}'),
        _tool_call("call_2", "multiply", '{"a": 2, "b": 5}'),
    )
    client = genai.Client(
        {"fake": {"content": "5 and 10.", "replies": [calls_tools]}}
    )
    messages = [{"role": "user", "content": "What are 2 + 3 and 2 * 5?"}]

    response = client.chat.completions.create(
        model="fake/m",
        messages=messages,
        tools=[add, multiply],
        max_turns=3,
        temperature=0,
    )

    tool_messages = [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "add",
            "content": "5",
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "multiply",
            "content": "10",
        },
    ]
    [(_, fake)] = created
    [first, second] = fake.calls
    assert first[2] == messages
    assert second[2] == [*messages, calls_tools, *tool_messages]
    assert first[3] == second[3]
    assert first[3] == {
        "temperature": 0,
        "tools": genai.Tools([add, multiply]).definitions(),
    }
    assert response.choices[0].message.content == "5 and 10."
    assert response.choices[0].intermediate_messages == [
        calls_tools,
        *tool_messages,
        response.choices[0].message,
    ]
    [earlier] = response.intermediate_responses
    assert earlier.choices[0].message == calls_tools
    assert messages == [
        {"role": "user", "content": "What are 2 + 3 and 2 * 5?"}
    ]


def test_create_tool_loop_runs_a_function_tool_by_its_name(created):
    sum_tool = genai.tool(add, name="sum", description="Sums two numbers.")
    calls_tools = _calls_tools(_tool_call("call_1", "sum", '{"a": 2, "b": 3}'))
    client = genai.Client({"fake": {"content": "5.", "replies": [calls_tools]}})

    response = client.chat.completions.create(
        model="fake/m", messages=[], tools=[sum_tool], max_turns=2
    )

    [(_, fake)] = created
    [first, second] = fake.calls
    assert first[3] == {"tools": [sum_tool.definition()]}
    assert sum_tool.definition()["function"]["name"] == "sum"
    assert second[2] == [
        calls_tools,
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "sum",
            "content": "5",
        },
    ]
    assert response.choices[0].message.content == "5."


@pytest.mark.parametrize("max_turns", [1, 2, 3])
def test_create_stops_the_tool_loop_after_max_turns_requests(
    created, max_turns
):
    calls_tools = _calls_tools(_tool_call("call_1", "add", '{"a": 1, "b": 1}'))
    client = genai.Client({"fake": {"replies": [calls_tools] * 5}})

    response = client.chat.completions.create(
        model="fake/m", messages=[], tools=[add], max_turns=max_turns
    )

    [(_, fake)] = created
    assert len(fake.calls) == max_turns
    assert response.choices[0].finish_reason == "tool_calls"
    assert len(response.intermediate_responses) == max_turns - 1
    assert [
        _role(message) for message in response.choices[0].intermediate_messages
    ] == ["assistant", "tool"] * (max_turns - 1) + ["assistant"]


def test_create_tool_loop_raises_for_a_call_it_cannot_run(created):
    calls_tools = _calls_tools(_tool_call("call_1", "subtract", "{}"))
    client = genai.Client({"fake": {"replies": [calls_tools]}})

    with pytest.raises(ValueError, match="Cannot run tool 'subtract'"):
        client.chat.completions.create(
            model="fake/m", messages=[], tools=[add], max_turns=2
        )

    [(_, fake)] = created
    assert len(fake.calls) == 1


def test_create_ignores_max_turns_without_tools(created):
    response = genai.Client().chat.completions.create(
        model="fake/m", messages=[], max_turns=3
    )

    [(_, fake)] = created
    assert fake.calls == [("create", "m", [], {})]
    assert response.intermediate_responses is None


def test_create_rejects_stream_with_max_turns(created):
    with pytest.raises(
        ValueError, match="stream=True cannot be combined with max_turns"
    ):
        genai.Client().chat.completions.create(
            model="fake/m", messages=[], stream=True, tools=[add], max_turns=2
        )

    assert not created


@pytest.mark.parametrize("max_turns", [0, -1])
def test_create_rejects_max_turns_below_one(created, max_turns):
    with pytest.raises(
        ValueError, match=f"max_turns must be at least 1, got {max_turns}."
    ):
        genai.Client().chat.completions.create(
            model="fake/m", messages=[], tools=[add], max_turns=max_turns
        )

    assert not created


def test_create_rejects_a_tool_it_cannot_describe(created):
    with pytest.raises(TypeError, match="needs a type annotation"):
        genai.Client().chat.completions.create(
            model="fake/m", messages=[], tools=[lambda city: city]
        )

    assert not created


@pytest.mark.asyncio
async def test_acreate_with_max_turns_awaits_the_tool_loop(created):
    calls_tools = _calls_tools(
        _tool_call("call_1", "add", '{"a": 2, "b": 3}'),
        _tool_call("call_2", "multiply", '{"a": 2, "b": 5}'),
    )
    client = genai.Client(
        {"fake": {"content": "5 and 10.", "replies": [calls_tools]}}
    )

    response = await client.chat.completions.acreate(
        model="fake/m",
        messages=[],
        tools=genai.Tools([add, multiply]),
        max_turns=2,
    )

    [(_, fake)] = created
    assert [call[0] for call in fake.calls] == ["acreate", "acreate"]
    assert [message["content"] for message in fake.calls[1][2][1:]] == [
        "5",
        "10",
    ]
    assert response.choices[0].message.content == "5 and 10."
    assert len(response.choices[0].intermediate_messages) == 4


@pytest.mark.asyncio
async def test_acreate_rejects_stream_with_max_turns(created):
    with pytest.raises(
        ValueError, match="stream=True cannot be combined with max_turns"
    ):
        await genai.Client().chat.completions.acreate(
            model="fake/m", messages=[], stream=True, tools=[add], max_turns=2
        )

    assert not created
