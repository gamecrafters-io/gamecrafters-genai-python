import concurrent.futures
import threading
import time

import pytest

import genai
from genai import provider
from genai.framework import chat


def _completion(model, content, reasoning_content=None):
    message = chat.Message(
        role="assistant", content=content, reasoning_content=reasoning_content
    )
    return chat.ChatCompletion(
        id="fake",
        created=0,
        model=model,
        choices=[chat.Choice(index=0, message=message, finish_reason="stop")],
    )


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
    """Records its calls and answers with the content it was configured with."""

    def __init__(self, content="Hello!", reasoning_content=None):
        self.content = content
        self.reasoning_content = reasoning_content
        self.calls = []

    def chat_completions_create(self, model, messages, **kwargs):
        self.calls.append(("create", model, messages, kwargs))
        return _completion(model, self.content, self.reasoning_content)

    async def achat_completions_create(self, model, messages, **kwargs):
        self.calls.append(("acreate", model, messages, kwargs))
        return _completion(model, self.content, self.reasoning_content)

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
        model="fake:fake-model", messages=messages, temperature=0.2
    )

    assert response.choices[0].message.content == "Hello!"
    [(provider_key, fake)] = created
    assert provider_key == "fake"
    assert fake.calls == [
        ("create", "fake-model", messages, {"temperature": 0.2})
    ]


def test_create_splits_the_model_at_the_first_colon(created):
    genai.Client().chat.completions.create(
        model="fake:org/model:v1", messages=[]
    )

    [(_, fake)] = created
    assert fake.calls[0][1] == "org/model:v1"


@pytest.mark.parametrize("model", ["fake-model", ":fake-model", "fake:"])
def test_create_rejects_a_model_without_provider_and_name(created, model):
    with pytest.raises(
        ValueError, match="expected the format '<provider>:<model>'"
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
        genai.Client().chat.completions.create(model="nope:m", messages=[])

    assert not created


def test_client_creates_each_provider_once_with_its_config(created):
    client = genai.Client({"fake": {"content": "Configured."}})

    first = client.chat.completions.create(model="fake:a", messages=[])
    client.chat.completions.create(model="fake:b", messages=[])
    client.chat.completions.create(model="other:c", messages=[])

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
        client.chat.completions.create(model="fake:m", messages=[])
        return client.providers["fake"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        used = list(executor.map(request, range(8)))

    [(_, fake)] = created
    assert all(llm_provider is fake for llm_provider in used)
    assert len(fake.calls) == 8


def test_configure_recreates_the_provider_with_the_new_config(created):
    client = genai.Client({"fake": {"content": "Old."}})
    client.chat.completions.create(model="fake:m", messages=[])

    client.configure({"fake": {"content": "New."}})
    response = client.chat.completions.create(model="fake:m", messages=[])

    assert response.choices[0].message.content == "New."
    assert len(created) == 2


@pytest.mark.usefixtures("created")
def test_client_copies_the_provider_configs():
    provider_configs = {"fake": {"content": "Original."}}
    client = genai.Client(provider_configs)

    provider_configs["fake"]["content"] = "Changed."
    response = client.chat.completions.create(model="fake:m", messages=[])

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

    response = client.chat.completions.create(model="fake:m", messages=[])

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

    response = client.chat.completions.create(model="fake:m", messages=[])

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

    response = client.chat.completions.create(model="fake:m", messages=[])

    message = response.choices[0].message
    assert message.content == content
    assert message.reasoning_content is None


def test_create_with_stream_returns_the_provider_stream(created):
    stream = genai.Client().chat.completions.create(
        model="fake:m", messages=[], stream=True, max_tokens=3
    )

    chunks = list(stream)

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["Hello!"]
    [(_, fake)] = created
    assert fake.calls == [("stream", "m", [], {"max_tokens": 3})]


@pytest.mark.asyncio
async def test_acreate_awaits_the_provider(created):
    client = genai.Client({"fake": {"content": "<think>Hm.</think>Hi!"}})

    response = await client.chat.completions.acreate(
        model="fake:m", messages=[], top_p=0.9
    )

    assert response.choices[0].message.content == "Hi!"
    assert response.choices[0].message.reasoning_content == "Hm."
    [(_, fake)] = created
    assert fake.calls == [("acreate", "m", [], {"top_p": 0.9})]


@pytest.mark.asyncio
async def test_acreate_with_stream_returns_the_provider_async_stream(created):
    stream = await genai.Client().chat.completions.acreate(
        model="fake:m", messages=[], stream=True
    )

    contents = [chunk.choices[0].delta.content async for chunk in stream]

    assert contents == ["Hello!"]
    [(_, fake)] = created
    assert fake.calls == [("astream", "m", [], {})]
