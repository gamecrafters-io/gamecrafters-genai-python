import asyncio
import collections.abc
import sys
import textwrap
import threading
import time

import pytest

from genai import errors
from genai import provider
from genai.framework import chat

_FAKE_PACKAGE = "fake_genai_providers"

_FAKE_ADAPTERS = {
    "__init__.py": "",
    "_shared.py": "SHARED = True\n",
    "notes.txt": "Not a module.\n",
    "echo.py": """
        from genai import provider
        from genai.framework import chat


        class EchoProvider(provider.Provider):

            def __init__(self, greeting="Echo"):
                self.greeting = greeting

            def chat_completions_create(self, model, messages, **kwargs):
                message = chat.Message(role="assistant", content=self.greeting)
                return chat.ChatCompletion(
                    id="echo",
                    created=0,
                    model=model,
                    choices=[chat.Choice(index=0, message=message)],
                )
        """,
    "derived.py": """
        import abc

        from fake_genai_providers.echo import EchoProvider
        from genai import provider


        class AbstractProvider(provider.Provider):

            @abc.abstractmethod
            def rename(self): ...


        class DerivedProvider(EchoProvider):
            pass
        """,
    "missing_sdk.py": "import fake_sdk_that_is_not_installed\n",
    "no_provider.py": "VALUE = 1\n",
    "two_providers.py": """
        from fake_genai_providers import echo


        class FirstProvider(echo.EchoProvider):
            pass


        class SecondProvider(echo.EchoProvider):
            pass
        """,
}


@pytest.fixture(name="fake_adapters")
def fixture_fake_adapters(tmp_path, monkeypatch):
    package = tmp_path / _FAKE_PACKAGE
    package.mkdir()
    for file_name, source in _FAKE_ADAPTERS.items():
        (package / file_name).write_text(
            textwrap.dedent(source).lstrip(), encoding="utf-8"
        )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(provider.ProviderFactory, "_PACKAGE", _FAKE_PACKAGE)
    provider.ProviderFactory.get_supported_providers.cache_clear()
    yield package
    provider.ProviderFactory.get_supported_providers.cache_clear()
    for module_name in list(sys.modules):
        if module_name.partition(".")[0] == _FAKE_PACKAGE:
            del sys.modules[module_name]


def _chunk(content: str) -> chat.ChatCompletionChunk:
    return chat.ChatCompletionChunk(
        id="chunk",
        created=0,
        model="test-model",
        choices=[
            chat.StreamChoice(index=0, delta=chat.ChoiceDelta(content=content))
        ],
    )


class _SyncOnlyProvider(provider.Provider):

    def chat_completions_create(self, model, messages, **kwargs):
        del messages, kwargs  # Unused.
        return chat.ChatCompletion(
            id="sync",
            created=0,
            model=model,
            choices=[
                chat.Choice(
                    index=0, message=chat.Message(role="assistant", content="")
                )
            ],
        )


class _RecordingProvider(provider.Provider):
    """Records the threads and arguments of its synchronous methods."""

    def __init__(
        self,
        contents: collections.abc.Iterable[str] = ("Hel", "lo"),
        error: Exception | None = None,
    ):
        self.contents = contents
        self.error = error
        self.threads = []
        self.kwargs = None
        self.closed = threading.Event()

    def chat_completions_create(self, model, messages, **kwargs):
        self.threads.append(threading.get_ident())
        self.kwargs = kwargs
        message = chat.Message(role="assistant", content=f"{len(messages)}")
        return chat.ChatCompletion(
            id="recorded",
            created=0,
            model=model,
            choices=[chat.Choice(index=0, message=message)],
        )

    def chat_completions_create_stream(self, model, messages, **kwargs):
        self.kwargs = kwargs
        try:
            for content in self.contents:
                self.threads.append(threading.get_ident())
                yield _chunk(content)
                time.sleep(0.001)
            if self.error is not None:
                raise self.error
        finally:
            self.closed.set()


async def _collect(
    stream: collections.abc.AsyncIterator[chat.ChatCompletionChunk],
) -> list[str | None]:
    return [chunk.choices[0].delta.content async for chunk in stream]


@pytest.mark.usefixtures("fake_adapters")
def test_get_supported_providers_lists_public_adapter_modules():
    assert provider.ProviderFactory.get_supported_providers() == (
        "derived",
        "echo",
        "missing_sdk",
        "no_provider",
        "two_providers",
    )


def test_get_supported_providers_scans_the_package_once(fake_adapters):
    first = provider.ProviderFactory.get_supported_providers()
    (fake_adapters / "late.py").write_text("", encoding="utf-8")

    assert provider.ProviderFactory.get_supported_providers() is first


@pytest.mark.usefixtures("fake_adapters")
def test_get_supported_providers_does_not_import_adapters():
    provider.ProviderFactory.get_supported_providers()

    assert f"{_FAKE_PACKAGE}.echo" not in sys.modules


def test_get_supported_providers_scans_the_genai_providers_package():
    provider.ProviderFactory.get_supported_providers.cache_clear()

    assert provider.ProviderFactory.get_supported_providers() == (
        "anthropic",
        "deepseek",
        "google",
        "openai",
    )


@pytest.mark.parametrize(
    ("provider_key", "class_name"),
    [
        ("anthropic", "AnthropicProvider"),
        ("deepseek", "DeepSeekProvider"),
        ("google", "GoogleProvider"),
        ("openai", "OpenAIProvider"),
    ],
)
def test_create_provider_loads_the_built_in_adapters(provider_key, class_name):
    llm_provider = provider.ProviderFactory.create_provider(
        provider_key, {"api_key": "test-key"}
    )

    assert type(llm_provider).__name__ == class_name
    assert type(llm_provider).__module__ == f"genai.providers.{provider_key}"


@pytest.mark.usefixtures("fake_adapters")
def test_create_provider_passes_config_to_the_adapter_class():
    echo = provider.ProviderFactory.create_provider("echo", {"greeting": "Hi"})

    assert type(echo).__name__ == "EchoProvider"
    response = echo.chat_completions_create("test-model", [])
    assert response.choices[0].message.content == "Hi"


@pytest.mark.usefixtures("fake_adapters")
def test_create_provider_picks_the_class_the_adapter_defines():
    derived = provider.ProviderFactory.create_provider("derived")

    assert type(derived).__name__ == "DerivedProvider"


@pytest.mark.usefixtures("fake_adapters")
def test_create_provider_rejects_unknown_key():
    with pytest.raises(
        ValueError, match=r"Unsupported provider 'unknown'.*: derived, echo"
    ):
        provider.ProviderFactory.create_provider("unknown")


@pytest.mark.usefixtures("fake_adapters")
def test_create_provider_explains_how_to_install_missing_sdk():
    with pytest.raises(ImportError) as excinfo:
        provider.ProviderFactory.create_provider("missing_sdk")

    message = str(excinfo.value)
    assert "requires 'fake_sdk_that_is_not_installed'" in message
    assert '"gamecrafters-genai[missing_sdk]"' in message
    assert excinfo.value.name == "fake_sdk_that_is_not_installed"
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


@pytest.mark.parametrize(
    "provider_key, count", [("no_provider", 0), ("two_providers", 2)]
)
@pytest.mark.usefixtures("fake_adapters")
def test_create_provider_requires_exactly_one_provider_class(
    provider_key, count
):
    with pytest.raises(ImportError, match=f"but defines {count}"):
        provider.ProviderFactory.create_provider(provider_key)


def test_provider_requires_chat_completions_create():
    class IncompleteProvider(provider.Provider):
        pass

    with pytest.raises(TypeError):
        IncompleteProvider()  # pylint: disable=abstract-class-instantiated


@pytest.mark.asyncio
async def test_achat_completions_create_runs_in_a_worker_thread():
    recording = _RecordingProvider()

    response = await recording.achat_completions_create(
        "test-model", [{"role": "user", "content": "Hi"}], temperature=0.5
    )

    assert response.choices[0].message.content == "1"
    assert recording.kwargs == {"temperature": 0.5}
    assert recording.threads != [threading.get_ident()]


def test_chat_completions_create_stream_is_unsupported_by_default():
    with pytest.raises(
        errors.GenAIError, match="_SyncOnlyProvider does not support streaming"
    ):
        _SyncOnlyProvider().chat_completions_create_stream("test-model", [])


@pytest.mark.asyncio
async def test_achat_completions_create_stream_forwards_sync_chunks():
    recording = _RecordingProvider()

    contents = await _collect(
        recording.achat_completions_create_stream(
            "test-model", [], max_tokens=5
        )
    )

    assert contents == ["Hel", "lo"]
    assert recording.kwargs == {"max_tokens": 5}
    assert threading.get_ident() not in recording.threads
    assert recording.closed.is_set()


@pytest.mark.asyncio
async def test_achat_completions_create_stream_reraises_stream_errors():
    recording = _RecordingProvider(error=errors.GenAIError("Stream broke."))
    stream = recording.achat_completions_create_stream("test-model", [])

    first = await anext(stream)
    second = await anext(stream)
    with pytest.raises(errors.GenAIError, match="Stream broke."):
        await anext(stream)

    assert first.choices[0].delta.content == "Hel"
    assert second.choices[0].delta.content == "lo"


@pytest.mark.asyncio
async def test_achat_completions_create_stream_is_unsupported_by_default():
    stream = _SyncOnlyProvider().achat_completions_create_stream(
        "test-model", []
    )

    with pytest.raises(errors.GenAIError, match="does not support streaming"):
        await _collect(stream)


@pytest.mark.asyncio
async def test_achat_completions_create_stream_closes_abandoned_streams():
    endless = _RecordingProvider(contents=iter(lambda: "tick", None))
    stream = endless.achat_completions_create_stream("test-model", [])

    first = await anext(stream)
    await stream.aclose()

    assert first.choices[0].delta.content == "tick"
    assert await asyncio.to_thread(endless.closed.wait, 5)
