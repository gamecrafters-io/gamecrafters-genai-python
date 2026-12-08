"""The provider contract and the factory that loads provider adapters.

A provider adapter is a module `genai/providers/<provider_key>.py` that defines
one concrete `Provider` subclass. `ProviderFactory` discovers the adapters from
the files of that package and imports one only when it creates its provider,
so the SDK behind an adapter is imported only once that provider is used.

Typical usage:

    provider = ProviderFactory.create_provider("openai", {"api_key": key})
    response = provider.chat_completions_create(
        "gpt-5-mini", [{"role": "user", "content": "Hello!"}]
    )
"""

import abc
import asyncio
import collections.abc
import enum
import functools
import importlib
import importlib.resources
import inspect
import threading
import types
from typing import Any

from genai.framework import chat


class LLMError(Exception):
    """An error raised by a provider or its SDK."""


class _StreamEvent(enum.Enum):
    """What a stream worker thread hands to the event loop."""

    CHUNK = enum.auto()
    ERROR = enum.auto()
    END = enum.auto()


class Provider(abc.ABC):
    """A chat completions adapter for one LLM provider.

    Subclasses implement `chat_completions_create`. They override the other
    methods when their SDK supports native async calls or streaming; the
    defaults make every provider awaitable and report missing streaming
    support explicitly.
    """

    @abc.abstractmethod
    def chat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """Creates a chat completion.

        Args:
            model: The provider's name for the model, without the provider
                prefix.
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format. Providers do not modify it.
            **kwargs: Request parameters in the OpenAI format, such as
                `temperature`, `max_tokens`, and `tools`.

        Returns:
            The completion, in the canonical format.

        Raises:
            LLMError: The provider failed to create the completion.
        """

    async def achat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """Creates a chat completion without blocking the event loop.

        The default runs `chat_completions_create` in a worker thread, so a
        provider without an async SDK is awaitable too. Takes the same
        arguments and raises the same errors as `chat_completions_create`.

        Returns:
            The completion, in the canonical format.
        """
        return await asyncio.to_thread(
            self.chat_completions_create, model, messages, **kwargs
        )

    def chat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]:
        """Streams a chat completion.

        Takes the same arguments as `chat_completions_create`. The default
        raises, since streaming needs provider support.

        Returns:
            An iterator over the chunks of the completion, in order.

        Raises:
            LLMError: The provider does not support streaming, or failed to
                stream the completion.
        """
        del model, messages, kwargs  # Unused by the default.
        raise LLMError(
            f"{type(self).__name__} does not support streaming chat"
            " completions."
        )

    async def achat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]:
        """Streams a chat completion without blocking the event loop.

        The default iterates `chat_completions_create_stream` in a worker
        thread and hands each chunk to the event loop through an
        `asyncio.Queue`, so a provider with a synchronous stream is
        async-iterable too. Once the consumer stops early, the worker stops
        reading and closes the synchronous stream. Takes the same arguments
        and raises the same errors as `chat_completions_create_stream`.

        Yields:
            The chunks of the completion, in order.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[_StreamEvent, Any]] = asyncio.Queue()
        stopped = threading.Event()

        def forward(event: _StreamEvent, payload: Any) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (event, payload))
            except RuntimeError:  # The event loop closed: nobody is reading.
                stopped.set()

        def produce() -> None:
            try:
                stream = self.chat_completions_create_stream(
                    model, messages, **kwargs
                )
                try:
                    for chunk in stream:
                        if stopped.is_set():
                            break
                        forward(_StreamEvent.CHUNK, chunk)
                finally:
                    if isinstance(stream, types.GeneratorType):
                        stream.close()
            except Exception as e:  # pylint: disable=broad-exception-caught
                # Not swallowed: the consumer re-raises it.
                forward(_StreamEvent.ERROR, e)
            finally:
                forward(_StreamEvent.END, None)

        loop.run_in_executor(None, produce)
        try:
            while True:
                event, payload = await queue.get()
                if event is _StreamEvent.CHUNK:
                    yield payload
                elif event is _StreamEvent.ERROR:
                    raise payload
                else:
                    return
        finally:
            stopped.set()


class ProviderFactory:
    """Discovers provider adapters and creates providers from them.

    The adapters are the modules of the `genai.providers` package whose names
    do not start with an underscore, and each module's name is its provider
    key: `genai/providers/openai.py` is the adapter for "openai".
    """

    _PACKAGE = "genai.providers"

    @classmethod
    @functools.cache
    def get_supported_providers(cls) -> tuple[str, ...]:
        """Returns the keys of the provider adapters, sorted.

        The package is scanned once per process and no adapter is imported.
        """
        return tuple(
            sorted(
                entry.name.removesuffix(".py")
                for entry in importlib.resources.files(cls._PACKAGE).iterdir()
                if entry.is_file()
                and entry.name.endswith(".py")
                and not entry.name.startswith("_")
            )
        )

    @classmethod
    def create_provider(
        cls,
        provider_key: str,
        config: collections.abc.Mapping[str, Any] | None = None,
    ) -> Provider:
        """Creates a provider, importing its adapter on first use.

        Args:
            provider_key: The key of the provider, such as "openai".
            config: The keyword arguments for the provider's constructor, such
                as `base_url` and `api_key`.

        Returns:
            A new instance of the provider class that the adapter defines.

        Raises:
            ValueError: No adapter has the key `provider_key`.
            ImportError: The SDK that the adapter needs is not installed, or
                the adapter does not define exactly one concrete `Provider`
                subclass.
        """
        supported_providers = cls.get_supported_providers()
        if provider_key not in supported_providers:
            raise ValueError(
                f"Unsupported provider {provider_key!r}; the supported"
                f" providers are: {', '.join(supported_providers)}."
            )

        module_name = f"{cls._PACKAGE}.{provider_key}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name == module_name:
                raise
            raise ImportError(
                f"The {provider_key!r} provider requires {e.name!r}, which"
                " is not installed. Install the provider's extra with `uv add"
                f' "gamecrafters-genai[{provider_key}]"` or `pip install'
                f' "gamecrafters-genai[{provider_key}]"`.',
                name=e.name,
            ) from e

        provider_class = _find_provider_class(module)
        return provider_class(**(config or {}))


def _find_provider_class(module: types.ModuleType) -> type[Provider]:
    """Returns the concrete `Provider` subclass that `module` defines.

    Args:
        module: An imported provider adapter.

    Raises:
        ImportError: The module defines no concrete `Provider` subclass, or
            more than one.
    """
    provider_classes = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, Provider)
        and value is not Provider
        and value.__module__ == module.__name__
        and not inspect.isabstract(value)
    ]
    if len(provider_classes) != 1:
        raise ImportError(
            f"Provider adapter {module.__name__!r} must define exactly one"
            f" concrete Provider subclass, but defines"
            f" {len(provider_classes)}.",
            name=module.__name__,
        )
    return provider_classes[0]
