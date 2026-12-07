"""The client that routes chat completions to providers.

A model is named as `"<provider>:<model>"`, such as `"openai:gpt-5-mini"`:
the client creates the provider for the part before the first colon on first
use and passes it the rest as the model name.

Typical usage:

    client = genai.Client({"openai": {"api_key": openai_api_key}})
    response = client.chat.completions.create(
        model="openai:gpt-5-mini",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)
"""

import collections.abc
import threading
from typing import Any, Literal, overload

from genai import provider
from genai.framework import chat

_THINK_START_TAG = "<think>"
_THINK_END_TAG = "</think>"


class Client:
    """A chat completions client for every supported provider.

    The client is safe to share between threads: each provider is created
    once, on the first request that needs it.

    Attributes:
        provider_configs: The constructor arguments of each provider, by
            provider key.
        providers: The providers created so far, by provider key.
    """

    def __init__(
        self,
        provider_configs: (
            collections.abc.Mapping[str, collections.abc.Mapping[str, Any]]
            | None
        ) = None,
    ):
        """Initializes the client.

        Args:
            provider_configs: The constructor arguments of each provider, by
                provider key, such as `{"openai": {"api_key": key}}`. A
                provider without an entry is created without arguments, and
                then usually reads its API key from the environment.

        Raises:
            ValueError: A key of `provider_configs` is not a supported
                provider.
        """
        self.provider_configs: dict[str, dict[str, Any]] = {}
        self.providers: dict[str, provider.Provider] = {}
        self._lock = threading.Lock()
        self._chat: Chat | None = None
        self.configure(provider_configs)

    @property
    def chat(self) -> Chat:
        """The chat API."""
        if self._chat is None:
            self._chat = Chat(self)
        return self._chat

    def configure(
        self,
        provider_configs: (
            collections.abc.Mapping[str, collections.abc.Mapping[str, Any]]
            | None
        ) = None,
    ) -> None:
        """Sets the constructor arguments of providers.

        Each entry replaces the provider's previous configuration. A provider
        that was already created is created again, with the new arguments, by
        the next request that needs it.

        Args:
            provider_configs: The constructor arguments of each provider, by
                provider key.

        Raises:
            ValueError: A key of `provider_configs` is not a supported
                provider.
        """
        if not provider_configs:
            return
        for provider_key in provider_configs:
            _check_provider_key(provider_key)
        with self._lock:
            for provider_key, config in provider_configs.items():
                self.provider_configs[provider_key] = dict(config)
                self.providers.pop(provider_key, None)

    def _resolve_provider(self, model: str) -> tuple[provider.Provider, str]:
        """Returns the provider and the model name that `model` refers to.

        Creates the provider on first use. The lock makes concurrent first
        requests share one instance.

        Args:
            model: The model, as `"<provider>:<model>"`. Only the first colon
                separates the two, so the model name can contain colons.

        Raises:
            ValueError: `model` does not have the `"<provider>:<model>"`
                format, or names an unsupported provider.
        """
        provider_key, _, model_name = model.partition(":")
        if not provider_key or not model_name:
            raise ValueError(
                f"Invalid model {model!r}; expected the format"
                " '<provider>:<model>', such as 'openai:gpt-5-mini'."
            )
        _check_provider_key(provider_key)
        with self._lock:
            llm_provider = self.providers.get(provider_key)
            if llm_provider is None:
                llm_provider = provider.ProviderFactory.create_provider(
                    provider_key, self.provider_configs.get(provider_key)
                )
                self.providers[provider_key] = llm_provider
        return llm_provider, model_name


class Chat:
    """The chat API of a client.

    Attributes:
        completions: The chat completions API.
    """

    def __init__(self, client: Client):
        self.completions = Completions(client)


class Completions:
    """The chat completions API of a client."""

    def __init__(self, client: Client):
        self._client = client

    @overload
    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[False] = False,
        **kwargs: Any,
    ) -> chat.ChatCompletion: ...

    @overload
    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]: ...

    @overload
    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion | collections.abc.Iterator[chat.ChatCompletionChunk]
    ): ...

    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool = False,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion | collections.abc.Iterator[chat.ChatCompletionChunk]
    ):
        """Creates a chat completion.

        A response whose content starts with a `<think>...</think>` block,
        as some reasoning models write it, gets that block's text as its
        `reasoning_content` and the rest as its content.

        Args:
            model: The model, as `"<provider>:<model>"`.
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format.
            stream: Whether to stream the completion in chunks.
            **kwargs: Request parameters in the OpenAI format, such as
                `temperature`, `max_tokens`, and `tools`.

        Returns:
            The completion, or with `stream=True` an iterator over its chunks.

        Raises:
            ValueError: `model` is not a valid model of a supported provider.
            ImportError: The provider's SDK is not installed.
            LLMError: The provider failed to create the completion.
        """
        llm_provider, model_name = self._client._resolve_provider(model)
        if stream:
            return llm_provider.chat_completions_create_stream(
                model_name, messages, **kwargs
            )
        response = llm_provider.chat_completions_create(
            model_name, messages, **kwargs
        )
        return _extract_thinking_content(response)

    @overload
    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[False] = False,
        **kwargs: Any,
    ) -> chat.ChatCompletion: ...

    @overload
    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[True],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]: ...

    @overload
    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion
        | collections.abc.AsyncIterator[chat.ChatCompletionChunk]
    ): ...

    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool = False,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion
        | collections.abc.AsyncIterator[chat.ChatCompletionChunk]
    ):
        """Creates a chat completion without blocking the event loop.

        Takes the same arguments, and raises the same errors, as `create`.

        Returns:
            The completion, or with `stream=True` an async iterator over its
            chunks.
        """
        llm_provider, model_name = self._client._resolve_provider(model)
        if stream:
            return llm_provider.achat_completions_create_stream(
                model_name, messages, **kwargs
            )
        response = await llm_provider.achat_completions_create(
            model_name, messages, **kwargs
        )
        return _extract_thinking_content(response)


def _check_provider_key(provider_key: str) -> None:
    """Raises ValueError unless `provider_key` is a supported provider."""
    supported_providers = provider.ProviderFactory.get_supported_providers()
    if provider_key not in supported_providers:
        raise ValueError(
            f"Unsupported provider {provider_key!r}; the supported providers"
            f" are: {', '.join(supported_providers)}."
        )


def _extract_thinking_content(
    response: chat.ChatCompletion,
) -> chat.ChatCompletion:
    """Moves a leading `<think>` block into each message's reasoning.

    Some reasoning models write their reasoning into the content as
    `<think>...</think>` before the answer. The block's text becomes the
    message's `reasoning_content`, after any reasoning the provider returned
    separately, and the answer after the block becomes its content.

    Args:
        response: The completion, which is modified in place.

    Returns:
        The same completion.
    """
    for choice in response.choices:
        message = choice.message
        content = (message.content or "").lstrip()
        end = content.find(_THINK_END_TAG)
        if not content.startswith(_THINK_START_TAG) or end == -1:
            continue
        reasoning = content[len(_THINK_START_TAG) : end].strip()
        if message.reasoning_content:
            reasoning = f"{message.reasoning_content}\n\n{reasoning}"
        message.reasoning_content = reasoning
        message.content = content[end + len(_THINK_END_TAG) :].strip()
    return response
