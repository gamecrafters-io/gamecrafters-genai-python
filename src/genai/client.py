"""The client that routes chat completions to providers.

A model is named as `"<provider>/<model>"`, such as `"openai/gpt-5-mini"`:
the client creates the provider for the part before the first slash on first
use and passes it the rest as the model name.

Typical usage:

    client = genai.Client({"openai": {"api_key": openai_api_key}})
    response = client.chat.completions.create(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)

Given Python functions as `tools` and a `max_turns`, a request runs the tool
calls that the model makes until it answers:

    response = client.chat.completions.create(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "Is it warm in Paris?"}],
        tools=[get_weather],
        max_turns=3,
    )
"""

import collections.abc
import dataclasses
import threading
from typing import Any, Literal, TypeAlias, overload

from genai import provider
from genai.framework import chat
from genai.utilities import structured_output
from genai.utilities import tooling

_THINK_START_TAG = "<think>"
_THINK_END_TAG = "</think>"

# The tools that a request takes: a `Tools`, or the tools to make one of.
_ToolsArgument: TypeAlias = (
    tooling.Tools | collections.abc.Iterable[tooling.Tool]
)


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
                provider key, such as `{"openai": {"api_key": key}}`. Every
                built-in provider takes a `base_url`, the server to send its
                requests to in place of the provider's API, and an `api_key`.
                Without them, a built-in provider reads its base URL and API
                key from the environment. A provider without an entry is
                created without arguments.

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
            model: The model, as `"<provider>/<model>"`. Only the first slash
                separates the two, so the model name can contain slashes.

        Raises:
            ValueError: `model` does not have the `"<provider>/<model>"`
                format, or names an unsupported provider.
        """
        provider_key, _, model_name = model.partition("/")
        if not provider_key or not model_name:
            raise ValueError(
                f"Invalid model {model!r}; expected the format"
                " '<provider>/<model>', such as 'openai/gpt-5-mini'."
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
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> chat.ChatCompletion: ...

    @overload
    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[True],
        tools: _ToolsArgument | None = None,
        max_turns: None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]: ...

    @overload
    def create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool,
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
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
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion | collections.abc.Iterator[chat.ChatCompletionChunk]
    ):
        """Creates a chat completion.

        With both `tools` and `max_turns`, runs the automatic tool loop: while
        the model calls tools, it runs the calls with `Tools.execute_tool` and
        sends the results back, making at most `max_turns` requests. The
        final response keeps the earlier responses in its
        `intermediate_responses`, and its first choice keeps the messages
        that the loop added to the conversation, ending with the final
        message, in its `intermediate_messages`. When the model still calls
        tools in the last allowed response, that response comes back with
        its calls not run.

        A response whose content starts with a `<think>...</think>` block,
        as some reasoning models write it, gets that block's text as its
        `reasoning_content` and the rest as its content.

        Args:
            model: The model, as `"<provider>/<model>"`.
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format. It is not modified.
            stream: Whether to stream the completion in chunks.
            tools: The tools that the model can call: a `Tools`, or Python
                functions and tool definitions to make one of. Without
                `max_turns`, only their definitions go to the model, and the
                caller runs the calls.
            max_turns: The most requests that the automatic tool loop makes;
                ignored without `tools`.
            response_format: The format of the answer: a pydantic model
                class, for a JSON object that matches the model's JSON
                schema, or a response format in the OpenAI format, such as
                `{"type": "json_object"}`. The message's content is then the
                answer as JSON text.
            **kwargs: Request parameters in the OpenAI format, such as
                `temperature`, `max_tokens`, and `tool_choice`.

        Returns:
            The completion, or with `stream=True` an iterator over its chunks.

        Raises:
            ValueError: `model` is not a valid model of a supported provider,
                `max_turns` is less than 1 or comes with `stream=True`, the
                provider cannot take `response_format`, or the tool loop got
                a tool call that it cannot run. An exception that a tool
                raises propagates too.
            TypeError: A tool cannot be described to the model, or
                `response_format` is neither a pydantic model class nor a
                mapping.
            ImportError: The provider's SDK is not installed.
            GenAIError: The provider failed to create the completion.
        """
        _check_max_turns(max_turns, stream)
        if tools is not None:
            tools = _as_tools(tools)
            kwargs["tools"] = tools.definitions()
        if response_format is not None:
            kwargs["response_format"] = structured_output.to_response_format(
                response_format
            )
        llm_provider, model_name = self._client._resolve_provider(model)
        if stream:
            return llm_provider.chat_completions_create_stream(
                model_name, messages, **kwargs
            )
        if tools is not None and max_turns is not None:
            return self._tool_runner(
                llm_provider, model_name, messages, tools, max_turns, kwargs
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
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> chat.ChatCompletion: ...

    @overload
    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: Literal[True],
        tools: _ToolsArgument | None = None,
        max_turns: None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]: ...

    @overload
    async def acreate(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        *,
        stream: bool,
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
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
        tools: _ToolsArgument | None = None,
        max_turns: int | None = None,
        response_format: structured_output.ResponseFormat | None = None,
        **kwargs: Any,
    ) -> (
        chat.ChatCompletion
        | collections.abc.AsyncIterator[chat.ChatCompletionChunk]
    ):
        """Creates a chat completion without blocking the event loop.

        Takes the same arguments, and raises the same errors, as `create`.
        The automatic tool loop runs the calls with `Tools.aexecute_tool`.

        Returns:
            The completion, or with `stream=True` an async iterator over its
            chunks.
        """
        _check_max_turns(max_turns, stream)
        if tools is not None:
            tools = _as_tools(tools)
            kwargs["tools"] = tools.definitions()
        if response_format is not None:
            kwargs["response_format"] = structured_output.to_response_format(
                response_format
            )
        llm_provider, model_name = self._client._resolve_provider(model)
        if stream:
            return llm_provider.achat_completions_create_stream(
                model_name, messages, **kwargs
            )
        if tools is not None and max_turns is not None:
            return await self._atool_runner(
                llm_provider, model_name, messages, tools, max_turns, kwargs
            )
        response = await llm_provider.achat_completions_create(
            model_name, messages, **kwargs
        )
        return _extract_thinking_content(response)

    def _tool_runner(
        self,
        llm_provider: provider.Provider,
        model_name: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        tools: tooling.Tools,
        max_turns: int,
        parameters: dict[str, Any],
    ) -> chat.ChatCompletion:
        """Runs the automatic tool loop that `create` describes.

        Args:
            llm_provider: The provider to send the requests to.
            model_name: The model name, without the provider.
            messages: The conversation before the loop.
            tools: The tools whose calls to run.
            max_turns: The most requests to make.
            parameters: The other request parameters, including the tool
                definitions.

        Returns:
            The final response.
        """
        loop = _ToolLoop(list(messages), max_turns)
        while True:
            response = llm_provider.chat_completions_create(
                model_name, loop.messages, **parameters
            )
            tool_calls = loop.add_response(response)
            if not tool_calls:
                return loop.final_response()
            loop.add_tool_messages(tools.execute_tool(tool_calls))

    async def _atool_runner(
        self,
        llm_provider: provider.Provider,
        model_name: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        tools: tooling.Tools,
        max_turns: int,
        parameters: dict[str, Any],
    ) -> chat.ChatCompletion:
        """Runs the automatic tool loop of `acreate`; see `_tool_runner`."""
        loop = _ToolLoop(list(messages), max_turns)
        while True:
            response = await llm_provider.achat_completions_create(
                model_name, loop.messages, **parameters
            )
            tool_calls = loop.add_response(response)
            if not tool_calls:
                return loop.final_response()
            loop.add_tool_messages(await tools.aexecute_tool(tool_calls))


@dataclasses.dataclass
class _ToolLoop:
    """The state of an automatic tool loop.

    Attributes:
        messages: The conversation to send with the next request.
        max_turns: The most requests that the loop makes.
        responses: The responses so far, oldest first.
        added_messages: The messages that the loop added to the conversation,
            and the last response's message.
    """

    messages: list[chat.Message | dict[str, Any]]
    max_turns: int
    responses: list[chat.ChatCompletion] = dataclasses.field(
        default_factory=list
    )
    added_messages: list[chat.Message | dict[str, Any]] = dataclasses.field(
        default_factory=list
    )

    def add_response(
        self, response: chat.ChatCompletion
    ) -> list[chat.ChatCompletionMessageToolCall]:
        """Records a response and returns the tool calls to run next.

        Returns:
            The tool calls of the response's first choice, or an empty list
            when the loop ends because the model called no tool or because
            this was the last request the loop may make.
        """
        self.responses.append(_extract_thinking_content(response))
        if not response.choices:
            return []
        message = response.choices[0].message
        self.added_messages.append(message)
        if not message.tool_calls or len(self.responses) >= self.max_turns:
            return []
        # Each request gets a list of its own; later turns do not change it.
        self.messages = [*self.messages, message]
        return message.tool_calls

    def add_tool_messages(self, tool_messages: list[dict[str, Any]]) -> None:
        """Adds the results of the tool calls to the conversation."""
        self.added_messages.extend(tool_messages)
        self.messages = [*self.messages, *tool_messages]

    def final_response(self) -> chat.ChatCompletion:
        """Returns the last response with the loop's intermediate results."""
        *earlier_responses, response = self.responses
        response.intermediate_responses = earlier_responses
        if response.choices:
            response.choices[0].intermediate_messages = self.added_messages
        return response


def _check_max_turns(max_turns: int | None, stream: bool) -> None:
    """Raises ValueError unless `max_turns` is None or can run a tool loop."""
    if max_turns is None:
        return
    if stream:
        raise ValueError(
            "stream=True cannot be combined with max_turns: run the tool loop"
            " without streaming, or stream and run the tool calls yourself."
        )
    if max_turns < 1:
        raise ValueError(f"max_turns must be at least 1, got {max_turns}.")


def _as_tools(tools: _ToolsArgument) -> tooling.Tools:
    """Returns `tools` as a `Tools`, making one of them if needed."""
    if isinstance(tools, tooling.Tools):
        return tools
    return tooling.Tools(tools)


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
