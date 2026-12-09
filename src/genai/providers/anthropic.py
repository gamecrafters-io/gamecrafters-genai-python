"""The Anthropic provider, on the official `anthropic` SDK.

`AnthropicMessageConverter` converts the OpenAI-format conversation into the
Messages API format, and the API's responses and stream events back:

- System and developer messages, wherever they are, become the `system`
  prompt. The caller's message list is not modified.
- Tool calls become `tool_use` blocks and tool messages `tool_result` blocks.
  Consecutive messages of one role merge, so the results of parallel tool
  calls share one user message.
- `image_url` parts become image blocks, from base64 data URLs or http(s)
  URLs.
- Every `tool_use` block of a response becomes a tool call, and `thinking`
  blocks become the message's `reasoning_content`.
- A `json_schema` `response_format` becomes the format of `output_config`,
  with its schema in the subset of JSON Schema that Anthropic takes, as the
  SDK's `transform_schema` converts it. Anthropic has no JSON output without
  a schema, so a `json_object` format raises.

Typical usage:

    client = genai.Client({"anthropic": {"api_key": anthropic_api_key}})
    response = client.chat.completions.create(
        model="anthropic/claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Without a `base_url` or an `api_key`, the SDK reads them from the
`ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` environment variables. The API
requires `max_tokens`, so requests without it get a default of 4096.
Parameters that the SDK's `messages.create` does not define go in
`extra_body`.
"""

import collections.abc
import dataclasses
import json
import time
from typing import Any

import anthropic

from genai import errors
from genai import provider
from genai.framework import chat
from genai.framework import converter

_DEFAULT_MAX_TOKENS = 4096
_SYSTEM_ROLES = frozenset({"system", "developer"})
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
_TOOL_CHOICES = {"auto": "auto", "required": "any", "none": "none"}


@dataclasses.dataclass
class StreamState:
    """What one Anthropic stream has reported so far.

    Attributes:
        id: The message ID, from the `message_start` event.
        model: The model, from the `message_start` event.
        created: When the message started, in Unix seconds.
        start_usage: The token usage of the `message_start` event, which
            holds the prompt token counts.
        tool_call_indexes: The tool call index of each `tool_use` block, by
            content block index: Anthropic counts every content block, the
            OpenAI format only the tool calls.
    """

    id: str = ""
    model: str = ""
    created: int = 0
    start_usage: Any = None
    tool_call_indexes: dict[int, int] = dataclasses.field(default_factory=dict)


class AnthropicMessageConverter:
    """Converts between canonical messages and the Anthropic Messages API."""

    def convert_request(
        self,
        messages: collections.abc.Iterable[
            chat.Message | collections.abc.Mapping[str, Any]
        ],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Converts messages into the system prompt and messages of a request.

        Args:
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format. It is not modified.

        Returns:
            The system prompt, made of the texts of the system and developer
            messages, or None without them; and the other messages in the
            Messages API format.

        Raises:
            ValueError: A message has content or tool call arguments that the
                Messages API cannot take.
        """
        system_texts = []
        converted: list[dict[str, Any]] = []
        for message in messages:
            message_dict = converter.message_to_dict(message)
            role = message_dict.get("role")
            if role in _SYSTEM_ROLES:
                text = converter.content_text(message_dict.get("content"))
                if text:
                    system_texts.append(text)
                continue
            if role == "assistant":
                entry = {
                    "role": "assistant",
                    "content": _assistant_blocks(message_dict),
                }
            elif role == "tool":
                entry = {
                    "role": "user",
                    "content": [_tool_result_block(message_dict)],
                }
            else:
                entry = {
                    "role": "user",
                    "content": _user_content(message_dict.get("content")),
                }
            if not entry["content"]:
                continue
            if converted and converted[-1]["role"] == entry["role"]:
                blocks = _as_blocks(converted[-1]["content"])
                blocks.extend(_as_blocks(entry["content"]))
                converted[-1]["content"] = blocks
            else:
                converted.append(entry)
        return "\n\n".join(system_texts) or None, converted

    def convert_parameters(
        self, parameters: collections.abc.Mapping[str, Any]
    ) -> dict[str, Any]:
        """Converts OpenAI request parameters into Messages API parameters.

        `max_completion_tokens` becomes `max_tokens`, which defaults to 4096;
        `stop` becomes `stop_sequences`; function tools, `tool_choice`, and
        `parallel_tool_calls` take the Anthropic format; and a `json_schema`
        `response_format` becomes the format of `output_config`, unless
        `output_config` has one. Other parameters pass through, so
        Anthropic's own parameters, such as `thinking`, work too.

        Args:
            parameters: The request parameters in the OpenAI format.

        Returns:
            New request parameters for `messages.create`.

        Raises:
            ValueError: `tool_choice` or `response_format` has an unsupported
                value.
        """
        request = dict(parameters)
        max_completion_tokens = request.pop("max_completion_tokens", None)
        if request.get("max_tokens") is None:
            request["max_tokens"] = max_completion_tokens or _DEFAULT_MAX_TOKENS
        stop = request.pop("stop", None)
        if stop is not None:
            request["stop_sequences"] = (
                [stop] if isinstance(stop, str) else list(stop)
            )
        if request.get("tools"):
            request["tools"] = [_tool(tool) for tool in request["tools"]]
        tool_choice = request.pop("tool_choice", None)
        parallel_tool_calls = request.pop("parallel_tool_calls", None)
        if tool_choice is not None or parallel_tool_calls is False:
            choice = _tool_choice(
                "auto" if tool_choice is None else tool_choice
            )
            if parallel_tool_calls is False and choice["type"] != "none":
                choice["disable_parallel_tool_use"] = True
            request["tool_choice"] = choice
        response_format = request.pop("response_format", None)
        if response_format is not None:
            output_format = _output_format(response_format)
            if output_format is not None:
                output_config = dict(request.get("output_config") or {})
                output_config.setdefault("format", output_format)
                request["output_config"] = output_config
        return request

    def convert_response(self, response: Any) -> chat.ChatCompletion:
        """Converts a Messages API response into a canonical completion.

        Args:
            response: The `anthropic.types.Message` of `messages.create`.

        Returns:
            The completion, with the text blocks as the content, the thinking
            blocks as the reasoning, and every `tool_use` block as a tool
            call.
        """
        texts = []
        thoughts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "thinking":
                thoughts.append(block.thinking)
            elif block.type == "tool_use":
                tool_calls.append(
                    chat.ChatCompletionMessageToolCall(
                        id=block.id,
                        function=chat.Function(
                            name=block.name, arguments=json.dumps(block.input)
                        ),
                    )
                )
        message = chat.Message(
            role="assistant",
            content="".join(texts) or None,
            reasoning_content="\n\n".join(thoughts) or None,
            tool_calls=tool_calls or None,
        )
        return chat.ChatCompletion(
            id=response.id,
            created=int(time.time()),
            model=response.model,
            choices=[
                chat.Choice(
                    index=0,
                    message=message,
                    finish_reason=_finish_reason(response.stop_reason),
                )
            ],
            usage=_completion_usage(response.usage),
        )

    def convert_stream_event(
        self, event: Any, state: StreamState
    ) -> chat.ChatCompletionChunk | None:
        """Converts one stream event into a canonical chunk.

        Args:
            event: An event of the Messages API stream.
            state: The state of the stream, which this method updates. Use a
                new one for each stream.

        Returns:
            The chunk, or None for an event without anything to report, such
            as a ping or the end of a content block.
        """
        if event.type == "message_start":
            state.id = event.message.id
            state.model = event.message.model
            state.created = int(time.time())
            state.start_usage = event.message.usage
            return _chunk(state, chat.ChoiceDelta(role="assistant"))
        if event.type == "content_block_start":
            return _convert_block_start(event, state)
        if event.type == "content_block_delta":
            return _convert_block_delta(event, state)
        if event.type == "message_delta":
            return _chunk(
                state,
                chat.ChoiceDelta(),
                finish_reason=_finish_reason(event.delta.stop_reason),
                usage=_completion_usage(event.usage, state.start_usage),
            )
        return None


class AnthropicProvider(provider.Provider):
    """Chat completions through the Anthropic Messages API.

    Attributes:
        client: The SDK client for synchronous requests.
        async_client: The SDK client for asynchronous requests.
        converter: The converter between canonical messages and the Messages
            API.
    """

    _PROVIDER_NAME = "Anthropic"

    def __init__(self, **config: Any):
        """Creates the SDK clients.

        Args:
            **config: Arguments of `anthropic.Anthropic`, such as `base_url`,
                `api_key`, `timeout`, and `max_retries`, for both clients.
        """
        self.client = anthropic.Anthropic(**config)
        self.async_client = anthropic.AsyncAnthropic(**config)
        self.converter = AnthropicMessageConverter()

    def chat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            response = self.client.messages.create(**request)
        except anthropic.AnthropicError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        return self.converter.convert_response(response)

    async def achat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            response = await self.async_client.messages.create(**request)
        except anthropic.AnthropicError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        return self.converter.convert_response(response)

    def chat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]:
        """See base class."""
        request = self._request(model, messages, kwargs)
        state = StreamState()
        try:
            with self.client.messages.create(stream=True, **request) as events:
                for event in events:
                    chunk = self.converter.convert_stream_event(event, state)
                    if chunk is not None:
                        yield chunk
        except anthropic.AnthropicError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e

    async def achat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]:
        """See base class."""
        request = self._request(model, messages, kwargs)
        state = StreamState()
        try:
            events = await self.async_client.messages.create(
                stream=True, **request
            )
            async with events:
                async for event in events:
                    chunk = self.converter.convert_stream_event(event, state)
                    if chunk is not None:
                        yield chunk
        except anthropic.AnthropicError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e

    def _request(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        kwargs: collections.abc.Mapping[str, Any],
    ) -> dict[str, Any]:
        """Returns the arguments of `messages.create` for a request."""
        system, request_messages = self.converter.convert_request(messages)
        request = self.converter.convert_parameters(kwargs)
        request["model"] = model
        request["messages"] = request_messages
        if system is not None:
            request["system"] = system
        return request


def _user_content(content: Any) -> str | list[dict[str, Any]]:
    """Returns user content as a string or as Anthropic content blocks."""
    if not content or isinstance(content, str):
        return content or ""
    blocks = []
    for part in content:
        block = _content_block(part)
        if block is not None:
            blocks.append(block)
    return blocks


def _content_block(part: collections.abc.Mapping[str, Any]) -> Any:
    """Returns an OpenAI content part as an Anthropic block.

    Returns:
        The block, or None for an empty text part, which Anthropic rejects.

    Raises:
        ValueError: The part is not a text part or an image with a base64 data
            URL or an http(s) URL.
    """
    part_type = part.get("type")
    if part_type == "text":
        text = part.get("text")
        return {"type": "text", "text": text} if text else None
    if part_type == "image_url":
        url = part["image_url"]["url"]
        data_url = converter.parse_data_url(url)
        if data_url is not None:
            media_type, data = data_url
            source = {"type": "base64", "media_type": media_type, "data": data}
        elif url.startswith(("http://", "https://")):
            source = {"type": "url", "url": url}
        else:
            raise ValueError(
                "Unsupported image URL for Anthropic: expected a base64 data"
                f" URL or an http(s) URL, got {url[:80]!r}."
            )
        return {"type": "image", "source": source}
    raise ValueError(
        f"Unsupported content part type for Anthropic: {part_type!r}."
    )


def _assistant_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Returns an assistant message as text and `tool_use` blocks."""
    blocks = []
    text = converter.content_text(message.get("content"))
    if text:
        blocks.append({"type": "text", "text": text})
    for tool_call in message.get("tool_calls") or ():
        function = tool_call["function"]
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call["id"],
                "name": function["name"],
                "input": converter.parse_arguments(function.get("arguments")),
            }
        )
    return blocks


def _tool_result_block(message: dict[str, Any]) -> dict[str, Any]:
    """Returns a tool message as a `tool_result` block."""
    return {
        "type": "tool_result",
        "tool_use_id": message["tool_call_id"],
        "content": converter.content_text(message.get("content")),
    }


def _as_blocks(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns message content as a list of content blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content)


def _tool(tool: collections.abc.Mapping[str, Any]) -> Any:
    """Returns an OpenAI function tool in the Anthropic format.

    Tools of other types are taken to be in the Anthropic format already,
    such as Anthropic's server tools, and pass through.
    """
    if tool.get("type") != "function":
        return tool
    function = tool["function"]
    anthropic_tool = {
        "name": function["name"],
        "input_schema": function.get("parameters")
        or {"type": "object", "properties": {}},
    }
    if function.get("description"):
        anthropic_tool["description"] = function["description"]
    return anthropic_tool


def _tool_choice(tool_choice: Any) -> dict[str, Any]:
    """Returns an OpenAI `tool_choice` in the Anthropic format.

    Raises:
        ValueError: `tool_choice` is a string other than "auto", "required",
            and "none".
    """
    if isinstance(tool_choice, str):
        if tool_choice not in _TOOL_CHOICES:
            raise ValueError(
                f"Unsupported tool_choice {tool_choice!r}; expected 'auto',"
                " 'required', 'none', or a function."
            )
        return {"type": _TOOL_CHOICES[tool_choice]}
    if tool_choice.get("type") == "function":
        return {"type": "tool", "name": tool_choice["function"]["name"]}
    return dict(tool_choice)  # Already in the Anthropic format.


def _output_format(
    response_format: collections.abc.Mapping[str, Any],
) -> dict[str, Any] | None:
    """Returns an OpenAI `response_format` as an Anthropic output format.

    Returns:
        The `json_schema` output format of a `json_schema` response format,
        or None for a `text` one, which is the default.

    Raises:
        ValueError: The response format is neither `text` nor `json_schema`
            with a schema that Anthropic can take.
    """
    format_type = response_format.get("type")
    if format_type == "text":
        return None
    if format_type != "json_schema":
        raise ValueError(
            f"Unsupported response_format type {format_type!r} for Anthropic;"
            " expected 'text' or 'json_schema'."
        )
    schema = (response_format.get("json_schema") or {}).get("schema")
    if schema is None:
        raise ValueError(
            "A json_schema response_format needs a schema for Anthropic."
        )
    try:
        schema = anthropic.transform_schema(schema)
    except ValueError as e:
        raise ValueError(
            f"Cannot convert the response_format schema for Anthropic: {e}"
        ) from e
    return {"type": "json_schema", "schema": schema}


def _finish_reason(stop_reason: str | None) -> str | None:
    """Returns an Anthropic stop reason as an OpenAI finish reason."""
    if stop_reason is None:
        return None
    return _FINISH_REASONS.get(stop_reason, "stop")


def _completion_usage(*usages: Any) -> chat.CompletionUsage:
    """Returns Anthropic token usage in the canonical form.

    Anthropic counts the prompt tokens read from or written to the cache
    apart from `input_tokens`; the prompt tokens add them up, as OpenAI
    counts them.

    Args:
        *usages: The usages that report the counts, most recent first, such
            as a stream's `message_delta` usage and then its `message_start`
            usage. Each count comes from the first usage that reports it.
    """
    input_tokens = _token_count("input_tokens", usages)
    cache_read_tokens = _token_count("cache_read_input_tokens", usages)
    cache_creation_tokens = _token_count("cache_creation_input_tokens", usages)
    output_tokens = _token_count("output_tokens", usages)
    thinking_tokens = _token_count(
        "thinking_tokens",
        [getattr(usage, "output_tokens_details", None) for usage in usages],
    )
    prompt_tokens = input_tokens + cache_read_tokens + cache_creation_tokens
    return chat.CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=output_tokens,
        total_tokens=prompt_tokens + output_tokens,
        prompt_tokens_details=chat.PromptTokensDetails(
            cached_tokens=cache_read_tokens
        ),
        completion_tokens_details=(
            chat.CompletionTokensDetails(reasoning_tokens=thinking_tokens)
            if thinking_tokens
            else None
        ),
    )


def _token_count(field: str, usages: collections.abc.Iterable[Any]) -> int:
    """Returns the first count of `field` that one of `usages` reports."""
    for usage in usages:
        count = getattr(usage, field, None)
        if count is not None:
            return count
    return 0


def _convert_block_start(
    event: Any, state: StreamState
) -> chat.ChatCompletionChunk | None:
    """Converts a `content_block_start` event into a canonical chunk."""
    block = event.content_block
    if block.type == "tool_use":
        index = len(state.tool_call_indexes)
        state.tool_call_indexes[event.index] = index
        tool_call = chat.ChoiceDeltaToolCall(
            index=index,
            id=block.id,
            type="function",
            function=chat.ChoiceDeltaFunction(name=block.name, arguments=""),
        )
        return _chunk(state, chat.ChoiceDelta(tool_calls=[tool_call]))
    if block.type == "text" and block.text:
        return _chunk(state, chat.ChoiceDelta(content=block.text))
    return None


def _convert_block_delta(
    event: Any, state: StreamState
) -> chat.ChatCompletionChunk | None:
    """Converts a `content_block_delta` event into a canonical chunk."""
    delta = event.delta
    if delta.type == "text_delta" and delta.text:
        return _chunk(state, chat.ChoiceDelta(content=delta.text))
    if delta.type == "thinking_delta" and delta.thinking:
        return _chunk(state, chat.ChoiceDelta(reasoning_content=delta.thinking))
    if delta.type == "input_json_delta" and delta.partial_json:
        index = state.tool_call_indexes.get(event.index)
        if index is None:
            return None
        tool_call = chat.ChoiceDeltaToolCall(
            index=index,
            function=chat.ChoiceDeltaFunction(arguments=delta.partial_json),
        )
        return _chunk(state, chat.ChoiceDelta(tool_calls=[tool_call]))
    return None


def _chunk(
    state: StreamState,
    delta: chat.ChoiceDelta,
    *,
    finish_reason: str | None = None,
    usage: chat.CompletionUsage | None = None,
) -> chat.ChatCompletionChunk:
    """Returns a single-choice chunk of the stream that `state` describes."""
    return chat.ChatCompletionChunk(
        id=state.id,
        created=state.created,
        model=state.model,
        choices=[
            chat.StreamChoice(index=0, delta=delta, finish_reason=finish_reason)
        ],
        usage=usage,
    )
