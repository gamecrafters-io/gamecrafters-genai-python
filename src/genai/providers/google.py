"""The Google provider: the Gemini API, through the `google-genai` SDK.

`GoogleMessageConverter` converts the OpenAI-format conversation into Gemini
contents, and the API's responses and stream chunks back:

- System and developer messages become the `system_instruction`.
- Assistant messages become `model` contents and tool messages
  `function_response` parts. Consecutive contents of one role merge, since
  Gemini expects `user` and `model` turns to alternate, so the results of
  parallel tool calls share one content.
- Function calls without an ID get `call_<n>` IDs, and a tool message's
  `tool_call_id` leads back to the function name its response needs.
- The thought signature of a function call travels in the tool call's
  `extra_content` as `{"google": {"thought_signature": "<base64>"}}` and goes
  back with the call: Gemini 3 models reject the function calls of the
  current turn without their signatures.
- Tool parameter schemas lose the JSON Schema keywords outside Gemini's
  schema subset, such as `additionalProperties` and `$schema`.
- A `json_object` or `json_schema` `response_format` asks for JSON with the
  `application/json` response media type, and the schema of a `json_schema`
  one becomes the response JSON schema, which takes JSON Schema as it is.

Typical usage:

    client = genai.Client({"google": {"api_key": google_api_key}})
    response = client.chat.completions.create(
        model="google/gemini-flash-latest",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Without a `base_url` or an `api_key`, the provider reads them from the
`GOOGLE_BASE_URL` and `GOOGLE_API_KEY` environment variables.
"""

import base64
import collections.abc
import contextlib
import dataclasses
import json
import mimetypes
import os
import time
from typing import Any

from google import genai as google_genai
from google.genai import errors as google_errors
from google.genai import types as google_types

from genai import errors
from genai import provider
from genai.framework import chat
from genai.framework import converter

_SYSTEM_ROLES = frozenset({"system", "developer"})
# The keywords of the OpenAPI schema subset that function declarations take.
_SCHEMA_KEYS = frozenset(
    {
        "anyOf",
        "default",
        "description",
        "enum",
        "example",
        "format",
        "items",
        "maxItems",
        "maxLength",
        "maxProperties",
        "maximum",
        "minItems",
        "minLength",
        "minProperties",
        "minimum",
        "nullable",
        "pattern",
        "properties",
        "propertyOrdering",
        "required",
        "title",
        "type",
    }
)
_FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
}
_FUNCTION_CALLING_MODES = {"auto": "AUTO", "required": "ANY", "none": "NONE"}


@dataclasses.dataclass
class StreamState:
    """What one Gemini stream has reported so far.

    Attributes:
        model: The model of the request, until a chunk names its version.
        created: When the stream started, in Unix seconds.
        id: The response ID, from the first chunk that has one.
        started: Whether a chunk with the assistant role was produced.
        tool_call_count: The number of function calls so far.
        finish_reason: The finish reason, once a chunk reports it.
        usage_metadata: The latest token usage that a chunk reported.
    """

    model: str
    created: int = dataclasses.field(default_factory=lambda: int(time.time()))
    id: str = ""
    started: bool = False
    tool_call_count: int = 0
    finish_reason: Any = None
    usage_metadata: Any = None


class GoogleMessageConverter:
    """Converts between canonical messages and Gemini contents."""

    def convert_request(
        self,
        messages: collections.abc.Iterable[
            chat.Message | collections.abc.Mapping[str, Any]
        ],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Converts messages into a system instruction and Gemini contents.

        Args:
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format. It is not modified.

        Returns:
            The system instruction, made of the texts of the system and
            developer messages, or None without them; and the other messages
            as contents.

        Raises:
            ValueError: A message has content or tool call arguments that
                Gemini cannot take.
        """
        system_texts = []
        contents: list[dict[str, Any]] = []
        function_names: dict[str, str] = {}
        for message in messages:
            message_dict = converter.message_to_dict(message)
            role = message_dict.get("role")
            if role in _SYSTEM_ROLES:
                text = converter.content_text(message_dict.get("content"))
                if text:
                    system_texts.append(text)
                continue
            if role == "assistant":
                content = {
                    "role": "model",
                    "parts": _model_parts(message_dict, function_names),
                }
            elif role == "tool":
                content = {
                    "role": "user",
                    "parts": [
                        _function_response_part(message_dict, function_names)
                    ],
                }
            else:
                content = {
                    "role": "user",
                    "parts": _user_parts(message_dict.get("content")),
                }
            if not content["parts"]:
                continue
            if contents and contents[-1]["role"] == content["role"]:
                contents[-1]["parts"].extend(content["parts"])
            else:
                contents.append(content)
        return "\n\n".join(system_texts) or None, contents

    def convert_parameters(
        self, parameters: collections.abc.Mapping[str, Any]
    ) -> dict[str, Any]:
        """Converts OpenAI request parameters into a generation config.

        `max_completion_tokens` and `max_tokens` become `max_output_tokens`,
        `stop` becomes `stop_sequences`, `tools` and `tool_choice` take the
        Gemini format, and `response_format` becomes `response_mime_type`
        and `response_json_schema`, unless the parameters give them. Other
        parameters pass through as fields of `GenerateContentConfig`, such as
        `temperature` or `thinking_config`.

        Args:
            parameters: The request parameters in the OpenAI format.

        Returns:
            A new `GenerateContentConfig`, as a dict.

        Raises:
            ValueError: `tool_choice` or `response_format` has an unsupported
                value.
        """
        config = dict(parameters)
        for key in ("max_completion_tokens", "max_tokens"):
            max_tokens = config.pop(key, None)
            if max_tokens is not None:
                config.setdefault("max_output_tokens", max_tokens)
        stop = config.pop("stop", None)
        if stop is not None:
            config["stop_sequences"] = (
                [stop] if isinstance(stop, str) else list(stop)
            )
        if config.get("tools"):
            config["tools"] = _tools(config["tools"])
        tool_choice = config.pop("tool_choice", None)
        if tool_choice is not None:
            config["tool_config"] = {
                "function_calling_config": _function_calling_config(tool_choice)
            }
        response_format = config.pop("response_format", None)
        if response_format is not None:
            for key, value in _response_config(response_format).items():
                config.setdefault(key, value)
        return config

    def convert_response(
        self, response: Any, model: str
    ) -> chat.ChatCompletion:
        """Converts a Gemini response into a canonical completion.

        Args:
            response: The `GenerateContentResponse` of `generate_content`.
            model: The model of the request, for a response without a model
                version.

        Returns:
            The completion, with one choice per candidate. A response without
            candidates, such as for a blocked prompt, gets one empty choice.
        """
        choices = [
            _choice(candidate, position)
            for position, candidate in enumerate(response.candidates or ())
        ]
        if not choices:
            blocked = getattr(response.prompt_feedback, "block_reason", None)
            choices = [
                chat.Choice(
                    index=0,
                    message=chat.Message(role="assistant"),
                    finish_reason="content_filter" if blocked else None,
                )
            ]
        created = response.create_time
        return chat.ChatCompletion(
            id=response.response_id or "",
            created=int(created.timestamp() if created else time.time()),
            model=response.model_version or model,
            choices=choices,
            usage=_completion_usage(response.usage_metadata),
        )

    def convert_stream_chunk(
        self, response: Any, state: StreamState
    ) -> chat.ChatCompletionChunk | None:
        """Converts one chunk of a Gemini stream into a canonical chunk.

        The finish reason and the token usage wait for `finish_stream`, so a
        Gemini chunk that carries them along with text gives two chunks.

        Args:
            response: A `GenerateContentResponse` of the stream.
            state: The state of the stream, which this method updates. Use a
                new one for each stream.

        Returns:
            The chunk, or None for a Gemini chunk without text or function
            calls.
        """
        state.id = state.id or response.response_id or ""
        state.model = response.model_version or state.model
        if response.usage_metadata is not None:
            state.usage_metadata = response.usage_metadata
        if not response.candidates:
            return None
        candidate = response.candidates[0]
        if candidate.finish_reason is not None:
            state.finish_reason = candidate.finish_reason
        texts, thoughts, tool_calls = _split_parts(
            candidate, state.tool_call_count
        )
        if not (texts or thoughts or tool_calls):
            return None
        delta = chat.ChoiceDelta(
            role=None if state.started else "assistant",
            content="".join(texts) or None,
            reasoning_content="".join(thoughts) or None,
            tool_calls=[
                chat.ChoiceDeltaToolCall.model_validate(
                    {"index": state.tool_call_count + position, **tool_call}
                )
                for position, tool_call in enumerate(tool_calls)
            ]
            or None,
        )
        state.started = True
        state.tool_call_count += len(tool_calls)
        return _chunk(state, delta)

    def finish_stream(self, state: StreamState) -> chat.ChatCompletionChunk:
        """Returns the last chunk of a stream.

        Args:
            state: The state of the stream after its last Gemini chunk.

        Returns:
            A chunk with the stream's finish reason and token usage.
        """
        return _chunk(
            state,
            chat.ChoiceDelta(role=None if state.started else "assistant"),
            finish_reason=_finish_reason(
                state.finish_reason, state.tool_call_count > 0
            ),
            usage=_completion_usage(state.usage_metadata),
        )


class GoogleProvider(provider.Provider):
    """Chat completions through the Gemini Developer API.

    Attributes:
        client: The SDK client; `client.aio` makes the asynchronous requests.
        converter: The converter between canonical messages and Gemini
            contents.
    """

    _PROVIDER_NAME = "Google"

    def __init__(self, *, base_url: str | None = None, **config: Any):
        """Creates the SDK client.

        Args:
            base_url: The base URL of the API, such as a proxy's, in place of
                `https://generativelanguage.googleapis.com`. It becomes the
                base URL of `http_options`, over any base URL there. Without
                it, the base URL of `http_options` or else the
                `GOOGLE_BASE_URL` environment variable applies.
            **config: Arguments of `google.genai.Client`, such as `api_key`
                and `http_options`.

        Raises:
            GenAIError: The SDK rejected the configuration, such as when no API
                key is set.
        """
        try:
            http_options = google_types.HttpOptions.model_validate(
                config.get("http_options") or {}
            )
            if base_url is None and not http_options.base_url:
                base_url = os.environ.get("GOOGLE_BASE_URL") or None
            if base_url is not None:
                config["http_options"] = http_options.model_copy(
                    update={"base_url": base_url}
                )
            self.client = google_genai.Client(**config)
        except ValueError as e:
            raise errors.client_creation_error(self._PROVIDER_NAME, e) from e
        self.converter = GoogleMessageConverter()

    def chat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            response = self.client.models.generate_content(**request)
        except google_errors.APIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        return self.converter.convert_response(response, model)

    async def achat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            response = await self.client.aio.models.generate_content(**request)
        except google_errors.APIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        return self.converter.convert_response(response, model)

    def chat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]:
        """See base class."""
        request = self._request(model, messages, kwargs)
        state = StreamState(model=model)
        try:
            with contextlib.closing(
                self.client.models.generate_content_stream(**request)
            ) as responses:
                for response in responses:
                    chunk = self.converter.convert_stream_chunk(response, state)
                    if chunk is not None:
                        yield chunk
        except google_errors.APIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        yield self.converter.finish_stream(state)

    async def achat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]:
        """See base class."""
        request = self._request(model, messages, kwargs)
        state = StreamState(model=model)
        try:
            responses = await self.client.aio.models.generate_content_stream(
                **request
            )
            async with contextlib.aclosing(responses):
                async for response in responses:
                    chunk = self.converter.convert_stream_chunk(response, state)
                    if chunk is not None:
                        yield chunk
        except google_errors.APIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e
        yield self.converter.finish_stream(state)

    def _request(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        kwargs: collections.abc.Mapping[str, Any],
    ) -> dict[str, Any]:
        """Returns the arguments of `generate_content` for a request."""
        system, contents = self.converter.convert_request(messages)
        config = self.converter.convert_parameters(kwargs)
        if system is not None:
            config["system_instruction"] = system
        return {"model": model, "contents": contents, "config": config}


def _user_parts(content: Any) -> list[dict[str, Any]]:
    """Returns user content as Gemini parts.

    Raises:
        ValueError: A part is not a text part or an image that Gemini can
            take.
    """
    if not content:
        return []
    if isinstance(content, str):
        return [{"text": content}]
    parts = []
    for part in content:
        part_type = part.get("type")
        if part_type == "text":
            if part.get("text"):
                parts.append({"text": part["text"]})
        elif part_type == "image_url":
            parts.append(_image_part(part["image_url"]["url"]))
        else:
            raise ValueError(
                f"Unsupported content part type for Google: {part_type!r}."
            )
    return parts


def _image_part(url: str) -> dict[str, Any]:
    """Returns the URL of an `image_url` part as a Gemini part.

    A base64 data URL becomes inline data. Gemini fetches other URLs itself,
    and needs their media type, which comes from the file extension.

    Raises:
        ValueError: The URL is not a data URL and has no known file extension.
    """
    data_url = converter.parse_data_url(url)
    if data_url is not None:
        mime_type, data = data_url
        return {
            "inline_data": {
                "mime_type": mime_type,
                "data": base64.b64decode(data),
            }
        }
    mime_type, _ = mimetypes.guess_type(url)
    if mime_type is None:
        raise ValueError(
            f"Cannot tell the media type of the image URL {url[:80]!r} for"
            " Google: use a base64 data URL or a URL with a file extension."
        )
    return {"file_data": {"file_uri": url, "mime_type": mime_type}}


def _model_parts(
    message: dict[str, Any], function_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Returns an assistant message as Gemini parts.

    Args:
        message: The assistant message.
        function_names: The function names by tool call ID, to which this
            function adds the message's tool calls.
    """
    parts: list[dict[str, Any]] = []
    text = converter.content_text(message.get("content"))
    if text:
        parts.append({"text": text})
    for tool_call in message.get("tool_calls") or ():
        function = tool_call["function"]
        function_names[tool_call["id"]] = function["name"]
        part: dict[str, Any] = {
            "function_call": {
                "name": function["name"],
                "args": converter.parse_arguments(function.get("arguments")),
            }
        }
        extra_content = tool_call.get("extra_content") or {}
        signature = (extra_content.get("google") or {}).get("thought_signature")
        if signature:
            part["thought_signature"] = base64.b64decode(signature)
        parts.append(part)
    return parts


def _function_response_part(
    message: dict[str, Any], function_names: dict[str, str]
) -> dict[str, Any]:
    """Returns a tool message as a `function_response` part.

    The function name comes from the tool call that the message answers, or
    else from the message's `name`.
    """
    tool_call_id = message["tool_call_id"]
    name = (
        function_names.get(tool_call_id) or message.get("name") or tool_call_id
    )
    return {
        "function_response": {
            "name": name,
            "response": _function_response(message.get("content")),
        }
    }


def _function_response(content: Any) -> dict[str, Any]:
    """Returns a tool result as the JSON object a function response takes.

    A JSON object passes as it is; any other result becomes the `output`,
    the key Gemini reads a function's output from.
    """
    text = converter.content_text(content)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return {"output": text}
    return result if isinstance(result, dict) else {"output": result}


def _tools(tools: collections.abc.Iterable[Any]) -> list[Any]:
    """Returns OpenAI tools as Gemini tools.

    Function tools become the declarations of one Gemini tool. Other tools
    are taken to be in the Gemini format already, such as
    `{"google_search": {}}`, and pass through.
    """
    declarations = []
    gemini_tools = []
    for tool in tools:
        if tool.get("type") == "function":
            declarations.append(_function_declaration(tool["function"]))
        else:
            gemini_tools.append(tool)
    if declarations:
        gemini_tools.insert(0, {"function_declarations": declarations})
    return gemini_tools


def _function_declaration(
    function: collections.abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Returns an OpenAI function definition as a function declaration."""
    declaration = {"name": function["name"]}
    if function.get("description"):
        declaration["description"] = function["description"]
    parameters = function.get("parameters")
    # A function without parameters has no schema: Gemini rejects an object
    # schema without properties.
    if parameters and parameters.get("properties"):
        declaration["parameters"] = _prune_schema(parameters)
    return declaration


def _prune_schema(schema: Any) -> Any:
    """Returns a JSON schema without the keywords Gemini does not accept."""
    if not isinstance(schema, collections.abc.Mapping):
        return schema
    pruned = {}
    for key, value in schema.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "properties":
            pruned[key] = {
                name: _prune_schema(item) for name, item in value.items()
            }
        elif key == "items":
            pruned[key] = _prune_schema(value)
        elif key == "anyOf":
            pruned[key] = [_prune_schema(item) for item in value]
        else:
            pruned[key] = value
    return pruned


def _function_calling_config(tool_choice: Any) -> dict[str, Any]:
    """Returns an OpenAI `tool_choice` as a function calling config.

    Raises:
        ValueError: `tool_choice` is not "auto", "required", "none", or a
            function.
    """
    if isinstance(tool_choice, str) and tool_choice in _FUNCTION_CALLING_MODES:
        return {"mode": _FUNCTION_CALLING_MODES[tool_choice]}
    if (
        isinstance(tool_choice, collections.abc.Mapping)
        and tool_choice.get("type") == "function"
    ):
        return {
            "mode": "ANY",
            "allowed_function_names": [tool_choice["function"]["name"]],
        }
    raise ValueError(
        f"Unsupported tool_choice {tool_choice!r}; expected 'auto',"
        " 'required', 'none', or a function."
    )


def _response_config(
    response_format: collections.abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Returns the generation config fields of an OpenAI `response_format`.

    Returns:
        The JSON media type for a `json_object` or `json_schema` response
        format, with the schema of a `json_schema` one as the response JSON
        schema; no fields for a `text` one, which is the default.

    Raises:
        ValueError: The response format has an unsupported type.
    """
    format_type = response_format.get("type")
    if format_type == "text":
        return {}
    if format_type not in ("json_object", "json_schema"):
        raise ValueError(
            f"Unsupported response_format type {format_type!r} for Google;"
            " expected 'text', 'json_object', or 'json_schema'."
        )
    fields = {"response_mime_type": "application/json"}
    schema = (response_format.get("json_schema") or {}).get("schema")
    if format_type == "json_schema" and schema is not None:
        fields["response_json_schema"] = schema
    return fields


def _choice(candidate: Any, position: int) -> chat.Choice:
    """Returns a Gemini candidate as a canonical choice."""
    texts, thoughts, tool_calls = _split_parts(candidate, 0)
    message = chat.Message(
        role="assistant",
        content="".join(texts) or None,
        reasoning_content="".join(thoughts) or None,
        tool_calls=[
            chat.ChatCompletionMessageToolCall.model_validate(tool_call)
            for tool_call in tool_calls
        ]
        or None,
    )
    return chat.Choice(
        index=position if candidate.index is None else candidate.index,
        message=message,
        finish_reason=_finish_reason(candidate.finish_reason, bool(tool_calls)),
    )


def _split_parts(
    candidate: Any, first_call_index: int
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Splits the parts of a candidate into texts, thoughts, and tool calls.

    Args:
        candidate: A candidate of a response or of a stream chunk.
        first_call_index: The index of the candidate's first function call in
            the message, which synthesized tool call IDs count from.

    Returns:
        The texts of the answer, the texts of the thoughts, and the function
        calls as tool call dicts in the OpenAI format.
    """
    texts = []
    thoughts = []
    tool_calls = []
    content = candidate.content
    for part in (content.parts if content else None) or ():
        if part.function_call is not None:
            index = first_call_index + len(tool_calls)
            tool_calls.append(_tool_call(part, index))
        elif part.text:
            (thoughts if part.thought else texts).append(part.text)
    return texts, thoughts, tool_calls


def _tool_call(part: Any, index: int) -> dict[str, Any]:
    """Returns a function call part as a tool call dict in the OpenAI format.

    Args:
        part: The part with the function call.
        index: The index of the call in its message, for the `call_<n>` ID
            of a function call without an ID.
    """
    function_call = part.function_call
    tool_call: dict[str, Any] = {
        "id": function_call.id or f"call_{index}",
        "type": "function",
        "function": {
            "name": function_call.name,
            "arguments": json.dumps(function_call.args or {}),
        },
    }
    if part.thought_signature:
        signature = base64.b64encode(part.thought_signature).decode("ascii")
        tool_call["extra_content"] = {
            "google": {"thought_signature": signature}
        }
    return tool_call


def _finish_reason(reason: Any, has_tool_calls: bool) -> str | None:
    """Returns a Gemini finish reason as an OpenAI finish reason.

    Gemini has no finish reason for function calls, so a message with tool
    calls finishes with "tool_calls".
    """
    if has_tool_calls:
        return "tool_calls"
    if reason is None:
        return None
    name = getattr(reason, "value", reason)
    return _FINISH_REASONS.get(name, name.lower())


def _completion_usage(metadata: Any) -> chat.CompletionUsage | None:
    """Returns Gemini usage metadata in the canonical form.

    Gemini counts the thought tokens apart from the candidate tokens, and the
    prompt tokens of tool results apart from the prompt; the canonical
    counts add them up, as OpenAI counts them.
    """
    if metadata is None:
        return None
    prompt_tokens = (metadata.prompt_token_count or 0) + (
        metadata.tool_use_prompt_token_count or 0
    )
    thoughts_tokens = metadata.thoughts_token_count or 0
    completion_tokens = (metadata.candidates_token_count or 0) + thoughts_tokens
    total_tokens = metadata.total_token_count
    return chat.CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=(
            prompt_tokens + completion_tokens
            if total_tokens is None
            else total_tokens
        ),
        prompt_tokens_details=chat.PromptTokensDetails(
            cached_tokens=metadata.cached_content_token_count or 0
        ),
        completion_tokens_details=(
            chat.CompletionTokensDetails(reasoning_tokens=thoughts_tokens)
            if thoughts_tokens
            else None
        ),
    )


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
