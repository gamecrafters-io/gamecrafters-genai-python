"""Conversion between canonical messages and provider request formats.

`OpenAICompliantMessageConverter` serves the providers whose APIs speak the
OpenAI Chat Completions format. The functions are shared by the converters of
providers with formats of their own.

Typical usage:

    message_converter = converter.OpenAICompliantMessageConverter()
    request_messages = message_converter.convert_request(messages)
    completion = message_converter.convert_response(sdk_response)
"""

import collections.abc
import json
import re
from typing import Any

import pydantic

from genai.framework import chat

_DATA_URL_PATTERN = re.compile(
    r"data:([\w.+-]+/[\w.+-]+);base64,(.*)", re.IGNORECASE | re.DOTALL
)


class OpenAICompliantMessageConverter:
    """Converts between canonical messages and the OpenAI wire format.

    Attributes:
        send_reasoning_content: Whether requests keep the `reasoning_content`
            of assistant messages, which OpenAI does not define but DeepSeek
            needs back.
    """

    def __init__(self, *, send_reasoning_content: bool = False):
        self.send_reasoning_content = send_reasoning_content

    def convert_request(
        self,
        messages: collections.abc.Iterable[
            chat.Message | collections.abc.Mapping[str, Any]
        ],
    ) -> list[dict[str, Any]]:
        """Converts messages into the `messages` of a request.

        Canonical messages lose their unset fields, and every tool call loses
        its `extra_content`, which the OpenAI format does not define. The
        caller's messages are not modified.

        Args:
            messages: The conversation, as canonical messages or as dicts in
                the OpenAI format.

        Returns:
            New message dicts in the OpenAI format.
        """
        converted = []
        for message in messages:
            message_dict = message_to_dict(message)
            if not self.send_reasoning_content:
                message_dict.pop("reasoning_content", None)
            for tool_call in message_dict.get("tool_calls") or ():
                tool_call.pop("extra_content", None)
            converted.append(message_dict)
        return converted

    def convert_response(self, response: Any) -> chat.ChatCompletion:
        """Converts an OpenAI-shaped response into a canonical completion.

        Args:
            response: The response, as an SDK model or as a dict.

        Returns:
            The completion, with every field the canonical models define,
            including fields that only some providers add, such as
            `reasoning_content`.
        """
        return chat.ChatCompletion.model_validate(_to_payload(response))

    def convert_chunk(self, chunk: Any) -> chat.ChatCompletionChunk:
        """Converts an OpenAI-shaped stream chunk into a canonical chunk.

        Args:
            chunk: The chunk, as an SDK model or as a dict.

        Returns:
            The chunk, with every field the canonical models define.
        """
        return chat.ChatCompletionChunk.model_validate(_to_payload(chunk))


def message_to_dict(
    message: chat.Message | collections.abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Returns a message as a new dict in the OpenAI format.

    Args:
        message: A canonical message, or a message dict in the OpenAI format.

    Returns:
        The fields set on a canonical message, or a shallow copy of a dict.
        Either way, the tool calls are new dicts that the caller may modify.
    """
    if isinstance(message, pydantic.BaseModel):
        return message.model_dump(exclude_none=True)
    message_dict = dict(message)
    if message_dict.get("tool_calls"):
        message_dict["tool_calls"] = [
            _to_dict(tool_call) for tool_call in message_dict["tool_calls"]
        ]
    return message_dict


def content_text(content: Any) -> str:
    """Returns the text of a message's content.

    Args:
        content: The content: a string, a list of content parts in the OpenAI
            format, or None.

    Returns:
        The string, or the texts of the text parts joined by newlines. Parts
        of other types are skipped.
    """
    if not content:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(
        part["text"]
        for part in content
        if part.get("type") == "text" and part.get("text")
    )


def parse_data_url(url: str) -> tuple[str, str] | None:
    """Splits a base64 data URL into its media type and data.

    Args:
        url: The URL of an `image_url` content part.

    Returns:
        The lowercase media type and the base64-encoded data of a
        `data:<media type>;base64,<data>` URL, or None for another URL.
    """
    match = _DATA_URL_PATTERN.fullmatch(url)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2)


def parse_arguments(
    arguments: str | collections.abc.Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Parses the arguments of a tool call.

    Args:
        arguments: The JSON-encoded arguments, or the arguments as a dict.

    Returns:
        The arguments; empty arguments give an empty dict.

    Raises:
        ValueError: `arguments` is not a JSON-encoded object.
    """
    if not arguments:
        return {}
    if isinstance(arguments, collections.abc.Mapping):
        return dict(arguments)
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Tool call arguments must be a JSON object, got {arguments!r}."
        ) from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Tool call arguments must be a JSON object, got {arguments!r}."
        )
    return parsed


def _to_dict(value: Any) -> dict[str, Any]:
    """Returns the set fields of a model, or a shallow copy of a mapping."""
    if isinstance(value, pydantic.BaseModel):
        return value.model_dump(exclude_none=True)
    return dict(value)


def _to_payload(value: Any) -> Any:
    """Returns the data of an SDK model as a dict, and other values as is."""
    if isinstance(value, pydantic.BaseModel):
        return value.model_dump()
    return value
