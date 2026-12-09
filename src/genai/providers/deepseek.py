"""The DeepSeek provider, on the `openai` SDK and DeepSeek's compatible API.

DeepSeek returns the reasoning of thinking mode as `reasoning_content`. Once a
request has tools, DeepSeek needs that reasoning back in the assistant
messages of later requests, so this provider keeps it in requests.

DeepSeek's JSON output takes the `response_format` `{"type": "json_object"}`
but no JSON schema, so a `json_schema` format becomes a `json_object` one,
and a system message after the conversation gives the model the schema.

Typical usage:

    client = genai.Client({"deepseek": {"api_key": deepseek_api_key}})
    response = client.chat.completions.create(
        model="deepseek/deepseek-flash",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Without a `base_url` or an `api_key`, the provider reads them from the
`DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY` environment variables. Parameters
that the `openai` SDK does not define, such as `thinking`, go in `extra_body`.
"""

import collections.abc
import json
import os
from typing import Any

from genai import errors
from genai.framework import chat
from genai.framework import converter
from genai.providers import openai as openai_provider

_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_DEEPSEEK_API_KEY = ""


class DeepSeekProvider(openai_provider.OpenAIProvider):
    """Chat completions through the DeepSeek API."""

    _PROVIDER_NAME = "DeepSeek"

    def __init__(self, **config: Any):
        """Creates the SDK clients for the DeepSeek API.

        Args:
            **config: Arguments of `openai.OpenAI`, such as `base_url`, which
                defaults to the `DEEPSEEK_BASE_URL` environment variable or
                else the DeepSeek API, `api_key`, and `timeout`.

        Raises:
            GenAIError: Neither `api_key` nor `DEEPSEEK_API_KEY` is set.
        """
        # A base URL of None would make the SDK send the DeepSeek key to
        # OPENAI_BASE_URL or OpenAI instead.
        if config.get("base_url") is None:
            config["base_url"] = (
                os.environ.get("DEEPSEEK_BASE_URL") or _DEEPSEEK_BASE_URL
            )
        if config.get("api_key") is None:
            config["api_key"] = (
                os.environ.get("DEEPSEEK_API_KEY") or _DEEPSEEK_API_KEY
            )
        # Without a key, the SDK would send OPENAI_API_KEY to DeepSeek.
        if not config["api_key"]:
            raise errors.GenAIError(
                "No DeepSeek API key: set `api_key` in the provider config or"
                " the DEEPSEEK_API_KEY environment variable."
            )
        super().__init__(**config)
        self.converter = converter.OpenAICompliantMessageConverter(
            send_reasoning_content=True
        )

    def _request(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        kwargs: collections.abc.Mapping[str, Any],
    ) -> dict[str, Any]:
        """Returns the arguments of `chat.completions.create` for a request.

        A `json_schema` response format becomes `{"type": "json_object"}`,
        and its schema goes to the model in a system message after the
        conversation.
        """
        request = super()._request(model, messages, kwargs)
        response_format = request.get("response_format")
        if (
            not isinstance(response_format, collections.abc.Mapping)
            or response_format.get("type") != "json_schema"
        ):
            return request
        schema = (response_format.get("json_schema") or {}).get("schema")
        request["response_format"] = {"type": "json_object"}
        request["messages"] = [
            *request["messages"],
            {"role": "system", "content": _json_instruction(schema)},
        ]
        return request


def _json_instruction(schema: Any) -> str:
    """Returns the instruction to answer in JSON that matches `schema`.

    DeepSeek's JSON output needs the word "JSON" in the prompt, and the model
    a description of the object to write.
    """
    if schema is None:
        return "Reply with a JSON object."
    return (
        "Reply with a JSON object that matches this JSON schema, rather than"
        f" the schema itself: {json.dumps(schema, ensure_ascii=False)}"
    )
