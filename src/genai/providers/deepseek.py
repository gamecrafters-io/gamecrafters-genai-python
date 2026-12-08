"""The DeepSeek provider, on the `openai` SDK and DeepSeek's compatible API.

DeepSeek returns the reasoning of thinking mode as `reasoning_content`. Once a
request has tools, DeepSeek needs that reasoning back in the assistant
messages of later requests, so this provider keeps it in requests.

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

import os
from typing import Any

from genai import provider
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
            LLMError: Neither `api_key` nor `DEEPSEEK_API_KEY` is set.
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
            raise provider.LLMError(
                "No DeepSeek API key: set `api_key` in the provider config or"
                " the DEEPSEEK_API_KEY environment variable."
            )
        super().__init__(**config)
        self.converter = converter.OpenAICompliantMessageConverter(
            send_reasoning_content=True
        )
