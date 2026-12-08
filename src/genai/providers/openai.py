"""The OpenAI provider, on the official `openai` SDK.

Requests and responses keep the Chat Completions format, so the adapter only
removes the fields that OpenAI does not define and wraps SDK errors.

Typical usage:

    client = genai.Client({"openai": {"api_key": openai_api_key}})
    response = client.chat.completions.create(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Without a `base_url` or an `api_key`, the SDK reads them from the
`OPENAI_BASE_URL` and `OPENAI_API_KEY` environment variables.
"""

import collections.abc
from typing import Any

import openai

from genai import provider
from genai.framework import chat
from genai.framework import converter


class OpenAIProvider(provider.Provider):
    """Chat completions through the OpenAI API.

    Attributes:
        client: The SDK client for synchronous requests.
        async_client: The SDK client for asynchronous requests.
        converter: The converter between canonical and OpenAI messages.
    """

    _PROVIDER_NAME = "OpenAI"

    def __init__(self, **config: Any):
        """Creates the SDK clients.

        Args:
            **config: Arguments of `openai.OpenAI`, such as `base_url`,
                `api_key`, `timeout`, and `max_retries`, for both clients.

        Raises:
            LLMError: The SDK rejected the configuration, such as when no API
                key is set.
        """
        try:
            self.client = openai.OpenAI(**config)
            self.async_client = openai.AsyncOpenAI(**config)
        except openai.OpenAIError as e:
            raise provider.LLMError(
                f"Could not create the {self._PROVIDER_NAME} client: {e}"
            ) from e
        self.converter = converter.OpenAICompliantMessageConverter()

    def chat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request_messages = self.converter.convert_request(messages)
        try:
            response = self.client.chat.completions.create(
                model=model, messages=request_messages, **kwargs
            )
        except openai.OpenAIError as e:
            raise self._request_error(e) from e
        return self.converter.convert_response(response)

    async def achat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request_messages = self.converter.convert_request(messages)
        try:
            response = await self.async_client.chat.completions.create(
                model=model, messages=request_messages, **kwargs
            )
        except openai.OpenAIError as e:
            raise self._request_error(e) from e
        return self.converter.convert_response(response)

    def chat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.Iterator[chat.ChatCompletionChunk]:
        """See base class."""
        request_messages = self.converter.convert_request(messages)
        try:
            with self.client.chat.completions.create(
                model=model, messages=request_messages, stream=True, **kwargs
            ) as stream:
                for chunk in stream:
                    yield self.converter.convert_chunk(chunk)
        except openai.OpenAIError as e:
            raise self._request_error(e) from e

    async def achat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]:
        """See base class."""
        request_messages = self.converter.convert_request(messages)
        try:
            stream = await self.async_client.chat.completions.create(
                model=model, messages=request_messages, stream=True, **kwargs
            )
            async with stream:
                async for chunk in stream:
                    yield self.converter.convert_chunk(chunk)
        except openai.OpenAIError as e:
            raise self._request_error(e) from e

    def _request_error(self, error: openai.OpenAIError) -> provider.LLMError:
        """Returns the error to raise for a failed SDK request."""
        return provider.LLMError(
            f"The {self._PROVIDER_NAME} request failed: {error}"
        )
