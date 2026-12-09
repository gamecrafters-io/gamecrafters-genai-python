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

from genai import errors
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
            GenAIError: The SDK rejected the configuration, such as when no API
                key is set.
        """
        try:
            self.client = openai.OpenAI(**config)
            self.async_client = openai.AsyncOpenAI(**config)
        except openai.OpenAIError as e:
            raise errors.client_creation_error(self._PROVIDER_NAME, e) from e
        self.converter = converter.OpenAICompliantMessageConverter()

    def chat_completions_create(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> chat.ChatCompletion:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            response = self.client.chat.completions.create(**request)
        except openai.OpenAIError as e:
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
            response = await self.async_client.chat.completions.create(
                **request
            )
        except openai.OpenAIError as e:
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
        try:
            with self.client.chat.completions.create(
                stream=True, **request
            ) as stream:
                for chunk in stream:
                    yield self.converter.convert_chunk(chunk)
        except openai.OpenAIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e

    async def achat_completions_create_stream(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        **kwargs: Any,
    ) -> collections.abc.AsyncIterator[chat.ChatCompletionChunk]:
        """See base class."""
        request = self._request(model, messages, kwargs)
        try:
            stream = await self.async_client.chat.completions.create(
                stream=True, **request
            )
            async with stream:
                async for chunk in stream:
                    yield self.converter.convert_chunk(chunk)
        except openai.OpenAIError as e:
            raise errors.request_error(self._PROVIDER_NAME, e) from e

    def _request(
        self,
        model: str,
        messages: collections.abc.Sequence[chat.Message | dict[str, Any]],
        kwargs: collections.abc.Mapping[str, Any],
    ) -> dict[str, Any]:
        """Returns the arguments of `chat.completions.create` for a request.

        The parameters pass through as they are, for the API to check, so
        that parameters of OpenAI-compatible APIs work too.
        """
        return {
            **kwargs,
            "model": model,
            "messages": self.converter.convert_request(messages),
        }
