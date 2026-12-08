"""The errors that providers raise, and the helpers that build them.

A provider raises `GenAIError` for its own failures and for its SDK's, and
callers catch it as `genai.GenAIError`. Provider adapters build the error for a
failed request with `request_error`, and the one for a configuration that the
SDK rejects with `client_creation_error`, so that every provider reports them
alike.

Typical usage:

    try:
        response = self.client.messages.create(**request)
    except anthropic.AnthropicError as e:
        raise errors.request_error(self._PROVIDER_NAME, e) from e
"""


class GenAIError(Exception):
    """An error raised by a provider or its SDK."""


def client_creation_error(provider_name: str, error: Exception) -> GenAIError:
    """Returns the error to raise when the SDK rejects a configuration.

    Args:
        provider_name: The name of the provider, such as "OpenAI".
        error: The SDK's error, which the caller raises the result from.

    Returns:
        A `GenAIError` that names the provider and the SDK's error.
    """
    return GenAIError(f"Could not create the {provider_name} client: {error}")


def request_error(provider_name: str, error: Exception) -> GenAIError:
    """Returns the error to raise for a failed SDK request.

    Args:
        provider_name: The name of the provider, such as "OpenAI".
        error: The SDK's error, which the caller raises the result from.

    Returns:
        A `GenAIError` that names the provider and the SDK's error.
    """
    return GenAIError(f"The {provider_name} request failed: {error}")
