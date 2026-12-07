"""GameCrafters GenAI: unified multi-provider LLM access and tool execution.

`Client` sends chat completions in the OpenAI format to any supported provider
and returns them in the same format, whichever provider answered:

    import genai

    client = genai.Client()
    response = client.chat.completions.create(
        model="anthropic:claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)

Each provider's SDK is an optional extra, such as `gamecrafters-genai[openai]`,
and is imported only when a client first uses that provider.
"""

from genai.client import Client
from genai.framework.chat import ChatCompletion, ChatCompletionChunk, Message
from genai.provider import LLMError, Provider, ProviderFactory

__all__ = (
    "Client",
    "Message",
    "ChatCompletion",
    "ChatCompletionChunk",
    "Provider",
    "ProviderFactory",
    "LLMError",
)
