"""GameCrafters GenAI: unified multi-provider LLM access and tool execution.

`Client` sends chat completions in the OpenAI format to any supported provider
and returns them in the same format, whichever provider answered:

    import genai

    client = genai.Client()
    response = client.chat.completions.create(
        model="anthropic/claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)

Each provider's SDK is an optional extra, such as `gamecrafters-genai[openai]`,
and is imported only when a client first uses that provider.

`Tools` turns Python functions into tools that models can call, and runs the
calls; given `max_turns`, a request runs them until the model answers. The
`tool` decorator makes a function a `FunctionTool` where it is defined, under
its own name and description or under ones that it gives.

A request's `response_format`, such as a pydantic model class, asks the model
for an answer in JSON that matches a schema.
"""

from genai.client import Client
from genai.errors import GenAIError
from genai.framework.chat import ChatCompletion, ChatCompletionChunk, Message
from genai.provider import Provider, ProviderFactory
from genai.utilities.tooling import FunctionTool, Tools, tool

__all__ = (
    "Client",
    "Message",
    "ChatCompletion",
    "ChatCompletionChunk",
    "Provider",
    "ProviderFactory",
    "GenAIError",
    "Tools",
    "FunctionTool",
    "tool",
)
