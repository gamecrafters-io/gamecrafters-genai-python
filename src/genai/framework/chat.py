"""Canonical chat completion models shared by every provider.

The models follow the OpenAI Chat Completions wire format. Each provider
adapter converts its SDK's responses into `ChatCompletion` and its stream
events into `ChatCompletionChunk`, so callers read the output of every provider
the same way, for example as `response.choices[0].message.content`.

Two fields extend the wire format for the automatic tool loop:
`ChatCompletion.intermediate_responses` holds the responses of the earlier
turns, and `Choice.intermediate_messages` holds the messages exchanged on the
way to the final answer.
"""

from typing import Any, Literal, TypeAlias

import pydantic

Role: TypeAlias = Literal["developer", "system", "user", "assistant", "tool"]


class Function(pydantic.BaseModel):
    """A function call requested by the model.

    Attributes:
        name: The name of the function to call.
        arguments: The arguments as a JSON-encoded object. Models can produce
            invalid JSON or parameters the function does not define, so
            validate them before calling the function.
    """

    name: str
    arguments: str


class ChatCompletionMessageToolCall(pydantic.BaseModel):
    """A tool call in an assistant message.

    Attributes:
        id: The ID that the tool message answering this call refers to.
        type: The type of the tool; only functions are supported.
        function: The function the model asked to call.
        extra_content: Provider data that must go back with the call in
            later requests, by provider, such as Google's thought signature
            as `{"google": {"thought_signature": "<base64>"}}`.
    """

    id: str
    type: Literal["function"] = "function"
    function: Function
    extra_content: dict[str, Any] | None = None


class Message(pydantic.BaseModel):
    """A chat message, such as the assistant's reply in a choice.

    Attributes:
        role: The author of the message.
        content: The text of the message.
        reasoning_content: The reasoning the model produced before its
            answer, when the provider returns it.
        tool_calls: The tool calls the model asked for.
        tool_call_id: The ID of the tool call that a tool message answers.
        name: The name of the function whose result a tool message carries,
            or of the participant who wrote another message.
        refusal: The model's refusal message, when it declined to answer.
    """

    role: Role
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ChatCompletionMessageToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    refusal: str | None = None


class PromptTokensDetails(pydantic.BaseModel):
    """A breakdown of the tokens in a prompt.

    Attributes:
        audio_tokens: The audio input tokens in the prompt.
        cached_tokens: The prompt tokens read from the provider's cache.
    """

    audio_tokens: int | None = None
    cached_tokens: int | None = None


class CompletionTokensDetails(pydantic.BaseModel):
    """A breakdown of the tokens in a completion.

    Attributes:
        accepted_prediction_tokens: The tokens of a predicted output that
            appeared in the completion.
        audio_tokens: The audio tokens the model generated.
        reasoning_tokens: The tokens the model generated for reasoning.
        rejected_prediction_tokens: The tokens of a predicted output that did
            not appear in the completion, which still count as completion
            tokens.
    """

    accepted_prediction_tokens: int | None = None
    audio_tokens: int | None = None
    reasoning_tokens: int | None = None
    rejected_prediction_tokens: int | None = None


class CompletionUsage(pydantic.BaseModel):
    """The token usage of a request.

    Attributes:
        completion_tokens: The number of tokens in the completion.
        prompt_tokens: The number of tokens in the prompt.
        total_tokens: The number of tokens in the prompt and the completion.
        completion_tokens_details: A breakdown of the completion tokens.
        prompt_tokens_details: A breakdown of the prompt tokens.
    """

    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    completion_tokens_details: CompletionTokensDetails | None = None
    prompt_tokens_details: PromptTokensDetails | None = None


class Choice(pydantic.BaseModel):
    """A completion choice.

    Attributes:
        index: The position of the choice in the list of choices.
        message: The message the model generated.
        finish_reason: Why the model stopped, such as "stop", "length",
            "tool_calls", or "content_filter". Providers can report other
            reasons, so it is not limited to these values.
        logprobs: The log probabilities of the message tokens, when
            requested.
        intermediate_messages: The assistant and tool messages exchanged by
            the automatic tool loop, ending with this choice's message, or
            None when the loop did not run.
    """

    index: int
    message: Message
    finish_reason: str | None = None
    logprobs: dict[str, Any] | None = None
    intermediate_messages: list[Message | dict[str, Any]] | None = None


class ChatCompletion(pydantic.BaseModel):
    """A chat completion response.

    Attributes:
        id: The unique identifier of the completion.
        object: The object type, always "chat.completion".
        created: The Unix timestamp, in seconds, of when it was created.
        model: The model that generated the completion.
        choices: The completion choices.
        usage: The token usage of the request, when the provider reports it.
        service_tier: The service tier that processed the request.
        system_fingerprint: The backend configuration the model ran with.
        intermediate_responses: The responses of the earlier turns of the
            automatic tool loop, oldest first, or None when the loop did not
            run.
    """

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: CompletionUsage | None = None
    service_tier: str | None = None
    system_fingerprint: str | None = None
    intermediate_responses: list[ChatCompletion] | None = None


class ChoiceDeltaFunction(pydantic.BaseModel):
    """A fragment of a function call in a streamed tool call.

    Attributes:
        name: The name of the function, sent with the first fragment.
        arguments: The next part of the JSON-encoded arguments.
    """

    name: str | None = None
    arguments: str | None = None


class ChoiceDeltaToolCall(pydantic.BaseModel):
    """A fragment of a tool call in a streamed message.

    Attributes:
        index: The position of the tool call in the message, which joins the
            fragments of one call.
        id: The ID of the tool call, sent with the first fragment.
        type: The type of the tool, sent with the first fragment.
        function: The fragment of the function call.
        extra_content: Provider data that must go back with the call, as in
            `ChatCompletionMessageToolCall.extra_content`.
    """

    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: ChoiceDeltaFunction | None = None
    extra_content: dict[str, Any] | None = None


class ChoiceDelta(pydantic.BaseModel):
    """The change a stream chunk makes to a message.

    Attributes:
        role: The author of the message, sent with the first chunk.
        content: The next part of the text.
        reasoning_content: The next part of the reasoning.
        tool_calls: The fragments of tool calls.
        refusal: The next part of the refusal message.
    """

    role: Role | None = None
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ChoiceDeltaToolCall] | None = None
    refusal: str | None = None


class StreamChoice(pydantic.BaseModel):
    """A choice in a stream chunk.

    Attributes:
        index: The position of the choice in the list of choices.
        delta: The change to the choice's message.
        finish_reason: Why the model stopped, sent with the last chunk of the
            choice.
        logprobs: The log probabilities of the delta tokens, when requested.
    """

    index: int
    delta: ChoiceDelta
    finish_reason: str | None = None
    logprobs: dict[str, Any] | None = None


class ChatCompletionChunk(pydantic.BaseModel):
    """A chunk of a streamed chat completion.

    Attributes:
        id: The unique identifier of the completion, the same in every chunk.
        object: The object type, always "chat.completion.chunk".
        created: The Unix timestamp, in seconds, of when the completion was
            created.
        model: The model that generates the completion.
        choices: The choices the chunk changes, which is empty in a chunk
            that only reports usage.
        usage: The token usage of the request, in the chunk that reports it.
        service_tier: The service tier that processes the request.
        system_fingerprint: The backend configuration the model runs with.
    """

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
    usage: CompletionUsage | None = None
    service_tier: str | None = None
    system_fingerprint: str | None = None
