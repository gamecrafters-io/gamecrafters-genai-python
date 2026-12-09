<a id="readme-top"></a>

<div align="center">
  <h1>gamecrafters-genai</h1>

  <p>
    One client for chat completions from OpenAI, DeepSeek, Anthropic, and
    Google, in the OpenAI format, with Python functions as tools.
  </p>

[![PyPI][pypi-shield]][pypi-url]
[![Python][python-shield]][pypi-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][pypi-url]

  <p>
    <a href="#usage">Usage</a>
    &middot;
    <a href="https://github.com/gamecrafters-io/gamecrafters-genai-python/issues/new">Report a bug</a>
    &middot;
    <a href="https://github.com/gamecrafters-io/gamecrafters-genai-python/issues/new">Suggest a feature</a>
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#providers">Providers</a></li>
        <li><a href="#streaming">Streaming</a></li>
        <li><a href="#async-requests">Async Requests</a></li>
        <li><a href="#tools">Tools</a></li>
        <li><a href="#structured-outputs">Structured Outputs</a></li>
      </ul>
    </li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

## About The Project

`gamecrafters-genai` sends chat completion requests to several LLM providers
through one client. You write each request in OpenAI's chat completions format
and name its model as `<provider>/<model>`, such as `openai/gpt-5-mini`; the
client translates the request for that provider and returns the answer in the
same format, whichever provider gave it. Switching providers is a matter of
changing the model name.

Key features:

- One `create` call for OpenAI, DeepSeek, Anthropic, and Google, with
  messages, parameters, and responses in the OpenAI format.
- Each provider's SDK is an optional extra, imported only when a request first
  uses that provider.
- Streaming with `stream=True`, and async requests with `acreate`.
- Tools from Python functions, with an optional `@genai.tool` decorator: type
  annotations and docstrings describe them to the model, and pydantic
  validates the arguments of each call.
- An automatic tool loop: given `max_turns`, a request runs the tool calls that
  the model makes and sends back the results until the model answers.
- Structured outputs: `response_format` asks for an answer in JSON that matches
  a pydantic model or a JSON schema, in the form that each provider takes.
- The model's reasoning, where the provider returns it, in the message's
  `reasoning_content`.

### Built With

- [Python](https://www.python.org/)
- [Pydantic](https://docs.pydantic.dev/)
- [docstring-parser](https://github.com/rr-/docstring_parser)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [Google Gen AI SDK](https://github.com/googleapis/python-genai)
- [uv](https://docs.astral.sh/uv/)

[Back to top](#readme-top)

## Getting Started

### Prerequisites

- Python: 3.14 or later
- An API key for each provider you use

### Installation

1. Install the package with the extra of each provider you use: `openai`,
   `deepseek`, `anthropic`, `google`, or `all` for every provider.

   ```sh
   pip install "gamecrafters-genai[openai]"
   ```

   In a uv project, add it as a dependency instead:

   ```sh
   uv add "gamecrafters-genai[openai]"
   ```

2. Set the API keys of your providers in the environment.

   ```dotenv
   OPENAI_API_KEY=your_openai_api_key
   DEEPSEEK_API_KEY=your_deepseek_api_key
   ANTHROPIC_API_KEY=your_anthropic_api_key
   GOOGLE_API_KEY=your_google_api_key
   ```

[Back to top](#readme-top)

## Usage

The package is imported as `genai`. Send a chat completion request:

```python
import genai

client = genai.Client()
response = client.chat.completions.create(
    model="openai/gpt-5-mini",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

This prints the model's answer, such as `Hello! How can I help you today?`. To
ask another provider, change the model, such as to
`anthropic/claude-sonnet-5-5`. Messages can be dicts in the OpenAI format or
`genai.Message` objects, and request parameters in the OpenAI format, such as
`temperature` and `max_tokens`, go in as keyword arguments. The response is a
`genai.ChatCompletion` in the OpenAI format.

### Providers

The client creates each provider on the first request that names it. By
default, a provider reads its base URL, if one is set, and its API key from
the environment:

- `openai`: `OPENAI_BASE_URL` and `OPENAI_API_KEY`
- `deepseek`: `DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY`
- `anthropic`: `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`
- `google`: `GOOGLE_BASE_URL` and `GOOGLE_API_KEY`

To pass the keys yourself, or other arguments of a provider's constructor,
give the client a configuration for each provider:

```python
client = genai.Client(
    {
        "openai": {"api_key": openai_api_key},
        "anthropic": {"api_key": anthropic_api_key},
    }
)
```

To send a provider's requests to another server, such as a proxy or a gateway
that serves the provider's API, set its `base_url`:

```python
client = genai.Client(
    {
        "openai": {
            "base_url": "https://gateway.example.com/v1",
            "api_key": openai_api_key,
        },
        "anthropic": {
            "base_url": "https://gateway.example.com",
            "api_key": anthropic_api_key,
        },
    }
)
```

A base URL replaces the provider's default one, so it takes the same form:
`https://api.openai.com/v1` for OpenAI, `https://api.deepseek.com` for
DeepSeek, `https://api.anthropic.com` for Anthropic, and
`https://generativelanguage.googleapis.com` for Google. A `base_url` in the
configuration takes precedence over the environment variable.

`client.configure` takes the same mapping later; a provider that was already
created is created again, with the new arguments, by its next request. A
provider whose SDK is not installed raises an `ImportError` that names the
extra to install, and a provider's failure raises `genai.GenAIError`.

### Streaming

With `stream=True`, `create` returns an iterator over the completion's chunks,
each a `genai.ChatCompletionChunk` in the OpenAI format:

```python
stream = client.chat.completions.create(
    model="openai/gpt-5-mini",
    messages=[{"role": "user", "content": "Tell me a story."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

### Async Requests

`acreate` is `create` for async code: it takes the same arguments and does not
block the event loop. With `stream=True`, awaiting it gives an async iterator
over the chunks.

```python
import asyncio

import genai


async def main():
    client = genai.Client()
    response = await client.chat.completions.acreate(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)


asyncio.run(main())
```

### Tools

A Python function, sync or async, becomes a tool named after the function.
Each parameter needs a type annotation, which can be any type that pydantic
validates, and the docstring gives the descriptions of the tool and its
parameters. Given `tools` and `max_turns`, a request runs the tool calls that
the model makes and sends back the results until the model answers, making at
most `max_turns` requests:

```python
def get_weather(city: str, days: int = 1) -> dict[str, object]:
    """Returns the weather forecast for a city.

    Args:
        city: The name of the city.
        days: The number of days to forecast.
    """
    return {"city": city, "days": days, "forecast": "sunny"}


response = client.chat.completions.create(
    model="openai/gpt-5-mini",
    messages=[{"role": "user", "content": "Is it warm in Paris?"}],
    tools=[get_weather],
    max_turns=3,
)
print(response.choices[0].message.content)
```

The response keeps the earlier responses in `intermediate_responses`, and its
first choice keeps the messages that the loop added to the conversation, ending
with the final message, in `intermediate_messages`. If the model still calls
tools in the last allowed response, that response comes back with its calls not
run.

To describe a function as a tool where you define it, decorate it with
`@genai.tool`, or with `@genai.tool(name=..., description=...)` to give the
tool another name or description than the function's:

```python
@genai.tool(name="get_local_time", description="Returns the time in a city.")
def get_time(city: str) -> str:
    return "12:00"
```

A function that cannot be a tool, such as one with a parameter that has no
type annotation, then raises a `TypeError` where it is defined rather than on
the first request. The decorated function still runs when called directly,
goes into `tools` like any function, and gives its tool definition with
`get_time.definition()`.

Without `max_turns`, only the tools' definitions go to the model, and you run
the calls with `genai.Tools`:

```python
tools = genai.Tools([get_weather])
messages = [{"role": "user", "content": "Is it warm in Paris?"}]
response = client.chat.completions.create(
    model="openai/gpt-5-mini", messages=messages, tools=tools
)
message = response.choices[0].message
messages += [message, *tools.execute_tool(message.tool_calls)]
```

`execute_tool` validates the arguments of every call before running any, and
returns a tool message for each call, with the function's result as is if it
is a string and as JSON otherwise; `aexecute_tool` does the same without
blocking the event loop. Send `messages` again for the model's answer. Tools
can also include tool definitions in the OpenAI format and a provider's own
tools, such as Google's `{"google_search": {}}`, which go to the model as is.

### Structured Outputs

`response_format` asks the model to answer in JSON. Given a pydantic model
class, the answer is a JSON object that matches the model's schema, and the
message's content parses into the model:

```python
import pydantic


class Capital(pydantic.BaseModel):
    country: str
    city: str


response = client.chat.completions.create(
    model="openai/gpt-5-mini",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    response_format=Capital,
)
capital = Capital.model_validate_json(response.choices[0].message.content)
print(capital.city)
```

The class goes to the provider as a `json_schema` response format named after
the class, with its JSON schema in the strict form of OpenAI's structured
outputs: every property is required, even one with a default, and objects take
no other properties. A field whose type allows `None` lets the model answer
`null`.

`response_format` also takes a response format in the OpenAI format, such as
`{"type": "json_object"}` for any JSON object, or a `json_schema` format with a
schema that you write. Each provider takes it in its own way:

- OpenAI takes it as is.
- DeepSeek takes JSON objects but no schema, so a `json_schema` format becomes
  `{"type": "json_object"}`, and its schema goes to the model in a system
  message after the conversation. The model follows the schema, but the API
  does not enforce it.
- Anthropic takes the schema of a `json_schema` format as its output format,
  with the keywords that it does not support, such as `minimum`, moved into
  descriptions. Anthropic has no JSON output without a schema, so a
  `json_object` format raises a `ValueError`.
- Google answers with the `application/json` media type, and the schema of a
  `json_schema` format becomes the response JSON schema.

The answer may still not parse, such as when it reaches `max_tokens`, which
makes the choice's `finish_reason` `"length"`.

[Back to top](#readme-top)

## Roadmap

Track planned work and known problems in the [issue tracker][issues-url].

[Back to top](#readme-top)

## Contributing

Use issues to discuss bugs and proposals. To submit a code change:

1. Fork the repository.
2. Create a branch: `git checkout -b feature/feature-name`.
3. Make your changes, then run the checks from the repository root:
   `uv sync` and `uv run pytest`.
4. Commit your changes: `git commit -m "feat: Describe the change"`.
5. Push your branch: `git push origin feature/feature-name`.
6. Open a pull request describing the change and how you verified it.

The live tests in `tests/integration` run only for the providers whose API keys
are set. `GENAI_TEST_<PROVIDER>_MODEL`, such as `GENAI_TEST_OPENAI_MODEL`,
overrides the model they use, and `uv run pytest -m "not integration"` leaves
them out.

To add a provider, add a module `src/genai/providers/<provider_key>.py` that
defines one concrete `genai.Provider` subclass, and an extra for its SDK in
`pyproject.toml`. The module's name is the provider key, and the client imports
the module only when a request first names that provider. The subclass raises
`genai.GenAIError` for its failures, and `genai.errors` builds the errors for a
failed request and for a configuration that the SDK rejects.

[Back to top](#readme-top)

## Contact

GameCrafters: [support@gamecrafters.io](mailto:support@gamecrafters.io)

[Back to top](#readme-top)

## License

This project is licensed under the MIT License.

[Back to top](#readme-top)

[pypi-shield]: https://img.shields.io/pypi/v/gamecrafters-genai.svg?style=for-the-badge
[pypi-url]: https://pypi.org/project/gamecrafters-genai/
[python-shield]: https://img.shields.io/pypi/pyversions/gamecrafters-genai.svg?style=for-the-badge
[issues-shield]: https://img.shields.io/github/issues/gamecrafters-io/gamecrafters-genai-python.svg?style=for-the-badge
[issues-url]: https://github.com/gamecrafters-io/gamecrafters-genai-python/issues
[license-shield]: https://img.shields.io/pypi/l/gamecrafters-genai.svg?style=for-the-badge
