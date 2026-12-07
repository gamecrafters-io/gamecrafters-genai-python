"""Python functions as tools that models can call.

`Tools` describes Python functions to models as function tools in the OpenAI
format, and runs the tool calls that a model's response makes. It infers the
JSON Schema of each function's parameters from its signature, and the
descriptions from its docstring in the Google, reStructuredText, NumPy, or
Epydoc style.

Typical usage:

    def get_weather(city: str, days: int = 1) -> dict[str, Any]:
        ...

    tools = genai.Tools([get_weather])
    response = client.chat.completions.create(
        model="openai:gpt-5-mini", messages=messages, tools=tools
    )
    message = response.choices[0].message
    messages += [message, *tools.execute_tool(message.tool_calls)]

`Completions.create` takes the same tools and, given `max_turns`, runs the
tool calls itself until the model answers.
"""

import asyncio
import collections.abc
import copy
import dataclasses
import inspect
from typing import Any, TypeAlias

import docstring_parser
import pydantic

from genai.framework import chat
from genai.framework import converter

# A tool: a Python function to describe and run, or a tool definition to send
# to the model as is.
Tool: TypeAlias = (
    collections.abc.Callable[..., Any] | collections.abc.Mapping[str, Any]
)
# A tool call of a model's response, as a model or as a dict in the OpenAI
# format.
ToolCall: TypeAlias = (
    chat.ChatCompletionMessageToolCall | collections.abc.Mapping[str, Any]
)

_KEYWORD_PARAMETER_KINDS = frozenset(
    {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
)
_DEFINITIONS_PREFIX = "#/$defs/"
# JSON Schema keywords whose value is a schema, a list of schemas, or a
# mapping from names to schemas.
_SCHEMA_KEYWORDS = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAPPING_KEYWORDS = frozenset(
    {"dependentSchemas", "patternProperties", "properties"}
)
# Keywords of pydantic's schemas that tool definitions leave out: the
# definitions get inlined, the discriminator's mapping points into them, and
# the titles repeat the names.
_DROPPED_KEYWORDS = frozenset({"$defs", "discriminator", "title"})
_ANY_ADAPTER = pydantic.TypeAdapter(Any)


@dataclasses.dataclass(frozen=True)
class _Function:
    """A Python function that tool calls can run.

    Attributes:
        name: The name of the tool, which is the function's name.
        definition: The tool definition in the OpenAI format.
        function: The function.
        arguments_model: The model that validates the arguments of a call.
    """

    name: str
    definition: dict[str, Any]
    function: collections.abc.Callable[..., Any]
    arguments_model: type[pydantic.BaseModel]


@dataclasses.dataclass(frozen=True)
class _Call:
    """A tool call with validated arguments, ready to run.

    Attributes:
        id: The ID of the tool call.
        name: The name of the tool.
        function: The function to run.
        arguments: The validated arguments, by parameter name.
    """

    id: str
    name: str
    function: collections.abc.Callable[..., Any]
    arguments: dict[str, Any]


class Tools:
    """Tools that models can call: Python functions and tool definitions.

    A Python function, sync or async, becomes a function tool named after the
    function. Each parameter needs a type annotation, which can be any type
    that pydantic validates, such as `int`, `list[str]`, `Literal["a", "b"]`,
    or a pydantic model, and a parameter with a default value is optional.
    The docstring gives the descriptions of the tool and its parameters.

    A tool definition is a mapping in the OpenAI format, such as
    `{"type": "function", "function": {"name": ..., "parameters": ...}}`, or a
    provider's own tool, such as Gemini's `{"google_search": {}}`. It goes to
    the model as is; the caller runs any call to a function it defines.
    """

    def __init__(self, tools: collections.abc.Iterable[Tool] = ()):
        """Initializes the tools.

        Args:
            tools: The Python functions and tool definitions, in the order to
                present them to the model.

        Raises:
            TypeError: A tool is neither callable nor a mapping, or a
                function's parameters cannot be described, such as a
                parameter without a type annotation, `*args`, or a recursive
                type.
            ValueError: Two tools have the same name.
        """
        self._definitions: list[dict[str, Any]] = []
        self._functions: dict[str, _Function] = {}
        names: set[str] = set()
        for tool in tools:
            function = None
            if isinstance(tool, collections.abc.Mapping):
                definition = copy.deepcopy(dict(tool))
            elif callable(tool):
                function = _describe_function(tool)
                definition = function.definition
            else:
                raise TypeError(
                    "A tool must be a function or a tool definition mapping,"
                    f" got {tool!r}."
                )
            name = _function_name(definition)
            if name is not None:
                if name in names:
                    raise ValueError(f"More than one tool is named {name!r}.")
                names.add(name)
            if function is not None:
                self._functions[function.name] = function
            self._definitions.append(definition)

    def definitions(self) -> list[dict[str, Any]]:
        """Returns the definitions to send to the model as `tools`.

        Returns:
            A copy of each tool's definition in the OpenAI format, in the
            order the tools were given.
        """
        return copy.deepcopy(self._definitions)

    def execute_tool(
        self, tool_calls: collections.abc.Iterable[ToolCall] | None
    ) -> list[dict[str, Any]]:
        """Runs the tool calls of a model's response.

        Validates the arguments of every call before running any, then runs
        the calls in order. An async function runs in an event loop of its
        own. An exception that a function raises propagates.

        Args:
            tool_calls: The tool calls, such as the `tool_calls` of a response
                message.

        Returns:
            A tool message for each call, in order: a dict with the call's ID
            as `tool_call_id`, the tool's `name`, and as `content` the
            function's result, a string as is and any other value as JSON.

        Raises:
            ValueError: A call names no Python function of these tools, or
                its arguments are not valid for the function.
        """
        calls = [self._prepare(tool_call) for tool_call in tool_calls or ()]
        return [_tool_message(call, _run(call)) for call in calls]

    async def aexecute_tool(
        self, tool_calls: collections.abc.Iterable[ToolCall] | None
    ) -> list[dict[str, Any]]:
        """Runs the tool calls of a model's response without blocking.

        Works like `execute_tool`, except that it awaits an async function
        and runs a sync one in a worker thread.
        """
        calls = [self._prepare(tool_call) for tool_call in tool_calls or ()]
        return [_tool_message(call, await _arun(call)) for call in calls]

    def _prepare(self, tool_call: ToolCall) -> _Call:
        """Finds the function of a tool call and validates its arguments.

        Raises:
            ValueError: The call names no Python function of these tools, or
                its arguments are not valid for the function.
        """
        call_id, name, arguments = _read_tool_call(tool_call)
        function = self._functions.get(name)
        if function is None:
            raise ValueError(
                f"Cannot run tool {name!r}: no Python function of these tools"
                " has that name."
            )
        try:
            values = function.arguments_model.model_validate(
                converter.parse_arguments(arguments)
            )
        except ValueError as e:  # Includes pydantic.ValidationError.
            raise ValueError(f"Invalid arguments for tool {name!r}: {e}") from e
        return _Call(
            id=call_id,
            name=name,
            function=function.function,
            # The fields' values keep their types, such as nested models,
            # which model_dump() would turn into dicts.
            arguments={
                field: getattr(values, field)
                for field in function.arguments_model.model_fields
            },
        )


def _describe_function(
    function: collections.abc.Callable[..., Any],
) -> _Function:
    """Describes a Python function as a function tool.

    Raises:
        TypeError: The function has no name, or its parameters cannot be
            described.
    """
    name = getattr(function, "__name__", None)
    if not name:
        raise TypeError(f"Tool {function!r} has no __name__ to name it by.")
    docstring = docstring_parser.parse(inspect.getdoc(function) or "")
    descriptions = {
        parameter.arg_name: parameter.description
        for parameter in docstring.params
    }
    # eval_str resolves the string annotations of `from __future__ import
    # annotations` in the function's own module.
    signature = inspect.signature(function, eval_str=True)
    fields = {
        parameter.name: _field(name, parameter, descriptions)
        for parameter in signature.parameters.values()
    }
    arguments_model = pydantic.create_model(f"{name}_arguments", **fields)
    definition: dict[str, Any] = {"name": name}
    description = "\n\n".join(
        text
        for text in (docstring.short_description, docstring.long_description)
        if text
    )
    if description:
        definition["description"] = description
    definition["parameters"] = _normalize_schema(
        arguments_model.model_json_schema()
    )
    return _Function(
        name=name,
        definition={"type": "function", "function": definition},
        function=function,
        arguments_model=arguments_model,
    )


def _field(
    tool_name: str,
    parameter: inspect.Parameter,
    descriptions: dict[str, str | None],
) -> tuple[Any, Any]:
    """Returns the pydantic field definition of a function parameter.

    Raises:
        TypeError: The parameter is not a keyword parameter, or it has no
            type annotation.
    """
    if parameter.kind not in _KEYWORD_PARAMETER_KINDS:
        raise TypeError(
            f"Parameter {parameter.name!r} of tool {tool_name!r} must be"
            " passable by keyword; tools cannot take *args, **kwargs, or"
            " positional-only parameters."
        )
    if parameter.annotation is inspect.Parameter.empty:
        raise TypeError(
            f"Parameter {parameter.name!r} of tool {tool_name!r} needs a type"
            " annotation."
        )
    if parameter.default is inspect.Parameter.empty:
        default = ...
    else:
        default = parameter.default
    return parameter.annotation, pydantic.Field(
        default, description=descriptions.get(parameter.name)
    )


def _normalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Returns a pydantic JSON Schema in a form that every provider takes.

    Inlines the definitions that `$ref` references point to, drops titles,
    turns discriminated unions into plain `anyOf` unions, and drops the null
    branch of optional types, so that `{"anyOf": [{"type": "string"},
    {"type": "null"}]}` becomes `{"type": "string"}`.

    Raises:
        TypeError: The schema has a recursive type, which cannot be inlined.
    """
    return _normalize_subschema(schema, schema.get("$defs", {}), ())


def _normalize_subschema(
    schema: dict[str, Any],
    definitions: dict[str, Any],
    expanding: tuple[str, ...],
) -> dict[str, Any]:
    """Normalizes a schema whose references point into `definitions`.

    Args:
        schema: The schema.
        definitions: The schemas that `$ref` references can point to, by
            name.
        expanding: The names of the definitions being inlined around the
            schema.

    Raises:
        TypeError: The schema has a recursive type.
    """
    reference = schema.get("$ref")
    if reference is not None:
        name = reference.removeprefix(_DEFINITIONS_PREFIX)
        if name in expanding:
            raise TypeError(
                "Tool parameters cannot have recursive types, such as"
                f" {name!r}."
            )
        siblings = {
            key: value for key, value in schema.items() if key != "$ref"
        }
        return _normalize_subschema(
            {**definitions[name], **siblings}, definitions, (*expanding, name)
        )
    normalized = {}
    for keyword, value in schema.items():
        if keyword in _DROPPED_KEYWORDS:
            continue
        if keyword in _SCHEMA_KEYWORDS and isinstance(value, dict):
            value = _normalize_subschema(value, definitions, expanding)
        elif keyword in _SCHEMA_LIST_KEYWORDS:
            value = [
                _normalize_subschema(item, definitions, expanding)
                for item in value
            ]
        elif keyword in _SCHEMA_MAPPING_KEYWORDS:
            value = {
                key: _normalize_subschema(item, definitions, expanding)
                for key, item in value.items()
            }
        # Pydantic writes discriminated unions as oneOf, which fewer providers
        # support than anyOf; each branch's constant discriminator value keeps
        # the branches exclusive either way.
        normalized["anyOf" if keyword == "oneOf" else keyword] = value
    return _drop_null_branch(normalized)


def _drop_null_branch(schema: dict[str, Any]) -> dict[str, Any]:
    """Drops the null branch of an `anyOf` union, as of an optional type.

    A single remaining branch replaces the union, under the schema's other
    keywords, such as the parameter's description and default.
    """
    branches = schema.get("anyOf")
    if branches is None:
        return schema
    others = [branch for branch in branches if branch != {"type": "null"}]
    if not others or len(others) == len(branches):
        return schema
    if len(others) > 1:
        return {**schema, "anyOf": others}
    rest = {key: value for key, value in schema.items() if key != "anyOf"}
    return {**others[0], **rest}


def _function_name(definition: dict[str, Any]) -> str | None:
    """Returns the name of a function tool, or None for another tool."""
    if definition.get("type") != "function":
        return None
    return definition.get("function", {}).get("name")


def _read_tool_call(tool_call: ToolCall) -> tuple[str, str, Any]:
    """Returns the ID, the function name, and the arguments of a tool call."""
    if isinstance(tool_call, collections.abc.Mapping):
        function = tool_call["function"]
        return tool_call["id"], function["name"], function.get("arguments")
    return tool_call.id, tool_call.function.name, tool_call.function.arguments


def _run(call: _Call) -> Any:
    """Runs a call, an async function in an event loop of its own."""
    if inspect.iscoroutinefunction(call.function):
        return asyncio.run(call.function(**call.arguments))
    return call.function(**call.arguments)


async def _arun(call: _Call) -> Any:
    """Runs a call, a sync function in a worker thread."""
    if inspect.iscoroutinefunction(call.function):
        return await call.function(**call.arguments)
    return await asyncio.to_thread(call.function, **call.arguments)


def _tool_message(call: _Call, result: Any) -> dict[str, Any]:
    """Returns the tool message that answers a call with its result.

    A string result is the content as is; any other result is encoded as
    JSON, with the string form of what JSON cannot encode.
    """
    if isinstance(result, str):
        content = result
    else:
        content = _ANY_ADAPTER.dump_json(result, fallback=str).decode()
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": content,
    }
