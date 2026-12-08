import asyncio
import datetime
import enum
import inspect
import re
import threading
from typing import Annotated, Any, Literal

import pydantic
import pytest

from genai.framework import chat
from genai.utilities import tools as genai_tools


class Unit(enum.Enum):
    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"


class Place(pydantic.BaseModel):
    """A place on Earth."""

    city: str
    country: str | None = None


class Trip(pydantic.BaseModel):
    origin: Place
    stops: list[Place] = []


class Cat(pydantic.BaseModel):
    kind: Literal["cat"]
    lives: int


class Dog(pydantic.BaseModel):
    kind: Literal["dog"]
    good: bool


class Node(pydantic.BaseModel):
    children: list["Node"] = []


class _Opaque:

    def __str__(self):
        return "opaque"


def get_weather(
    city: str, days: int = 1, unit: Unit = Unit.CELSIUS
) -> dict[str, Any]:
    """Returns the weather forecast for a city.

    The forecast comes from the weather service.

    Args:
        city: The city's name.
        days: How many days to forecast.
        unit: The temperature unit.
    """
    return {"city": city, "days": days, "unit": unit}


def plan_trip(
    trip: Trip,
    title: str,
    note: str | None = None,
    mode: Literal["car", "train"] | None = None,
    budget: Annotated[int, pydantic.Field(ge=0)] = 100,
) -> str:
    """Plans a trip."""
    return f"{title}: {trip.origin.city}, {mode}, {note}, {budget}"


def adopt(pet: Annotated[Cat | Dog, pydantic.Field(discriminator="kind")]):
    """Adopts a pet."""
    return type(pet).__name__


def ping() -> str:
    return "pong"


def no_annotation(city):
    return city


def var_positional(*cities: str):
    return cities


def var_keyword(**options: str):
    return options


def positional_only(city: str, /):
    return city


def walk(root: Node) -> int:
    return len(root.children)


def _call(call_id, name, arguments):
    return chat.ChatCompletionMessageToolCall(
        id=call_id, function=chat.Function(name=name, arguments=arguments)
    )


_PLACE_SCHEMA = {
    "type": "object",
    "description": "A place on Earth.",
    "properties": {
        "city": {"type": "string"},
        "country": {"type": "string", "default": None},
    },
    "required": ["city"],
}


def test_definitions_describe_functions_by_signature_and_docstring():
    tools = genai_tools.Tools([get_weather])

    assert tools.definitions() == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": (
                    "Returns the weather forecast for a city.\n\n"
                    "The forecast comes from the weather service."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "The city's name.",
                        },
                        "days": {
                            "type": "integer",
                            "default": 1,
                            "description": "How many days to forecast.",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "default": "celsius",
                            "description": "The temperature unit.",
                        },
                    },
                    "required": ["city"],
                },
            },
        }
    ]


def test_definitions_inline_nested_models_and_flatten_optional_types():
    [definition] = genai_tools.Tools([plan_trip]).definitions()

    assert definition["function"]["parameters"] == {
        "type": "object",
        "properties": {
            "trip": {
                "type": "object",
                "properties": {
                    "origin": _PLACE_SCHEMA,
                    "stops": {
                        "type": "array",
                        "items": _PLACE_SCHEMA,
                        "default": [],
                    },
                },
                "required": ["origin"],
            },
            "title": {"type": "string"},
            "note": {"type": "string", "default": None},
            "mode": {
                "type": "string",
                "enum": ["car", "train"],
                "default": None,
            },
            "budget": {"type": "integer", "minimum": 0, "default": 100},
        },
        "required": ["trip", "title"],
    }


def test_definitions_turn_discriminated_unions_into_any_of():
    [definition] = genai_tools.Tools([adopt]).definitions()

    assert definition["function"]["parameters"]["properties"]["pet"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "const": "cat"},
                    "lives": {"type": "integer"},
                },
                "required": ["kind", "lives"],
            },
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "const": "dog"},
                    "good": {"type": "boolean"},
                },
                "required": ["kind", "good"],
            },
        ]
    }


def test_definitions_of_a_function_without_parameters_or_docstring():
    assert genai_tools.Tools([ping]).definitions() == [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def test_definitions_of_a_bound_method_leave_out_self():
    class Counter:

        def __init__(self):
            self.total = 0

        def add(self, amount: int) -> int:
            """Adds to the total."""
            self.total += amount
            return self.total

    counter = Counter()
    tools = genai_tools.Tools([counter.add])

    tools.execute_tool([_call("call_1", "add", '{"amount": 2}')])

    assert tools.definitions()[0]["function"]["parameters"] == {
        "type": "object",
        "properties": {"amount": {"type": "integer"}},
        "required": ["amount"],
    }
    assert counter.total == 2


def test_definitions_keep_tool_definitions_as_given():
    definition = {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    server_tool = {"google_search": {}}
    tools = genai_tools.Tools([definition, get_weather, server_tool])

    definitions = tools.definitions()
    definitions[0]["function"]["name"] = "changed"
    definition["function"]["name"] = "changed too"

    assert [
        entry.get("function", {}).get("name") for entry in tools.definitions()
    ] == ["get_time", "get_weather", None]
    assert tools.definitions()[2] == server_tool


@pytest.mark.parametrize(
    ("tool", "error"),
    [
        (
            no_annotation,
            "Parameter 'city' of tool 'no_annotation' needs a type annotation.",
        ),
        (var_positional, "Parameter 'cities' of tool 'var_positional' must"),
        (var_keyword, "Parameter 'options' of tool 'var_keyword' must"),
        (positional_only, "Parameter 'city' of tool 'positional_only' must"),
        (walk, "Tool parameters cannot have recursive types, such as 'Node'."),
        (42, "A tool must be a function or a tool definition mapping, got 42."),
    ],
)
def test_tools_reject_what_they_cannot_describe(tool, error):
    with pytest.raises(TypeError, match=error):
        genai_tools.Tools([tool])


def test_tools_reject_two_tools_with_the_same_name():
    definition = {"type": "function", "function": {"name": "get_weather"}}

    with pytest.raises(
        ValueError, match="More than one tool is named 'get_weather'."
    ):
        genai_tools.Tools([get_weather, definition])


@pytest.mark.parametrize(
    "decorate", [genai_tools.tool, genai_tools.tool()], ids=["bare", "called"]
)
def test_tool_describes_a_function_as_tools_do(decorate):
    function_tool = decorate(get_weather)

    assert isinstance(function_tool, genai_tools.FunctionTool)
    assert function_tool.name == "get_weather"
    assert function_tool.definition() == (
        genai_tools.Tools([get_weather]).definitions()[0]
    )


def test_tool_still_runs_as_the_function():
    @genai_tools.tool
    def get_time(zone: str = "UTC") -> str:
        """Returns the current time.

        Args:
            zone: The time zone.
        """
        return f"12:00 {zone}"

    definition = get_time.definition()
    definition["function"]["name"] = "changed"

    assert get_time("CET") == "12:00 CET"
    assert get_time.__name__ == "get_time"
    assert inspect.getdoc(get_time).startswith("Returns the current time.")
    assert str(inspect.signature(get_time)) == "(zone: str = 'UTC') -> str"
    assert repr(get_time) == "<FunctionTool 'get_time'>"
    assert genai_tools.Tools([get_time]).definitions() == [
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Returns the current time.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "zone": {
                            "type": "string",
                            "default": "UTC",
                            "description": "The time zone.",
                        }
                    },
                },
            },
        }
    ]


def test_tool_gives_the_tool_another_name_and_description():
    @genai_tools.tool(name="look_up", description="Looks a word up.")
    def find(word: str) -> str:
        """Finds a word in the dictionary.

        Args:
            word: The word to find.
        """
        return f"{word}: found"

    tools = genai_tools.Tools([find])

    assert find.__name__ == "find"
    assert tools.definitions() == [
        {
            "type": "function",
            "function": {
                "name": "look_up",
                "description": "Looks a word up.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "word": {
                            "type": "string",
                            "description": "The word to find.",
                        }
                    },
                    "required": ["word"],
                },
            },
        }
    ]
    assert tools.execute_tool(
        [_call("call_1", "look_up", '{"word": "tool"}')]
    ) == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "look_up",
            "content": "tool: found",
        }
    ]
    with pytest.raises(ValueError, match="Cannot run tool 'find'"):
        tools.execute_tool([_call("call_2", "find", '{"word": "tool"}')])


def test_tool_names_a_callable_without_a_name():
    class Increment:
        """Adds one to a number."""

        def __call__(self, number: int) -> int:
            return number + 1

    increment = genai_tools.tool(Increment(), name="increment")

    assert increment.name == "increment"
    assert increment(1) == 2
    with pytest.raises(
        TypeError,
        match=re.escape("has no name: give it one with tool(name=...)."),
    ):
        genai_tools.Tools([Increment()])


def test_tool_keeps_an_async_function_async():
    @genai_tools.tool
    async def fetch(url: str) -> str:
        """Fetches a page."""
        await asyncio.sleep(0)
        return f"fetched {url}"

    [message] = genai_tools.Tools([fetch]).execute_tool(
        [_call("call_1", "fetch", '{"url": "b"}')]
    )

    assert inspect.iscoroutinefunction(fetch)
    assert asyncio.run(fetch("a")) == "fetched a"
    assert message["content"] == "fetched b"


@pytest.mark.parametrize(
    ("function", "error"),
    [
        (
            no_annotation,
            "Parameter 'city' of tool 'no_annotation' needs a type annotation.",
        ),
        (
            "look_up",
            "A tool must be a function, got 'look_up'. To name a tool, use"
            " tool(name=...).",
        ),
    ],
)
def test_tool_rejects_what_it_cannot_describe(function, error):
    with pytest.raises(TypeError, match=re.escape(error)):
        genai_tools.tool(function)


def test_tools_reject_a_function_tool_named_like_another_tool():
    renamed_ping = genai_tools.tool(ping, name="get_weather")

    with pytest.raises(
        ValueError, match="More than one tool is named 'get_weather'."
    ):
        genai_tools.Tools([get_weather, renamed_ping])


def test_execute_tool_runs_parallel_calls_with_validated_arguments():
    received = []

    def locate(place: Place, unit: Unit = Unit.CELSIUS) -> Place:
        """Locates a place."""
        received.append((place, unit))
        return place

    tools = genai_tools.Tools([get_weather, locate, adopt])

    messages = tools.execute_tool(
        [
            _call("call_1", "get_weather", '{"city": "Paris", "days": "2"}'),
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "locate",
                    "arguments": {
                        "place": {"city": "Oslo"},
                        "unit": "fahrenheit",
                    },
                },
            },
            _call("call_3", "adopt", '{"pet": {"kind": "dog", "good": true}}'),
        ]
    )

    assert received == [(Place(city="Oslo"), Unit.FAHRENHEIT)]
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_weather",
            "content": '{"city":"Paris","days":2,"unit":"celsius"}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "locate",
            "content": '{"city":"Oslo","country":null}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_3",
            "name": "adopt",
            "content": "Dog",
        },
    ]


def test_execute_tool_validates_every_call_before_running_any():
    ran = []

    def record(text: str) -> str:
        ran.append(text)
        return text

    tools = genai_tools.Tools([record, get_weather])

    with pytest.raises(
        ValueError, match="Invalid arguments for tool 'get_weather'"
    ) as raised:
        tools.execute_tool(
            [
                _call("call_1", "record", '{"text": "hi"}'),
                _call("call_2", "get_weather", '{"days": 2}'),
            ]
        )

    assert not ran
    assert isinstance(raised.value.__cause__, pydantic.ValidationError)


def test_execute_tool_rejects_arguments_that_are_not_a_json_object():
    tools = genai_tools.Tools([get_weather])

    with pytest.raises(
        ValueError,
        match=(
            "Invalid arguments for tool 'get_weather': Tool call arguments"
            " must be a JSON object"
        ),
    ):
        tools.execute_tool([_call("call_1", "get_weather", "[1, 2]")])


@pytest.mark.parametrize("name", ["get_time", "nope"])
def test_execute_tool_rejects_a_call_without_a_python_function(name):
    definition = {"type": "function", "function": {"name": "get_time"}}
    tools = genai_tools.Tools([get_weather, definition])

    with pytest.raises(ValueError, match=f"Cannot run tool '{name}'"):
        tools.execute_tool([_call("call_1", name, "{}")])


@pytest.mark.parametrize("tool_calls", [None, []])
def test_execute_tool_without_calls_returns_no_messages(tool_calls):
    assert genai_tools.Tools([get_weather]).execute_tool(tool_calls) == []


@pytest.mark.parametrize(
    ("result", "content"),
    [
        ("Sunny", "Sunny"),
        (None, "null"),
        ([1, 2.5, True], "[1,2.5,true]"),
        (Place(city="Oslo"), '{"city":"Oslo","country":null}'),
        (datetime.date(2026, 12, 6), '"2026-12-06"'),
        (_Opaque(), '"opaque"'),
    ],
)
def test_execute_tool_returns_strings_as_is_and_other_results_as_json(
    result, content
):
    def answer() -> Any:
        return result

    tools = genai_tools.Tools([answer])

    [message] = tools.execute_tool([_call("call_1", "answer", "")])

    assert message["content"] == content


def test_execute_tool_runs_an_async_function_in_an_event_loop():
    async def get_time(place: Place) -> str:
        await asyncio.sleep(0)
        return f"Noon in {place.city}"

    tools = genai_tools.Tools([get_time])

    [message] = tools.execute_tool(
        [_call("call_1", "get_time", '{"place": {"city": "Oslo"}}')]
    )

    assert message["content"] == "Noon in Oslo"


@pytest.mark.asyncio
async def test_aexecute_tool_awaits_async_functions_and_threads_sync_ones():
    threads = {}

    def shout(text: str) -> str:
        threads["shout"] = threading.get_ident()
        return text.upper()

    async def whisper(text: str) -> str:
        threads["whisper"] = threading.get_ident()
        await asyncio.sleep(0)
        return text.lower()

    tools = genai_tools.Tools([shout, whisper])

    messages = await tools.aexecute_tool(
        [
            _call("call_1", "whisper", '{"text": "Hi"}'),
            _call("call_2", "shout", '{"text": "Hi"}'),
        ]
    )

    assert [(message["name"], message["content"]) for message in messages] == [
        ("whisper", "hi"),
        ("shout", "HI"),
    ]
    assert threads["whisper"] == threading.get_ident()
    assert threads["shout"] != threading.get_ident()


@pytest.mark.asyncio
async def test_aexecute_tool_validates_every_call_before_running_any():
    ran = []

    async def record(text: str) -> str:
        ran.append(text)
        return text

    tools = genai_tools.Tools([record])

    with pytest.raises(ValueError, match="Invalid arguments for tool 'record'"):
        await tools.aexecute_tool(
            [
                _call("call_1", "record", '{"text": "hi"}'),
                _call("call_2", "record", "{}"),
            ]
        )

    assert not ran
