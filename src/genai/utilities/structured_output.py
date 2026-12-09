"""Structured outputs: answers in JSON that match a schema.

A request's `response_format` asks the model for an answer in a format. In
the OpenAI format, `{"type": "json_object"}` asks for a JSON object, and a
`json_schema` format for a JSON object that matches its schema. A pydantic
model class stands for a `json_schema` format with the model's JSON schema, in
the strict form of OpenAI's structured outputs, so the answer parses into the
model.

Typical usage:

    class Rating(pydantic.BaseModel):
        score: int
        reason: str

    response = client.chat.completions.create(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "Rate this answer: ..."}],
        response_format=Rating,
    )
    rating = Rating.model_validate_json(response.choices[0].message.content)

Each provider takes the format in its own way: OpenAI as it is, DeepSeek as a
JSON object with the schema in an instruction, Anthropic as an output format,
and Google as a response schema.
"""

import collections.abc
import inspect
from typing import Any, TypeAlias

import pydantic

# A response format: a pydantic model class, or a response format in the
# OpenAI format.
ResponseFormat: TypeAlias = (
    type[pydantic.BaseModel] | collections.abc.Mapping[str, Any]
)

_DEFINITIONS_PREFIX = "#/$defs/"
# The JSON Schema keywords of pydantic's schemas whose value is a schema, a
# list of schemas, or a mapping from names to schemas.
_SCHEMA_KEYWORDS = frozenset({"additionalProperties", "items"})
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAPPING_KEYWORDS = frozenset({"$defs", "properties"})


def to_response_format(response_format: ResponseFormat) -> dict[str, Any]:
    """Returns a response format in the OpenAI format.

    Args:
        response_format: A pydantic model class, or a response format in the
            OpenAI format, such as `{"type": "json_object"}`.

    Returns:
        For a model class, a strict `json_schema` format named after the
        class, with the model's JSON schema in the strict form; for a
        mapping, a shallow copy of it.

    Raises:
        TypeError: `response_format` is neither a pydantic model class nor a
            mapping.
    """
    if inspect.isclass(response_format) and issubclass(
        response_format, pydantic.BaseModel
    ):
        schema = response_format.model_json_schema()
        return {
            "type": "json_schema",
            "json_schema": {
                "name": response_format.__name__,
                "schema": _strict_schema(schema, schema.get("$defs", {})),
                "strict": True,
            },
        }
    if isinstance(response_format, collections.abc.Mapping):
        return dict(response_format)
    raise TypeError(
        "response_format must be a pydantic model class or a response format"
        f" mapping in the OpenAI format, got {response_format!r}."
    )


def _strict_schema(
    schema: collections.abc.Mapping[str, Any],
    definitions: collections.abc.Mapping[str, Any],
    expanding: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Returns a pydantic JSON Schema in the strict form of structured outputs.

    Every object lists all its properties as required and, unless the schema
    sets `additionalProperties`, gets `"additionalProperties": false`; a
    nullable property keeps its null branch, so the model can answer null for
    it. A reference with other keywords next to it becomes the definition it
    points to, with those keywords; a discriminated union becomes a plain
    `anyOf` union; and a null default is dropped.

    Args:
        schema: The schema, which is not modified.
        definitions: The schemas that `$ref` references can point to, by
            name.
        expanding: The names of the definitions being inlined around the
            schema.
    """
    reference = schema.get("$ref")
    if isinstance(reference, str) and len(schema) > 1:
        name = reference.removeprefix(_DEFINITIONS_PREFIX)
        definition = definitions.get(name)
        # Strict mode takes no keywords next to a reference, but a recursive
        # type cannot be inlined into itself, so its reference stays.
        if (
            reference.startswith(_DEFINITIONS_PREFIX)
            and isinstance(definition, collections.abc.Mapping)
            and name not in expanding
        ):
            siblings = {
                key: value for key, value in schema.items() if key != "$ref"
            }
            return _strict_schema(
                {**definition, **siblings}, definitions, (*expanding, name)
            )
    def strict_item(item: Any) -> Any:
        if isinstance(item, collections.abc.Mapping):
            return _strict_schema(item, definitions, expanding)
        return item

    strict: dict[str, Any] = {}
    for keyword, value in schema.items():
        if keyword == "discriminator" or (
            keyword == "default" and value is None
        ):
            continue
        if keyword in _SCHEMA_KEYWORDS:
            value = strict_item(value)
        elif keyword in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
            value = [strict_item(item) for item in value]
        elif keyword in _SCHEMA_MAPPING_KEYWORDS and isinstance(
            value, collections.abc.Mapping
        ):
            value = {key: strict_item(item) for key, item in value.items()}
        # Pydantic writes discriminated unions as oneOf, which strict mode
        # does not take; each branch's constant discriminator value keeps the
        # branches exclusive either way.
        if keyword == "oneOf" and "anyOf" not in schema:
            keyword = "anyOf"
        strict[keyword] = value
    if strict.get("type") == "object":
        strict.setdefault("additionalProperties", False)
    if isinstance(strict.get("properties"), collections.abc.Mapping):
        strict["required"] = list(strict["properties"])
    return strict
