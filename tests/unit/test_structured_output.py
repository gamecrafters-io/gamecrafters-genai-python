from typing import Annotated, Literal

import pydantic
import pytest

from genai.utilities import structured_output

_STEP_SCHEMA = {
    "description": "A step of the solution.",
    "properties": {
        "explanation": {"title": "Explanation", "type": "string"},
        "output": {"title": "Output", "type": "string"},
    },
    "required": ["explanation", "output"],
    "title": "Step",
    "type": "object",
    "additionalProperties": False,
}


class Step(pydantic.BaseModel):
    """A step of the solution."""

    explanation: str
    output: str


class Solution(pydantic.BaseModel):
    """A solution, step by step."""

    steps: list[Step]
    final_step: Step = pydantic.Field(description="The last step.")
    note: str | None = None
    scores: dict[str, int] = {}


class Cat(pydantic.BaseModel):
    kind: Literal["cat"]
    lives: int


class Dog(pydantic.BaseModel):
    kind: Literal["dog"]
    good: bool


class Adoption(pydantic.BaseModel):
    pet: Annotated[Cat | Dog, pydantic.Field(discriminator="kind")]


class Node(pydantic.BaseModel):
    name: str
    children: list["Node"] = []


def test_to_response_format_gives_a_model_a_strict_json_schema_format():
    response_format = structured_output.to_response_format(Solution)

    assert response_format == {
        "type": "json_schema",
        "json_schema": {
            "name": "Solution",
            "schema": {
                "$defs": {"Step": _STEP_SCHEMA},
                "description": "A solution, step by step.",
                "properties": {
                    "steps": {
                        "items": {"$ref": "#/$defs/Step"},
                        "title": "Steps",
                        "type": "array",
                    },
                    "final_step": {
                        **_STEP_SCHEMA,
                        "description": "The last step.",
                    },
                    "note": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "title": "Note",
                    },
                    "scores": {
                        "additionalProperties": {"type": "integer"},
                        "default": {},
                        "title": "Scores",
                        "type": "object",
                    },
                },
                "required": ["steps", "final_step", "note", "scores"],
                "title": "Solution",
                "type": "object",
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def test_to_response_format_turns_a_discriminated_union_into_any_of():
    response_format = structured_output.to_response_format(Adoption)

    schema = response_format["json_schema"]["schema"]
    assert schema["properties"]["pet"] == {
        "anyOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}],
        "title": "Pet",
    }
    assert schema["$defs"]["Cat"]["additionalProperties"] is False
    assert schema["$defs"]["Dog"]["required"] == ["kind", "good"]


def test_to_response_format_keeps_the_reference_of_a_recursive_type():
    response_format = structured_output.to_response_format(Node)

    schema = response_format["json_schema"]["schema"]
    assert "$ref" not in schema
    assert schema["required"] == ["name", "children"]
    assert schema["properties"]["children"]["items"] == {
        "$ref": "#/$defs/Node"
    }
    assert schema["$defs"]["Node"]["additionalProperties"] is False


def test_to_response_format_does_not_modify_the_models_schema():
    schema = Solution.model_json_schema()

    structured_output.to_response_format(Solution)

    assert Solution.model_json_schema() == schema
    assert "additionalProperties" not in schema["$defs"]["Step"]


@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "text"},
        {"type": "json_object"},
        {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {}},
            },
        },
    ],
    ids=["text", "json_object", "json_schema"],
)
def test_to_response_format_copies_a_mapping(response_format):
    converted = structured_output.to_response_format(response_format)

    assert converted == response_format
    assert converted is not response_format


@pytest.mark.parametrize(
    "response_format",
    ["json_object", int, Step(explanation="Add.", output="2")],
    ids=["string", "class", "instance"],
)
def test_to_response_format_rejects_other_values(response_format):
    with pytest.raises(TypeError, match="response_format must be"):
        structured_output.to_response_format(response_format)
