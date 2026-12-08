import pytest

from genai import errors


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (errors.request_error, "The DeepSeek request failed: Timed out."),
        (
            errors.client_creation_error,
            "Could not create the DeepSeek client: Timed out.",
        ),
    ],
    ids=["request", "client_creation"],
)
def test_errors_name_the_provider_and_the_sdk_error(build, message):
    error = build("DeepSeek", TimeoutError("Timed out."))

    assert isinstance(error, errors.GenAIError)
    assert str(error) == message
