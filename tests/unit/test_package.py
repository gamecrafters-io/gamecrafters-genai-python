import importlib.resources
import subprocess
import sys
import textwrap

import genai
from genai import client
from genai import errors
from genai import provider
from genai.framework import chat
from genai.utilities import tooling

# Runs in a fresh interpreter, where a meta path finder stands in for an
# environment without the optional provider SDKs and records every attempt to
# import one of them.
_IMPORT_WITHOUT_PROVIDER_SDKS = textwrap.dedent("""
    import importlib.abc
    import sys

    attempted = []


    class ProviderSDKBlocker(importlib.abc.MetaPathFinder):

        def find_spec(self, name, path, target=None):
            if name.partition(".")[0] in ("anthropic", "openai") or (
                name.startswith("google.genai")
            ):
                attempted.append(name)
                message = f"No module named {name!r}"
                raise ModuleNotFoundError(message, name=name)
            return None


    sys.meta_path.insert(0, ProviderSDKBlocker())
    import genai

    sys.exit(f"import genai loaded {attempted}" if attempted else 0)
    """)


def test_import_without_provider_sdks():
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_WITHOUT_PROVIDER_SDKS],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_package_ships_py_typed_marker():
    assert importlib.resources.files(genai).joinpath("py.typed").is_file()


def test_package_exports_the_public_api():
    assert genai.__all__ == (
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
    assert genai.Client is client.Client
    assert genai.Message is chat.Message
    assert genai.ChatCompletion is chat.ChatCompletion
    assert genai.ChatCompletionChunk is chat.ChatCompletionChunk
    assert genai.Provider is provider.Provider
    assert genai.ProviderFactory is provider.ProviderFactory
    assert genai.GenAIError is errors.GenAIError
    assert genai.Tools is tooling.Tools
    assert genai.FunctionTool is tooling.FunctionTool
    assert genai.tool is tooling.tool
