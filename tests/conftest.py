import pytest

from llm_client import GeminiClient


@pytest.fixture(scope="session")
def client():
    return GeminiClient()
