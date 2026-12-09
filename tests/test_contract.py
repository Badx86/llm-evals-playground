import json

import pytest
from pydantic import BaseModel, ValidationError

from llm_client import GeminiClient, LLMError


class Sentiment(BaseModel):
    label: str
    confidence: float


def test_returns_non_empty_text(client):
    r = client.generate("Reply with the single word: ready")
    assert r.text.strip()


def test_exact_answer_on_deterministic_task(client):
    r = client.generate("What is 17 * 23? Reply with the number only, no other text.")
    assert r.text.strip() == "391"


def test_follows_json_schema(client):
    prompt = (
        "Classify the sentiment of the review: 'The delivery was late and the food was cold.' "
        'Reply with raw JSON only, no markdown: {"label": "positive|negative|neutral", "confidence": 0.0-1.0}'
    )
    r = client.generate(prompt)
    try:
        result = Sentiment.model_validate(json.loads(r.text))
    except (json.JSONDecodeError, ValidationError) as e:
        pytest.fail(f"Response does not match schema: {e}\nRaw response: {r.text!r}")
    assert result.label == "negative"
    assert 0.0 <= result.confidence <= 1.0


def test_usage_is_reported(client):
    r = client.generate("Reply with the single word: ok")
    assert r.input_tokens > 0
    assert r.output_tokens > 0


def test_invalid_key_raises():
    bad = GeminiClient(api_key="invalid-key")
    with pytest.raises(LLMError) as exc:
        bad.generate("ping")
    assert exc.value.status_code in (400, 401, 403)
