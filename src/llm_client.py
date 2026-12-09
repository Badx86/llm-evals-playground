import os

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int


class LLMError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"{status_code}: {message}")
        self.status_code = status_code


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.environ["GEMINI_API_KEY"]
        self.model = model or os.environ["LLM_MODEL"]
        self._http = httpx.Client(
            base_url=BASE_URL,
            timeout=timeout,
            headers={"x-goog-api-key": self.api_key},
        )

    def generate(self, prompt: str, temperature: float = 0.0) -> LLMResponse:
        resp = self._http.post(
            f"/models/{self.model}:generateContent",
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature},
            },
        )
        if resp.status_code != 200:
            raise LLMError(resp.status_code, resp.text[:300])

        data = resp.json()
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=data["candidates"][0]["content"]["parts"][0]["text"],
            model=data.get("modelVersion", self.model),
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
        )
