import json
from http.client import HTTPException
from urllib.request import Request, urlopen

from .prompts import SYSTEM, USER

BASE = "http://127.0.0.1:11434/api/"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, seed=42, timeout=120):
        self.timeout = timeout
        self.digest = None
        self.config = {
            "model": MODEL, "stream": False, "keep_alive": "10m",
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 96, "seed": seed},
        }

    def _request(self, route, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(BASE + route, data, {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except (OSError, HTTPException, ValueError) as exc:
            raise OllamaError(f"{type(exc).__name__} {exc}") from exc
        if not isinstance(result, dict) or "error" in result:
            raise OllamaError(str(result))
        return result

    def check(self):
        version = self._request("version").get("version")
        for model in self._request("tags").get("models", []):
            if model.get("name") == MODEL:
                self.digest = model.get("digest")
                return version
        raise OllamaError(f"Missing local model {MODEL}")

    def generate(self, caption):
        return self._request("generate", {
            **self.config, "system": SYSTEM, "prompt": USER.format(k1_caption=caption),
        })
