from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: int = 900):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Không kết nối được Ollama tại {self.base_url}. "
                "Hãy mở Ollama và tải model dịch trước."
            ) from exc

    def chat_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        temperature: float = 0.2,
        think: bool | str = False,
        images: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        user_message: dict[str, Any] = {"role": "user", "content": user}
        if images:
            user_message["images"] = [
                base64.b64encode(Path(image).read_bytes()).decode("ascii") for image in images
            ]
        response = self._post("/api/chat", {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                user_message,
            ],
            "format": schema,
            "stream": False,
            "think": think,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "num_ctx": 8192,
                "num_predict": 2048,
                "repeat_penalty": 1.05,
            },
        })
        content = response.get("message", {}).get("content", "")
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise OllamaError("Model local trả về JSON không hợp lệ.") from exc

    def unload(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0})
        except OllamaError:
            pass
