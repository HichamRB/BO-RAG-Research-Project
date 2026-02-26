from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import requests
from PIL import Image


@dataclass
class VLLMOCRClient:
    base_url: str     # like http://host:8000/v1
    model: str
    timeout_s: int = 180

    def _image_bgr_to_data_url(self, image_bgr: np.ndarray) -> str:
        # BGR -> RGB
        rgb = image_bgr[:, :, ::-1]
        im = Image.fromarray(rgb)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def ocr_image_bgr(self, image_bgr: np.ndarray) -> str:
        """
        Calls OpenAI-compatible chat completions endpoint:
        POST {base_url}/chat/completions

        NOTE: This assumes your vLLM is started with multimodal support for image inputs.
        """
        url = self.base_url.rstrip("/") + "/chat/completions"
        data_url = self._image_bgr_to_data_url(image_bgr)

        prompt = (
            "You are an OCR and document layout extractor.\n"
            "Return the OCR in DeepSeek OCR2 block format using <|ref|> and <|det|>.\n"
            "Preserve reading order and separate titles/paragraphs when possible.\n"
            "Return only the OCR result.\n"
        )

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0,
        }

        r = requests.post(url, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        j = r.json()

        # Standard OpenAI-compatible response
        content = j["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            # Some servers may return list chunks; join if needed
            content = str(content)
        return content