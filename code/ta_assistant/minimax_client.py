"""MiniMax API client module providing OpenAI-compatible interfaces."""

import base64
import io
from dataclasses import dataclass, field
from typing import Any, Iterable, List

import openai
from PIL import Image


@dataclass
class MiniMaxGenerateParams:
    """Parameters for text generation."""
    max_new_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.9
    model: str = "MiniMax-M2.7"


class MiniMaxChat:
    """MiniMax chat completion client."""

    def __init__(self, api_key: str, base_url: str = "https://api.minimax.chat/v1"):
        """Initialize the chat client.

        Args:
            api_key: MiniMax API key.
            base_url: API base URL.
        """
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def stream_chat(self, messages: List[Any], params: MiniMaxGenerateParams) -> Iterable[str]:
        """Stream chat completions.

        Args:
            messages: List of message dictionaries.
            params: Generation parameters.

        Yields:
            Text chunks from the stream.
        """
        stream = self.client.chat.completions.create(
            model=params.model,
            messages=messages,
            max_tokens=params.max_new_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class MiniMaxEmbedder:
    """MiniMax embeddings client."""

    def __init__(self, api_key: str, base_url: str = "https://api.minimax.chat/v1"):
        """Initialize the embedder client.

        Args:
            api_key: MiniMax API key.
            base_url: API base URL.
        """
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def embed_texts(self, texts: List[str], normalize: bool = True) -> List[List[float]]:
        """Embed multiple texts.

        Args:
            texts: List of texts to embed.
            normalize: Whether to normalize embeddings.

        Returns:
            List of embedding vectors.
        """
        response = self.client.embeddings.create(
            model="embedding",
            input=texts,
        )
        embeddings = [item.embedding for item in response.data]
        if normalize:
            import numpy as np
            embeddings = [self._normalize(emb) for emb in embeddings]
        return embeddings

    def embed_query(self, text: str, normalize: bool = True) -> List[float]:
        """Embed a single query text.

        Args:
            text: Text to embed.
            normalize: Whether to normalize the embedding.

        Returns:
            Embedding vector.
        """
        response = self.client.embeddings.create(
            model="embedding",
            input=[text],
        )
        embedding = response.data[0].embedding
        if normalize:
            import numpy as np
            embedding = self._normalize(embedding)
        return embedding

    def _normalize(self, vector: List[float]) -> List[float]:
        """Normalize a vector to unit length."""
        import numpy as np
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return [v / norm for v in vector]


class MiniMaxVision:
    """MiniMax vision client for OCR."""

    def __init__(self, api_key: str, base_url: str = "https://api.minimax.chat/v1"):
        """Initialize the vision client.

        Args:
            api_key: MiniMax API key.
            base_url: API base URL.
        """
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def ocr(self, image: Image.Image, params: MiniMaxGenerateParams) -> str:
        """Extract text from an image using vision API.

        Args:
            image: PIL Image to process.
            params: Generation parameters.

        Returns:
            Extracted text from the image.
        """
        image_b64 = self._image_to_base64(image)
        image_url = f"data:image/jpeg;base64,{image_b64}"

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please extract all text from this image.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url,
                        },
                    },
                ],
            }
        ]

        response = self.client.chat.completions.create(
            model=params.model,
            messages=messages,
            max_tokens=params.max_new_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
        )
        return response.choices[0].message.content or ""

    def _image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string.

        Args:
            image: PIL Image.

        Returns:
            Base64 encoded image string.
        """
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
