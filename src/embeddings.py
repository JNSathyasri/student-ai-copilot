"""
Embedding utilities for the Student Performance AI Copilot.

Uses Sentence Transformers to generate dense vector
representations for documents and user queries.
"""

from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer

from config.logger import logger


class EmbeddingManager:
    """
    Handles embedding generation using Sentence Transformers.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:

        logger.info(
            "Loading embedding model: %s",
            model_name,
        )

        self.model = SentenceTransformer(model_name)

        logger.info(
            "Embedding model loaded successfully."
        )

    def embed_documents(
        self,
        documents: List[str],
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        """

        logger.info(
            "Generating embeddings for %d documents...",
            len(documents),
        )

        embeddings = self.model.encode(
            documents,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.tolist()

    def embed_query(
        self,
        query: str,
    ) -> List[float]:
        """
        Generate embedding for a single query.
        """

        logger.info(
            "Generating query embedding..."
        )

        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.tolist()

    @property
    def embedding_dimension(
        self,
    ) -> int:
        """
        Return embedding vector size.
        """

        return self.model.get_embedding_dimension()