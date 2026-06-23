"""
RAG indexing: dense vector embedding generation via sentence-transformers.

Resume / interview talking points
----------------------------------
- Built a local embedding service that converts chunked document text into
  fixed-dimensional vectors for semantic search, eliminating per-token API fees
  during bulk indexing of portfolio research PDFs.
- Selected BAAI/bge-small-en-v1.5 as a cost/quality sweet spot: competitive
  retrieval accuracy on English prose with small memory footprint suitable for
  laptop-scale development and batch jobs.
- Loaded the transformer once per process (singleton-style constructor) to
  amortize cold-start latency across thousands of chunks — a standard production
  pattern for inference pipelines.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict
import numpy as np

from sentence_transformers import SentenceTransformer


from rag.chunker import ChunkRecord

logger = logging.getLogger(__name__)

# BGE small English v1.5 — 384-dim embeddings, strong MTEB retrieval scores
# relative to model size; runs efficiently on CPU for offline indexing.
DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class EmbeddedChunkRecord(TypedDict):
    chunk_id: int
    text: str
    length: int

    ticker: str
    document_type: str
    file_name: str

    embedding: list[float]


class EmbeddingGenerator:
    """
    Converts text chunks into dense vectors for vector-database indexing.

    What embeddings are
    -------------------
    An embedding is a fixed-length numeric vector (here, 384 floats) that
    encodes the *semantic meaning* of a text passage. Texts with similar
    meaning map to nearby points in vector space even when they share few
    overlapping keywords — e.g., "net profit margin" and "bottom-line
    profitability" sit close together.

    Why vector search works
    -----------------------
    At query time we embed the user's question into the *same* vector space.
    Retrieval becomes geometric: find the stored chunk vectors closest to the
    query vector. This replaces brittle keyword matching (BM25) for paraphrases
    and conceptual questions common in financial research ("How did leverage
    change?" vs. exact "debt-to-equity ratio" wording in a filing).

    Cosine similarity
    -----------------
    Similarity is measured as the cosine of the angle between two vectors:
    cos(θ) = (A · B) / (||A|| × ||B||). Values near 1.0 mean aligned direction
    (semantically similar); near 0.0 mean unrelated. We L2-normalize embeddings
    at encode time so cosine similarity reduces to a fast dot product — the
    default metric in most vector stores (Qdrant, Pinecone, FAISS).

    Why bge-small-en-v1.5 was chosen
    --------------------------------
    - **Quality**: BGE (Beijing General Embedding) models rank well on MTEB
      retrieval benchmarks for English.
    - **Size**: "small" variant (~33M params) fits in memory on a dev laptop
      and encodes batches quickly on CPU.
    - **Dimension**: 384-d reduces index storage vs. 768/1536-d models with
      acceptable recall@k for domain PDFs when paired with sensible chunking.
    - **Local inference**: No network round-trip per chunk during indexing.

    Cost advantages over API embeddings
    -------------------------------------
    Cloud embedding APIs (OpenAI, Cohere, Voyage) charge per token and add
    latency per request. Indexing a 200-page report may produce hundreds of
    chunks — API costs scale linearly and repeat on every re-index. Local
    sentence-transformers incur a one-time model download and compute only;
    ideal for iterative RAG development, backfills, and air-gapped environments.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """
        Load the sentence-transformer model once for reuse across all calls.

        Design decision — eager load in constructor
        -------------------------------------------
        Model weights are expensive to load from disk (~seconds). Initializing
        here avoids repeated cold starts when `generate_embeddings` is called
        many times in a pipeline loop.

        Parameters
        ----------
        model_name : str
            Hugging Face model id understood by SentenceTransformer.

        Raises
        ------
        TypeError
            If model_name is not a string.
        ValueError
            If model_name is empty.
        RuntimeError
            If the model fails to load (missing deps, download error, OOM).
        """
        if not isinstance(model_name, str):
            raise TypeError(
                f"model_name must be str, got {type(model_name).__name__}"
            )
        if not model_name.strip():
            raise ValueError("model_name must not be empty")

        self.model_name = model_name.strip()
        logger.info("Loading embedding model: %s", self.model_name)

        try:
            self._model = SentenceTransformer(self.model_name)
            self.embedding_dimension = (
                self._model.get_sentence_embedding_dimension()
            )
        except Exception as exc:
            logger.error(
                "Failed to load SentenceTransformer model %s: %s",
                self.model_name,
                exc,
            )
            raise RuntimeError(
                f"Could not load embedding model '{self.model_name}': {exc}"
            ) from exc

        logger.info(
            "Embedding model ready (max_seq_length=%s)",
            getattr(self._model, "max_seq_length", "unknown"),
        )

    def generate_embeddings(
        self, chunks: list[ChunkRecord]
    ) -> list[EmbeddedChunkRecord]:
        """
        Embed a batch of chunk records and attach vectors to each item.

        Parameters
        ----------
        chunks : list[ChunkRecord]
            Output from DocumentChunker.chunk_document(), each dict containing
            ``chunk_id``, ``text``, and ``length``.

        Returns
        -------
        list[EmbeddedChunkRecord]
            Same metadata plus an ``embedding`` list of floats, e.g.
            [{"chunk_id": 1, "text": "...", "length": 923, "embedding": [...]}]

        Raises
        ------
        TypeError
            If chunks is not a list or records have wrong field types.
        ValueError
            If chunks is empty or records are missing required keys.
        RuntimeError
            If the underlying model encode step fails.
        """
        validated_chunks = self._validate_chunks(chunks)
        texts = [chunk["text"] for chunk in validated_chunks]

        logger.info(
            "Generating embeddings for %d chunk(s) with %s",
            len(texts),
            self.model_name,
        )

        try:
            vectors = self._model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
                # Normalized vectors → cosine similarity == dot product at
                # search time; standard practice for BGE retrieval pipelines.
                normalize_embeddings=True,
            )
        except Exception as exc:
            logger.error("Embedding encode failed: %s", exc)
            raise RuntimeError(f"Embedding generation failed: {exc}") from exc

        embedded_records = self._attach_embeddings(validated_chunks, vectors)

        logger.info(
            "Generated %d embedding(s), dimension=%d",
            len(embedded_records),
            len(embedded_records[0]["embedding"]) if embedded_records else 0,
        )
        return embedded_records

    def _validate_chunks(self, chunks: list[ChunkRecord]) -> list[ChunkRecord]:
        """Validate structure and types before invoking the transformer."""
        if not isinstance(chunks, list):
            raise TypeError(
                f"chunks must be list, got {type(chunks).__name__}"
            )
        if not chunks:
            raise ValueError("chunks must not be empty")

        required_keys = {"chunk_id", "text", "length"}
        validated: list[ChunkRecord] = []

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError(
                    f"chunk at index {index} must be dict, "
                    f"got {type(chunk).__name__}"
                )

            missing = required_keys - chunk.keys()
            if missing:
                raise ValueError(
                    f"chunk at index {index} missing keys: {sorted(missing)}"
                )

            chunk_id = chunk["chunk_id"]
            text = chunk["text"]
            length = chunk["length"]

            if not isinstance(chunk_id, int) or isinstance(chunk_id, bool):
                raise TypeError(
                    f"chunk_id at index {index} must be int, "
                    f"got {type(chunk_id).__name__}"
                )
            if not isinstance(text, str):
                raise TypeError(
                    f"text at index {index} must be str, "
                    f"got {type(text).__name__}"
                )
            if not isinstance(length, int) or isinstance(length, bool):
                raise TypeError(
                    f"length at index {index} must be int, "
                    f"got {type(length).__name__}"
                )
            if not text.strip():
                raise ValueError(f"text at index {index} must not be empty")

            validated_chunk = ChunkRecord(
                chunk_id=chunk_id,
                text=text.strip(),
                length=length,
            )

            if "ticker" in chunk:
                validated_chunk["ticker"] = chunk["ticker"]

            if "document_type" in chunk:
                validated_chunk["document_type"] = chunk["document_type"]

            if "file_name" in chunk:
                validated_chunk["file_name"] = chunk["file_name"]

            validated.append(validated_chunk)

        return validated

    @staticmethod
    def _attach_embeddings(
        chunks: list[ChunkRecord],
        vectors: Any,
    ) -> list[EmbeddedChunkRecord]:
        """Merge numpy embedding matrix rows back into chunk dicts."""
        array = np.asarray(vectors, dtype=np.float32)

        if array.ndim != 2:
            raise RuntimeError(
                f"Expected 2-D embedding matrix, got shape {array.shape}"
            )
        if array.shape[0] != len(chunks):
            raise RuntimeError(
                f"Embedding count ({array.shape[0]}) != chunk count ({len(chunks)})"
            )

        results: list[EmbeddedChunkRecord] = []

        for chunk, vector in zip(chunks, array):
            results.append(
                EmbeddedChunkRecord(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    length=chunk["length"],

                    ticker=chunk.get("ticker", ""),
                    document_type=chunk.get("document_type", ""),
                    file_name=chunk.get("file_name", ""),
                    
                    embedding=vector.tolist(),
                )
            )

        return results
    def embed_query(
        self,
        query: str,
    ) -> list[float]:

        vector = self._model.encode(
            query,
            normalize_embeddings=True,
        )

        return vector.tolist()
