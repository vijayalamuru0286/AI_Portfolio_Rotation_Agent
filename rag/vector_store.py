"""
RAG retrieval layer: persistent vector storage and similarity search via Qdrant.

Resume / interview talking points
----------------------------------
- Implemented a local, disk-backed vector index for stock research chunks,
  connecting embedding generation to sub-second semantic retrieval at query time.
- Chose Qdrant with cosine distance to align with L2-normalized BGE embeddings
  and to support metadata payloads (ticker, document type) for scoped search.
- Designed idempotent upserts with deterministic point IDs so re-indexing the
  same filing updates vectors in place without duplicate retrieval noise.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Sequence, TypedDict, Union

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.embedding import EmbeddedChunkRecord

from qdrant_client.models import Filter
from qdrant_client.models import FieldCondition
from qdrant_client.models import MatchValue

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

DEFAULT_COLLECTION_NAME = "stock_documents"
DEFAULT_STORAGE_PATH = "./vector_db"


class SearchResult(TypedDict):
    """Single retrieval hit returned by QdrantVectorStore.search()."""

    score: float
    ticker: str
    document_type: str
    file_name: str

    chunk_id: int
    text: str


class QdrantVectorStore:
    """
    Local persistent vector database for embedded document chunks.

    Why a vector DB is required
    ---------------------------
    Embeddings turn text into points in high-dimensional space, but you still
    need an engine that can *find nearest neighbors* among millions of vectors
    quickly. A vector DB provides approximate nearest-neighbor (ANN) indexes
    (HNSW in Qdrant) so query latency stays in milliseconds instead of brute-
    force O(n) scans over every chunk in your corpus.

    Relational DB vs. vector DB
    ---------------------------
    - **Relational DB (PostgreSQL, etc.)**: excels at exact matches, joins,
      aggregations, and transactional updates on structured rows. Poor fit for
      "find passages *semantically similar* to this question."
    - **Vector DB (Qdrant)**: optimized for similarity search on dense vectors
      plus attached JSON payloads. Complements — not replaces — SQL stores:
      metadata (ticker, filing type) lives in payloads while vectors power
      semantic recall for RAG context injection.

    Cosine similarity
    -----------------
    We index with `Distance.COSINE`, matching our L2-normalized BGE embeddings.
    Cosine measures directional alignment (semantic similarity) independent of
    vector magnitude. Qdrant returns higher scores for closer matches; with
    normalized vectors this is equivalent to a dot product.

    Why metadata filtering matters
    ------------------------------
    Portfolio RAG often needs scoped retrieval: "only Mazdock 10-K" or "quarterly
    filings for ABB." Payload fields (`ticker`, `document_type`, `file_name`)
    enable pre-filtering before or during ANN search, improving precision and
    preventing cross-ticker contamination in LLM context windows.

    Why Qdrant was chosen
    ---------------------
    - **Local persistence**: `QdrantClient(path=...)` runs embedded with on-disk
      storage — no Docker required for development.
    - **Payload + vector in one store**: chunk text and business metadata ship
      together, simplifying the RAG retrieval API.
    - **Production path**: same client API scales to a remote Qdrant cluster
      when the portfolio agent moves off a laptop.
    - **Cosine + HNSW**: first-class support for the metric our embedding model
      expects.
    """

    def __init__(
        self,
        embedding_dimension: int,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        storage_path: PathLike = DEFAULT_STORAGE_PATH,
    ) -> None:
        """
        Open (or create) a local persistent Qdrant instance and collection.

        Parameters
        ----------
        embedding_dimension : int
            Size of embedding vectors (384 for BAAI/bge-small-en-v1.5).
        collection_name : str
            Qdrant collection that holds stock document chunks.
        storage_path : str | Path
            Directory for on-disk Qdrant persistence.

        Raises
        ------
        TypeError
            If arguments have invalid types.
        ValueError
            If embedding_dimension <= 0 or string params are empty.
        RuntimeError
            If Qdrant client or collection initialization fails.
        """
        self.embedding_dimension = self._validate_embedding_dimension(
            embedding_dimension
        )
        self.collection_name = self._validate_non_empty_str(
            collection_name, "collection_name"
        )
        self.storage_path = self._resolve_storage_path(storage_path)

        logger.info(
            "Initializing Qdrant vector store (collection=%s, path=%s, dim=%d)",
            self.collection_name,
            self.storage_path,
            self.embedding_dimension,
        )

        try:
            self._client = QdrantClient(path=str(self.storage_path))
            self._ensure_collection()
        except UnexpectedResponse as exc:
            logger.error("Qdrant API error during initialization: %s", exc)
            raise RuntimeError(
                f"Qdrant initialization failed: {exc}"
            ) from exc
        except OSError as exc:
            logger.error(
                "Filesystem error opening Qdrant path %s: %s",
                self.storage_path,
                exc,
            )
            raise RuntimeError(
                f"Could not open Qdrant storage at {self.storage_path}: {exc}"
            ) from exc
        except Exception as exc:
            logger.error("Unexpected Qdrant initialization failure: %s", exc)
            raise RuntimeError(
                f"Qdrant vector store initialization failed: {exc}"
            ) from exc

        logger.info("Qdrant vector store ready")

    def upsert_documents(
        self, embedded_chunks: list[EmbeddedChunkRecord]
    ) -> int:
        """
        Insert or update embedded chunks in the collection.

        Parameters
        ----------
        embedded_chunks : list[EmbeddedChunkRecord]
            Output from EmbeddingGenerator.generate_embeddings().

        Returns
        -------
        int
            Number of points upserted.

        Raises
        ------
        TypeError
            If embedded_chunks is not a list or records have wrong types.
        ValueError
            If the list is empty or vectors have wrong dimensionality.
        RuntimeError
            If the Qdrant upsert operation fails.
        """
        validated = self._validate_embedded_chunks(embedded_chunks)
        points = [self._to_point_struct(chunk) for chunk in validated]

        logger.info(
            "Upserting %d point(s) into collection %s",
            len(points),
            self.collection_name,
        )

        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
        except UnexpectedResponse as exc:
            logger.error("Qdrant upsert API error: %s", exc)
            raise RuntimeError(f"Failed to upsert documents: {exc}") from exc
        except Exception as exc:
            logger.error("Unexpected upsert failure: %s", exc)
            raise RuntimeError(f"Failed to upsert documents: {exc}") from exc

        logger.info("Upsert complete (%d point(s))", len(points))
        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        ticker: str | None = None,
        document_type: str | None = None,
    ) -> list[SearchResult]:
        """
        Retrieve the top-k most similar chunks to a query embedding.

        Parameters
        ----------
        query_vector : list[float]
            Embedding of the user query (same model/dimension as indexed docs).
        top_k : int
            Maximum number of hits to return.

        Returns
        -------
        list[SearchResult]
            Ranked hits, e.g.
            [{"score": 0.87, "ticker": "MAZDOCK", "document_type": "10-K",
              "text": "..."}]

        Raises
        ------
        TypeError
            If query_vector or top_k have invalid types.
        ValueError
            If query_vector is empty, wrong length, or top_k <= 0.
        RuntimeError
            If the Qdrant search operation fails.
        """
        vector = self._validate_query_vector(query_vector)
        limit = self._validate_top_k(top_k)

        conditions = []

        if ticker:

            conditions.append(
                FieldCondition(
                    key="ticker",
                    match=MatchValue(
                        value=ticker
                    ),
                )
            )

        if document_type:

            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(
                        value=document_type
                    ),
                )
            )

        query_filter = None

        if conditions:

            query_filter = Filter(
                must=conditions
            )

        logger.info(
            "Searching collection %s (top_k=%d, dim=%d)",
            self.collection_name,
            limit,
            len(vector),
        )

        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=limit,
                with_payload=True,
                query_filter=query_filter,
            )

            hits = response.points

        except UnexpectedResponse as exc:
            logger.error("Qdrant search API error: %s", exc)
            raise RuntimeError(f"Vector search failed: {exc}") from exc

        except Exception as exc:
            logger.error("Unexpected search failure: %s", exc)
            raise RuntimeError(f"Vector search failed: {exc}") from exc

        results: list[SearchResult] = []

        for hit in hits:
            payload = hit.payload or {}
            results.append(
                SearchResult(
                    score=float(hit.score),
                    ticker=str(payload.get("ticker", "")),
                    document_type=str(payload.get("document_type", "")),
                    file_name=str(payload.get("file_name", "")),
                    chunk_id=int(payload.get("chunk_id", 0)),
                    text=str(payload.get("text", "")),
                )
            )

        logger.info("Search returned %d hit(s)", len(results))
        return results

    def _ensure_collection(self) -> None:
        """Create the collection if missing; validate dimension if it exists."""
        if self._client.collection_exists(self.collection_name):
            info = self._client.get_collection(self.collection_name)
            existing_size = info.config.params.vectors.size
            if existing_size != self.embedding_dimension:
                raise ValueError(
                    f"Collection '{self.collection_name}' exists with "
                    f"vector size {existing_size}, expected "
                    f"{self.embedding_dimension}. Use a different collection "
                    f"name or delete the existing index."
                )
            logger.debug(
                "Collection %s already exists (dim=%d)",
                self.collection_name,
                existing_size,
            )
            return

        logger.info(
            "Creating collection %s (dim=%d, distance=COSINE)",
            self.collection_name,
            self.embedding_dimension,
        )
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )

    @staticmethod
    def _point_id(ticker: str, file_name: str, chunk_id: int) -> int:
        """
        Deterministic 63-bit positive integer ID for idempotent upserts.

        Same (ticker, file_name, chunk_id) always maps to the same Qdrant point,
        so re-indexing updates in place instead of duplicating chunks.
        """
        key = f"{ticker}:{file_name}:{chunk_id}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
        return int.from_bytes(digest, byteorder="big") & 0x7FFFFFFFFFFFFFFF

    def _to_point_struct(self, chunk: EmbeddedChunkRecord) -> PointStruct:
        """Map an embedded chunk dict to a Qdrant PointStruct."""
        ticker = chunk["ticker"]
        file_name = chunk["file_name"]
        chunk_id = chunk["chunk_id"]

        return PointStruct(
            id=self._point_id(ticker, file_name, chunk_id),
            vector=chunk["embedding"],
            payload={
                "ticker": ticker,
                "document_type": chunk["document_type"],
                "file_name": file_name,
                "chunk_id": chunk_id,
                "text": chunk["text"],
                "length": chunk["length"],
            },
        )

    def _validate_embedded_chunks(
        self, embedded_chunks: list[EmbeddedChunkRecord]
    ) -> list[EmbeddedChunkRecord]:
        """Validate upsert input records and embedding dimensions."""
        if not isinstance(embedded_chunks, list):
            raise TypeError(
                f"embedded_chunks must be list, got {type(embedded_chunks).__name__}"
            )
        if not embedded_chunks:
            raise ValueError("embedded_chunks must not be empty")

        required_keys = {
            "chunk_id",
            "text",
            "length",
            "ticker",
            "document_type",
            "file_name",
            "embedding",
        }
        validated: list[EmbeddedChunkRecord] = []

        for index, chunk in enumerate(embedded_chunks):
            if not isinstance(chunk, dict):
                raise TypeError(
                    f"embedded chunk at index {index} must be dict, "
                    f"got {type(chunk).__name__}"
                )

            missing = required_keys - chunk.keys()
            if missing:
                raise ValueError(
                    f"embedded chunk at index {index} missing keys: "
                    f"{sorted(missing)}"
                )

            chunk_id = chunk["chunk_id"]
            text = chunk["text"]
            length = chunk["length"]
            ticker = chunk["ticker"]
            document_type = chunk["document_type"]
            file_name = chunk["file_name"]
            embedding = chunk["embedding"]

            if not isinstance(chunk_id, int) or isinstance(chunk_id, bool):
                raise TypeError(f"chunk_id at index {index} must be int")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"text at index {index} must be non-empty str")
            if not isinstance(length, int) or isinstance(length, bool):
                raise TypeError(f"length at index {index} must be int")
            for field_name, value in (
                ("ticker", ticker),
                ("document_type", document_type),
                ("file_name", file_name),
            ):
                if not isinstance(value, str):
                    raise TypeError(
                        f"{field_name} at index {index} must be str, "
                        f"got {type(value).__name__}"
                    )
            if not isinstance(embedding, list):
                raise TypeError(
                    f"embedding at index {index} must be list, "
                    f"got {type(embedding).__name__}"
                )
            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    f"embedding at index {index} has dimension "
                    f"{len(embedding)}, expected {self.embedding_dimension}"
                )
            if not all(isinstance(value, (int, float)) for value in embedding):
                raise TypeError(
                    f"embedding at index {index} must contain only numbers"
                )

            validated.append(
                EmbeddedChunkRecord(
                    chunk_id=chunk_id,
                    text=text.strip(),
                    length=length,
                    ticker=ticker.strip(),
                    document_type=document_type.strip(),
                    file_name=file_name.strip(),
                    embedding=[float(value) for value in embedding],
                )
            )

        return validated

    def _validate_query_vector(self, query_vector: list[float]) -> list[float]:
        """Validate query embedding before search."""
        if not isinstance(query_vector, list):
            raise TypeError(
                f"query_vector must be list, got {type(query_vector).__name__}"
            )
        if len(query_vector) != self.embedding_dimension:
            raise ValueError(
                f"query_vector dimension {len(query_vector)} != "
                f"expected {self.embedding_dimension}"
            )
        if not all(isinstance(value, (int, float)) for value in query_vector):
            raise TypeError("query_vector must contain only numbers")

        return [float(value) for value in query_vector]

    @staticmethod
    def _validate_top_k(top_k: int) -> int:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError(f"top_k must be int, got {type(top_k).__name__}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        return top_k

    @staticmethod
    def _validate_embedding_dimension(embedding_dimension: int) -> int:
        if (
            not isinstance(embedding_dimension, int)
            or isinstance(embedding_dimension, bool)
        ):
            raise TypeError(
                "embedding_dimension must be int, "
                f"got {type(embedding_dimension).__name__}"
            )
        if embedding_dimension <= 0:
            raise ValueError(
                f"embedding_dimension must be positive, got {embedding_dimension}"
            )
        return embedding_dimension

    @staticmethod
    def _validate_non_empty_str(value: str, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(
                f"{field_name} must be str, got {type(value).__name__}"
            )
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty")
        return stripped

    @staticmethod
    def _resolve_storage_path(storage_path: PathLike) -> Path:
        if not isinstance(storage_path, (str, Path)):
            raise TypeError(
                f"storage_path must be str or Path, got {type(storage_path).__name__}"
            )
        path = Path(storage_path).expanduser()
        if not str(path).strip():
            raise ValueError("storage_path must not be empty")
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    def close(self) -> None:
        """
        Close the Qdrant client.
        """

        if hasattr(self, "_client") and self._client is not None:
            self._client.close()
   
