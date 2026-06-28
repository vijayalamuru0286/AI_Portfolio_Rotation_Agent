from __future__ import annotations

import logging
from typing import TypedDict

from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore

from rag.bm25_store import BM25Store
from rag.rrf import rrf_fusion
from rag.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class RetrievedChunk(TypedDict):
    score: float

    chunk_id: int
    text: str
    length: int

    ticker: str
    document_type: str
    file_name: str


class Retriever:
    """
    Semantic retriever for RAG.

    Responsibilities
    ----------------
    1. Convert user query -> embedding vector
    2. Search Qdrant
    3. Return top-k relevant chunks

    Future:
    -------
    Query
      ↓
    Embedding
      ↓
    Vector Search
      ↓
    Cross Encoder Reranker
      ↓
    LLM
    """

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_generator: EmbeddingGenerator,
    ) -> None:

        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.bm25 = BM25Store()
        self.reranker = CrossEncoderReranker()

        self.bm25.load("bm25.pkl")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        ticker: str | None = None,
        document_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve top-k chunks for a query.

        Parameters
        ----------
        query : str
            User query

        top_k : int
            Number of chunks to return

        Returns
        -------
        list[RetrievedChunk]
        """

        if not isinstance(query, str):
            raise TypeError(
                f"query must be str, got {type(query).__name__}"
            )

        query = query.strip()

        if not query:
            raise ValueError("query cannot be empty")

        logger.info(
            "Retrieving documents for query='%s'",
            query,
        )

        query_vector = self.embedding_generator.embed_query(query)

        candidate_k = 20

        vector_results = self.vector_store.search(
            query_vector=query_vector,
            top_k=candidate_k,
            ticker=ticker,
            document_type=document_type,
        )

        bm25_results = self.bm25.search(
            query=query,
            top_k=candidate_k,
            ticker=ticker,
            document_type=document_type,
        )

        fused_results = rrf_fusion(
            vector_results,
            bm25_results,
        )

        reranked_results = self.reranker.rerank(
            query=query,
            chunks=fused_results,
            top_k=top_k,
        )
        
        search_results = reranked_results
        
        logger.info(
            "Vector=%d BM25=%d Final=%d",
            len(vector_results),
            len(bm25_results),
            len(search_results),
        )

        retrieved_chunks: list[RetrievedChunk] = []

        for result in search_results:


            retrieved_chunks.append(
                RetrievedChunk(
                    score=result.get(
                        "score",
                        result.get("bm25_score", 0.0)
                    ),

                    chunk_id=result["chunk_id"],
                    text=result["text"],
                    length=result.get("length", len(result["text"])),

                    ticker=result["ticker"],
                    document_type=result["document_type"],
                    file_name=result["file_name"],
                )
            )

        logger.info(
            "Retrieved %d chunks",
            len(retrieved_chunks),
        )

        return retrieved_chunks

    