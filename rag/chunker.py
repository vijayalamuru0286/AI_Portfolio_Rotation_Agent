"""
RAG preprocessing: document chunking for embedding and retrieval.

Resume / interview talking points
----------------------------------
- Implemented configurable text chunking as a dedicated pipeline stage between
  ingestion (PDFLoader) and vector indexing, enabling tunable recall/precision
  without re-parsing source documents.
- Used RecursiveCharacterTextSplitter to respect natural text boundaries
  (paragraphs, sentences) before hard character cuts — a pragmatic choice that
  improves embedding coherence vs. naive fixed-width slicing.
- Exposed chunk metadata (`chunk_id`, `length`) for observability, cost
  estimation, and downstream citation in LLM responses.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from typing import NotRequired

logger = logging.getLogger(__name__)


class ChunkRecord(TypedDict):
    chunk_id: int
    text: str
    length: int

    ticker: NotRequired[str]
    document_type: NotRequired[str]
    file_name: NotRequired[str]


class DocumentChunker:
    """
    Splits long documents into retrieval-sized chunks for RAG indexing.

    Why chunking is required in RAG
    ---------------------------------
    Embedding models and vector stores operate on fixed context windows.
    A 200-page annual report cannot be embedded or retrieved as a single unit:
    the model would truncate or dilute semantics. Chunking creates many small,
    searchable units so a query can match the *specific* passage that answers it
    rather than an entire document average.

    Recall vs. precision tradeoffs
    ------------------------------
    - **Smaller chunks** → higher precision: each vector represents a narrow
      topic, so top-k results are more focused. Risk: relevant context may be
      split across chunks (lower recall).
    - **Larger chunks** → higher recall: more surrounding context per hit.
      Risk: noisy passages rank alongside the answer (lower precision).
    Production systems tune `chunk_size` against domain vocabulary density
    (e.g., dense financial tables vs. narrative MD&A sections).

    Why overlap is important
    ------------------------
    Hard splits can cut mid-sentence or mid-thought. Overlap duplicates a tail
    of chunk N at the head of chunk N+1 so boundary facts (definitions, metric
    names, pronoun antecedents) appear intact in at least one chunk. Typical
    overlap is 10–20% of chunk_size; default here is 200/1000 = 20%.

    Impact on embedding quality
    ---------------------------
    Embeddings encode *local* semantic neighborhoods. Chunks that end abruptly
    produce weaker, ambiguous vectors. Recursive splitting (paragraph → line →
    space → character) keeps syntactic units together, yielding more stable
    cosine similarity at query time.

    Impact on token costs
    ---------------------
    Every chunk is embedded once at index time (embedding API cost ∝ chunk
    count × tokens per chunk). Overlap increases chunk count and duplicates
    tokens across adjacent chunks — a deliberate spend for retrieval quality.
    Smaller `chunk_size` multiplies vectors stored in the index (storage +
    search cost). These defaults (1000 chars, 200 overlap) balance cost and
    quality for general prose; tune per corpus after measuring hit rate@k.
    """

    def __init__(self, chunk_size: int = 1500, chunk_overlap: int = 300) -> None:
        """
        Configure the splitter used for all subsequent chunk_document calls.

        Parameters
        ----------
        chunk_size : int
            Target maximum characters per chunk (LangChain measures length in
            characters for RecursiveCharacterTextSplitter).
        chunk_overlap : int
            Characters repeated between consecutive chunks to preserve context
            at boundaries.

        Raises
        ------
        TypeError
            If chunk_size or chunk_overlap are not integers.
        ValueError
            If chunk_size <= 0, chunk_overlap < 0, or overlap >= chunk_size.
        """
        self._validate_splitter_params(chunk_size, chunk_overlap)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter tries separators in order, falling back
        # to coarser breaks only when needed — better than a single delimiter cut.
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

        logger.debug(
            "DocumentChunker initialized (chunk_size=%d, chunk_overlap=%d)",
            self.chunk_size,
            self.chunk_overlap,
        )

    def chunk_document(self, text: str, metadata=None) -> list[ChunkRecord]:
        """
        Split document text into ordered, metadata-rich chunks.

        Parameters
        ----------
        text : str
            Full document string, typically from PDFLoader.load_pdf().

        Returns
        -------
        list[ChunkRecord]
            Ordered chunks, e.g.
            [{"chunk_id": 1, "text": "...", "length": 923}, ...]

        Raises
        ------
        TypeError
            If `text` is not a string.
        ValueError
            If `text` is empty or whitespace-only.
        RuntimeError
            If LangChain splitting fails unexpectedly.
        """
        normalized = self._validate_and_normalize_text(text)

        try:
            raw_chunks = self._splitter.split_text(normalized)
        except Exception as exc:
            # Catch broad failures from LangChain (regex, encoding edge cases)
            # and re-raise with context for pipeline alerting.
            logger.error("Text splitting failed: %s", exc)
            raise RuntimeError(
                f"Document chunking failed: {exc}"
            ) from exc

        if not raw_chunks:
            raise ValueError(
                "Splitter returned no chunks despite non-empty input text"
            )

        records: list[ChunkRecord] = []

        for index, chunk_text in enumerate(raw_chunks, start=1):
            stripped = chunk_text.strip()
            if not stripped:
                # Skip zero-length fragments; overlap logic can occasionally
                # emit whitespace-only segments on exotic inputs.
                logger.warning("Skipping empty chunk at index %d", index)
                continue

            chunk_record = ChunkRecord(
                chunk_id=len(records) + 1,
                text=stripped,
                length=len(stripped),
            )

            if metadata:
                chunk_record.update(metadata)

            records.append(chunk_record)

        if not records:
            raise ValueError(
                "All splitter output was empty after normalization"
            )

        logger.info(
            "Chunked document: %d character(s) → %d chunk(s) "
            "(chunk_size=%d, overlap=%d)",
            len(normalized),
            len(records),
            self.chunk_size,
            self.chunk_overlap,
        )
        return records

    @staticmethod
    def _validate_splitter_params(
        chunk_size: int, chunk_overlap: int
    ) -> None:
        """Fail fast on invalid splitter configuration."""
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
            raise TypeError(
                f"chunk_size must be int, got {type(chunk_size).__name__}"
            )
        if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
            raise TypeError(
                f"chunk_overlap must be int, got {type(chunk_overlap).__name__}"
            )
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(
                f"chunk_overlap must be non-negative, got {chunk_overlap}"
            )
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )

    @staticmethod
    def _validate_and_normalize_text(text: str) -> str:
        """Ensure input is a non-empty string suitable for splitting."""
        if not isinstance(text, str):
            raise TypeError(
                f"text must be str, got {type(text).__name__}"
            )

        normalized = " ".join(text.split())
        if not normalized:
            raise ValueError("text must not be empty or whitespace-only")

        return normalized
