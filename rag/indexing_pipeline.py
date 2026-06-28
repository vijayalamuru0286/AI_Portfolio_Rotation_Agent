from __future__ import annotations

import logging
from pathlib import Path

from rag.loader import PDFLoader
from rag.chunker import DocumentChunker
from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore

from rag.bm25_store import BM25Store

from ingestion.registry import DocumentRegistry
from ingestion.hash_utils import compute_file_hash

from ingestion.company_master import CompanyMaster

logger = logging.getLogger(__name__)


class IndexingPipeline:
    """
    End-to-end document indexing pipeline.

    PDF
      ↓
    Text Extraction
      ↓
    Chunking
      ↓
    Embedding
      ↓
    Qdrant
    """

    def __init__(self) -> None:

        self.loader = PDFLoader()

        self.chunker = DocumentChunker(
            chunk_size=1500,
            chunk_overlap=300,
        )

        self.embedding_generator = EmbeddingGenerator()

        self.vector_store = QdrantVectorStore(
            embedding_dimension=
            self.embedding_generator.embedding_dimension
        )

        self.company_master = CompanyMaster()

        self.registry = DocumentRegistry()

    def index_docs_folder(
        self,
        docs_root: str = "docs",
    ) -> None:
        """
        Scan docs folder recursively and index all PDFs.
        """

        docs_path = Path(docs_root)

        if not docs_path.exists():
            raise FileNotFoundError(
                f"Docs folder not found: {docs_root}"
            )

        pdf_files = list(
            docs_path.rglob("*.pdf")
        )

        logger.info(
            "Found %d PDF files",
            len(pdf_files)
        )

        all_chunks = []
        for pdf_file in pdf_files:

            try:
                chunks = self.index_single_pdf(pdf_file)

                all_chunks.extend(chunks)

            except Exception as exc:

                logger.exception(
                    "Failed indexing %s : %s",
                    pdf_file,
                    exc,
                )

        logger.info(
            "Indexing complete...."
        )

        bm25 = BM25Store()

        bm25.build(all_chunks)

        bm25.save("bm25.pkl")

    def index_single_pdf(
        self,
        pdf_path: Path,
    ) -> int:

        logger.info(
            "Processing PDF: %s",
            pdf_path.name,
        )
        
        file_hash = compute_file_hash(pdf_path)

        if self.registry.exists(file_hash):

            logger.info(
                "Skipping already indexed file: %s",
                pdf_path.name,
            )

            return []

        ticker = self._extract_ticker(pdf_path)

        company = self.company_master.get_company(
            ticker
        )

        document_type = self._extract_document_type(
            pdf_path.name
        )

        text = self.loader.load_pdf(pdf_path)

        chunks = self.chunker.chunk_document(text)

        for chunk in chunks:

            chunk["ticker"] = ticker

            chunk["company_name"] = company["company_name"]

            chunk["sector"] = company["sector"]

            chunk["industry"] = company["industry"]

            chunk["document_type"] = document_type

            chunk["file_name"] = pdf_path.name

        embedded_chunks = (
            self.embedding_generator.generate_embeddings(
                chunks
            )
        )

        self.vector_store.upsert_documents(
            embedded_chunks
        )

        self.registry.add(
            file_hash,
            {
                "file_name": pdf_path.name,
                "ticker": ticker,
                "document_type": document_type,
                "chunks": len(embedded_chunks),
            },
        )

        self.registry.save()

        return embedded_chunks

    @staticmethod
    def _extract_ticker(
        pdf_path: Path,
    ) -> str:
        """
        docs/ABB/ABB_Concall.pdf
              ↑
           ticker
        """

        return pdf_path.parent.name.upper()

    @staticmethod
    def _extract_document_type(
        file_name: str,
    ) -> str:

        lower = file_name.lower()

        if "concall" in lower:
            return "CONCALL"

        if "investor" in lower:
            return "INVESTOR_PRESENTATION"

        if "annual" in lower:
            return "ANNUAL_REPORT"

        if "quarter" in lower:
            return "QUARTERLY_REPORT"

        return "UNKNOWN"