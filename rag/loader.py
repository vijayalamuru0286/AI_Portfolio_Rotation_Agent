"""
RAG document ingestion: PDF text extraction via PyMuPDF.

Resume / interview talking points
----------------------------------
- Built a reusable ingestion component for a retrieval-augmented pipeline,
  decoupling raw document I/O from chunking and embedding stages.
- Chose PyMuPDF (fitz) for CPU-efficient, dependency-light PDF parsing suitable
  for batch processing of financial filings and research PDFs on local infra.
- Applied defensive validation and structured exception handling so upstream
  orchestration can retry, skip, or surface bad documents without crashing the
  full indexing job.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import fitz  # PyMuPDF — imported as `fitz` per library convention

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


class PDFLoader:
    """
    Loads plain text from PDF files for downstream RAG preprocessing.

    Design decision — class vs. function
    ------------------------------------
    A small class keeps the public API stable (`load_pdf`) while leaving room
    to add configuration later (e.g., page ranges, OCR fallback, metadata
    extraction) without changing call sites in the ingestion pipeline.

    Design decision — PyMuPDF
    -------------------------
    PyMuPDF binds to MuPDF and typically outperforms pure-Python parsers on
    large document batches. For text-native PDFs (annual reports, broker notes),
    `page.get_text()` is sufficient and avoids paid OCR APIs — a practical
    trade-off for portfolio-analysis workloads where latency and cost matter.
    """

    # Separator between pages preserves approximate document structure for
    # chunking heuristics that prefer paragraph boundaries over arbitrary splits.
    _PAGE_SEPARATOR = "\n\n"

    def load_pdf(self, pdf_path: PathLike) -> str:
        """
        Extract and return the full text content of a PDF.

        Parameters
        ----------
        pdf_path : str | pathlib.Path
            Filesystem path to a readable PDF file.

        Returns
        -------
        str
            All page text concatenated in document order.

        Raises
        ------
        TypeError
            If `pdf_path` is not a string or Path.
        ValueError
            If the path is empty or the PDF contains no extractable text.
        FileNotFoundError
            If the file does not exist.
        PermissionError
            If the file exists but cannot be read.
        fitz.FileDataError
            If the file is missing, corrupt, or not a valid PDF.
        RuntimeError
            For unexpected PyMuPDF failures after the document is opened.
        """
        resolved_path = self._resolve_and_validate_path(pdf_path)
        logger.info("Loading PDF: %s", resolved_path)

        # Context manager guarantees the native document handle is released even
        # when extraction fails mid-loop — important for long batch jobs.
        try:
            with fitz.open(resolved_path) as document:
                return self._extract_text_from_document(document, resolved_path)
        except fitz.FileDataError as exc:
            # PyMuPDF raises FileDataError for corrupt/truncated PDFs and some
            # invalid paths; wrap with path context for operational debugging.
            logger.error("Invalid or corrupt PDF: %s", resolved_path)
            raise fitz.FileDataError(
                f"Could not open PDF (invalid or corrupt file): {resolved_path}"
            ) from exc
        except PermissionError:
            logger.error("Permission denied reading PDF: %s", resolved_path)
            raise
        except OSError as exc:
            # Covers unreadable media, stale NFS handles, etc., distinct from
            # logical PDF parsing errors handled above.
            logger.error("OS error while reading PDF %s: %s", resolved_path, exc)
            raise OSError(
                f"Failed to read PDF at {resolved_path}: {exc}"
            ) from exc

    def _resolve_and_validate_path(self, pdf_path: PathLike) -> Path:
        """
        Normalize and validate the input path before touching PyMuPDF.

        Design decision — validate early
        ----------------------------------
        Fail fast on missing files and wrong types so we never pass ambiguous
        input into native code; clearer errors also simplify unit tests and
        pipeline monitoring.
        """
        if not isinstance(pdf_path, (str, Path)):
            raise TypeError(
                f"pdf_path must be str or Path, got {type(pdf_path).__name__}"
            )

        path = Path(pdf_path).expanduser()
        if not str(path).strip():
            raise ValueError("pdf_path must not be empty")

        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        if path.suffix.lower() != ".pdf":
            # Warn but proceed: some exports use non-standard extensions while
            # still being valid PDF bytes — PyMuPDF is the final authority.
            logger.warning(
                "Expected .pdf extension, got %r for %s", path.suffix, path
            )

        return path.resolve()

    def _extract_text_from_document(
        self, document: fitz.Document, source_path: Path
    ) -> str:
        """
        Iterate all pages and join extracted text.

        Design decision — page-ordered concatenation
        ------------------------------------------------
        RAG chunkers often rely on reading order; iterating `range(len(doc))`
        preserves publisher layout order better than ad-hoc text dumps.

        Resume note: demonstrates awareness that ingestion quality directly
        bounds retrieval recall — garbage text in means poor embeddings out.
        """
        if document.page_count == 0:
            raise ValueError(f"PDF has no pages: {source_path}")

        page_texts: list[str] = []

        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)
                # "text" mode returns plain UTF-8 suitable for tokenizers;
                # avoids HTML-like markup from other extraction modes.
                raw_text = page.get_text("text")
            except RuntimeError as exc:
                logger.error(
                    "Failed to extract page %d from %s: %s",
                    page_index,
                    source_path,
                    exc,
                )
                raise RuntimeError(
                    f"Text extraction failed on page {page_index} of {source_path}"
                ) from exc

            cleaned = " ".join(raw_text.split())
            if cleaned:
                page_texts.append(cleaned)

        if not page_texts:
            raise ValueError(
                f"No extractable text found in PDF (possibly scanned/image-only): "
                f"{source_path}"
            )

        combined = self._PAGE_SEPARATOR.join(page_texts)
        logger.info(
            "Extracted %d non-empty page(s), %d character(s) from %s",
            len(page_texts),
            len(combined),
            source_path,
        )
        return combined
