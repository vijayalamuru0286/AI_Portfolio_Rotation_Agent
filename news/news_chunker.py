from __future__ import annotations

from news.news_models import NewsArticle


class NewsChunker:

    """
    Converts a NewsArticle into a RAG chunk.

    Unlike PDFs, each news article is typically
    represented as a single chunk.
    """

    def chunk(
        self,
        article: NewsArticle,
    ) -> dict:

        text = (
            f"{article.title}\n\n"
            f"{article.summary}"
        )

        return {

            "chunk_id": 1,

            "text": text,

            "length": len(text),

            "ticker": article.ticker,

            "document_type": "NEWS",

            "file_name": article.url,

            "source": article.source,

            "published_at":
                article.published_at.isoformat(),

            "company_name":
                article.company_name,
        }