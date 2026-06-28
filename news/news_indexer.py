from __future__ import annotations

import logging
from datetime import datetime

from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore

from news.news_fetcher import NewsFetcher
from news.news_chunker import NewsChunker
from news.news_registry import NewsRegistry

logger = logging.getLogger(__name__)


class NewsIndexer:
    """
    End-to-end News Indexing Pipeline.

    News Provider
          ↓
    Registry
          ↓
    Chunk
          ↓
    Embedding
          ↓
    Qdrant
    """

    def __init__(
        self,
        fetcher: NewsFetcher,
        embedding_generator: EmbeddingGenerator,
        vector_store: QdrantVectorStore,
    ) -> None:

        self.fetcher = fetcher

        self.registry = NewsRegistry()

        self.chunker = NewsChunker()

        self.embedding_generator = embedding_generator

        self.vector_store = vector_store

    def index_company_news(
        self,
        ticker: str,
        company_name: str,
    ) -> int:
        """
        Fetch and index all latest news for one company.
        """

        articles = self.fetcher.fetch_company_news(
            ticker=ticker,
            company_name=company_name,
        )

        logger.info(
            "Fetched %d article(s) for %s",
            len(articles),
            ticker,
        )

        indexed_count = 0

        for article in articles:

            news_hash = self.registry.generate_hash(
                title=article.title,
                summary=article.summary,
                source=article.source,
            )

            if self.registry.exists(news_hash):

                logger.info(
                    "Already indexed : %s",
                    article.title,
                )

                continue

            chunk = self.chunker.chunk(article)

            embedded_chunk = (
                self.embedding_generator.generate_embeddings(
                    [chunk]
                )
            )

            self.vector_store.upsert_documents(
                embedded_chunk
            )

            self.registry.add(
                news_hash,
                {
                    "ticker":
                        article.ticker,

                    "company_name":
                        article.company_name,

                    "title":
                        article.title,

                    "source":
                        article.source,

                    "url":
                        article.url,

                    "published_at":
                        article.published_at.isoformat(),

                    "indexed_at":
                        datetime.now().isoformat(),
                },
            )

            indexed_count += 1

        self.registry.save()

        logger.info(
            "%s -> %d new article(s) indexed",
            ticker,
            indexed_count,
        )

        return indexed_count

    def index_all_news(
        self,
        companies: list[dict],
    ) -> int:
        """
        Index news for all companies.
        """

        total = 0

        for company in companies:

            total += self.index_company_news(
                ticker=company["ticker"],
                company_name=company["company_name"],
            )

        logger.info(
            "Total new articles indexed : %d",
            total,
        )

        return total