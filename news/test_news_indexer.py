import logging

from news.news_fetcher import NewsFetcher
from news.mock_provider import MockNewsProvider
from news.news_indexer import NewsIndexer

from rag.embedding import EmbeddingGenerator
from rag.vector_store import QdrantVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

provider = MockNewsProvider()

fetcher = NewsFetcher(
    providers=[provider]
)

embedding_generator = EmbeddingGenerator()

vector_store = QdrantVectorStore(
    embedding_dimension=
    embedding_generator.embedding_dimension
)

indexer = NewsIndexer(
    fetcher=fetcher,
    embedding_generator=embedding_generator,
    vector_store=vector_store,
)

indexer.index_company_news(
    ticker="DATAPATTERNS",
    company_name="Data Patterns",
)

vector_store.close()
