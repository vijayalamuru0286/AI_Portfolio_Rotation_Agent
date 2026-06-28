import logging

from news.news_fetcher import NewsFetcher
from news.mock_provider import MockNewsProvider



logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

provider = MockNewsProvider()

fetcher = NewsFetcher(
    providers=[provider]
)


vector_store.close()